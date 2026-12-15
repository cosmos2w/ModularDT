from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from channelthermal.inverse.assembly_bank import RequestCompiler, RequestError, load_bank

from honf_inverse_core.assembly.bank import align_ids, dense_role_reads, geometry_membership, standardize_targets
from honf_inverse_core.assembly.types import Normalization

ROUND = (
    Path(__file__).resolve().parents[1]
    / "diagnostics"
    / "generated"
    / "2026-12-15_Round-1_Query_Guided_Assembly__query-guided-self-assembly"
)


def _request(*observables, **fixed):
    return {"fixed": fixed, "requirements": [{"observable": observable, "lower": 1.0} for observable in observables]}


@pytest.fixture
def compiler(monkeypatch):
    terms = {
        "outlet_mean_T": {"operator": "area_mean", "support": "outlet"},
        "material_peak_T": {"operator": "maximum", "support": "all_present_disk_samples"},
        "pressure_drop": {"operator": "area_mean_inlet_minus_outlet", "support": "inlet,outlet"},
        "q12_p": {"operator": "point", "support": "q12"},
    }
    metadata = {
        "terms": terms,
        "rectangles": {"inlet": [0.0, 0.96, 0.0, 6.0], "outlet": [11.04, 12.0, 0.0, 6.0]},
        "train_quantiles": {observable: [0.0, 1.0, 2.0, 3.0, 4.0] for observable in terms},
        "cell_area": 0.0087890625,
    }
    dataset = {
        "kpi_requests.json": metadata,
        "public_queries.json": {
            "queries": [
                {"query_id": name, "ix": ix, "iy": iy, "xy": [(ix + 0.5) * 0.09375, (iy + 0.5) * 0.09375]}
                for name, ix, iy in (("inlet_point", 7, 7), ("q12", 16, 16), ("outlet_point", 119, 7))
            ]
        },
    }

    # The compiler works with neither a private training nor an evaluator file.
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda path, **_: json.dumps(dataset[path.name]))
        return RequestCompiler(Path("unused"))


def _normalization():
    return Normalization(
        torch.tensor([1.45, 1.0, 0.5]),
        torch.tensor([10.55, 5.0, 2.0]),
        torch.zeros(3),
        torch.ones(3),
        torch.zeros(1),
        torch.ones(1),
        torch.ones(1, dtype=torch.bool),
    )


def test_compiler_preserves_bounds_support_and_source_precision(compiler):
    request = _request("pressure_drop", "material_peak_T", "q12_p")
    request["requirements"].append({"observable": "pressure_drop", "upper": 3.0})
    reverse = {**request, "requirements": list(reversed(request["requirements"]))}
    norm = _normalization()
    batch = compiler.compile([request, reverse], norm)
    for field in fields(batch):
        tensor = getattr(batch, field.name)
        assert torch.equal(tensor[0], tensor[1]), field.name
    assert batch.term_mask[0].tolist() == [True, True, True]
    assert batch.support[0].T.tolist() == [[0, 0, 0], [1, 0, -1], [0, 1, 0]]
    assert batch.terms[0, 1, -5:-1].tolist() == [-0.5, 0.5, 1, 1]
    assert batch.terms[0, 2, -5:-1].tolist() == [-0.5, 0.0, 1, 0]
    assert batch.count.tolist() == batch.control.tolist() == [-1, -1]

    inventory = [(3.123456789012345, 2.0, 1.876543210987654), (8.0, 3.0, 0.8)]
    completion = _request("outlet_mean_T", members=inventory, re=50, count_range=(1, 4))
    assert compiler.parse(completion).fixed_members == tuple(inventory)
    conditioned = compiler.compile([completion, request], norm)
    allowed = torch.tensor(compiler.counts)[conditioned.allowed[0]]
    assert allowed.tolist() == [2, 3, 4]
    assert conditioned.control[0] == compiler.controls.index(50)
    assert conditioned.fixed_mask.tolist() == [[True, True], [False, False]]
    torch.testing.assert_close(norm.decode(conditioned.fixed[0]), torch.tensor(inventory))
    assert not conditioned.fixed[1].any()

    # This count/control pairing does not occur in the real Thermal TRAIN bank.
    cross = compiler.parse(_request("outlet_mean_T", count=5, re=50))
    assert cross.allowed_counts == (5,)
    assert cross.re == 50
    extrapolated = compiler.parse({"requirements": [{"observable": "outlet_mean_T", "lower": 7.0}]})
    assert extrapolated.extrapolated_observables == ("outlet_mean_T",)


@pytest.mark.parametrize(
    "payload,status,detail",
    [
        (_request("unknown"), "unsupported", "Unknown observable"),
        (_request("q12_p", re=170), "unsupported", "Reynolds"),
        (_request("q12_p", nu=0.01), "unsupported", "nu"),
        (_request("q12_p", count=8), "unsupported", "Fixed count"),
        (_request("q12_p", count_range=[11, 11]), "unsupported", "no supported count"),
        (_request("q12_p", count_range=[4, 2]), "conflict", "empty intersection"),
        (_request("q12_p", count=2, count_range=[3, 4]), "conflict", "empty intersection"),
        (_request("q12_p", member=[1.546875, 1.546875, 1.0]), "conflict", "required q12_p fluid point"),
        (_request("q12_p", member=[0.0, 2.0, 1.0]), "conflict", "physical bounds"),
        (_request("q12_p", members=[[3.0, 2.0, 1.0], [3.2, 2.5, 1.0]]), "conflict", "center separation"),
        (_request("q12_p", count=1, members=[[3.0, 2.0, 1.0], [5.0, 2.0, 1.0]]), "conflict", "fixed inventory"),
        ({**_request("q12_p"), "case_id": "0001"}, "unsupported", "only fixed and requirements"),
        (
            {"requirements": [{"observable": "q12_p", "lower": 2.0}, {"observable": "q12_p", "upper": 1.0}]},
            "conflict",
            "empty intersection",
        ),
    ],
)
def test_compiler_reports_specific_conflicts_and_unsupported_inputs(compiler, payload, status, detail):
    with pytest.raises(RequestError, match=detail) as failure:
        compiler.parse(payload)
    assert failure.value.status == status


def test_sparse_reads_scatter_by_original_id_after_query_alignment():
    rows = align_ids(["north", "south"], ["south", "north"], label="synthetic query axis")
    actual = dense_role_reads(
        np.array([0, 1, 0, 0]),
        np.array([42, 5, 5, 42]),
        np.array([0.2, 0.1, 0.5, 0.3]),
        rows,
        np.array([5, 42]),
        label="member reads",
    )
    np.testing.assert_allclose(actual, [[0.1, 0.0], [0.5, 0.5]])
    with pytest.raises(ValueError, match="unknown original ID 17"):
        dense_role_reads(np.array([0]), np.array([17]), np.array([0.5]), rows, np.array([5, 42]), label="member reads")
    with pytest.raises(ValueError, match="missing IDs"):
        align_ids(["north", "east"], ["south", "north"], label="synthetic query axis")


def test_train_standardization_uses_only_measured_fluid_and_masks_constant_channels():
    raw = np.array([[[0.2, 0.2], [0.8, 0.3]], [[0.5, 0.5], [0.0, 0.0]]])
    active = np.array([[True, True], [True, False]])
    fields = np.array([[[1, 10], [np.nan, np.nan]], [[1e6, -3], [3, 10]]])
    valid = np.array([[True, False], [False, True]])
    contexts = np.array([[[1, 4], [9, 4]], [[17, 4], [25, 4]]])
    norm, members, query = standardize_targets(raw, active, np.zeros(2), np.ones(2), fields, valid, contexts)
    assert norm.query_mean.tolist() == [2.0, 10.0, 13.0, 4.0]
    assert norm.query_variable.tolist() == [True, False, True, False]
    assert query[..., 0].tolist() == [[-1, 0], [0, 1]]
    assert not query[..., 1::2].any()
    assert torch.all(query[..., 2][~torch.from_numpy(valid)] != 0)
    assert not members[~torch.from_numpy(active)].any()
    torch.testing.assert_close(norm.decode(members[active]), torch.tensor(raw[active], dtype=torch.float32))


def test_geometry_entropy_uses_only_positive_multi_member_rows():
    positions = np.array([[0.0, 0.3], [0.9, 0.3], [0.4, 0.4]])
    centers = np.array([[[0.1, 0.3], [0.8, 0.3], [0, 0]], [[0.6, 0.3], [0, 0], [0, 0]]])
    active = np.array([[True, True, False], [True, False, False]])
    honf = np.array([[[0.9, 0.1, 0], [0.2, 0.8, 0], [0, 0, 0]], [[1, 0, 0], [1, 0, 0], [0, 0, 0]]])
    mass = np.array([[0.2, 0.4, 0], [0.4, 0.8, 0]])
    geometry, diagnostics = geometry_membership(positions, centers, active, honf, mass)
    assert diagnostics["eligible_entropy_rows"] == 2
    assert abs(diagnostics["entropy_residual"]) < 1e-10
    np.testing.assert_allclose(geometry.sum(-1), (mass > 0).astype(float))
    assert np.all(geometry[:, :, 2] == 0)
    assert np.all(geometry[1, :2, 0] == 1)


@pytest.fixture(scope="module")
def actual_bank():
    if not ROUND.is_dir():
        pytest.skip("The prepared Thermal TRAIN bank is stored locally")
    return load_bank(ROUND)


def test_prepared_train_loader_and_public_validation_requests(actual_bank):
    bank = actual_bank
    assert bank.diagnostics["teacher_epoch"] == 2138
    assert bank.diagnostics["teacher_weights"] == "averaged"
    assert bank.diagnostics["fit_associations"] == 7593
    assert bank.diagnostics["eligible_entropy_rows"] == 16320
    assert abs(bank.diagnostics["entropy_residual"]) < 1e-9
    assert bank.queries.shape == (600, 32, 389)
    assert bank.encoded_queries.shape == (600, 32, 128)
    assert bank.honf.shape == bank.geometry.shape == (600, 32, 12)
    assert int(bank.valid.sum()) == 18383
    assert bank.weights.dtype == torch.float64
    assert bank.weights.sum().item() == pytest.approx(1.0)
    assert not bank.queries[..., : bank.spec.field_dim][~bank.valid].any()
    assert bank.public.terms.shape[:2] == (106, 2)
    assert bank.public.allowed.all() and not bank.public.fixed_mask.any()
    torch.testing.assert_close(bank.honf.sum(-1), (bank.strength[..., 0] > 0).float())

    validation_rows = (ROUND / "intervals" / "validation_public.jsonl").read_text().splitlines()
    order = json.loads((ROUND / "checks" / "training_join.json").read_text())["ordered_validation_rows_zero_based"]
    compiler = RequestCompiler(ROUND)
    validation = compiler.compile([json.loads(validation_rows[row]) for row in order], bank.norm)
    assert validation.terms.shape[:2] == (45, 3)
    assert int(validation.fixed_mask.sum()) == 9


def test_identical_public_draw_after_switching_private_witness(actual_bank):
    from honf_inverse_core.assembly.batches import Draws, Provider
    from honf_inverse_core.assembly.network import AssemblyNetwork
    from honf_inverse_core.assembly.sampling import sample

    bank = actual_bank
    # Two distinct counts and control settings share an interval request.
    indices = [bank.case_ids.index(key) for key in ("0001", "0008")]
    assert bank.count[indices[0]] != bank.count[indices[1]]
    assert bank.control[indices[0]] != bank.control[indices[1]]
    assert all(0 in bank.requests[index] for index in indices)
    public = []
    for index in indices:
        free = torch.tensor([True])
        draw = Draws(torch.tensor([index]), torch.tensor([0]), free, free, torch.tensor([-1]))
        batch = Provider(bank, 378).batch(draw, "HONF")
        public.append(batch.public)
    for field in fields(public[0]):
        assert torch.equal(getattr(public[0], field.name), getattr(public[1], field.name))
    for route in ("Joint_Context_Flow", "Shared_Query_Assembly"):
        model = AssemblyNetwork(bank.spec, route).eval()
        first, second = (sample(model, request, bank.norm, seed=20261215) for request in public)
        for frame, other in zip(first.frames, second.frames, strict=True):
            assert torch.equal(frame.members, other.members)
            assert torch.equal(frame.assignment, other.assignment)
            assert torch.equal(frame.fields, other.fields)
