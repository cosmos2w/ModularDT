"""Round-2 public and factual boundaries on the Thermal fixture."""

import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from channelthermal.inverse import local_assembly_data
from channelthermal.inverse.local_assembly import (
    FIELD_CHANNELS,
    QUERY_IDS,
    SUPPORT_REDUCTIONS,
    ThermalLocalCompiler,
    ThermalLocalScales,
    ThermalSupport,
    ThermalTerm,
    geometry_penalty,
    thermal_geometry,
)
from channelthermal.inverse.local_assembly_data import LocalAssemblyProvider

GENERATED = Path(__file__).resolve().parents[1] / "diagnostics" / "generated"
ROUND_1 = GENERATED / "2026-12-15_Round-1_Query_Guided_Assembly__query-guided-self-assembly"
SUPPORT = GENERATED / "2026-12-16_Round-2_Local_Field_Assembly__query-guided-self-assembly" / "support"


@pytest.fixture
def compiler(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    queries = []
    for index, name in enumerate(QUERY_IDS):
        ix, iy = 7 + 16 * (index % 8), 7 + 16 * (index // 8)
        queries.append({"query_id": name, "ix": ix, "iy": iy, "xy": [(ix + 0.5) * 0.09375, (iy + 0.5) * 0.09375]})
    (dataset / "public_queries.json").write_text(json.dumps({"queries": queries}))
    rectangles = {
        "middle_fluid": (3.0, 9.0, 0.0, 6.0),
        "upper_fluid": (0.0, 12.0, 3.0, 6.0),
        "inlet_strip": (0.0, 0.96, 0.0, 6.0),
        "outlet_strip": (11.04, 12.0, 0.0, 6.0),
    }
    (dataset / "kpi_requests.json").write_text(
        json.dumps(
            {
                "rectangles": rectangles,
                "grid_cells_by_support": {
                    "middle_fluid": 4096,
                    "upper_fluid": 4096,
                    "inlet_strip": 640,
                    "outlet_strip": 640,
                },
                "minimum_requested_rectangle_fluid_fraction": 0.8,
            }
        )
    )
    return ThermalLocalCompiler(tmp_path, ThermalLocalScales((1.0, 0.0, 1.0, 0.0, 2.0), (2.0, 1.0, 3.0, 1.0, 4.0)))


def test_typed_public_record_exact_values_ordered_support_and_global_material(compiler):
    difference = ThermalTerm(
        "difference", "temperature", (ThermalSupport("point", "q13"), ThermalSupport("point", "q21")), lower=0.5
    )
    exact = ThermalTerm("point", "p", (ThermalSupport("point", "q13"),), value=2.0, tolerance=0.125)
    material = ThermalTerm(*SUPPORT_REDUCTIONS["material_peak_T"], upper=10.0)
    request = compiler.parse({"count": 4, "re": 90, "terms": list(map(asdict, (difference, exact, material)))})
    record = request.to_record()
    reverse = compiler.parse({**record, "terms": list(reversed(record["terms"]))})
    assert reverse == request
    assert record["budget"]["sum_interval"] == [4.0, 6.0]
    assert record["conditions"]["nu"] == 0.01
    assert record["inventory"]["free"] == [True, True, True]
    with pytest.raises(ValueError, match="unsupported keys"):
        compiler.parse({**record, "source_id": "0472"})
    with pytest.raises(ValueError, match="Inconsistent Thermal public conditions"):
        compiler.parse({**record, "conditions": {**record["conditions"], "nu": 0.02}})

    public = compiler.compile([request, reverse])
    support = public.support[0, :, request.terms.index(difference)]
    assert support[:, 0].nonzero().flatten().tolist() == [13]
    assert support[:, 1].nonzero().flatten().tolist() == [21]
    assert public.global_terms[0, request.terms.index(material)]
    assert not public.support[0, :, request.terms.index(material)].any()
    assert public.measure[0].unique().tolist() == [2.25]
    assert public.observed[0].nonzero().tolist() == [[13, FIELD_CHANNELS.index("p")]]
    assert public.values[0, 13, FIELD_CHANNELS.index("p")].item() == pytest.approx(1 / 3)
    assert torch.equal(public.terms[0], public.terms[1])


def test_native_required_support_and_interval_closure(compiler):
    base = {"count": 4, "re": 90}
    term = ThermalTerm(
        "difference",
        "temperature",
        (ThermalSupport("point", "q13"), ThermalSupport("point", "q21")),
        lower=0.5,
        lower_closed=False,
    )
    fields, valid = np.zeros((32, 5)), np.ones((32, 5), dtype=bool)
    fields[13, -1] = 0.5
    request = compiler.parse({**base, "terms": [asdict(term)]})
    [score] = compiler.score_terms(request, fields, valid, {}, iqrs=[2.0])
    assert score == {
        "value": 0.5,
        "margin": 0.0,
        "error": None,
        "met": False,
        "native_violation": 0.0,
        "open_boundary_failure": True,
        "zero_iqr": False,
        "normalized_violation": 0.0,
    }
    request = compiler.parse({**base, "terms": [{**asdict(term), "lower_closed": True}]})
    assert compiler.score_terms(request, fields, valid, {})[0]["met"]
    valid[21, -1] = False
    assert compiler.score_terms(request, fields, valid, {})[0]["value"] is None
    native_peak = ThermalTerm(*SUPPORT_REDUCTIONS["material_peak_T"], lower=10.0)
    peak = compiler.parse({**base, "terms": [asdict(native_peak)]})
    assert not compiler.score_terms(peak, fields, valid, {})[0]["met"]
    assert compiler.score_terms(peak, fields, valid, {"material_peak_T": 11.0})[0]["met"]


def test_base_pair_uses_same_legal_start_and_noise_and_largest_violation(compiler):
    payload = {"count": 12, "re": 90}
    supports = (ThermalSupport("point", "q13"), ThermalSupport("point", "q21"))
    negative = ThermalTerm("difference", "temperature", supports, upper=-0.5)
    positive = ThermalTerm("difference", "temperature", supports, lower=0.5)
    requests = [compiler.parse({**payload, "terms": [asdict(term)]}) for term in (negative, positive)]
    public = compiler.compile(requests)
    initial, trials = compiler.draw_initial(
        requests, [np.random.default_rng(92), np.random.default_rng(92)], public=public
    )
    assert trials[0] == trials[1]
    assert all(1 <= attempt <= 128 for attempt in trials[0].center_trials)
    assert 1 <= trials[0].power_trials <= 32
    assert torch.equal(initial.members[0], initial.members[1])
    assert torch.equal(initial.fields[0], initial.fields[1])
    assert not thermal_geometry(compiler.scales.decode_members(initial.members[0].numpy()), 12)[1]

    request = compiler.parse({"count": 3, "re": 90})
    public = compiler.compile([request])
    raw = np.zeros((1, 12, 3))
    raw[0, :3] = ((2.0, 2.0, 1.0), (3.045, 2.0, 1.0), (8.0, 4.0, 1.0))
    initial = compiler.encode_initial(public, raw, np.zeros((1, 32, 5)))
    assert thermal_geometry(raw[0, :3], 3)[1] == ["pair_clearance"]
    assert geometry_penalty(initial.members, public).item() == pytest.approx(0.05, abs=1e-6)
    raw[0, :3, 2] = 0.5
    initial = compiler.encode_initial(public, raw, np.zeros((1, 32, 5)))
    assert geometry_penalty(initial.members, public).item() == pytest.approx(1.0)


@pytest.fixture(scope="module")
def factual_bank():
    if not ROUND_1.is_dir() or not SUPPORT.is_dir():
        pytest.skip("The saved Thermal preparation bank and assessment support are local artifacts")
    return LocalAssemblyProvider(ROUND_1, SUPPORT)


def test_factual_membership_calibration_and_lookup_match_support(factual_bank):
    bank = factual_bank
    assert (len(bank.fit_ids), len(bank.dev_ids), len(bank.fit_links), len(bank.dev_links)) == (351, 39, 6453, 715)
    assert {state.group for state in bank.fit_states}.isdisjoint({state.group for state in bank.dev_states})
    assert "teacher" not in bank.training_normalization
    fit_values = np.concatenate([state.fields[state.valid].reshape(-1, 5) for state in bank.fit_states])
    np.testing.assert_array_equal(fit_values.mean(axis=0, dtype=np.float64), bank.scales.field_mean)
    keys = Counter(link.request for link in bank.fit_links if link.family == "contrast")
    assert (len(keys), sum(count > 1 for count in keys.values())) == (747, 369)
    assert len(bank.validation_views) == 39

    with (SUPPORT / "assessment_private.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            request = bank.view(
                int(row["count"]), float(row["re"]), int(row["stencil_index"]), row["family"], row["label_or_level"]
            )
            witness = bank.states_by_id[row["source_id"]]
            assert all(
                score["met"]
                for score in bank.compiler.score_terms(
                    request,
                    witness.fields,
                    witness.valid,
                    witness.reductions,
                )
            ), row
            assert len(bank.fit_answers(request)) == int(row["fit_answers"]), row


def test_teacher_targets_share_member_permutation_and_preserve_common_draws(factual_bank, monkeypatch):
    physical = factual_bank
    actual_loader = local_assembly_data._load_teacher
    requested_ids = []

    def capture(root, compiler, states, *, members):
        requested_ids.append(tuple(state.case_id for state in states))
        return actual_loader(root, compiler, states, members=members)

    monkeypatch.setattr(local_assembly_data, "_load_teacher", capture)
    teacher = LocalAssemblyProvider(ROUND_1, SUPPORT, context=True, members=True)
    assert requested_ids == [physical.fit_ids]
    assert teacher.training_normalization["teacher"]["epoch"] == 2138
    row = physical.fit_ids.index("0470")
    view = physical.fit_views[row][3][0]
    common = physical.batch([row], [view], np.random.default_rng(42))
    supervised = teacher.batch([row], [view], np.random.default_rng(42))
    for actual, expected in (
        (supervised.initial.members, common.initial.members),
        (supervised.initial.fields, common.initial.fields),
        (supervised.target_members, common.target_members),
        (supervised.target_fields, common.target_fields),
        (supervised.time, common.time),
        (supervised.base_center_trials, common.base_center_trials),
        (supervised.base_attribute_trials, common.base_attribute_trials),
    ):
        assert torch.equal(actual, expected)
    assert common.teacher_context is common.teacher_incidence is common.teacher_strength is None
    assert supervised.teacher_context.shape == (1, 32, 384)

    state = physical.fit_states[row]
    raw = np.zeros((1, 12, 3))
    raw[0, : state.count] = state.members[::-1]
    initial = physical.compiler.encode_initial(common.public, raw, np.zeros((1, 32, 5)))
    aligned = teacher.batch([row], [view], np.random.default_rng(55), fixed_time=0.9, initial=initial)
    assert aligned.original_member_ids[0, : state.count].tolist() == list(reversed(state.member_ids))
    assert (aligned.original_member_ids[0, state.count :] == -1).all()
    torch.testing.assert_close(aligned.target_members, initial.members)
    with np.load(ROUND_1 / "teacher" / "train_targets" / "0470.npz", allow_pickle=False) as trace:
        weights = np.zeros((32, state.count))
        columns = {member_id: column for column, member_id in enumerate(reversed(state.member_ids))}
        shares = [columns[member_id] for member_id in trace["original_id_M"]]
        np.add.at(weights, (trace["query_index_M"], shares), trace["coefficient_M"])
        total = weights.sum(axis=-1, keepdims=True)
        expected = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0.0)
        np.testing.assert_allclose(aligned.teacher_incidence[0, :, : state.count], expected, atol=1e-7)
        np.testing.assert_allclose(aligned.teacher_strength[0, :, 0], total.ravel(), atol=1e-7)

    dev = teacher.batch([0], [teacher.validation_views[0]], np.random.default_rng(19), split="dev")
    assert requested_ids == [physical.fit_ids, physical.dev_ids]
    assert dev.state_weight.item() == 1.0
    assert not dev.target_fields[~dev.field_valid].any()
    assert torch.equal(dev.public.values[dev.public.observed], dev.initial.fields[dev.public.observed])
