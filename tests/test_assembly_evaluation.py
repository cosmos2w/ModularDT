"""CPU tests for candidate support, exact preservation, and TRAIN retrieval."""

import csv
import json

import numpy as np
import pytest
import torch
from channelthermal.inverse import assembly_evaluation
from channelthermal.inverse.assembly_evaluation import Evaluator, geometry_penalty


@pytest.fixture
def public_bank(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    definitions = {
        "middle_mean_T": ("temperature", "area_mean", "middle_fluid"),
        "outlet_mean_T": ("temperature", "area_mean", "outlet_fluid"),
        "upper_peak_T": ("temperature", "maximum", "upper_fluid"),
        "lower_mean_u": ("u", "area_mean", "lower_fluid"),
        "material_peak_T": ("module_internal_temperature", "maximum", "all_present_disk_samples"),
        "pressure_drop": ("p", "area_mean_inlet_minus_outlet", "inlet_strip,outlet_strip"),
        "q12_p": ("p", "point", "q12"),
        "q18_T": ("temperature", "point", "q18"),
    }
    metadata = {
        "terms": {
            name: {"field": field, "operator": operator, "support": support}
            for name, (field, operator, support) in definitions.items()
        },
        "train_quantiles": {name: [0.0, 0.5, 1.0, 1.5, 50.0] for name in definitions},
        "rectangles": {
            "middle_fluid": [3.0, 9.0, 0.0, 6.0],
            "outlet_fluid": [9.0, 12.0, 0.0, 6.0],
            "upper_fluid": [0.0, 12.0, 3.0, 6.0],
            "lower_fluid": [0.0, 12.0, 0.0, 3.0],
            "inlet_strip": [0.0, 0.96, 0.0, 6.0],
            "outlet_strip": [11.04, 12.0, 0.0, 6.0],
        },
        "minimum_requested_rectangle_fluid_fraction": 0.8,
        "cell_area": (12.0 / 128) * (6.0 / 64),
    }
    queries = []
    for iy in (7, 23, 39, 55):
        for ix in (7, 23, 39, 55, 71, 87, 103, 119):
            queries.append(
                {
                    "query_id": f"q{len(queries):02d}",
                    "ix": ix,
                    "iy": iy,
                    "xy": [(ix + 0.5) * 12.0 / 128, (iy + 0.5) * 6.0 / 64],
                }
            )
    (dataset / "kpi_requests.json").write_text(json.dumps(metadata))
    (dataset / "public_queries.json").write_text(json.dumps({"queries": queries}))
    return tmp_path


def _request(*terms, **fixed):
    return {
        "requirements": [{"observable": name, "lower": lower, "upper": upper} for name, lower, upper in terms],
        "fixed": fixed,
    }


def test_geometry_penalty_has_active_pair_and_bound_gradients():
    members = torch.tensor(
        [
            [[2.0, 2.0, 1.0], [2.55, 2.0, 1.0], [float("nan")] * 3],
            [[11.15, 5.6, 0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[float("nan")] * 3] * 3,
        ],
        requires_grad=True,
    )
    active = torch.tensor([[True, True, False], [True, False, False], [False, False, False]])
    penalty = geometry_penalty(members, active)
    torch.testing.assert_close(penalty, torch.tensor([0.25, 0.05**2 + 0.1**2 + 0.2**2, 0.0]))
    penalty.sum().backward()
    assert members.grad[0, 0, 0] > 0 > members.grad[0, 1, 0]
    assert (members.grad[~active] == 0).all()
    assert torch.isfinite(members.grad).all()


def test_scoring_uses_full_native_support_and_fails_missing_required_observations(public_bank, monkeypatch):
    evaluator = Evaluator(public_bank)
    snapshot = {
        "epoch": 2138,
        "experiment_identity": {
            "recipe": {
                "name": "2026-12-14_Protected_Factual_Response_Retained_Activations_Thermal_Train600_Fresh_R17_22",
            }
        },
        "parameter_averaging_state": {"start_epoch": 1000, "half_life_epochs": 50.0, "count": 1139},
    }
    model = object()
    restores = []

    def load(path, *, map_location):
        assert path == public_bank / "teacher/latest_snapshot.pt"
        assert map_location == "cpu"
        return snapshot

    def restore(checkpoint, *, device, weights):
        assert checkpoint is snapshot and device == "cpu" and weights == "averaged"
        restores.append(weights)
        return model

    def native(predictor, design, *, tau, mode):
        assert predictor is model and mode == "full" and not torch.is_grad_enabled()
        x, y = design.fluid_xy_source.T
        fluid = design.fluid_valid.copy()
        if design.structure["re"].item() == 60.0:
            fluid[x < 0.96] = False
        assert design.structure["material_params"][0, 0].item() == pytest.approx(0.9 / design.structure["re"].item())
        fields = {
            name: {"prediction": torch.as_tensor(prediction), "mask": torch.as_tensor(fluid)}
            for name, prediction in (
                ("flow/u", np.full_like(x, 1.25)),
                ("flow/v", x),
                ("flow/p", 12.0 - x),
                ("flow/omega", x + y),
                ("temperature/fluid", 2.0 * x + y),
            )
        }
        fields["temperature/material"] = {
            "prediction": torch.tensor([[1.0, 9.0, 1000.0]]),
            "mask": torch.tensor([[True, True, False]]),
        }
        return {"fields": fields, "work": {"native_fluid_queries": len(x)}}

    monkeypatch.setattr(assembly_evaluation, "load_trusted_checkpoint", load)
    monkeypatch.setattr(assembly_evaluation, "restore_relation_anchored_predictor", restore)
    monkeypatch.setattr(assembly_evaluation, "score_native_design", native)
    expected = {
        "middle_mean_T": 15.0,
        "outlet_mean_T": 24.0,
        "upper_peak_T": 29.859375,
        "lower_mean_u": 1.25,
        "material_peak_T": 9.0,
        "pressure_drop": 11.0625,
        "q12_p": 5.296875,
        "q18_T": 11.109375,
    }
    valid = evaluator.score(_request(*((name, value, value) for name, value in expected.items())), [[2, 1.5, 1]], 50.0)
    assert valid["success"] and valid["values"] == expected
    assert set(valid["margins"].values()) == {0.0}
    assert valid["coverage"]["all_present_disk_samples"] == {"valid": 2, "total": 3}
    assert valid["work"]["native_fluid_queries"] == 128 * 64
    assert np.asarray(valid["public_fields"]).shape == (32, 5)

    point = evaluator.compiler.positions[18].tolist()
    missing = evaluator.score(
        _request(("q18_T", 0.0, None), ("pressure_drop", 0.0, None), ("outlet_mean_T", 24.5, None)),
        [[*point, 1.0]],
        60.0,
    )
    assert missing["valid_geometry"] and not missing["success"]
    assert missing["missing_observables"] == ["pressure_drop", "q18_T"]
    assert missing["coverage"]["inlet_strip"]["fraction"] == 0.0
    assert missing["violations"] == {"outlet_mean_T": 0.5, "pressure_drop": None, "q18_T": None}
    assert missing["public_valid"][18] is False and missing["public_fields"][18] == [None] * 5
    unrequested = evaluator.score(_request(("outlet_mean_T", 24.0, 24.0)), [[*point, 1.0]], 60.0)
    assert unrequested["success"]
    assert restores == ["averaged"]
    json.dumps(missing, allow_nan=False)


def test_invalid_geometry_skips_replay_and_checks_fixed_values_exactly(public_bank):
    evaluator = Evaluator(public_bank)
    fixed = [5.123456789, 2.0, 1.0]
    request = _request(("middle_mean_T", None, 50.0), count=2, re=50.0, member=fixed)
    shifted = float(np.float32(fixed[0]))
    result = evaluator.score(request, [[shifted, 2.0, 1.0], [5.5, 2.0, 1.0]], 60.0)
    assert not result["success"] and not result["valid_geometry"] and not result["work"]
    assert set(result["invalid_reasons"]) == {"fixed_reynolds_number_changed", "fixed_member_changed", "pair_clearance"}
    assert result["geometry_margins"]["pair_clearance"] < 0.0
    assert result["timing_seconds"]["native_replay"] == 0.0
    tiny_shortfall = evaluator.score(
        _request(("middle_mean_T", None, 50.0), count_range=[1, 2]), [[float(np.nextafter(1.45, 0.0)), 2.0, 1.0]], 50.0
    )
    assert tiny_shortfall["invalid_reasons"] == ["x_lower"]


def test_retrieval_and_permutation_invariant_copy_detection(public_bank):
    first = [2.000000041, 2.0, 1.0]
    second = [5.000000041, 3.0, 1.5]
    dataset = public_bank / "dataset"
    sample_rows = [
        ([first, second], 50.0, False),
        ([first, second], 50.0, False),
        ([second, first], 60.0, True),
        ([first, second], 70.0, True),
    ]
    evaluator = Evaluator(public_bank)
    names = tuple(evaluator.compiler.metadata["terms"])
    with (
        (dataset / "training_designs.jsonl").open("w") as designs,
        (dataset / "train_factual_kpis.csv").open("w", newline="") as kpis,
    ):
        csv_rows = csv.DictWriter(kpis, ["case_id", *names])
        csv_rows.writeheader()
        for row, (members, control, available) in enumerate(sample_rows):
            case_id = f"{row + 1:04}"
            designs.write(
                json.dumps(
                    {
                        "case_id": case_id,
                        "source_split": "train",
                        "source_row": row,
                        "train_mask": True,
                        "centers": [member[:2] for member in members],
                        "heat_powers": [member[2] for member in members],
                        "condition": {"re": control},
                        "use_as_unique_state": row != 1,
                    }
                )
                + "\n"
            )
            csv_rows.writerow({"case_id": case_id, "q18_T": 1.0 if available else None})

    request = _request(("q18_T", 1.0, 1.0), count_range=[2, 3], members=[second])
    assert evaluator.retrieve(request) == "0003"
    assert evaluator.retrieve(_request(("q18_T", 1.0, None), re=50.0)) is None
    rounded_fixed = np.asarray(second, dtype=np.float32).tolist()
    assert evaluator.retrieve(_request(("q18_T", 1.0, None), member=rounded_fixed)) is None

    full = evaluator.nearest(request, [second, first], 50.0)
    assert full["coordinate"] == {"case_id": "0001", "rms": 0.0}
    assert full["state"] == {"case_id": "0001", "rms": 0.0}
    assert full["free_coordinate"]["rms"] == 0.0
    assert all(full[key] for key in ("coordinate_copy", "state_copy", "exact_coordinate_copy", "exact_state_copy"))

    rounded = evaluator.nearest(request, [second, np.asarray(first, dtype=np.float32).tolist()], 50.0)
    assert rounded["coordinate_copy"] and rounded["state_copy"]
    assert not rounded["exact_coordinate_copy"] and not rounded["exact_state_copy"]
    assert rounded["free_coordinate"]["rms"] == pytest.approx(first[0] - 2.0)

    changed_control = evaluator.nearest(request, [second, first], 80.0)
    assert changed_control["coordinate_copy"] and not changed_control["state_copy"]
    assert not changed_control["count_control_seen_in_train"] and changed_control["state"]["case_id"] == "0004"
