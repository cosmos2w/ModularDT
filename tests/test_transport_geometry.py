"""Round-4 physical feasibility, source identity and matched control work."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from channelthermal.inverse.local_assembly import (
    AXIS_LENGTHS,
    DOMAIN,
    QUERY_IDS,
    ThermalLocalCompiler,
    ThermalLocalRequest,
    ThermalLocalScales,
    ThermalSupport,
    ThermalTerm,
    sample_legal_base,
)
from channelthermal.inverse.transport_controls import bounded_search, draw_matched_direct
from channelthermal.inverse.transport_geometry import MEMBER_RANGE, SENSOR_DISTANCE, TransportGeometry
from honf_inverse_core.assembly.local_types import LocalSpec


def test_legal_start_keeps_the_original_sampling_law_and_records_work():
    request = ThermalLocalRequest(4, 90, ())
    original, trials = sample_legal_base(4, np.random.default_rng(23))
    geometry = TransportGeometry(request, {})
    start = geometry.start(np.random.default_rng(23))
    assert start.status == "unchanged"
    assert np.array_equal(start.members, original)
    assert np.array_equal(start.raw_members, original)
    assert start.trials == trials
    assert start.displacement_rms == 0 and start.solves == 0
    stress = geometry.start(np.random.default_rng(23), independent=True)
    assert stress.source == "independent_box" and stress.trials is None
    assert np.array_equal(
        stress.raw_members, np.random.default_rng(23).uniform((1.45, 1, 0.5), (10.55, 5, 2), size=(4, 3))
    )
    json.dumps(stress.to_record(), allow_nan=False)


def test_joint_repair_is_bounded_preserves_identity_and_handles_coincident_records():
    request = ThermalLocalRequest(4, 90, ())
    sensors = {"q15": (3.0, 2.0)}
    ids = ("heater-1", "heater-2", "heater-3", "heater-4")
    raw = np.array([[3.0, 2.0, 2.8], [3.0, 2.0, 2.3], [8.0, -0.5, 2.0], [10.0, 4.0, 0.6]])
    free = np.ones_like(raw, dtype=bool)
    free[-1] = False
    geometry = TransportGeometry(request, sensors, member_ids=ids, free=free)
    repaired = geometry.repair(raw)
    assert repaired.status == "repaired" and repaired.failure is None
    assert 1 <= repaired.solves <= 6 and repaired.attempts[-1]["kind"] == "hard"
    assert {"occupied_sensor_q15", "pair_clearance", "y_lower", "budget_upper"} <= set(repaired.raw_failures)
    assert repaired.displacement_rms > 0
    assert np.array_equal(repaired.members[~free], raw[~free])
    assert not geometry.check(repaired.members)[1]
    order = np.array([1, 0, 3, 2])
    permuted = TransportGeometry(request, sensors, member_ids=np.asarray(ids)[order], free=free[order])
    permuted_repair = permuted.repair(raw[order])
    np.testing.assert_allclose(permuted_repair.members, repaired.members[order], atol=1e-7)

    impossible = TransportGeometry(request, sensors, free=np.zeros_like(raw, dtype=bool)).repair(raw)
    assert impossible.members is None and impossible.failure == "fixed_record_outside_box"
    assert impossible.solves == 0
    immovable = np.array([[3.0, 2.0, 1.0], [4.0, 4.0, 1.0], [7.0, 3.0, 1.0], [9.0, 2.0, 1.0]])
    free = np.ones_like(immovable, dtype=bool)
    free[0, :2] = False
    blocked = TransportGeometry(request, sensors, free=free).repair(immovable)
    assert blocked.members is None and blocked.failure == "fixed_clearance_violation"
    json.dumps(blocked.to_record(), allow_nan=False)


def test_move_protects_the_full_segment_and_rechecks_roundtrip():
    request = ThermalLocalRequest(2, 90, ())
    geometry = TransportGeometry(request, {"q15": (3.5, 2.0)})
    current = np.array([[2.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    across = current.copy()
    across[0, 0] = 5.5
    assert not geometry.check(across)[1]
    moved = geometry.move(current, across)
    assert moved.members is not None and moved.solves == 1
    assert moved.members[0, 0] <= 3.5 - SENSOR_DISTANCE
    assert not geometry.check(moved.members)[1]
    assert moved.correction_rms > 0 and not moved.zero
    capped = geometry.move(current, across, step_fraction=0.10)
    assert capped.members is not None
    assert np.abs(capped.accepted_increment / MEMBER_RANGE).max() <= 0.10

    def bad_decoder(candidate):
        value = candidate.copy()
        value[0, :2] = (3.5, 2.0)
        return value

    failed = geometry.move(current, current, roundtrip=bad_decoder)
    assert failed.members is None and failed.failure == "invalid_decoded_projection"
    assert geometry.move(current, across, step_fraction=0).zero


def test_search_uses_one_read_per_slot_and_both_sides_of_one_center():
    geometry = TransportGeometry(ThermalLocalRequest(2, 90, ()), {})
    start = geometry.repair([[2.5, 2.5, 1.25], [8.5, 3.0, 1.25]])
    observations = iter([(False, 3.0), (False, None), (False, 0.4), (True, 0.0), (True, 0.0)])

    def score(members):
        assert not geometry.check(members)[1]
        passed, violation = next(observations)
        return {"success": passed, "measurable": violation is not None, "worst_normalized_miss": violation}

    result = bounded_search(geometry, start, np.random.default_rng(11), score)
    assert result["score_calls"] == result["scheduled_slots"] == 5
    trials = result["trials"]
    assert [trial["center_slot"] for trial in trials] == [None, 0, 0, 2, 2]
    assert result["first_passing_slot"] == 3
    for left, right, radius in [(1, 2, 0.10), (3, 4, 0.05)]:
        first = np.asarray(trials[left]["move"]["proposed_increment"]) / MEMBER_RANGE
        second = np.asarray(trials[right]["move"]["proposed_increment"]) / MEMBER_RANGE
        np.testing.assert_allclose(first, -second, atol=2e-16)
        assert np.sqrt(np.mean(first**2)) == pytest.approx(radius)
    assert result["selected_slot"] == min((3, 4), key=lambda slot: trials[slot]["displacement_from_start_rms"])
    assert result["score"]["success"]
    assert all(trial["score_seconds"] >= 0 and trial["members"] for trial in trials)


@pytest.fixture
def compiler(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    grid_size = np.array((DOMAIN["nx"], DOMAIN["ny"]))
    xy = np.asarray([(34 + index, 20) for index in range(32)])
    positions = (xy + 0.5) * np.asarray(AXIS_LENGTHS) / grid_size
    queries = [
        {"query_id": key, "ix": int(ix), "iy": int(iy), "xy": position.tolist()}
        for key, (ix, iy), position in zip(QUERY_IDS, xy, positions, strict=True)
    ]
    (dataset / "public_queries.json").write_text(json.dumps({"queries": queries}))
    (dataset / "kpi_requests.json").write_text(
        json.dumps({"rectangles": {}, "grid_cells_by_support": {}, "minimum_requested_rectangle_fluid_fraction": 0.8})
    )
    return ThermalLocalCompiler(tmp_path, ThermalLocalScales((0.0,) * 5, (1.0,) * 5))


def test_direct_control_preserves_source_field_noise_and_eight_old_moves(compiler):
    request = ThermalLocalRequest(2, 90, (ThermalTerm("point", "p", (ThermalSupport("point", "q00"),), lower=0),))
    geometry = TransportGeometry.from_request(compiler, request)
    source = np.array([[2.20000001, compiler.positions[0, 1], 1.25], [8.30000001, 4.00000001, 1.25]])
    start = geometry.repair(source)
    normalization = {
        "demand": {
            "point_iqr": np.full((32, 5), 1.0).tolist(),
            "difference_iqr": np.full((32, 32, 5), 1.0).tolist(),
        }
    }

    class OldVelocity:
        spec = LocalSpec(2, 3, 5, 1, compiler.term_dim, compiler.condition_dim)

        def __call__(self, public, members, fields, time, *_args, **_kwargs):
            velocity = torch.zeros_like(members)
            velocity[:, 0, 0] = 1.0
            return SimpleNamespace(member_velocity=velocity, field_velocity=torch.zeros_like(fields))

    record = draw_matched_direct(
        compiler, request, OldVelocity(), normalization, geometry, start, np.random.default_rng(7), capture=True
    )
    assert record["status"] == "recorded"
    assert record["model_evaluations"] == 8
    np.testing.assert_array_equal(record["base"]["members"], source)
    np.testing.assert_array_equal(record["path"][0], source)
    np.testing.assert_array_equal(
        record["base_fields_encoded"], np.random.default_rng(7).standard_normal((32, 5), dtype=np.float32)
    )
    assert len(record["path"]) == 9
    assert all(not geometry.check(members)[1] for members in record["path"])
    assert record["members"][0][0] <= compiler.positions[0, 0] - SENSOR_DISTANCE
    assert any(step["solve"] for step in record["steps"])
