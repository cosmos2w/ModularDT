import json
from types import SimpleNamespace

import numpy as np
import pytest
import test_response_solver
from channelthermal.inverse.local_assembly import ThermalLocalRequest
from channelthermal.inverse.rollout_service import rescore_recorded_pool, rollout_draw
from channelthermal.inverse.rollout_service_assessment import (
    ChargedReader,
    ReadQuotaReached,
    RolloutTask,
    load_tasks,
)
from channelthermal.inverse.transport_geometry import MEMBER_RANGE, TransportGeometry
from test_response_solver import PRESSURE, demand

observations = test_response_solver.observations


SOURCE = np.array([[2.0, 3.5, 1.25], [8.0, 4.0, 1.25]])
SEEDS = (15, 18, 23, 27)


class GeometryReader:
    """A known physical map for the real public request compiler and move checker."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.reads = []

    def read_dense(self, members, reynolds, *, requests, member_ids, organization):
        assert not self.geometry.check(members)[1]
        assert reynolds == self.geometry.request.re and requests == (self.geometry.request,)
        assert member_ids == self.geometry.member_ids and not organization
        self.reads.append(members.copy())
        fields = np.zeros((32, 5))
        fields[0, PRESSURE] = (members[0, 0] - SOURCE[0, 0]) / MEMBER_RANGE[0]
        valid = np.ones_like(fields, dtype=bool)
        observation = SimpleNamespace(members=members, fields=fields, valid=valid)
        receipt = {
            "fields": fields.tolist(),
            "valid": valid.tolist(),
            "missing_support": [],
            "timing_seconds": {"total": 0.0},
            "work": {"native_field_calls": 1},
        }
        return observation, receipt, None


def setting(observations, lower):
    request = ThermalLocalRequest(2, 90.0, (demand("p", 0, lower=lower),))
    geometry = TransportGeometry.from_request(observations.compiler, request)
    reader = GeometryReader(geometry)
    coeff = np.zeros((1, 32, 5, 2, 3))
    coeff[0, 0, PRESSURE, 0, 0] = 1.0
    parent = SimpleNamespace(
        network=SimpleNamespace(quadratic=False),
        observations=observations,
        capture=False,
        predict=lambda observation, reynolds, free: coeff,
        normalization={"teacher": {}},
    )
    return parent, geometry, reader, coeff


def test_rollout_stops_at_native_pass_and_preserves_exact_five_read_prefix(observations):
    parent, geometry, reader, _ = setting(observations, 0.28)
    long = rollout_draw(parent, reader, geometry, SEEDS, raw=SOURCE)
    assert long["success"] and long["termination"] == "verified_pass"
    assert not long["initial_pass"]
    assert long["calls"] == len(reader.reads) == long["first_pass_calls"] == 6
    assert len(long["actions"]) == 5
    assert not long["prefixes"]["5"]["success"] and long["prefixes"]["9"]["success"]
    assert long["prefixes"]["5"]["seconds"] == long["states"][4]["seconds"]
    assert long["first_pass_seconds"] == long["states"][5]["seconds"]
    assert np.all(np.diff([state["seconds"] for state in long["states"]]) > 0)
    short = rollout_draw(parent, GeometryReader(geometry), geometry, SEEDS, raw=SOURCE, read_limit=5)
    assert short["terminal_members"] == long["prefixes"]["5"]["terminal_members"]
    assert short["measurement"] == long["prefixes"]["5"]["measurement"]
    assert [state["members"] for state in short["states"]] == [state["members"] for state in long["states"][:5]]
    assert long["actions"][0]["audit"]["selected"] == "wide"
    candidates = long["actions"][0]["audit"]["candidates"]
    assert [candidate["radius"] for candidate in candidates] == [0, 0.03, 0.015, 0.03, 0.06, 0.03, 0.03]
    for candidate in (item for item in candidates if item["eligible"]):
        assert not geometry.check(candidate["members"])[1]
        assert np.max(np.abs((candidate["members"] - SOURCE) / MEMBER_RANGE)) <= candidate["radius"] + 1e-10
    json.dumps(long, allow_nan=False)


def test_finite_and_linear_rank_identical_feasible_motions_before_any_child_read(observations):
    parent, geometry, _, coeff = setting(observations, 0.28)
    even = np.zeros_like(coeff)
    even[0, 0, PRESSURE, 0, 0] = -40.0
    finite = SimpleNamespace(
        capture=False,
        network=SimpleNamespace(quadratic=True),
        predict=lambda observation, reynolds, free: np.concatenate([coeff, even]),
    )
    linear = rollout_draw(parent, GeometryReader(geometry), geometry, SEEDS, raw=SOURCE, read_limit=2)
    nonlinear = rollout_draw(
        parent, GeometryReader(geometry), geometry, SEEDS, raw=SOURCE, response=finite, read_limit=2
    )
    one, two = (row["actions"][0]["audit"] for row in (linear, nonlinear))
    assert one["selected"] != two["selected"]
    for original, changed in zip(one["candidates"], two["candidates"], strict=True):
        assert original["members"] == changed["members"]
        assert original["eligible"] == changed["eligible"]
        assert original.get("parent_forecast") == changed.get("parent_forecast")
    replay = rescore_recorded_pool(parent, linear, 0, response=finite)
    assert replay["recorded_selection"] == one["selected"]
    assert replay["ranked_slots"][0] == two["selected"]
    assert replay["scores"][-1]["forecast"] == next(
        candidate["response_forecast"]
        for candidate in two["candidates"]
        if candidate["slot"] == replay["scores"][-1]["slot"]
    )


def test_proposals_replace_only_equal_slots_and_action_scores_do_not_replace_forecasts(observations):
    parent, geometry, _, _ = setting(observations, 0.28)

    def propose(encoding, current_geometry, members, *, radius, count, seed):
        assert current_geometry is geometry and radius == 0.03 and count == 1
        assert seed > 0 and np.array_equal(encoding, members)
        proposed = members.copy()
        proposed[0, 1] += 0.02
        proposed[0, 0] += 0.02
        return (geometry.move(members, proposed, step_fraction=radius),)

    proposer = SimpleNamespace(encode=lambda observation, geo: observation.members, proposal_moves=propose)
    scorer = SimpleNamespace(
        encode=lambda observation, geo: observation.members,
        score=lambda encoding, motion: motion[:, 0, 1],
    )
    original = rollout_draw(parent, GeometryReader(geometry), geometry, SEEDS, raw=SOURCE, read_limit=2)
    proposed = rollout_draw(
        parent, GeometryReader(geometry), geometry, SEEDS, raw=SOURCE, proposer=proposer, read_limit=2
    )
    combined = rollout_draw(
        parent, GeometryReader(geometry), geometry, SEEDS, raw=SOURCE, proposer=proposer, scorer=scorer, read_limit=2
    )
    control, learned, both = (row["actions"][0]["audit"]["candidates"] for row in (original, proposed, combined))
    assert len(control) == len(learned) == len(both) == 7
    assert len({sum(candidate["eligible"] for candidate in pool) for pool in (control, learned, both)}) == 1
    for reference, candidate, paired in zip(control, learned, both, strict=True):
        assert reference["radius"] == candidate["radius"] == paired["radius"]
        assert candidate["members"] == paired["members"]
        assert candidate.get("parent_forecast") == paired.get("parent_forecast")
        if not candidate["slot"].startswith("signed_alternative"):
            assert reference["members"] == candidate["members"]
    assert sum(candidate["source"] == "learned" for candidate in learned) == 1
    assert learned[-1]["rejected_proposal"]["duplicate_of"] == learned[-2]["slot"]
    assert proposed["actions"][0]["audit"]["selected"] != combined["actions"][0]["audit"]["selected"]


def test_original_source_and_mode_are_independent_of_alternate_motion_stream(observations):
    _, geometry, _, _ = setting(observations, 0.28)
    task = RolloutTask("pressure_near", "root", "near", geometry.request, (11, 5), SOURCE, SOURCE, None)
    original = np.random.SeedSequence((11, 5, 0)).generate_state(4, dtype=np.uint64)
    assert task.seeds(0) == ((11, 5), *map(int, original[1:]))
    assert task.seeds(20261228)[0] == (11, 5)
    assert task.seeds(20261228)[1] != task.seeds(0)[1]
    assert task.seeds(20261228)[1] != task.seeds(20261229)[1]


def test_subset_schedule_uses_supplied_dev_start_and_excludes_counterparts(observations, tmp_path):
    _, geometry, _, _ = setting(observations, 0.28)
    row = {
        "request_id": "pressure_near",
        "base_id": "root",
        "side": "near",
        "request": geometry.request.to_record(),
        "source_seed": 33,
        "start": SOURCE.tolist(),
        "raw": True,
    }
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps({"partition": "DEV", "schedule": [row, dict(row, side="single")]}))
    (task,) = load_tasks(panel, observations.compiler, "DEV")
    assert task.source_entropy == (33,)
    np.testing.assert_equal(task.raw, SOURCE)
    with pytest.raises(ValueError, match="FIT or DEV"):
        load_tasks(panel, observations.compiler, "FIT")


def test_failed_native_attempt_is_charged_across_restarts(tmp_path):
    def fail():
        raise RuntimeError("simulated native failure")

    ledger = tmp_path / "reads.jsonl"
    reader = ChargedReader(SimpleNamespace(read_dense=fail), ledger, 1)
    reader.task = "trajectory"
    with pytest.raises(RuntimeError, match="simulated native failure"):
        reader.read_dense()
    assert reader.attempts == 1 and reader.native_calls == 0
    resumed = ChargedReader(SimpleNamespace(read_dense=fail), ledger, 1)
    with pytest.raises(ReadQuotaReached):
        resumed.read_dense()
    assert resumed.attempts == 0
    assert json.loads(ledger.read_text())["task"] == "trajectory"
