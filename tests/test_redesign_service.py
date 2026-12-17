import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from channelthermal.inverse.redesign_service import (
    ServiceConfiguration,
    ServiceReader,
    ServiceRequest,
    calibration_paths,
    return_at_reads,
    run_service,
    run_services,
)
from channelthermal.inverse.redesign_service_policy import score_menu
from channelthermal.inverse.redesign_service_reading import PaidRead
from channelthermal.inverse.response_inputs import DIMENSIONS
from channelthermal.inverse.rollout_service_assessment import ReadQuotaReached
from channelthermal.inverse.transport_geometry import MEMBER_RANGE, TransportGeometry
from channelthermal.inverse.transport_reader import TransportObservation
from test_rollout_service import SEEDS, SOURCE, observations, setting

from honf_inverse_core.assembly.redesign_network import RedesignResponse

__all__ = ["observations"]


class PublicReads:
    def __init__(self, parent, *, fail_at=None):
        self.compiler = parent.observations.compiler
        self.history = []
        self.fail_at = fail_at

    def read_many(self, tickets):
        batch = []
        for ticket in tickets:
            self.history.append(ticket)
            members = ticket.members
            work = {"native_field_calls": 1}
            receipt = {"work": work, "timing_seconds": {"total": 0.0}, "missing_support": []}
            if self.fail_at == len(self.history):
                batch.append(PaidRead(None, dict(receipt, work={"native_field_calls": 0}), "native_read_failed"))
                continue
            fields = np.zeros((32, 5))
            fields[0, 2] = (members[0, 0]-SOURCE[0, 0]) / MEMBER_RANGE[0]
            mask = np.ones(32, bool)
            mask[-1] = False
            availability = mask.copy()
            availability[29] = False
            shares = np.tile(np.array([0.2, 0.8]), (32, 1))
            shares[:, 0] += fields[0, 2] / 3
            shares[:, 1] -= fields[0, 2] / 3
            shares[~availability] = 0
            observation = TransportObservation(
                fields, np.broadcast_to(mask[:, None], fields.shape), mask, mask,
                members, ticket.member_ids, self.compiler.query_ids, np.arange(32), self.compiler.positions,
                {"epoch": 5000}, receipt["timing_seconds"], work, shares, np.full(32, 0.72), np.full(32, 0.28),
                availability,
            )
            batch.append(PaidRead(observation, receipt))
        return batch


def test_r6_caps_refreshes_member_information_and_keeps_failed_attempts(observations):
    parent, geometry, _, _ = setting(observations, 0.28)
    reader = PublicReads(parent, fail_at=3)
    result = run_service(
        parent, reader, geometry, SEEDS, raw=SOURCE, request_id="pressure", data_role="calibration",
        configuration=ServiceConfiguration(read_limit=9, early_stop=False),
    )
    assert result["dense_attempts"] == len(reader.history) == 3
    assert result["calls"] == 2
    assert result["actions"][1]["to_read"] == 3
    assert result["states"][0]["shares"] != result["states"][1]["shares"]
    assert result["states"][0]["native_support"][-1] is False
    assert result["states"][0]["available"][29] is False
    assert result["returns"]["5"]["attempted_reads"] == 3
    assert not result["returns"]["9"]["declared"]
    assert result["actions"][0]["counts"]["slots"] == 24
    assert result["actions"][0]["counts"]["proposed"] <= 24 * 4
    assert result["actions"][0]["accepted_prediction"]["teacher_change"][0] > 0
    json.dumps(result, allow_nan=False)


def test_r6_branch_budget_charges_shared_source_once_and_continuations_separately(observations):
    parent, geometry, _, _ = setting(observations, 1.8)
    config = ServiceConfiguration(read_limit=9, branches=2, radius_policy="fixed")
    items = [ServiceRequest(geometry, SEEDS, SOURCE, request_id=f"pressure_{index}") for index in range(2)]
    rows = run_services(parent, PublicReads(parent), items, configuration=config, batch_size=2)
    for row in rows:
        assert row["batch_request_count"] == 2
        assert row["calls"] == row["dense_attempts"] == 9
        assert [state["parent_read"] for state in row["states"]] == [None, 1, 2, 3, 4, 1, 6, 7, 8]
        assert len({source["mode_seed"] for source in row["sources"]}) == 2
        assert len(row["returns"]) == 1
        with pytest.raises(ValueError, match="independent execution"):
            return_at_reads(row, 5)


def test_r6_prefix_excludes_peer_startup_from_work_but_keeps_elapsed_time(observations, monkeypatch):
    from channelthermal.inverse import redesign_service

    parent, geometry, _, _ = setting(observations, 0.28)
    clock = 0.0
    original = TransportGeometry.start

    def start_with_cost(self, *args, **kwargs):
        nonlocal clock
        clock += 3.0
        return original(self, *args, **kwargs)

    monkeypatch.setattr(redesign_service, "perf_counter", lambda: clock)
    monkeypatch.setattr(TransportGeometry, "start", start_with_cost)
    items = [ServiceRequest(geometry, SEEDS, SOURCE, request_id=f"pressure_{index}") for index in range(2)]
    config = ServiceConfiguration(read_limit=2, early_stop=False)
    rows = run_services(parent, PublicReads(parent), items, configuration=config, batch_size=2)
    for row in rows:
        assert len(row["states"]) == 2
        assert row["states"][0]["seconds"] == 6.0
        assert row["allocated_service_seconds"] == 3.0
        assert [s["allocated_seconds"] for s in row["states"]] == [3.0, 3.0]


def test_r6_first_hit_and_calibration_truncate_the_same_action_law(observations):
    parent, geometry, _, _ = setting(observations, 0.02)
    run = run_service(
        parent, PublicReads(parent), geometry, SEEDS, raw=SOURCE, request_id="pressure", data_role="calibration",
        configuration=ServiceConfiguration(read_limit=5, early_stop=False, planning_margin=0.15),
    )
    first = return_at_reads(run, 5, policy="first_honf")
    held = return_at_reads(run, 5, policy="interior_honf", stop_margin=0.9)
    assert first["declared"] and held["declared"]
    assert first["attempted_reads"] < held["attempted_reads"] == run["dense_attempts"]
    assert held["low_confidence"] and not held["robust_interior"]
    truth = {
        ("pressure", state["read"]): [state["measurement"]["terms"][0]["value"] - state["read"]*0.01]
        for state in run["states"]
    }
    calibration = calibration_paths([run], truth)
    assert calibration["complete_paths"] == 1
    assert calibration["margin"] == pytest.approx(0.01*run["dense_attempts"])
    truth.pop(("pressure", run["dense_attempts"]))
    assert calibration_paths([run], truth)["incomplete_paths"] == 1


def test_r6_member_interventions_and_coherent_reindexing_use_the_same_fixed_actions(observations):
    parent, geometry, _, _ = setting(observations, 0.28)
    reader = PublicReads(parent)
    from channelthermal.inverse.redesign_service_reading import ReadTicket

    sensed = reader.read_many([ReadTicket(SOURCE, geometry.request, geometry.member_ids, "root")])[0].observation
    model = RedesignResponse("Aligned", **DIMENSIONS, width=16, rank=4, offset=True, change_bias=True).eval()
    model.normalization = {"field_mean": np.zeros(5), "field_std": np.ones(5)}
    model.field_scales = torch.ones(5)
    motion = np.zeros((2, *SOURCE.shape))
    motion[1, 0, 0] = 0.04
    original = score_menu(model, parent, geometry, sensed, motion)
    masked = score_menu(model, parent, geometry, sensed, motion, intervention="masked")
    cyclic = score_menu(model, parent, geometry, sensed, motion, intervention="cyclic")
    assert original["candidates"][0]["teacher_change"] == [0.0]
    assert original["candidates"][1]["teacher_change"] != masked["candidates"][1]["teacher_change"]
    assert original["candidates"][1]["teacher_change"] != cyclic["candidates"][1]["teacher_change"]
    index = [1, 0]
    ids = tuple(geometry.member_ids[i] for i in index)
    aligned = replace(sensed, shares=sensed.shares[:, index], members=SOURCE[index], member_ids=ids)
    alternative = TransportGeometry.from_request(
        parent.observations.compiler, geometry.request, member_ids=ids, free=geometry.free[index],
    )
    result = score_menu(model, parent, alternative, aligned, motion[:, index])
    assert result["candidates"][1]["teacher_change"] == pytest.approx(
        original["candidates"][1]["teacher_change"], abs=1e-7
    )


def test_r6_failed_dense_call_spends_the_persistent_budget(tmp_path):
    class NativeFailure:
        def read_dense(self):
            raise RuntimeError("native read interrupted")

    path = tmp_path / "charged.jsonl"
    reader = ServiceReader(NativeFailure(), ledger=path, quota=1)
    with pytest.raises(RuntimeError, match="interrupted"):
        reader.read_dense()
    assert reader.dense_attempts == 1
    with pytest.raises(ReadQuotaReached):
        ServiceReader(NativeFailure(), ledger=path, quota=1).read_dense()
    assert json.loads(path.read_text())["charged"] == 1


def test_r6_balanced_uses_matched_source_and_distinct_replication_noise(observations):
    class Control:
        def draw(self, request, geometry, start, rng):
            return {"members": start.members, "failure": start.failure, "generation_seconds": 0.0,
                    "model_evaluations": 1, "steps": [], "checkpoint": "protected"}

    parent, geometry, _, _ = setting(observations, 0.28)
    rows = [
        run_service(
            parent, PublicReads(parent), geometry, SEEDS, raw=SOURCE, balanced=Control(),
            configuration=ServiceConfiguration(
                read_limit=2, source_policy="balanced", early_stop=False, proposal_entropy=replication,
            ),
        )
        for replication in (0, 1)
    ]
    assert all(row["states"][0]["members"] == SOURCE.tolist() for row in rows)
    assert rows[0]["sources"][0]["noise_seed"] == SEEDS[3]
    assert rows[0]["sources"][0]["noise_seed"] != rows[1]["sources"][0]["noise_seed"]
    assert rows[0]["states"][1]["members"] != rows[1]["states"][1]["members"]
    assert all(not row["actions"] and row["calls"] == 2 for row in rows)
