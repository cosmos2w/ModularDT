"""Recorded-bank diagnostic checks without a teacher call or physical solve."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from channelthermal.inverse.multiregion_dataset import read_json, save_json
from channelthermal.inverse.multiregion_diagnostics import (
    DiagnosticBank,
    _training_health,
    forecast_batch,
    run_diagnostics,
)
from channelthermal.inverse.multiregion_forecast import prepare
from channelthermal.inverse.multiregion_inputs import DIMENSIONS, MAX_MEMBERS, encode_observation, encode_request
from channelthermal.inverse.multiregion_operations import NAMES, XY
from channelthermal.inverse.multiregion_train_inputs import prepare_multiregion_data
from channelthermal.inverse.transport_geometry import MEMBER_RANGE
from honf_inverse_core.assembly.multiregion_fit import CHECKPOINT_SCHEMA
from honf_inverse_core.assembly.multiregion_network import CONFIGURATIONS
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, DEFINITION_PATH

from test_multiregion_forecast import reader_observation, service_inputs, service_model


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def _stack(rows):
    return {name: torch.from_numpy(np.stack([row[name] for row in rows])) for name in rows[0]}


def _make_bank(path, normalization, *, second_visit=False):
    obs, requests, commands, valid, wide, distances = service_inputs()
    requests.append(requests[1])
    actual = reader_observation(obs[1].members + commands[1][1] * np.array([9.1, 4, 1.5]), shift=.02)
    obs.append(actual)
    commands.append(commands[1].copy())
    valid = np.concatenate((valid, valid[1:]), 0)
    wide = np.concatenate((wide, wide[1:]), 0)
    distances = np.concatenate((distances, distances[1:]), 0)
    if second_visit:
        destination = actual.members.copy()
        destination[0, :2] = XY[9]
        obs.append(reader_observation(destination, shift=.08))
        requests.append(requests[1])
        commands.append(commands[1].copy())
        valid = np.concatenate((valid, valid[1:2]), 0)
        wide = np.concatenate((wide, wide[1:2]), 0)
        distances = np.concatenate((distances, distances[1:2]), 0)
    inputs, labels, goals = [], [], []
    teacher, teacher_valid, reference, ref_valid = [], [], [], []
    records = []
    path.mkdir()
    for i, (observation, request, moves) in enumerate(zip(obs, requests, commands, strict=True)):
        features = encode_observation(observation, request, normalization, 0, i)
        features.pop("values")
        features.pop("valid")
        features["shuffle_index"] = np.stack([
            encode_observation(observation, request, normalization, seed, i)["shuffle_index"] for seed in range(3)
        ])
        normalized = np.where(observation.valid, observation.fields / normalization["field"], 0).astype(np.float32)
        first = len(teacher)
        slots = len(moves)
        for ordinal in range(slots):
            shift = 0.015 * ordinal
            teacher.append(np.where(observation.valid, normalized + shift, 0))
            teacher_valid.append(observation.valid)
            reference.append(np.where(observation.valid, normalized + .06 + shift, 0))
            valid_reference = observation.valid.copy()
            if ordinal == 3:
                valid_reference[127] = False
            ref_valid.append(valid_reference)
        actions = np.zeros((slots, MAX_MEMBERS, 3), np.float32)
        actions[:, :moves.shape[1]] = np.nan_to_num(moves)
        fixed = np.ones(slots, bool)
        fixed[5] = False
        inputs.append(dict(
            features, node=np.int64(first), child=first + np.arange(slots), motion=actions, motion_valid=valid[i],
            wider=wide[i], distance=distances[i].astype(np.float32), family=np.arange(slots) % 3,
            fixed=fixed, local=valid[i], mixed=valid[i], rectangles=np.array([[2, 3, 4]]),
            rectangle_valid=np.array([False]), gap_index=np.array([12, 13]), request_begin=np.int64(i),
            request_count=np.int64(1), target_begin=np.int64(i), depth=np.int64(max(0, i - 1)),
            previous=np.int64(i - 1 if i >= 2 else i), visited=np.bool_(i >= 2),
        ))
        goals.append(encode_request(request, normalization))
        cost = np.linspace(.4, 0, slots, dtype=np.float32)
        flags = np.zeros(slots, bool)
        labels.append(dict(
            current_cost=np.float32(.4), current_cost_valid=np.bool_(True),
            candidate_cost=cost, candidate_cost_valid=valid[i], candidate_hit=cost < .02,
            guard_loss=flags, guard_worse=flags, scale_menu=valid[i],
            continuation_cost=cost * .8, continuation_valid=valid[i], continuation_reference=np.int64(1),
            completion=np.arange(slots) % 3, completion_valid=valid[i],
            gap_cost=cost[[12, 13]], gap_valid=valid[i, [12, 13]], gap_cost_valid=valid[i, [12, 13]],
        ))
        base = {2: "visit", 3: "second_visit"}.get(i, f"root_{i}")
        root = "root_1" if i >= 2 else base
        records.append(dict(
            base=base, root=root, previous=records[i - 1]["base"] if i >= 2 else None,
            actions=[f"{base}_move_{step}" for step in range(1, slots)], requests=[request.request_id] if i < 2 else None,
        ))
    fields = dict(teacher=teacher, valid=teacher_valid, reference=reference, ref_valid=ref_valid)
    torch.save(dict(
        inputs=_stack(inputs), labels=_stack(labels), requests=_stack(goals),
        fields={name: torch.from_numpy(np.stack(rows)) for name, rows in fields.items()},
    ), path / "tensors.pt")
    torch.save(dict(occlusion_cost=torch.zeros(56, 6)), path / "edit_statistics.pt")
    save_json(path / "normalization.json", normalization)
    save_json(path / "bank.json", dict(
        normalization=normalization, teacher={"fixture": True}, records=records,
        panel=dict(training=[1], factual=[], monitoring=[0], training_diagnostic=[1], factual_diagnostic=[],
                   visited=[list(range(2, len(obs)))]),
        motions=24 * len(obs), requests=len(goals),
    ))
    return obs, requests


def test_matched_menu_masks_forbidden_labels_handles_direction_and_preserves_member_permutation(tmp_path):
    learner = service_model("Direct_Aligned")
    bank = tmp_path / "bank"
    _make_bank(bank, learner.normalization)
    data = DiagnosticBank(bank, 0, "cpu")
    _, _, recorded = next(data.batches("monitoring", 1))
    baseline = forecast_batch(learner, recorded, data.normalization)
    shuffled = forecast_batch(learner, recorded, data.normalization, "member_shares_reassigned")
    same = forecast_batch(learner, recorded, data.normalization, "whole_member_permutation")
    assert not baseline["legal"][0, 2] and not baseline["legal"][0, 5]
    assert np.isnan(baseline["physical_forecast_change"][0, 5]).all()
    assert baseline["legal"][0, 4]
    np.testing.assert_array_equal(baseline["motion"], shuffled["motion"])
    np.testing.assert_array_equal(baseline["applied_module_mass"], shuffled["applied_module_mass"])
    delta = baseline["physical_forecast_change"] - shuffled["physical_forecast_change"]
    assert np.nanmax(np.abs(delta)) > 1e-5
    np.testing.assert_allclose(baseline["physical_forecast_change"], same["physical_forecast_change"],
                               atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(baseline["dominant_member"], same["dominant_member"])
    assert np.isfinite(baseline["measured_directional_support"][0])
    product = baseline["transport_observed_contributions"][0, 1].sum(-1)
    assert np.all(product > 0)
    assert np.isclose(product.sum(), baseline["physical_observed_change"][0, 1, NAMES.index("transport")],
                      rtol=1e-5, atol=1e-5)
    assert baseline["physical_level_field_count"].shape == (1, 24, 4, 5)


def test_real_provider_initial_snapshot_records_panel_and_unavailable_reviews(tmp_path):
    learner = service_model("Adaptive_Field_Mass")
    bank = tmp_path / "bank"
    _make_bank(bank, learner.normalization)
    runs = tmp_path / "fits"
    run = runs / learner.configuration / "seed_0"
    checkpoint = run / "checkpoints/initial.pt"
    checkpoint.parent.mkdir(parents=True)
    save_json(run / CONFIG_PATH, {"bank": str(bank), "technical": True})
    torch.save(dict(
        schema=CHECKPOINT_SCHEMA, configuration=learner.configuration, seed=0, model=learner.state_dict(),
        dimensions=DIMENSIONS, epoch=0, bank=str(bank), normalization=learner.normalization,
    ), checkpoint)
    destination = tmp_path / "evidence"
    receipt = run_diagnostics(
        bank=bank, runs_root=runs, output=destination, configurations=[learner.configuration], seeds=[0],
        epochs=[0, 100], panels=["monitoring", "visited_diagnostic"], device="cpu", batch_size=1,
    )
    assert {item["status"] for item in receipt["results"]} == {"measured", "missing_checkpoint"}
    item = next(x for x in receipt["results"] if x["status"] == "measured")
    evaluated = Path(item["receipt"]).parent
    assert read_json(evaluated / "receipt.json")["technical"]
    visits = read_json(evaluated / "visited_diagnostic/membership.json")
    assert visits[0]["previous_id"] == "root_1"
    assert visits[0]["error_history_reassignment_from"] == "visit"
    with np.load(evaluated / "visited_diagnostic/recorded_inputs.npz", allow_pickle=False) as measured:
        assert measured["base_id"][0] == "visit"
        assert measured["mode_increments"].shape == (1, 3, 56, 6)
        assert measured["proposal_uses_history"].max() > 0
    with np.load(evaluated / "visited_diagnostic/without_error_history.npz", allow_pickle=False) as control:
        assert not control["proposal_uses_history"].any()


def test_adaptive_prefix_matches_two_paid_transitions_and_fresh_process(tmp_path):
    parent = service_model("Direct_Mass")
    learner = service_model("Adaptive_Field_Mass")
    learner.load_parents({"Direct_Mass": parent})
    bank = tmp_path / "bank"
    observations, requests = _make_bank(bank, learner.normalization, second_visit=True)
    provider = prepare_multiregion_data(bank, learner.configuration, 0, "cpu")
    provider.initialize_history(learner)

    history = None
    paid = []
    for index in (1, 2):
        old, new = observations[index:index + 2]
        executed = (new.members - old.members) / MEMBER_RANGE
        forecast = prepare(learner, [old], [requests[index]], [history], [9 - index], [index])
        forecast.score([executed[None]], [[True]], [[False]], [[0.0]])
        history = forecast.history_after([0], [new])[0]
        paid.append(history)
    np.testing.assert_allclose(provider.error_histories[2:4].numpy(), np.stack(paid), rtol=1e-5, atol=1e-6)
    assert paid[0][9].max() > 0
    np.testing.assert_array_equal(paid[0][9], paid[1][9])

    diagnostic = DiagnosticBank(bank, 0, "cpu")
    diagnostic.provider.indices["visited_diagnostic"] = torch.tensor([3])
    replayed, _, _ = diagnostic.histories(learner, 32)
    torch.testing.assert_close(replayed, provider.error_histories[3:4], rtol=0, atol=0)
    recovered, depths = provider.replay_history(learner, [3], batch_size=1)
    assert depths.tolist() == [0, 0, 1, 2]
    torch.testing.assert_close(recovered[3], provider.error_histories[3], rtol=0, atol=0)
    batch = provider.batch("training", torch.arange(provider.size("training")), epoch=1, device="cpu")
    assert "previous" not in batch
    indices = provider.indices["training"]
    torch.testing.assert_close(batch["history"], provider.error_histories[indices], rtol=0, atol=0)

    checkpoint = tmp_path / "model.pt"
    weights = tmp_path / "history.pt"
    torch.save(dict(
        schema=CHECKPOINT_SCHEMA, configuration=learner.configuration, seed=0, model=learner.state_dict(),
        dimensions=DIMENSIONS, epoch=0, bank=str(bank), normalization=learner.normalization,
    ), checkpoint)
    script = """
import sys
from pathlib import Path
import torch
from channelthermal.inverse.multiregion_train import load_multiregion_model
from channelthermal.inverse.multiregion_train_inputs import prepare_multiregion_data

torch.set_num_threads(1)
bank, checkpoint, output = sys.argv[1:]
model = load_multiregion_model(checkpoint, "cpu", expected_epoch=0)
provider = prepare_multiregion_data(Path(bank), model.configuration, model.seed, "cpu")
provider.initialize_history(model)
torch.save(provider.error_histories, output)
"""
    root = Path(__file__).resolve().parents[1]
    pythonpath = os.pathsep.join(str(root / folder) for folder in ("src", "Case_ThermalChannel/src"))
    subprocess.run([sys.executable, "-c", script, str(bank), str(checkpoint), str(weights)],
                   check=True, env=dict(os.environ, PYTHONPATH=pythonpath), timeout=30)
    torch.testing.assert_close(torch.load(weights, weights_only=True), provider.error_histories, rtol=0, atol=0)


def test_decision_root_allowance_rotation_preserves_recorded_panels_and_visited_depth(tmp_path):
    bank = tmp_path / "bank"
    _make_bank(bank, service_model("Direct_Mass").normalization)
    for name, lower in (("Adaptive_Field_Mass", 1), ("Scale_Select_Mass", 1),
                        ("Horizon_Field_Mass", 2), ("Safe_Relocation_Mass", 2)):
        provider = prepare_multiregion_data(bank, name, 0, "cpu")
        membership = torch.arange(provider.size("training"))
        allowances = []
        for offset in range(9 - lower):
            batch = provider.batch("training", membership, epoch=1 + 24 * offset, device="cpu")
            allowances.append(int(batch["remaining_reads"][0]))
            if provider.visits:
                assert batch["remaining_reads"][1] == 7
        assert sorted(allowances) == list(range(lower, 9))
        for split in ("monitoring", "training_diagnostic"):
            fixed = provider.batch(split, torch.tensor([0]), epoch=0, device="cpu")
            assert fixed["remaining_reads"].item() == 8
    finite = prepare_multiregion_data(bank, "Finite_Relocation_Mass", 0, "cpu")
    assert finite.batch("training", torch.tensor([0, 1]), epoch=25, device="cpu")["remaining_reads"].tolist() == [8, 7]


def test_health_checks_complete_order_and_reports_count_without_extra_evaluation(tmp_path):
    save_json(tmp_path / DEFINITION_PATH, dict(total_accumulation_order=["teacher_field"]))
    path = tmp_path / "metrics/history.csv"
    path.parent.mkdir()
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "teacher_field", "teacher_field_eligible", "gradient_norm", "optimizer_updates"))
        writer.writerow((1, .2, 8, .1, 2))
        writer.writerow((2, .1, 8, .05, 2))
    result = _training_health(tmp_path, 2)
    assert result["finite"] and result["cumulative_updates"] == 4
    assert result["terms"]["teacher_field"]["eligible_base_visits"] == 16
    with pytest.raises(ValueError, match="epoch prefix"):
        _training_health(tmp_path, 3)


def test_all_configurations_score_the_matching_provider_menu(tmp_path):
    bank = tmp_path / "bank"
    normalization = service_model("Teacher_Only_Mass").normalization
    _make_bank(bank, normalization)
    data = DiagnosticBank(bank, 1, "cpu")
    _, _, recorded = next(data.batches("monitoring", 1))
    for name in CONFIGURATIONS:
        learner = service_model(name)
        metrics = forecast_batch(learner, recorded, normalization)
        assert not metrics["nonfinite_forecast_cells"].any(), name
        assert metrics["legal"].sum() == 22, name
        if learner.proposal:
            assert np.isfinite(metrics["mode_probabilities"]).all(), name
        if learner.scale:
            assert np.isfinite(metrics["scale_forecast_advantage"]).all(), name
            assert np.isfinite(metrics["gap_ranking_logit"]).all(), name
        if learner.safe:
            assert np.isfinite(metrics["completion_probability"][metrics["legal"]]).all(), name
