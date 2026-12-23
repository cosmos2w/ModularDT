"""An uneven last batch must not change the declared replay coefficients or recovery state."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_conditional_replay import REPLAY_EXPOSURE
from honf_inverse_core.assembly.field_feasibility import FEASIBILITY_COLUMNS, FeasibilityEvaluation
from honf_inverse_core.assembly.field_fit import definitions, fit_epoch
from honf_inverse_core.assembly.field_objective import FieldVelocityObjective
from honf_inverse_core.assembly.field_replay_allocation import ReplayEvaluation
from honf_inverse_core.assembly.field_replay_fit import ReplayStudy, record_allocation
from honf_inverse_core.assembly.field_scale import ScaleReplayEvaluation, scale_columns


class _TwoBatches:
    batches, size = 2, 3

    def __init__(self):
        self.calls = 0

    def calculate(self, model, index, epoch, *, monitor):
        self.calls += 1
        n = 1 + index
        # The replay batch has already multiplied by the population factor.
        cost = model.weight.sum() * 0 + 2 * n * 3 / self.size
        rows = np.zeros(n, REPLAY_EXPOSURE)
        rows["epoch"] = epoch
        return ReplayEvaluation((cost, cost / 2), n, rows, {"replay_original_scheduled": n})

    def state_dict(self):
        return {"calls": self.calls}

    def load_state_dict(self, state):
        self.calls = state["calls"]


def test_interleaved_population_reduction_and_recovery(tmp_path):
    batches = {"training": _TwoBatches()}
    study = ReplayStudy(batches, tmp_path)
    data = SimpleNamespace(recipe=SimpleNamespace(velocity=True, focus="reversal"), replay_study=study,
                           size=lambda split: 3, batch=lambda *a, **kw: (None, None))
    metrics = definitions(velocity=True, focused=True, replay="interleaved", weak_velocity_weight=1.)
    record_allocation(metrics, None)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)

    def objective(model, *args, **kwargs):
        value = model.weight.square().sum()
        return FieldVelocityObjective(value, *([value] * 8), pair_diagnostics={})

    result, _ = fit_epoch(model, objective, data, "training", epoch=1, batch_size=2,
                          definitions=metrics, device="cpu", optimizer=optimizer, replay_batches=batches,
                          weak_velocity_weight=1.)
    assert result["replay_flow"] == 3 and result["replay_velocity"] == 1.5
    assert result["replay_original_scheduled"] == 3
    assert result["optimizer_updates"] == 4
    assert set(result) == {column["name"] for column in metrics["training_columns"]}
    saved = study.state_dict()
    study.append(np.zeros(2, REPLAY_EXPOSURE))
    batches["training"].calls = 4
    study.load_state_dict(saved)
    assert study.state_dict() == saved
    assert study.ledger.stat().st_size == 3 * REPLAY_EXPOSURE.itemsize
    with pytest.raises(ValueError, match="Missing paired exposures"):
        study.load_state_dict(dict(saved, rows=4))


def test_terminal_feasibility_accumulation_and_measurement_control(tmp_path):
    class _MeasuredBatches(_TwoBatches):
        def __init__(self, weight):
            super().__init__()
            self.feasibility = SimpleNamespace(weight=weight, columns=FEASIBILITY_COLUMNS,
                                               selection=lambda epoch, monitor: range(3))

        def calculate(self, model, index, epoch, *, monitor):
            replay = super().calculate(model, index, epoch, monitor=monitor)
            n = replay.scheduled
            terminal = model.weight.square().sum() * 0 + (index + 1.) * n
            if self.feasibility.weight == 0:
                terminal = terminal.detach()
            return replace(replay, feasibility=FeasibilityEvaluation(
                terminal, n, dict(feasibility_rollouts=2 * n, feasibility_velocity_evaluations=16 * n,
                                  feasibility_free_groups=4 * n, feasibility_legal_rollouts=n),
            ))

    initial = torch.nn.Linear(1, 1)

    def objective(model, *args, **kwargs):
        value = model.weight.square().sum()
        return FieldVelocityObjective(value, *([value] * 8), pair_diagnostics={})

    def fit(batches, label):
        model = deepcopy(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        replay = {"training": batches}
        study = ReplayStudy(replay, tmp_path / label)
        data = SimpleNamespace(recipe=SimpleNamespace(velocity=True, focus="reversal"), replay_study=study,
                               size=lambda split: 3, batch=lambda *args, **kwargs: (None, None))
        metrics = definitions(velocity=True, focused=True, replay="interleaved", weak_velocity_weight=1.)
        record_allocation(metrics, None, feasibility=getattr(batches, "feasibility", None))
        row, _ = fit_epoch(model, objective, data, "training", epoch=1, batch_size=2, definitions=metrics,
                           device="cpu", optimizer=optimizer, replay_batches=replay, weak_velocity_weight=1.)
        assert set(row) == {column["name"] for column in metrics["training_columns"]}
        return model, row, metrics, study.ledger.read_bytes()

    original, before, original_metrics, original_bytes = fit(_TwoBatches(), "original")
    measured, zero, zero_metrics, measured_bytes = fit(_MeasuredBatches(0.), "measured")
    _, active, active_metrics, active_bytes = fit(_MeasuredBatches(.05), "active")
    assert original_bytes == measured_bytes == active_bytes
    assert all(torch.equal(parameter, measured.state_dict()[name]) for name, parameter in original.state_dict().items())
    assert before == {name: zero[name] for name in before}
    assert original_metrics["total_accumulation_order"] + ["feasibility"] == active_metrics["total_accumulation_order"]
    assert zero_metrics["loss_terms"][-1]["weight"] == 0
    assert active["feasibility"] == zero["feasibility"] == 5 / 3
    assert active["feasibility_eligible"] == 3
    assert active["feasibility_rollouts"] == 6
    assert active["feasibility_velocity_evaluations"] == 48
    assert active["total"] == pytest.approx(before["total"] + .05 * 5 / 3)


def test_scale_loss_and_work_use_the_replay_validation_schema(tmp_path):
    class _ScaledBatches(_TwoBatches):
        scale_classes = ("hold", "close", "wide")

        def calculate(self, model, index, epoch, *, monitor):
            replay = super().calculate(model, index, epoch, monitor=monitor)
            n = replay.scheduled
            statistics = dict.fromkeys((item["name"] for item in scale_columns(self.scale_classes)), 0)
            statistics.update(scale_absolute_draws=16 * n, scale_posterior_velocity_evaluations=32 * n,
                              scale_target_close=.2 * n, scale_target_wide=.1 * n)
            return replace(replay, scale=ScaleReplayEvaluation(model.weight.sum() * 0. + .3 * n, n, statistics))

    replay = {"monitoring": _ScaledBatches()}
    study = ReplayStudy(replay, tmp_path)
    data = SimpleNamespace(recipe=SimpleNamespace(velocity=True, focus="reversal"), replay_study=study,
                           size=lambda split: 3, batch=lambda *args, **kwargs: (None, None))
    model = torch.nn.Linear(1, 1)

    def objective(model, *args, **kwargs):
        value = model.weight.sum() * 0.
        return FieldVelocityObjective(value, *([value] * 8), pair_diagnostics={})

    metrics = definitions(velocity=True, focused=True, replay="interleaved", weak_velocity_weight=1.)
    record_allocation(metrics, None, scale_classes=replay["monitoring"].scale_classes)
    row, _ = fit_epoch(model, objective, data, "monitoring", epoch=1, batch_size=2, definitions=metrics, device="cpu",
                       replay_batches=replay, weak_velocity_weight=1.)
    assert set(row) == {column["name"] for column in metrics["validation_columns"]} - {"partition"}
    assert row["replay_scale"] == pytest.approx(.45)
    assert row["replay_scale_eligible"] == 3
    assert row["scale_absolute_draws"] == 48
    assert row["scale_posterior_velocity_evaluations"] == 96
    assert row["scale_target_close"] == pytest.approx(.3)
    assert row["total"] == pytest.approx(4.545)
