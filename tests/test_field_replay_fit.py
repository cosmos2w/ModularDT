"""An uneven last batch must not change the declared replay coefficients or recovery state."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_conditional_replay import REPLAY_EXPOSURE
from honf_inverse_core.assembly.field_fit import definitions, fit_epoch
from honf_inverse_core.assembly.field_objective import FieldVelocityObjective
from honf_inverse_core.assembly.field_replay_allocation import ReplayEvaluation
from honf_inverse_core.assembly.field_replay_fit import ReplayStudy, record_allocation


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
