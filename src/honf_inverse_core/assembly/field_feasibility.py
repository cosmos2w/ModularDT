"""Terminal feasibility loss on matched, already recorded replay draws."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch

from .field_flow import integrate_field_flow
from .joint_network import FLOW_EVALUATIONS

FEASIBILITY_LOSS = "feasibility"
VISIT_PERIOD = 8
REPLAY_NOISE_DRAW = 0
FEASIBILITY_COLUMNS = (
    dict(name="feasibility_rollouts", dtype="int", unit="count",
         meaning="Completed eight-evaluation terminal proposals across both signs"),
    dict(name="feasibility_velocity_evaluations", dtype="int", unit="count",
         meaning="Extra neural velocity evaluations counted per proposal and Euler stage"),
    dict(name="feasibility_free_groups", dtype="int", unit="count",
         meaning="Independent free constraint groups across the terminal proposals"),
    dict(name="feasibility_legal_rollouts", dtype="int", unit="count",
         meaning="Initial terminal proposals passing the adapter's exact discrete validator"),
)


@dataclass(frozen=True)
class EndpointConstraints:
    """Adapter-owned signed, normalized margins, positive on violation, and exact legality."""

    residuals: torch.Tensor
    free: torch.Tensor
    legal: int
    totals: dict


@dataclass(frozen=True)
class FeasibilityEvaluation:
    loss_sum: torch.Tensor
    visits: int
    statistics: dict


class ReplayRollouts:
    """Select and integrate the same replay slot and keyed noise for either endpoint objective."""

    def __init__(self, weight, slots, *, requested_scale=None):
        if not isfinite(weight) or weight < 0:
            raise ValueError("Expected a finite nonnegative feasibility weight")
        self.weight = float(weight)
        # Keep each declared scale contiguous, then take each phase from that
        # ordering. A scale loses at most one slot to rounding in each phase.
        groups = [(None if requested_scale is None else requested_scale(question), question.slot_key)
                  for question in slots]
        groups.sort(key=lambda item: (item[0] is None, str(item[0]), item[1]))
        if len(groups) != len({key for _, key in groups}):
            raise ValueError("Feasibility selection needs unique replay slot addresses")
        self.phases = tuple(frozenset(key for _, key in groups[i::VISIT_PERIOD]) for i in range(VISIT_PERIOD))
        self.definition = {
            "visit_period": VISIT_PERIOD,
            "training_selection": "Order slots by declared requested scale and source-led slot address. "
                                  "Use phase (epoch - 1) modulo eight.",
            "monitor_selection": "Use a fixed phase zero on the existing exposed FIT monitor slots.",
            "requested_scale_available": any(label is not None for label, _ in groups),
            "noise_draw": REPLAY_NOISE_DRAW,
            "draws_per_request": 1,
            "euler_evaluations": FLOW_EVALUATIONS,
        }

    def selection(self, epoch, *, monitor):
        return self.phases[0 if monitor else (epoch - 1) % VISIT_PERIOD]

    def integrate(self, model, context, sample, selected, *, sampler, monitor):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.weight > 0):
            noise = sample.batch.noise
            indices = torch.as_tensor(selected, device=noise.device)
            sides = torch.stack((2 * indices, 2 * indices + 1), dim=1).flatten()
            context = context.select_rows(sides)
            # A model with a learned scale can supply a public gate and a
            # continuous context conditioned on its sampled category.
            if hasattr(model, "sample_rollout_scale"):
                with torch.no_grad():
                    draws = [
                        np.random.default_rng([*sampler.draw_address(
                            sample.questions[i], sample.slot_visits[i], monitor=monitor), 4]).random(dtype=np.float32)
                        for i in selected
                    ]
                    uniform = noise.new_tensor(draws).repeat_interleave(2)
                    scale = model.sample_rollout_scale(context, uniform)
                context = model.condition_rollout_scale(context, scale.detach())
            initial = noise.index_select(0, indices)[:, REPLAY_NOISE_DRAW].repeat_interleave(2, dim=0)
            return integrate_field_flow(model, context, initial, steps=FLOW_EVALUATIONS)


class ReplayFeasibility(ReplayRollouts):
    """Evaluate the geometry penalties on the matched terminal motions."""

    def __init__(self, weight, adapter, slots, *, requested_scale=None):
        super().__init__(weight, slots, requested_scale=requested_scale)
        self.adapter = adapter
        self.definition['constraints'] = adapter.definition

    @property
    def columns(self):
        return FEASIBILITY_COLUMNS + self.adapter.columns

    def evaluate(self, model, context, sample, selected, *, sampler, monitor):
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.weight > 0):
            final = self.integrate(model, context, sample, selected, sampler=sampler, monitor=monitor)
            requests = tuple((sample.questions[i].source, request) for i in selected
                             for request in sample.questions[i].pair.request_indices)
            constraints = self.adapter(final, requests)
            if (constraints.residuals.ndim != 2 or constraints.residuals.shape != constraints.free.shape
                    or constraints.free.dtype != torch.bool or len(constraints.free) != len(requests)):
                raise ValueError("Endpoint constraints must provide matching signed margins and free groups per proposal")
            counts = constraints.free.sum(dim=1)
            positive = constraints.residuals.masked_fill(~constraints.free, 0.).clamp_min(0.)
            loss_sum = (positive.square().sum(dim=1) / counts.clamp_min(1)).sum() / 2

        statistics = dict(feasibility_rollouts=len(requests),
                          feasibility_velocity_evaluations=len(requests) * FLOW_EVALUATIONS,
                          feasibility_free_groups=counts.sum(),
                          feasibility_legal_rollouts=constraints.legal,
                          **constraints.totals)
        return FeasibilityEvaluation(loss_sum, len(selected), statistics)
