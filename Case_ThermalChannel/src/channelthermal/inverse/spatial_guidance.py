"""Conditional edit sampling with a learned, differentiable field response."""

import numpy as np
import torch

from honf_inverse_core.assembly.spatial_response import (
    EditPotential, RequestedChanges, active_members, damped_direction,
)
from honf_runtime.compat import load_trusted_checkpoint

from .inventory_geometry import LOWER, UPPER, MIN_CENTER_DISTANCE, REQUIRED_FLUID_DISTANCE
from .spatial_conditions import XY
from .spatial_response_fit import FACTORS, ORIGIN, PAIRED, POINTWISE, SCHEMA, model_inputs
from .spatial_service import SpatialGenerator

LOCAL = "Shortened_Spatial_Prior"
STEPS = 8


def _repulsion(x, final, protected):
    """Smooth out near contacts during motion. The original decoder checks exact feasibility."""
    pos = x[..., :2]
    delta = pos[:, :, None] - pos[:, None]
    distance = delta.norm(dim=-1).clamp_min(1.e-6)
    pressure = (MIN_CENTER_DISTANCE + .02 - distance).clamp_min(0)
    force = (.55 * pressure / distance * final[:, None])[..., None] * delta
    displacement = force.sum(2)
    if protected.numel():
        delta = pos[:, :, None] - protected
        distance, nearest = delta.norm(dim=-1).min(2)
        away = pos - protected[nearest]
        clearance = (REQUIRED_FLUID_DISTANCE + .02 - distance).clamp_min(0)
        displacement = displacement + away * (clearance / distance.clamp_min(1.e-6))[..., None]
    return displacement


def _limit(x, active, final, reference, bounds):
    """Constrain mutable coordinates during integration. Infeasible records remain charged."""
    low, high, initial_min, initial_max = bounds
    positions = x[..., :2].clamp(min=low[:2], max=high[:2])
    power = x[..., 2].clamp(min=low[2], max=high[2])
    count = final.sum(1, keepdim=True)
    total = (power * final).sum(1, keepdim=True)
    gap = total.clamp(min=count.clamp_min(initial_min), max=(1.5 * count).clamp_max(initial_max)) - total
    room = torch.where(gap > 0, high[2] - power, power - low[2]) * active[..., 2]
    power = power + room * (gap / room.sum(1, keepdim=True).clamp_min(1.e-6)).clamp(-1., 1.)
    return torch.where(active, torch.cat((positions, power[..., None]), -1), reference)


class SpatialGuidance:
    """Transform one prior latent per slot, before the original single bounded decode."""

    def __init__(self, checkpoint, device):
        self.device = device
        self.checkpoint = checkpoint
        self.model = None
        self.name = LOCAL
        if checkpoint is not None:
            state = load_trusted_checkpoint(checkpoint)
            if (state["schema"] != SCHEMA or state["configuration"] not in (PAIRED, POINTWISE)
                    or state["epoch"] != 1000 or state["normalization"]["factors"] != list(FACTORS)):
                raise ValueError("Expected the raw epoch-1000 paired response")
            self.model = EditPotential(**state["dimensions"])
            self.model.load_state_dict(state["model"])
            self.model.to(device).eval().requires_grad_(False)
            self.seed = state["seed"]
            self.name = state["configuration"]
            self.scale = torch.tensor(state["normalization"]["std"], device=device)

    @torch.inference_mode(False)
    def __call__(self, snapshot, packet, final, active, proposed, uniforms, trace):
        source, condition = snapshot.source, packet.condition
        if source["power_mode"] != "bounded":
            raise ValueError("Spatial guidance currently supports bounded power only")
        n = len(source["members"])
        count, slots = final.shape

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.device)

        reference = np.zeros_like(proposed)
        reference[:, :n] = source["members"]
        reference[:, -1] = proposed[:, -1]
        base = tensor(reference)
        final_mask = torch.as_tensor(final, device=self.device)
        axes = torch.as_tensor(active, device=self.device) & final_mask[..., None]
        protected = tensor(packet.required_xy)
        bounds = tensor(LOWER), tensor(UPPER), *source["power_bounds"]
        initial = base + tensor([.26, .22, .24]) * ((tensor(proposed) - base) / tensor([1.2, .75, .55])).tanh()
        metric = tensor([.55, .55, .38])
        uniform = uniforms.clone().float()
        if self.model is not None:
            sites = sorted({term.site for row in condition.rows for term in row.terms})
            observed = tensor(snapshot.observation.field.fields[np.ix_(sites, FACTORS)])
            rows = RequestedChanges(condition, FACTORS, observed, sites)
            query = tensor(XY[sites] - ORIGIN)
            _, control = model_inputs(source["members"], [source["reynolds"]])
            control = tensor(control)
            center = tensor([*ORIGIN, 1.25])
            units = tensor([1., 1., .75])

            def potential(values, present):
                size = len(values)
                return self.model((values - center) / units, present, control.expand(size, -1),
                                  query.expand(size, -1, -1)) * self.scale

            old = potential(base[:1, :n], final_mask.new_ones((1, n)))

            def response(values):
                variable = values.detach().requires_grad_()
                residual = rows.residual(potential(variable, final_mask) - old)
                jac = torch.stack([
                    torch.autograd.grad(-v.sum(), variable, retain_graph=i + 1 < residual.size(1))[0]
                    for i, v in enumerate(residual.unbind(1))
                ], dim=1)
                return residual.detach(), jac * metric

            residual, jac = response(base)
        else:
            jac = base.new_zeros((count, 1, slots, 3))
            residual = base.new_zeros((count, 1))

        # Sample the participating incumbents. Birth coordinates are mandatory.
        selected = active_members(jac[:, :, :n], residual, axes[:, :n], uniform[:, :n])
        allowed = torch.cat((selected, axes[:, n:]), 1)
        x = _limit(torch.where(allowed, initial, base), allowed, final_mask, base, bounds)
        trajectory, residuals = [x], []
        for _ in range(STEPS):
            step = torch.zeros_like(x)
            if self.model is not None:
                residual, jac = response(x)
                residuals.append(residual)
                direction = damped_direction(jac * allowed[:, None], residual, .025)
                step = .75 * metric * direction.clamp(-.55, .55)
            proposed_step = x + step
            proposed_step[..., :2] += _repulsion(proposed_step, final_mask, protected)
            x = _limit(proposed_step, allowed, final_mask, base, bounds)
            trajectory.append(x)
        result = np.where(allowed.cpu().numpy(), x.cpu().numpy(), reference)
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite response-guided proposal")
        history = torch.stack(trajectory, 1).cpu().numpy() if trace else None
        gaps = torch.stack(residuals, 1).cpu().numpy() if trace and residuals else None
        metadata = [dict(response_evaluations=STEPS + 2 if self.model is not None else 0,
                         response_path=history[i] if trace else None,
                         response_residuals=gaps[i] if gaps is not None else None) for i in range(count)]
        return result, allowed.cpu().numpy(), metadata


class ResponseGenerator:
    """Use the routed spatial generator and a matching response checkpoint together."""

    def __init__(self, prior, guidance):
        if (prior.configuration != "Spatial_Routed_Flow" or prior.epoch != 1000
                or guidance.model is not None and guidance.seed != prior.seed):
            raise ValueError("Expected a matched routed prior and response seed")
        self.prior, self.guidance = prior, guidance
        self.configuration, self.seed, self.epoch = guidance.name, prior.seed, prior.epoch

    @classmethod
    def load(cls, prior, response=None, device="cpu"):
        return cls(SpatialGenerator.load(prior, device=device), SpatialGuidance(response, device))

    def draw(self, snapshot, condition, *, seed, count=8, trace=False, keep_inventory=False, slot_offset=0):
        batch = self.prior.draw(snapshot, condition, seed=seed, count=count, trace=trace,
                                keep_inventory=keep_inventory, slot_offset=slot_offset, proposal_transform=self.guidance)
        batch.update(configuration=self.configuration, treatment=self.configuration,
                     prior_configuration=self.prior.configuration)
        return batch
