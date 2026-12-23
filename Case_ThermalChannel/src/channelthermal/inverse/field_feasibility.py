"""Thermal terminal constraints in the same physical coordinates as public decoding."""

import numpy as np
import torch

from honf_inverse_core.assembly.field_feasibility import EndpointConstraints

from .inventory_geometry import LOWER, MIN_CENTER_DISTANCE, RANGE, REQUIRED_FLUID_DISTANCE, UPPER
from .spatial_conditions import XY


class ThermalFieldFeasibility:
    """Penalize reachable contacts left after the native analytic projection."""

    columns = (
        dict(name="feasibility_overlap_failures", dtype="int", unit="count",
             meaning="Terminal proposals with exact disk-clearance failure"),
        dict(name="feasibility_required_site_failures", dtype="int", unit="count",
             meaning="Terminal proposals with exact mandatory-fluid-site failure"),
        dict(name="feasibility_preclip_bound_sq_sum", dtype="float", unit="dimensionless",
             meaning="Sum of proposal means of squared member-bound excess divided by squared axis range, "
                     "before the analytic bound and resource projection"),
        dict(name="feasibility_preclip_power_sq_sum", dtype="float", unit="dimensionless",
             meaning="Sum of squared power-budget excess divided by squared total available power range, "
                     "before the analytic bound and resource projection"),
    )
    definition = {
        "projection_and_validator": "ThermalFieldBinding.decode uses the existing native FP64 initial decoder.",
        "overlap": "One reachable group per unordered pair with a free spatial axis. "
                   "Signed residual is one minus actual separation over minimum centre distance.",
        "required_fluid": "One reachable group per editable member for exclusion from all mandatory sites. "
                          "Use its closest reachable site and divide the separation by required fluid distance.",
        "enforced": "Analytic member bounds and power interval are enforced. Record pre-projection excess "
                    "diagnostically and exclude their structural zeros from the loss denominator.",
    }

    def __init__(self, binding):
        self.binding = binding

    def __call__(self, final, requests):
        """Apply the exact decoder, then differentiate spatial constraints at its returned coordinates."""
        # Read the native double-precision coordinates once, outside autograd.
        raw_motion = final.detach().cpu().numpy()
        proposals, owners, _ = raw_motion.shape
        points = np.zeros((proposals, owners, 2))
        derivative = np.zeros_like(points)
        nearest_sites = np.zeros_like(points)
        site_groups = np.zeros(points.shape[:2], bool)
        left, right = np.triu_indices(owners, 1)
        pair_groups = np.zeros((proposals, len(left)), bool)
        totals = dict.fromkeys((column["name"] for column in self.columns), 0)
        legal = 0
        for i, (motion, identity) in enumerate(zip(raw_motion, requests, strict=True)):
            binding, request = self.binding(*identity)
            count = len(binding.reference)
            initial = binding.decode(request, motion[:count])
            projected = np.asarray(initial["members"])
            decoded = np.asarray(initial["unprojected_members"])
            points[i, :count] = projected[:, :2]
            free = binding.active[:count]
            spatial = free[:, :2]
            # Only the power axes share an equality in the Thermal chart.
            # A free position's derivative is its physical scale everywhere
            # inside the clip, and zero wherever that coordinate is saturated.
            unclipped = (decoded[:, :2] >= LOWER[:2]) & (decoded[:, :2] <= UPPER[:2])
            derivative[i, :count] = binding.scales[:, :2] * (spatial & unclipped)
            lower = np.where(spatial, LOWER[:2], binding.reference[:, :2])
            upper = np.where(spatial, UPPER[:2], binding.reference[:, :2])
            present_pairs = right < count
            pair_groups[i, present_pairs] = _reachable_pairs(lower, upper, spatial, left[present_pairs],
                                                           right[present_pairs])
            required = XY[list(request.hard.required_sites)]
            if len(required):
                site_groups[i, :count], nearest_sites[i, :count] = _nearest_sites(
                    lower, upper, spatial.any(axis=1), projected[:, :2], required,
                )

            legal += initial["legal"]
            failures = initial["failures"]
            totals["feasibility_overlap_failures"] += "disk_clearance" in failures
            totals["feasibility_required_site_failures"] += "required_fluid" in failures
            bound_excess = (np.maximum(LOWER - decoded, decoded - UPPER).clip(min=0) / RANGE)[free]
            totals["feasibility_preclip_bound_sq_sum"] += float(bound_excess @ bound_excess) / max(1, len(bound_excess))
            low, high = binding.source["power_bounds"]
            raw_total = decoded[:, 2].sum()
            power_excess = max(0., low - raw_total, raw_total - high) / (count * RANGE[2])
            totals["feasibility_preclip_power_sq_sum"] += float(power_excess**2)

        device = final.device
        xy = final[..., :2].double()
        # Use the decoder's exact forward positions and the derivative of its
        # analytic transform, without a straight-through gradient at a clip.
        physical = torch.as_tensor(points, device=device)
        physical_scale = torch.as_tensor(derivative, device=device)
        positions = physical + (xy - xy.detach()) * physical_scale
        left = torch.as_tensor(left, device=device)
        right = torch.as_tensor(right, device=device)
        separation = torch.linalg.vector_norm(positions[:, left] - positions[:, right], dim=-1)
        occupancy = torch.linalg.vector_norm(positions - torch.as_tensor(nearest_sites, device=device), dim=-1)
        residuals = torch.cat((1 - separation / MIN_CENTER_DISTANCE, 1 - occupancy / REQUIRED_FLUID_DISTANCE), dim=1)
        groups = torch.as_tensor(np.column_stack((pair_groups, site_groups)), device=device)
        return EndpointConstraints(residuals, groups, legal, totals)


def _reachable_pairs(lower, upper, spatial, left, right):
    gap = np.maximum(lower[left] - upper[right], lower[right] - upper[left]).clip(min=0)
    return ((spatial[left] | spatial[right]).any(axis=1)
            & (np.hypot(gap[:, 0], gap[:, 1]) < MIN_CENTER_DISTANCE))


def _nearest_sites(lower, upper, editable, points, required):
    """Find one site per editable member with a gradient to reduce any actual exclusion failure."""
    gap = np.maximum(lower[:, None] - required, required - upper[:, None]).clip(min=0)
    reachable = editable[:, None] & (np.linalg.norm(gap, axis=-1) < REQUIRED_FLUID_DISTANCE)
    distances = np.linalg.norm(points[:, None] - required, axis=-1)
    nearest = np.argmin(np.where(reachable, distances, np.inf), axis=1)
    return reachable.any(axis=1), required[nearest]
