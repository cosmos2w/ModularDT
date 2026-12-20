"""Compile immutable Thermal episode targets and assess them on complete field arrays."""

from dataclasses import dataclass, replace

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import (
    SpatialCondition, SpatialRow, SpatialTerm, condition_values, passes, row_levels,
)
from .inventory_geometry import separation
from .spatial_conditions import compile_condition, legacy_functional
from .spatial_feedback import bounds, residual, step_band


@dataclass(frozen=True)
class Goal:
    physical: SpatialCondition
    ratio_scale: float | None = None
    flow_floor: float | None = None
    minimum_distance: float | None = None

    @property
    def scales(self):
        out = [r.scale for r in self.physical.rows]
        if self.ratio_scale is not None:
            out.extend([self.ratio_scale, legacy_flow(self.physical).scale * 6])
        if self.minimum_distance is not None:
            out.append(self.minimum_distance)
        return np.array(out)


def legacy_flow(condition):
    return next(r for r in condition.rows if r.dimension == "velocity length")


def _levels(fields, valid=None):
    n = float(row_levels(legacy_functional("transport"), fields, valid))
    q = float(row_levels(legacy_functional("flow"), fields, valid))
    if not np.isfinite([n, q]).all() or q <= 0:
        raise ValueError("Missing transport factors or nonpositive flow")
    return n, q


def issue_step(goal, initial, current, alpha=1.):
    """Convert each remaining original demand into a local field change."""
    step = residual(goal.physical, initial, current, alpha)
    if goal.ratio_scale is None:
        return step
    n0, q0 = _levels(initial)
    n, q = _levels(current)
    scale = goal.ratio_scale
    ratio = replace(legacy_functional("transport"), low=n0 / q0 + .5 * scale,
                    high=n0 / q0 + 1.5 * scale)
    change = step_band(ratio, n / q, alpha)
    rows = []
    for r in step.rows:
        if r.dimension == "velocity length":
            r = replace(r, low=max(bounds(r)[0], (goal.flow_floor - q) / 6.))
        rows.append(r)
    for lower, delta in ((True, change.low), (False, change.high)):
        limit = n / q + delta
        # The flow coefficient carries temperature units in this compound row.
        terms = ratio.terms + tuple(SpatialTerm(t.site, t.factors, -limit * t.weight,
                                               dimension=ratio.dimension)
                                   for t in legacy_functional("flow").terms)
        rhs = limit * q - n
        rows.append(SpatialRow(terms, ratio.dimension, scale * q, rhs if lower else None,
                               None if lower else rhs))
    return compile_condition(rows, step.required_sites)


def assess(goal, initial, current, initial_members, members, *, initial_valid=None, valid=None, errors=None):
    """Evaluate the joint goal relative to a baseline from the same measuring system."""
    condition = goal.physical
    values = condition_values(condition, current, valid, initial=initial, initial_valid=initial_valid)
    if not np.isfinite(values).all():
        return {"available": False, "reason": "support", "passed": False}
    passed = bool(passes(condition, values))
    limits = [bounds(r) for r in condition.rows]
    values = values.tolist()
    guards = [r.role == "guard" for r in condition.rows]
    if goal.ratio_scale is not None:
        try:
            n0, q0 = _levels(initial, initial_valid)
            n, q = _levels(current, valid)
        except ValueError:
            return {"available": False, "reason": "denominator", "passed": False}
        ratio = n / q - n0 / q0
        values.extend([ratio, q])
        limits.extend([(.5 * goal.ratio_scale, 1.5 * goal.ratio_scale), (goal.flow_floor, np.inf)])
        guards.extend([False, True])
        passed &= bool(limits[-2][0] <= ratio <= limits[-2][1] and q >= goal.flow_floor)
    physical_pass = passed
    if goal.minimum_distance is not None:
        distance = separation(initial_members, members)["spatial"]
        values.append(distance)
        limits.append((goal.minimum_distance, np.inf))
        guards.append(False)
        passed &= distance > goal.minimum_distance
    low, high = np.asarray(limits).T
    margins = np.minimum(values - low, high - values) / goal.scales
    deficits = np.maximum(0., -margins)
    return dict(available=True, passed=passed, physical_pass=physical_pass,
                stable=bool(passed and errors is not None and (margins > errors).all()),
                values=values, margins=margins.tolist(), deficits=deficits.tolist(), guards=guards,
                worst=float(deficits.max()), total=float(deficits.sum()), inward=float(margins.min()))


def rank(score, slot):
    return (not score["passed"], score["worst"], score["total"], -score["inward"], slot)
