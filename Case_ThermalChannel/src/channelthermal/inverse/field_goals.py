"""Compile physical Thermal requests, keeping the outlet ratio in the outer task."""

from dataclasses import replace

import numpy as np

from .joint_panels import goal
from .spatial_bank import family_scale
from .spatial_conditions import DY, XY, SpatialRow, SpatialTerm, compile_condition, legacy_functional, linear_row, row_levels


def outlet_moments(fields, valid=None):
    flow = legacy_functional("flow")
    quantity = float(row_levels(flow, fields, valid))
    if not np.isfinite(quantity):
        raise ValueError("Missing outlet velocity support")
    sites = [term.site for term in flow.terms]
    moment = np.dot(XY[sites, 1] * DY, np.asarray(fields, dtype=float)[sites, 0])
    return quantity, float(moment)


def centroid_condition(initial, current, scales, orientation):
    """Write absolute centroid limits as changes of signed velocity sums at this parent."""
    q0, m0 = outlet_moments(*initial)
    q, m = outlet_moments(*current)
    floor = scales["flow_floor"]
    if floor <= 0 or min(q0, q) < floor:
        raise ValueError("Flow below the positive outlet floor")
    flow = legacy_functional("flow")
    scale = scales["operations"]["flow"]
    rows = [replace(flow, role="guard", scale=scale, low=max(floor, q0 - .5 * scale) - q,
                    high=q0 + .5 * scale - q)]
    limits = m0 / q0 + DY * np.array((.5, 1.5) if orientation == 0 else (-1.5, -.5))
    unit = "velocity length squared"
    for side, limit in enumerate(limits):
        terms = tuple(SpatialTerm(t.site, (0,), (XY[t.site, 1] - limit) * DY, dimension=unit)
                      for t in flow.terms)
        rhs = limit * q - m
        rows.append(SpatialRow(terms, unit, q * DY, rhs if side == 0 else None, rhs if side else None))
    return compile_condition(rows)


def centroid_verdict(initial, candidate, scales, orientation):
    """Use the independently measured original ratio and native cell heights for scoring."""
    q0, m0 = outlet_moments(*initial)
    q, m = outlet_moments(*candidate)
    floor = scales["flow_floor"]
    if min(q0, q) < floor or floor <= 0:
        return dict(available=False, passed=False, reason="denominator")
    shift = (m / q - m0 / q0) / DY
    flow_change = (q - q0) / scales["operations"]["flow"]
    signed = shift * (1 - 2 * orientation)
    margins = [min(signed - .5, 1.5 - signed), .5 - abs(flow_change)]
    return dict(available=True, passed=min(margins) >= 0, values=[shift, flow_change],
                guards=[False, True], margins=margins, deficits=[max(0., -x) for x in margins],
                worst=max(0., -min(margins)))


def field_request(panel, orientation, support, scales, *, initial=None, current=None, unhinted=False):
    """Construct the public rows and optional shape independently of all candidate fields."""
    from honf_inverse_core.assembly.field_encoding import FieldPreference, FieldRequest

    if orientation not in (0, 1):
        raise ValueError("Expected one of the two paired orientations")
    if panel == "outlet_centroid":
        return FieldRequest(centroid_condition(initial, current if current is not None else initial, scales, orientation))
    if not support["sites"]:
        return None
    sign = 1 - 2 * orientation
    if panel in ("mixed_fields", "conservation", "joint_pressure"):
        hard = goal("mixed_fields", orientation, support, scales).physical
        if panel == "joint_pressure":
            scale = scales["operations"]["pressure_drop"]
            lo, hi = sorted((-.75 * sign * scale, -.25 * sign * scale))
            pressure = replace(legacy_functional("pressure_drop"), low=lo, high=hi, scale=scale)
            hard = compile_condition((*hard.rows, pressure), hard.required_sites)
        return FieldRequest(hard)
    if panel not in ("temperature_profile", "velocity_saddle"):
        raise ValueError(f"Unknown physical request {panel}")
    sites = tuple(support["sites"][0])
    warming = panel == "temperature_profile"
    width, factor, dimension = (8, 4, "temperature") if warming else (10, 0, "velocity")
    scale = family_scale(scales, dimension, width, width)
    lo, hi = (.5, 1.5) if warming else (-1.5, -.5)
    patch = linear_row(sites, factor, scale=scale, low=lo * scale, high=hi * scale)
    flow = scales["operations"]["flow"]
    guard = replace(legacy_functional("flow"), role="guard", scale=flow, low=-.5 * flow, high=.5 * flow)
    hard = compile_condition((patch, guard))
    if unhinted:
        return FieldRequest(hard)
    xy = XY[list(sites)]
    x, y = (xy - xy.mean(0)).T
    shape = x if warming else x * y
    shape = (shape - shape.mean()) / np.std(shape)
    preferred = FieldPreference(sites, factor, .5 * sign * scale * shape, np.ones(len(sites)), scale=scale,
                                projection="demeaned", specified_mean=False)
    return FieldRequest(hard, (preferred,))
