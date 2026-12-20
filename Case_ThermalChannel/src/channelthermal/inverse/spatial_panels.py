"""Reproducible physical regions and bands on the matched Thermal design panels."""

from dataclasses import replace

import numpy as np

from .spatial_conditions import (
    FACTOR_MASK, XY, cell_rectangle, compile_condition, legacy_functional, linear_row,
)
from .spatial_goals import Goal
from .spatial_templates import BANDS, rectangle_reservations

INNER = ("upstream", "downstream", "opposed_positive", "opposed_negative", "new_support", "several_mechanisms")
EPISODES = ("shifted_delivery", "competing_regions", "weighted_delivery", "structural_redesign")
WITNESS_BANDS = tuple((sign * lo, sign * hi, guard)
                      for lo, hi in BANDS for sign in (1, -1) for guard in (.5, 1.))


def place_supports(source, ordinal, seed=1909):
    """Choose the first jointly clear sites in each independent input-only stream."""
    xy = np.array(source["members"])[:, :2]
    valid = FACTOR_MASK & (np.linalg.norm(XY[:, None] - xy, axis=-1).min(1) >= .45001)[:, None]
    _, switches = rectangle_reservations()
    width = 4 if ordinal % 2 == 0 else 8
    w, h = ((10, 10), (16, 12), (8, 8))[ordinal % 3]
    proposed = {}

    def first(name, candidates, factors):
        rng = np.random.default_rng([seed, ordinal, len(proposed)])
        tries = []
        for idx in rng.permutation(len(candidates)):
            supports = candidates[idx]
            tries.append([region[0] for region in supports])
            if all(valid[list(sites), factor].all() for sites, factor in zip(supports, factors, strict=True)):
                proposed[name] = dict(attempts=tries, sites=supports)
                return
        proposed[name] = dict(attempts=tries, sites=None, reason="no_clear_support")

    first("moving", [(cell_rectangle(x, y, 8, 8), cell_rectangle(u, v, 8, 8))
                     for x, y, u, v in switches[8, 8]], (4, 4))
    opposed = [(cell_rectangle(x, y, width, width), cell_rectangle(x, 64 - width - y, width, width))
               for x in range(16, 113 - width, 4) for y in range(32, 57 - width, 4)]
    first("opposed", opposed, (4, 0))
    candidates = []
    for x in range(16, 113 - w, 4):
        for y in range(8, 57 - h, 4):
            sites = cell_rectangle(x, y, w, h)
            if ordinal % 3 == 2:
                sites = tuple(sorted(set(sites) - set(cell_rectangle(x + 4, y + 4, 4, 4))))
            candidates.append((sites,))
    first("new_support", candidates, (4,))
    proposed["size"] = [w, h]
    proposed["width"] = width
    proposed["downstream_shift"] = bool(ordinal % 2)
    return proposed


def panel_goal(name, supports, scales, witness=0):
    from .spatial_bank import family_scale

    def named(op, low, high, role="guard"):
        scale = scales["operations"][op]
        return replace(legacy_functional(op), scale=scale, low=None if low is None else low * scale,
                       high=None if high is None else high * scale, role=role)

    def patch(sites, size, factor, lo, hi, role="demand"):
        scale = family_scale(scales, "temperature" if factor == 4 else "velocity", *size)
        return linear_row(sites, factor, scale=scale, low=min(lo, hi) * scale, high=max(lo, hi) * scale, role=role)

    guard = named("flow", -.5, .5)
    if name == "competing_regions":
        return Goal(compile_condition([named("upper_transport", .5, 1.5, "demand"),
                                       named("lower_transport", -1.5, -.5, "demand"),
                                       named("pressure_drop", None, .5)]))
    if name == "weighted_delivery":
        base = compile_condition([guard, named("pressure_drop", None, 1.)],
                                 required_sites=[t.site for t in legacy_functional("transport").terms])
        return Goal(base, scales["ratio_scale"], scales["flow_floor"])
    if name == "new_support":
        sites = supports["new_support"]["sites"]
        if not sites:
            return None
        return Goal(compile_condition([patch(sites[0], supports["size"], 4, -1.5, -.5),
                                       named("pressure_drop", None, .5)]))
    if name in ("opposed_positive", "opposed_negative", "structural_redesign"):
        sites = supports["opposed"]["sites"]
        if not sites:
            return None
        size = (supports["width"],) * 2
        sign = -1 if name == "opposed_negative" else 1
        return Goal(compile_condition([patch(sites[0], size, 4, .5 * sign, 1.5 * sign),
                                       patch(sites[1], size, 0, -.5 * sign, -1.5 * sign), guard]),
                    minimum_distance=.10 if name == "structural_redesign" else None)
    sites = supports["moving"]["sites"]
    if not sites:
        return None
    if name == "shifted_delivery":
        side = int(supports["downstream_shift"])
        rows = [patch(sites[side], (8, 8), 4, 1., 2.),
                patch(sites[1 - side], (8, 8), 4, -.5, .5, "guard"), guard]
    elif name in ("upstream", "downstream"):
        rows = [patch(sites[int(name == "downstream")], (8, 8), 4, .5, 1.5), guard]
    elif name == "several_mechanisms":
        lo, hi, width = WITNESS_BANDS[witness]
        rows = [patch(sites[0], (8, 8), 4, lo, hi), named("flow", -width, width)]
        return Goal(compile_condition(rows))
    else:
        raise ValueError(f"Unknown design goal {name!r}")
    return Goal(compile_condition(rows, required_sites=(*sites[0], *sites[1])))
