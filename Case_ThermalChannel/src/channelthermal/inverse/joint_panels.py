"""Input-only joint requests, noise pairing, and physical opportunity probes."""

from collections import Counter
from dataclasses import replace

import numpy as np

from .inventory_geometry import RANGE, REQUIRED_FLUID_DISTANCE, separation, static_failures
from .inventory_solver import physical_identity
from .spatial_bank import family_scale
from .spatial_conditions import FACTOR_MASK, XY, cell_rectangle, compile_condition, legacy_functional, linear_row
from .spatial_goals import Goal
from .spatial_panels import panel_goal
from .spatial_population import _try_alternative, policy_source, population
from .spatial_templates import rectangle_reservations

SEED = 20261220
PRIMARY = ("protected_location", "mixed_fields")
PAIRS = (*PRIMARY, "conservation", "opposed_temperature", "voluntary_inventory", "moving_window")
EPISODES = ("mixed_fields", "conservation", "competing_regions", "weighted_delivery")
CONSERVED = ("conservation", "voluntary_inventory", "weighted_delivery")


def paired_seed(ordinal, family, model_seed):
    """Match orientations and all mixed resource laws, including the first episode slots."""
    group = "mixed_fields" if family in ("conservation", "voluntary_inventory") else family
    return [SEED, ordinal, (*PAIRS, *EPISODES[2:]).index(group), model_seed]


def reserved_pair(source, ordinal):
    """Draw in the inherited moving-window order. Require T in both and u in the second."""
    xy = np.asarray(source["members"])[:, :2]
    clear = np.linalg.norm(XY[:, None] - xy, axis=-1).min(1) >= REQUIRED_FLUID_DISTANCE
    candidates = rectangle_reservations()[1][8, 8]
    attempts = []
    for index in np.random.default_rng([SEED, ordinal, 0]).permutation(len(candidates)):
        x, y, u, v = candidates[index]
        left, right = cell_rectangle(x, y, 8, 8), cell_rectangle(u, v, 8, 8)
        attempts.append([left[0], right[0]])
        both = list(left + right)
        if (len(set(both)) == 128 and clear[both].all() and FACTOR_MASK[both, 4].all()
                and FACTOR_MASK[list(right), 0].all()):
            return dict(attempts=attempts, sites=(left, right))
    return dict(attempts=attempts, sites=None, reason="no_clear_joint_support")


def fresh_inputs(excluded):
    full, selected = population(excluded, seed=SEED)
    for source in full:
        name = "joint_" + source["source_id"]
        source.update(source_id=name, family_id=name, capture_id=name)
    return full, [dict(ordinal=i, source=s, support=reserved_pair(s, i)) for i, s in enumerate(selected)]


def goal(family, orientation, support, scales):
    if family in EPISODES[2:]:
        return panel_goal(family, {}, scales)
    if not support["sites"]:
        return None
    left, right = map(tuple, support["sites"])
    if family == "moving_window":
        return panel_goal(("upstream", "downstream")[orientation], {"moving": support}, scales)

    def patch(sites, factor, sign):
        scale = family_scale(scales, "temperature" if factor == 4 else "velocity", 8, 8)
        lo, hi = ((.5, 1.5) if sign > 0 else (-1.5, -.5)) if sign else (-.25, .25)
        return linear_row(sites, factor, scale=scale, low=lo * scale, high=hi * scale,
                          role="demand" if sign else "guard")

    flow = scales["operations"]["flow"]
    guard = replace(legacy_functional("flow"), scale=flow, low=-.5 * flow, high=.5 * flow, role="guard")
    if family == "protected_location":
        rows = [patch(left, 4, 1 - orientation), patch(right, 4, orientation)]
    elif family in PAIRS:
        sign = 1 - 2 * orientation
        rows = [patch(left, 4, sign), patch(right, 4 if family == "opposed_temperature" else 0, -sign)]
    else:
        raise ValueError(f"Unknown joint intervention {family}")
    return Goal(compile_condition([*rows, guard], required_sites=left + right))


def reference_edits(entry, seen):
    """Bounded input-only search with a single, fixed opportunity budget per source."""
    source, ordinal = entry["source"], entry["ordinal"]
    sites = entry["support"]["sites"]
    required = XY[np.ravel(sites)] if sites else ()
    original = np.asarray(source["members"])
    for mode in ("bounded", "fixed"):
        parent = policy_source(source, mode)
        for slot in range(24):
            kind = "local" if slot < 12 else "wide" if slot < 20 else "inventory"
            rng = np.random.default_rng([SEED, ordinal, int(mode == "fixed"), slot, 91])
            rejected = Counter()
            record = dict(ordinal=ordinal, family_id=source["family_id"], mode=mode, slot=slot, kind=kind,
                          reynolds=source["reynolds"])
            for _ in range(64):
                child, reason = _try_alternative(parent, slot if slot < 12 else slot + 8, rng)
                if reason is None:
                    failures = static_failures(child, required_xy=required)
                    if failures:
                        reason = failures[0]
                    elif kind == "local" and np.linalg.norm((child - original) / RANGE, axis=1).max() >= .03:
                        reason = "local_axis_limit"
                    elif kind == "wide" and separation(original, child)["spatial"] <= .10:
                        reason = "insufficient_spatial_motion"
                if reason is None:
                    key = physical_identity(child, source["reynolds"], unordered=True)
                    if key not in seen:
                        seen.add(key)
                        record.update(physical_id=physical_identity(child, source["reynolds"]), members=child.tolist())
                        break
                    reason = "duplicate"
                rejected[reason] += 1
            yield {**record, "refusals": dict(rejected)}
