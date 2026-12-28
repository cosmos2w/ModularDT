"""Input-only Thermal design populations and fixed reference edit streams."""

from collections import Counter

import numpy as np

from .inventory_construction import REYNOLDS, TOTALS
from .inventory_encoding import resource_masks
from .inventory_geometry import LOWER, UPPER, RANGE, project_power, separation, static_failures
from .inventory_solver import physical_identity
from .local_assembly import sample_legal_base


def population(excluded, seed=1909, *, per_count=100):
    """Choose by inventory and prescribed flow before generating any fields."""
    if per_count < 12:
        raise ValueError("At least twelve layouts per inventory are needed for the reference sample")
    rng = np.random.default_rng(seed)
    order = rng.permutation(REYNOLDS)
    sources, selected = [], []
    seen = set(excluded)
    for offset, count in enumerate((5, 6, 7)):
        for index in range(per_count):
            number = offset * per_count + index
            control = float(order[(index + offset) % 3])
            total = TOTALS[(index // 3) % 3]
            while True:
                x, _ = sample_legal_base(count, rng)
                x[:, 2] = project_power(x[:, 2], total)
                key = physical_identity(x, control, unordered=True)
                if key not in seen:
                    seen.add(key)
                    break
            ident = f"spatial_source_{number + 1:04d}"
            survival, immutable = np.zeros(count, bool), np.zeros((count, 3), bool)
            if index % 5 == 0:
                keep, axis, power = rng.choice(count, 3, replace=False)
                survival[keep], immutable[axis, rng.integers(2)], immutable[power, 2] = True, True, True
                if index % 10 == 0:
                    immutable[keep] = True
            sources.append(dict(source_id=ident, capture_id=ident, family_id=ident, members=x.tolist(),
                                member_ids=[f"module:{i}" for i in range(count)], reynolds=control,
                                role="independent", physical_id=physical_identity(x, control),
                                locked_survival=survival.tolist(), locked_axes=immutable.tolist(),
                                required_public=[], allowed_counts=[count - 1, count, count + 1],
                                power_mode="bounded", power_bounds=[count, 1.5 * count]))
        for j, re in enumerate(order):
            cells = [s for s in sources[-per_count:] if s["reynolds"] == re]
            selected.extend(cells[k] for k in rng.choice(len(cells), 3 + int(j == offset), replace=False))
    rng.shuffle(selected)
    return sources, selected


def policy_source(source, mode):
    if mode == "fixed":
        total = float(np.sum(np.array(source["members"])[:, 2]))
        source = {**source, "power_mode": mode, "power_bounds": [total, total]}
    elif mode != "bounded":
        raise ValueError("Unknown heat budget")
    options = resource_masks(source).any(axis=1)
    return {**source, "inventory_options": options.tolist()}


def _try_alternative(source, slot, rng):
    x = np.array(source["members"])
    n = len(x)
    free = ~np.array(source["locked_axes"])
    fixed = source["power_mode"] == "fixed"
    if slot < 20:
        chosen = rng.choice(n, 1 if slot < 12 else rng.integers(2, min(n, 4) + 1), replace=False)
        axis = slot % 2 if slot < 12 else 2
        if axis != 1:
            angle = rng.uniform(0., 2 * np.pi, len(chosen))
            delta = np.column_stack((np.sin(angle), np.cos(angle))) * rng.uniform(.005, .03, (len(chosen), 1))
            x[chosen, :2] += free[chosen, :2] * delta * RANGE[:2]
        if axis != 0:
            powered = chosen[free[chosen, 2]]
            if fixed:
                if len(powered) < 2:
                    powered = rng.choice(np.flatnonzero(free[:, 2]), 2, replace=False)
                x[powered[:2], 2] += rng.uniform(-.03, .03) * RANGE[2] * np.array([1., -1.])
            else:
                x[powered, 2] += rng.uniform(-.03, .03, len(powered)) * RANGE[2]
    elif slot < 28:
        x[:, :2] = np.where(free[:, :2], rng.uniform(LOWER[:2], UPPER[:2], (n, 2)), x[:, :2])
        if separation(source["members"], x)["spatial"] <= .10:
            return None, "short_wide_move"
    else:
        directions = [k for k in (1, 2) if source["inventory_options"][k]]
        if not directions:
            return None, "no_adjacent_count"
        event = directions[(slot - 28) % len(directions)]
        if event == 1:
            x = np.vstack([x, rng.uniform(LOWER, UPPER)])
            free = np.vstack([free, np.ones(3, bool)])
        else:
            drop = rng.choice(np.flatnonzero(resource_masks(source)[2]))
            x, free = np.delete(x, drop, 0), np.delete(free, drop, 0)
        movable = free[:, 2]
        lo, hi = source["power_bounds"]
        target = np.clip(x[:, 2].sum(), max(lo, len(x)), min(hi, 1.5 * len(x)))
        try:
            x[movable, 2] = project_power(x[movable, 2], target - x[~movable, 2].sum())
        except ValueError:
            return None, "locked_capacity"
    failures = static_failures(x, allowed_counts=source["allowed_counts"],
                               fixed_total=source["power_bounds"][0] if fixed else None)
    lo, hi = source["power_bounds"]
    if failures or not lo - 1.e-8 <= x[:, 2].sum() <= hi + 1.e-8:
        return None, failures[0] if failures else "initial_heat_budget"
    return x, None


def references(source, ordinal, seed=1909):
    """Reserve every reference slot. Missing endpoints and refusals remain explicit."""
    seen = {source["physical_id"]}
    for slot in range(32):
        rng = np.random.default_rng([seed, ordinal, int(source["power_mode"] == "fixed"), slot])
        failures = Counter()
        record = dict(family_id=source["family_id"], mode=source["power_mode"], slot=slot,
                      kind="local" if slot < 20 else "wide" if slot < 28 else "inventory")
        for _ in range(64):
            x, reason = _try_alternative(source, slot, rng)
            if reason is None:
                key = physical_identity(x, source["reynolds"])
                if key not in seen:
                    record.update(physical_id=key, members=x.tolist(), reynolds=source["reynolds"])
                    seen.add(key)
                    break
                reason = "unchanged_or_repeat"
            failures[reason] += 1
        yield {**record, "refusals": dict(failures)}
