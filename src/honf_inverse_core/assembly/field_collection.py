"""Request-independent coverage and paired forecast acquisition on editor FIT states."""

from collections import Counter
from itertools import combinations

import numpy as np

from .field_editor import adjust_motion, feasible_motion, project_request


def movers(move):
    return tuple(np.flatnonzero(np.any(move != 0., axis=-1)).tolist())


def legal_pool(allowed, legal, identify, rng, *, count, occupied=()):
    """Interleave singles and pairs, both signs and two radii, with no field calls."""
    indices = np.flatnonzero(allowed)
    singles = [(int(i),) for i in indices]
    pairs = list(combinations(indices.tolist(), 2))
    groups = [rows for rows in (singles, pairs) if rows]
    seen = set(occupied)
    result = []
    if not groups:
        return result
    for draw in range(4 * count):
        pool = groups[draw % len(groups)]
        group = pool[int(rng.integers(len(pool)))]
        phase = rng.uniform(0., np.pi, len(group))
        delta = np.zeros((len(allowed), 2))
        delta[list(group)] = np.column_stack([np.cos(phase), np.sin(phase)])
        if len(group) > 1 and rng.integers(2):
            delta[group[-1]] *= -1
        for radius in (rng.uniform(.10, .40), rng.uniform(.55, .98)):
            for sign in (-1, 1):
                motion = delta * (sign * radius)
                if not legal(motion):
                    continue
                key = identify(motion)
                if key not in seen:
                    result.append(motion)
                    seen.add(key)
                    if len(result) == count:
                        return result
    return result


def _axis_bins(motion):
    for member in movers(motion):
        axis = int(abs(motion[member]).argmax())
        yield member, axis, int(np.sign(motion[member, axis]))


def _movement_bins(moves):
    return Counter(item for motion in moves for item in _axis_bins(motion))


def _rank_exploration(pool, common, change, slope, benefit, signed, guard, seen):
    """Order trigger lists before any controlled slot has been evaluated."""
    axis_count = seen + _movement_bins(common)
    projected = np.einsum("and,npd->ap", pool, slope)
    after = signed - projected @ benefit.T
    baseline = signed.clip(0)

    def damage(z):
        return np.linalg.norm((z.clip(0) - baseline).clip(0) * guard, axis=-1)

    def progress(z):
        return np.linalg.norm(baseline) - np.linalg.norm(z.clip(0), axis=-1)

    measured = np.einsum("and,npd->ap", common, slope)
    discrepancy = np.linalg.norm(change - measured, axis=-1)
    support = [movers(move) for move in common]
    ranks = {key: [] for key in ("unrepresented", "guard", "disagreement", "compensating")}
    for i, move in enumerate(pool):
        counts = [axis_count[item] for item in _axis_bins(move)]
        if min(counts) == 0:
            ranks["unrepresented"].append((sum(counts), i))
        conflict = guard & (after[i] > signed)
        if conflict.any() and np.any((after[i] < signed) & (signed > 0)):
            ranks["guard"].append((float(abs(after[i, conflict]).min()), i))
        group = movers(move)
        candidates = [j for j, ids in enumerate(support) if ids == group]
        if candidates:
            distance = np.linalg.norm(common[candidates] - move, axis=(1, 2)) / np.sqrt(len(group))
            neighbor = candidates[int(distance.argmin())]
            ranks["disagreement"].append((-float(discrepancy[neighbor]), i))
        if len(group) == 2:
            effect = np.einsum("nd,npd->np", move[list(group)], slope[list(group)])
            alone = signed - effect @ benefit.T
            helpful = progress(alone)
            if helpful.max() > 0 and progress(after[i]) > 0:
                reduction = damage(alone[helpful.argmax()]) - damage(after[i])
                if reduction > 0:
                    ranks["compensating"].append((-float(reduction), i))
    return {key: sorted(values) for key, values in ranks.items()}


def _allocation(ranks, order, count):
    chosen, trace = [], []
    for reason, rows in ranks.items():
        for _ in range(2):
            if len(chosen) == count:
                return chosen, trace
            choices = [(value, i) for value, i in rows if i not in chosen]
            if choices:
                value, index = choices[0]
            else:
                value, index = None, next(i for i in order if i not in chosen)
            chosen.append(index)
            trace.append(dict(stratum=reason, available=len(choices), fallback=not choices, score=value, draw=index))
    return chosen, trace


def collect_menu(editor, scene, limits, legal, identify, read, rng, *, seen=None, allocation="both"):
    """Collect 15 common offers and 8 per allocation. State capture is a sixteenth common slot.

    All geometry, identity and forecast callbacks take incremental motions.
    Only the common union is eligible to determine the next FIT state.
    """
    if allocation not in ("both", "uniform", "targeted"):
        raise ValueError("Unsupported acquisition choice")
    raw, details = editor.propose(scene, limits, count=2)
    force = editor.force(scene, limits)
    common, lookup, offers, triples = [], {}, [], []
    adjusted = [raw, adjust_motion(force, raw, legal, angle=0), adjust_motion(force, raw, legal)]

    def include(vector, kind):
        motion, fraction = feasible_motion(vector, legal)
        index = -1
        if motion.any():
            key = identify(motion)
            if key not in lookup:
                lookup[key] = len(common)
                common.append(motion)
            index = lookup[key]
        offers.append(dict(kind=kind, raw=vector, realized=motion, fraction=fraction, index=index,
                           requested=movers(vector), actual=movers(motion)))
        return index

    for rank, group in enumerate(details["groups"]):
        slots = [include(vectors[rank], kind) for vectors, kind in zip(
            adjusted, ("direct", "length", "corrected"), strict=True)]
        triples.append(dict(group=group.tolist(), indices=slots))
    weight = np.linalg.norm(force, axis=-1)
    eligible = np.flatnonzero(scene.allowed & (weight > 0))
    top = eligible[np.argsort(-weight[eligible], kind="stable")[:2]]
    numerical = np.zeros_like(scene.xy)
    numerical[top] = .72 * force[top] / weight[top, None]
    include(adjust_motion(force, numerical[None], legal)[0], "numerical")
    pool = legal_pool(scene.allowed, legal, identify, rng, count=96, occupied=lookup)
    rng.shuffle(pool)
    n = 15 - len(common)
    common.extend(pool[:n])
    pool = np.asarray(pool[n:])
    if not common:
        raise ValueError("No legal FIT movement available")
    common = np.stack(common)
    values = read(common)
    count = min(8, len(pool))
    order = rng.permutation(len(pool)).tolist()
    uniform = order[:count] if allocation != "targeted" else []
    targeted, trace = [], []
    if count and allocation != "uniform":
        scale = scene.scale(editor.normalization)
        ranks = _rank_exploration(pool, common, (values - scene.values) / scale, details["response"],
                                  *project_request(limits, scene.values, scale), seen or Counter())
        targeted, trace = _allocation(ranks, order, count)
    new = list(dict.fromkeys(uniform + targeted))
    moves = common
    if new:
        moves = np.concatenate([moves, pool[new]])
        values = np.concatenate([values, read(pool[new])])
    slots = {}
    for key, extra in (("uniform", uniform), ("targeted", targeted)):
        if allocation in (key, "both"):
            slots[key] = list(range(len(common))) + [len(common) + new.index(i) for i in extra]
    if seen is not None:
        seen.update(_movement_bins(common))
    return dict(moves=moves, values=values, common=len(common), slots=slots, offers=offers,
                adjustments=triples, acquisition=trace, uniform_draws=uniform, pool_size=len(pool))


def select_allocation(menu, choice):
    """Preserve the common prefix, including the original direct and adjusted offers."""
    if not menu.get("slots"):
        return menu
    indices = menu["slots"][choice]
    return dict(menu, moves=menu["moves"][indices], values=menu["values"][indices],
                slots={choice: list(range(len(indices)))})


def next_state(menu, limits, identify, visited):
    """Stay within the shared collection, exploring unvisited states only on FIT."""
    count = menu["common"]
    gap = limits.measure(menu["values"][:count])["distance"]
    start = limits.measure(menu["scene"].values)["distance"]
    novel = [i for i in range(count) if identify(menu["moves"][i]) not in visited]
    preferred = [entry["indices"][2] for entry in menu["adjustments"] if entry["indices"][2] in novel]
    for mode, subset in (("corrected", preferred), ("common", novel)):
        if subset and min(gap[subset]) < start:
            return mode, min(subset, key=gap.__getitem__)
    if novel:
        return "exploration", max(novel, key=lambda i: np.linalg.norm(menu["moves"][i], axis=-1).sum())
    return "hold", -1
