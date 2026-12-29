"""Supervise a pre-legality motion density without turning unknown groups into negatives."""

import numpy as np

from .relocation_context import group_index


def observed_menu(prefix, alternatives, members):
    """Keep distinct, measured interior movements outside the public probe neighborhood."""
    groups = {tuple(g): i for i, g in enumerate(group_index(members))}
    hidden = {}
    for p in prefix[1:]:
        delta = np.asarray(p["layout"])
        movers = tuple(np.flatnonzero(np.linalg.norm(delta, axis=1)))
        hidden.setdefault(movers, []).append(delta)
    rows, seen = [], set()
    for slot, row in enumerate(alternatives):
        if row["status"] != "observed":
            continue
        delta = np.asarray(row["layout"])
        radius = np.linalg.norm(delta, axis=1)
        movers = tuple(np.flatnonzero(radius))
        if len(movers) not in (1, 2) or radius.max() >= 1:
            continue
        if any(np.linalg.norm(delta - d, axis=1).max() < 0.025 for d in hidden.get(movers, ())):
            continue
        key = tuple(delta.round(12).ravel())
        if key in seen:
            continue
        seen.add(key)
        pair = movers if len(movers) == 2 else movers * 2
        rows.append((groups[pair], delta[list(pair)], slot))
    return rows


def preference_targets(group, utility, margin, rng, floor=0.1):
    """Sample groups uniformly, then moves within group, and two safe reversing edits.

    utility and minimum normalized guard margin have shape (visit, goal, movement).
    A reversal requires the same two actions to be feasible for both requests.
    """
    count, goals, actions = utility.shape
    if goals != 2 or margin.shape != utility.shape or len(group) != actions:
        raise ValueError("Expected matched observed actions for an exchange of two goals")
    group = np.asarray(group)
    samples = np.zeros((count, 4), np.int64)
    active = np.zeros((count, 3), bool)
    multiple = np.zeros(count, bool)
    if not actions:
        return samples, active, multiple
    best = utility.max(-1, keepdims=True)
    preferred = (utility >= np.where(best >= 1, 1.0, np.maximum(0.1, best - 0.15))) & (margin >= 0)
    _, inverse = np.unique(group, return_inverse=True)
    sizes = preferred @ np.eye(inverse.max() + 1)[inverse]
    weights = preferred / sizes[..., inverse].clip(min=1)
    multiple = ((sizes > 0).sum(-1) > 1).any(-1)
    active[:, :2] = preferred.any(-1)
    limit = rng.random((count, 2, 1)) * weights.sum(-1, keepdims=True)
    samples[:, :2] = (weights.cumsum(-1) > limit).argmax(-1)
    safe = margin.min(1) >= floor
    left, right = utility.transpose(1, 0, 2)
    reversals = (
        (left[:, :, None] - left[:, None] >= 0.1)
        & (right[:, None] - right[:, :, None] >= 0.1)
        & safe[:, :, None]
        & safe[:, None, :]
    )
    active[:, 2] = reversals.any((1, 2))
    row, first, second = np.where(reversals)
    if len(row):
        counts = np.bincount(row, minlength=count)
        index = counts.cumsum() - counts + (rng.random(count) * counts).astype(int)
        samples[active[:, 2], 2:] = np.stack((first, second), -1)[index[active[:, 2]]]
    return samples, active, multiple


def stratified_visits(switch, multiple, rng):
    """Draw one visit per epoch from a family-specific catalogue of brief exchanges."""
    size = len(switch)
    selected = rng.permutation(size)
    strata = np.zeros(size, int)
    schedule = rng.permutation(size)
    for kind, mask, positions in [
        (1, switch, schedule[: size // 2]),
        (2, multiple, schedule[size // 2 : 3 * size // 4]),
    ]:
        if mask.any():
            selected[positions] = rng.choice(np.flatnonzero(mask), len(positions))
            strata[positions] = kind
    return selected, strata
