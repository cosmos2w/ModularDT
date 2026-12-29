"""Request-independent finite movements for measuring joint and isolated effects."""

from itertools import combinations

import numpy as np

from .relocation import common_movements


def intervention_menu(xy, available, ordinal, receiver_xy, legal):
    """Construct 56 trials using inputs alone. Keep failed trials and pair lineage."""
    xy = np.asarray(xy, float)
    rng = np.random.default_rng([ordinal, 517])
    rows = []
    zero = np.zeros_like(xy)

    def append(delta, category, sign, attempts=1):
        group = tuple(np.flatnonzero(np.linalg.norm(delta, axis=1)))
        rows.append({"layout": delta, "group": group, "source": category, "sign": sign, "attempts": attempts})

    for delta, _, sign in common_movements(xy, available, ordinal):
        append(delta, "common", sign)
    pairs = list(combinations(available, 2))
    if not pairs:
        raise ValueError("Joint interventions require two movable members")
    ranges = np.linalg.norm(xy[:, None] - np.asarray(receiver_xy)[None], axis=-1)
    distance = lambda pair: np.linalg.norm(xy[pair[0]] - xy[pair[1]])
    shared = lambda pair: np.min(ranges[list(pair)].max(axis=0))
    aligned = lambda pair: abs(xy[pair[0], 1] - xy[pair[1], 1]) - 0.5 * distance(pair)
    ordered = [sorted(pairs, key=rank) for rank in (distance, aligned, shared)]
    used = set()
    for i, category in enumerate(("nearest", "aligned", "shared", "uniform")):
        pool = ordered[i] if i < 3 else [pairs[k] for k in rng.permutation(len(pairs))]
        angle = rng.uniform(0, np.pi)
        offset = (0.15 if i < 2 else 0.65) * np.array([np.cos(angle), np.sin(angle)])
        for attempt, pair in enumerate(sorted(pool, key=used.__contains__)[:32], 1):
            first, second = zero.copy(), zero.copy()
            first[pair[0]] = offset
            second[pair[1]] = offset * (-1 if i % 2 else 1)
            triple = [first, second, first + second]
            if all(legal(sign * edit) for edit in triple for sign in (-1, 1)):
                break
        used.add(pair)
        for sign in (-1, 1):
            for delta in triple:
                append(sign * delta, category, sign, attempt)
    singles = [(i,) for i in available]
    for i in range(12):
        pool = pairs if i % 2 else singles
        if i in (8, 9):
            pool = sorted(pool, key=shared)
            category = "geometry"
        else:
            pool = [pool[k] for k in rng.permutation(len(pool))]
            category = "oblique" if i < 8 else "random"
        angles = rng.uniform(0, np.pi, len(pool[0]))
        length = np.full_like(angles, 0.5)
        if i < 8:
            length[0] = 0.1 + 0.8 * i / 7
            length[-1] = 1 - length[0] if i % 2 else length[0]
        offsets = length[:, None] * np.stack((np.cos(angles), np.sin(angles)), axis=-1)
        for attempt, group in enumerate(pool[:32], 1):
            delta = zero.copy()
            delta[list(group)] = offsets
            if legal(delta) and legal(-delta):
                break
        for sign in (-1, 1):
            append(sign * delta, category, sign, attempt)
    return rows
