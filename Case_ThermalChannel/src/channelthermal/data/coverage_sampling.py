"""Input-only Thermal sampling, stratified coverage and fixed-load relocation families."""

from __future__ import annotations

from collections import Counter
from itertools import permutations, product

import numpy as np
from scipy.spatial import cKDTree

from ..inverse.assembly_bank import DOMAIN
from ..inverse.inventory_geometry import static_failures

DIAMETER = 2 * DOMAIN["module_radius"]
COUNT_BANDS = ((4, 5, 6, 7), (9, 10, 12))
CELLS = ("small_separated", "small_close", "large_separated", "large_close")
CONDITIONS = (70, 90, 130)
FEATURES = ("count", "total_power", "largest_share", "power_std", "x_span", "y_span",
            "highest_x", "highest_y", "wall_clearance", "highest_neighbor")


class CenterHistory:
    """Test near coincidences within individual unrelated layouts, independent of row order."""

    def __init__(self, layouts, *, tolerance=.0225):
        layouts = list(layouts)
        counts = np.asarray([len(layout) for layout in layouts])
        if not len(counts) or np.any(counts < 1):
            raise ValueError("Expected nonempty reference layouts")
        self.owners = np.repeat(np.arange(len(layouts)), counts)
        self.required = np.minimum(counts, 2)
        self.tree = cKDTree(np.concatenate([np.asarray(layout)[:, :2] for layout in layouts]))
        self.tolerance = tolerance

    def __call__(self, members):
        neighbors = self.tree.query_ball_point(np.asarray(members)[:, :2], self.tolerance)
        hits = Counter(int(self.owners[index]) for row in neighbors for index in row)
        return any(n >= self.required[owner] for owner, n in hits.items())


def receivers(members):
    """Return the first highest-load heater and its nearest neighbor in persistent order."""
    members = np.asarray(members)
    highest = int(members[:, 2].argmax())
    distance = np.linalg.norm(members[:, :2] - members[highest, :2], axis=1)
    distance[highest] = np.inf
    return highest, int(distance.argmin())


def descriptors(members):
    """Native input descriptors. Wall clearance measures the gap to the upper or lower wall."""
    members = np.asarray(members, dtype=float)
    xy, load = members[:, :2], members[:, 2]
    highest, neighbor = receivers(members)
    clearance = np.minimum(xy[:, 1], DOMAIN["ly"] - xy[:, 1]).min() - DIAMETER / 2
    return np.array([len(load), load.sum(), load.max() / load.sum(), load.std(),
                     *np.ptp(xy, axis=0), *xy[highest], clearance,
                     np.linalg.norm(xy[highest] - xy[neighbor])])


def midranks(reference, rows):
    """Per-coordinate fraction of original scenes below a value plus half at that value."""
    ordered = np.sort(np.asarray(reference), axis=0)
    rows = np.atleast_2d(rows)
    return np.column_stack([(np.searchsorted(col, x, side="left") + np.searchsorted(col, x, side="right"))
                            / (2 * len(col)) for col, x in zip(ordered.T, rows.T, strict=True)])


def stratify_training(members):
    """Use all rows in the requested count bands, including historical loads outside new bounds."""
    rows = [descriptors(m) for m in members if len(m) in COUNT_BANDS[0] + COUNT_BANDS[1]]
    cells, thresholds = {}, []
    for band, counts in enumerate(COUNT_BANDS):
        values = np.stack([row for row in rows if row[0] in counts])
        threshold = float(np.median(values[:, -1]))
        thresholds.append(threshold)
        close = values[:, -1] <= threshold
        cells[CELLS[2 * band]] = values[~close]
        cells[CELLS[2 * band + 1]] = values[close]
    return cells, thresholds


def draw_pool(rng, native_draw, thresholds, conflicts, excluded_seeds, *, per_cell=100, max_attempts=50000):
    """Call the native sampler with independent seeds. Reject all ineligible prescriptions."""
    counts = COUNT_BANDS[0] + COUNT_BANDS[1]
    pool, log, accepted = {cell: [] for cell in CELLS}, [], []
    used = set(excluded_seeds)
    for ordinal in range(max_attempts):
        if len(accepted) == len(CELLS) * per_cell:
            break
        count = int(rng.choice(counts))
        seed = int(rng.integers(2**31))
        attempt = dict(ordinal=ordinal, seed=seed, count=count)
        log.append(attempt)
        if seed in used:
            attempt["reason"] = "repeated_seed"
            continue
        used.add(seed)
        members = np.asarray(native_draw(count, seed))
        errors = static_failures(members)
        if errors:
            attempt["reason"] = ",".join(errors)
            continue
        values = descriptors(members)
        band = int(count in COUNT_BANDS[1])
        cell = CELLS[2 * band + int(values[-1] <= thresholds[band])]
        attempt["cell"] = cell
        if len(pool[cell]) == per_cell:
            attempt["reason"] = "stratum_filled"
        elif conflicts(members):
            attempt["reason"] = "historical_overlap"
        elif any((np.linalg.norm(members[:, None, :2] - old[None, :, :2], axis=2).min(axis=1) <= .0225).sum() >= 2
                 for old in accepted):
            attempt["reason"] = "pool_overlap"
        else:
            re = CONDITIONS[len(pool[cell]) % len(CONDITIONS)]
            attempt.update(reason="accepted", reynolds=re)
            pool[cell].append(dict(ordinal=ordinal, seed=seed, cell=cell, members=members.tolist(),
                                   reynolds=re, features=values.tolist()))
            accepted.append(members)
    return pool, log


def select_parents(pool, reference, rng):
    """Take one uniform then two farthest-point draws per stratum in three successive blocks."""
    selected = []
    ranks = {cell: midranks(reference[cell], reference[cell]) for cell in CELLS}
    for block, uniform_re in enumerate(CONDITIONS, 1):
        for cell in CELLS:
            for re in (uniform_re, *(v for v in CONDITIONS if v != uniform_re)):
                choices = [row for row in pool[cell] if row["reynolds"] == re
                           and all(row["ordinal"] != item["ordinal"] for item in selected)]
                if not choices:
                    raise ValueError(f"No remaining {cell} candidates at Reynolds {re}")
                locations = midranks(reference[cell], [r["features"] for r in choices])
                nearest = np.abs(locations[:, None] - ranks[cell][None]).mean(axis=2).min(axis=1)
                uniform = re == uniform_re
                chosen = int(rng.integers(len(choices))) if uniform else int(nearest.argmax())
                selected.append(dict(choices[chosen], block=block, nearest=float(nearest[chosen]),
                                     draw="uniform" if uniform else "maximin", choices=len(choices)))
                ranks[cell] = np.vstack([ranks[cell], locations[chosen]])
    return selected


def family_displacements(members, kind, rng, *, available=None, conflicts=None):
    """Return three changes from the same parent in channel length units, or an empty dict.

    Free movers are row indices. The optional predicate receives a complete proposed member
    table and must exclude the current family from its history of unrelated installations.
    """
    members = np.asarray(members, dtype=float)
    if kind not in ("signed", "interaction") or static_failures(members):
        raise ValueError("Expected a legal Thermal parent and a signed or interaction family")
    free = list(range(len(members))) if available is None else list(available)
    if len(set(free)) != len(free) or not set(free) <= set(range(len(members))):
        raise ValueError("Mover permissions must be distinct original row indices")
    width = 1 if kind == "signed" else 2
    order = list(permutations(rng.permutation(free), width))
    phases = rng.uniform(0, 2 * np.pi, width)
    for fraction in (.25, .125):
        for indices in order:
            for heading in range(24):
                angle = phases + np.deg2rad(heading * 15)
                vectors = (fraction * DIAMETER) * np.column_stack((np.cos(angle), np.sin(angle)))
                first = np.zeros_like(members[:, :2])
                first[indices[0]] = vectors[0]
                if kind == "signed":
                    motions = dict(minus=-first, plus=first, double=2 * first)
                else:
                    second = np.zeros_like(first)
                    second[indices[1]] = vectors[1]
                    motions = dict(first=first, second=second, joint=first + second)
                for change in motions.values():
                    proposal = members.copy()
                    proposal[:, :2] += change
                    if static_failures(proposal) or (conflicts is not None and conflicts(proposal)):
                        break
                else:
                    return motions
    return {}


def select_families(parents, rng, conflicts):
    """Prefer complete first-block families, then balanced conditions and distinct first anchors."""
    choices, trials = [], []
    for cell, kind in zip(CELLS, ("interaction", "signed", "signed", "interaction"), strict=True):
        candidates = []
        for block in (1, 2):
            options = [p for p in parents if p["cell"] == cell and p["block"] == block]
            for index in rng.permutation(len(options)):
                parent = options[index]
                others = [row["members"] for row in parents if row["ordinal"] != parent["ordinal"]]
                unrelated = CenterHistory(others)
                changes = family_displacements(parent["members"], kind, rng,
                                               conflicts=lambda m: conflicts(m) or unrelated(m))
                trials.append(dict(cell=cell, ordinal=parent["ordinal"], block=block, kind=kind,
                                   complete=bool(changes)))
                if changes:
                    candidates.append((parent, changes))
            if candidates:
                break
        choices.append(candidates or [None])

    def priority(group):
        conditions = [None if anchor is None else anchor[0]["reynolds"] for anchor in group]
        balanced = sorted(Counter(conditions).values()) == [1, 1, 2] and None not in conditions
        return sum(anchor is None for anchor in group), not balanced, conditions[0] == conditions[1]

    def distinct(group):
        prior = []
        for anchor in group:
            if anchor is None:
                continue
            parent, changes = anchor
            siblings = [np.asarray(parent["members"])[:, :2] + delta for delta in changes.values()]
            if prior and any(CenterHistory(prior)(v) for v in siblings):
                return False
            prior.extend(siblings)
        return True

    groups = product(*(options + [None] if options != [None] else options for options in choices))
    return min((group for group in groups if distinct(group)), key=priority), trials


def coverage_views(parents, additions):
    """Use balanced third-block substitutions in cells without variants."""
    def selected(cells):
        return [p["case_id"] for p in parents if p["block"] < 3 or p["cell"] not in cells] + [
            child["case_id"] for child in additions if child["cell"] in cells
        ]

    diversity = selected(())
    return dict(original=[], first_block=diversity[:12], second_block=diversity[:24],
                diversity=diversity, two_families=selected(CELLS[:2]),
                complementary_families=selected(CELLS[2:]), four_families=selected(CELLS),
                additional_two_families=diversity + [p["case_id"] for p in additions if p["cell"] in CELLS[:2]],
                full_library=diversity + [p["case_id"] for p in additions])
