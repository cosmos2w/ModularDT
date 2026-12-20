"""Pair original Thermal TRAIN edits on two jointly clear training windows."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

import numpy as np

from .spatial_bank import family_scale
from .spatial_conditions import FACTOR_MASK, cell_rectangle, legacy_functional, row_levels
from .spatial_templates import BANDS, SEED, rectangle_reservations, training_templates


WINDOW_SIZE = 8
MAX_CHOICES = 256
RESPONSE_FACTORS = (0, 1, 2, 4)
DEMAND_FIELDS = ((0, "velocity"), (4, "temperature"))
GUARDS = ("flow", "pressure_drop")


@lru_cache(maxsize=1)
def _window_pool():
    _, _, _, _, retained = training_templates()
    reserved, _ = rectangle_reservations()
    origins, windows = [], []
    for x, y, width, height in retained:
        if (width, height) != (WINDOW_SIZE, WINDOW_SIZE):
            continue
        sites = cell_rectangle(x, y, width, height)
        if FACTOR_MASK[np.ix_(sites, RESPONSE_FACTORS)].all():
            origins.append((x, y, width, height))
            windows.append(sites)
    windows = np.asarray(windows, dtype=np.int64)
    origin_xy = np.asarray(origins)[:, :2]
    left, right = np.triu_indices(len(windows), k=1)
    apart = (np.abs(origin_xy[left] - origin_xy[right]) >= WINDOW_SIZE).any(axis=1)
    return windows, left[apart], right[apart], frozenset(reserved.intersection(origins))


def _demand_passes(fields, windows, begin, end, scales):
    bands = np.array([limits for low, high in BANDS for limits in ((low, high), (-high, -low))])
    passed = []
    for factor, dimension in DEMAND_FIELDS:
        level = fields[:, windows, factor].mean(axis=-1, dtype=np.float64)
        scale = family_scale(scales, dimension, WINDOW_SIZE, WINDOW_SIZE)
        delta = ((level[end] - level[begin]) / scale)[..., None]
        passed.append((delta >= bands[:, 0]) & (delta <= bands[:, 1]))
    return np.concatenate(passed, axis=-1)


def _guard_changes(fields, masks, begin, end, scales):
    levels = np.column_stack([row_levels(legacy_functional(name), fields, masks) for name in GUARDS])
    scale = np.array([scales["operations"][name] for name in GUARDS])
    return np.abs(levels[end] - levels[begin]) / scale


def _source_choices(edges, end, valid, demand, guards, left, right):
    contrasted, general = [], []
    edge_pairs = combinations(edges, 2) if len(edges) != 1 else ((edges[0], edges[0]),)
    for first, second in edge_pairs:
        jointly_valid = valid[end[first]] & valid[end[second]]
        usable = jointly_valid[left] & jointly_valid[right]
        first_window, second_window = left[usable], right[usable]
        if not len(first_window):
            continue
        source_rows = np.empty((len(first_window), 5), dtype=np.int64)
        source_rows[:, 0:2] = (first, second)
        source_rows[:, 2] = first_window
        source_rows[:, 3] = second_window
        max_guard = np.maximum(guards[first], guards[second])
        source_rows[:, 4] = int((max_guard <= 1.0).any()) + int((max_guard <= 0.5).any())

        first_only = demand[first] & ~demand[second]
        second_only = demand[second] & ~demand[first]
        forward = (first_only[first_window] & second_only[second_window]).any(axis=-1)
        reverse = (second_only[first_window] & first_only[second_window]).any(axis=-1)
        flip = reverse & ~forward
        source_rows[flip, 0:2] = (second, first)
        contrasted.append(source_rows[forward | reverse])
        general.append(source_rows[~(forward | reverse)])
    empty = np.empty((0, 5), dtype=np.int64)
    return (np.concatenate(contrasted), np.concatenate(general)) if general else (empty, empty)


def _general_coverage(rows, limit, rng):
    """Choose a randomly ordered witness for each represented edit before filling the quota."""
    shuffled = rng.permutation(rows)
    _, first = np.unique(shuffled[:, :2], return_index=True)
    witnesses = np.unique(first // 2)
    other = np.ones(len(shuffled), dtype=bool)
    other[witnesses] = False
    return shuffled[np.r_[witnesses, np.flatnonzero(other)][:limit]]


def _repeat_to_size(rows, size, rng):
    if len(rows) < size:
        return np.concatenate((rows, rows[rng.integers(len(rows), size=size - len(rows))]))
    return rows


def build_pairs(sources, begin, end, fields, masks, scales):
    """Return one int64 table per start with both edit indices and both 64-cell masks.

    Classify an edit pair as matched when one field, one signed physical interval
    and the same two windows give opposite pass/fail responses for both edits.
    Choose from those pairs and from general jointly clear examples on that start.
    Prefer a shared flow or pressure guard among the matched pairs. Preserve the
    general examples and repeat the shorter list to match exposure at each start.
    A start with only its hold retains that same edit on both sides for level labels.
    """
    windows, left, right, excluded = _window_pool()
    if excluded:
        raise ValueError("Round 9 reserved windows entered the training-window pool")
    begin, end = np.asarray(begin), np.asarray(end)
    valid = np.logical_and.reduce([masks[:, windows, factor].all(axis=-1) for factor in RESPONSE_FACTORS])
    demand = _demand_passes(fields, windows, begin, end, scales)
    guards = _guard_changes(fields, masks, begin, end, scales)
    outgoing = [[] for _ in sources]
    for index, source in enumerate(begin):
        outgoing[source].append(index)

    choices = []
    counts = Counter()
    contrast_edits, selected_edits, selected_children, selected_windows = set(), set(), set(), set()
    for source, edges in enumerate(outgoing):
        rng = np.random.default_rng([SEED, source, 31])
        source_valid = valid[source]
        supports = source_valid[left] & source_valid[right]
        contrast, general = _source_choices(
            edges, end, valid, demand, guards, left[supports], right[supports],
        )
        counts["available_contrast_rows"] += len(contrast)
        counts["available_guarded_contrast_rows"] += np.count_nonzero(contrast[:, 4])
        counts["available_general_rows"] += len(general)
        counts["sources_with_contrast"] += int(bool(len(contrast)))
        counts["sources_with_guarded_contrast"] += int(bool(np.any(contrast[:, 4])))
        hold_only = len(edges) == 1 and begin[edges[0]] == end[edges[0]]
        counts["hold_only_sources"] += int(hold_only)
        mix = bool(len(contrast) and len(general))
        limit = MAX_CHOICES // 2 if mix else MAX_CHOICES
        shuffled = rng.permutation(contrast)
        selected_contrast = shuffled[np.argsort(-shuffled[:, 4], kind="stable")[:limit]]
        selected_general = _general_coverage(general, limit, rng)
        counts["distinct_selected_contrast_rows"] += len(selected_contrast)
        counts["distinct_selected_general_rows"] += len(selected_general)
        counts["distinct_selected_half_scale_guarded_contrast_rows"] += np.count_nonzero(selected_contrast[:, 4] == 2)
        counts["distinct_selected_full_scale_guard_only_contrast_rows"] += np.count_nonzero(
            selected_contrast[:, 4] == 1
        )
        if mix:
            size = max(len(selected_contrast), len(selected_general))
            selected_contrast = _repeat_to_size(selected_contrast, size, rng)
            selected_general = _repeat_to_size(selected_general, size, rng)
        rows = np.concatenate((selected_contrast, selected_general))
        windows_used = rows[:, 2:4]
        choices.append(np.concatenate((
            rows[:, :2], windows[windows_used[:, 0]], windows[windows_used[:, 1]],
        ), axis=1))
        counts["selected_contrast_rows"] += len(selected_contrast)
        counts["selected_general_rows"] += len(selected_general)
        counts["selected_half_scale_guarded_contrast_rows"] += int(np.count_nonzero(selected_contrast[:, 4] == 2))
        counts["selected_full_scale_guard_only_contrast_rows"] += int(np.count_nonzero(selected_contrast[:, 4] == 1))
        counts["sources_with_selected_rows"] += int(bool(len(rows)))
        counts["sources_with_selected_guarded_contrast"] += int(bool(np.any(selected_contrast[:, 4])))
        counts["hold_only_sources_with_level_labels"] += int(hold_only and bool(len(rows)))
        contrast_edits.update(selected_contrast[:, :2].ravel())
        selected_edits.update(rows[:, :2].ravel())
        selected_children.update(end[rows[:, :2]].ravel())
        selected_windows.update(windows_used.ravel())
    summary = {
        **{name: int(count) for name, count in counts.items()},
        "sources": len(sources),
        "source_indices_without_rows": [i for i, rows in enumerate(choices) if not len(rows)],
        "distinct_selected_contrast_edits": len(contrast_edits),
        "distinct_selected_edits": len(selected_edits),
        "unrepresented_edit_indices": sorted(set(range(len(begin))) - selected_edits),
        "distinct_selected_children": len(selected_children),
        "allowed_training_windows": len(windows),
        "distinct_selected_windows": len(selected_windows),
        "reserved_windows_used": len(excluded),
        "maximum_choices_per_source": max(map(len, choices), default=0),
    }
    return choices, summary
