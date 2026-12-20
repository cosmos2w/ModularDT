"""Rebuild Thermal spatial answers exclusively from the final R8 Forward TRAIN authority."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, product
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from honf_inverse_core.assembly.spatial_conditions import canonical_row, passes

from .inventory_bank import matched_distance, physical_key, read_rows, write_json, write_rows
from .inventory_forward_train import _case, read_native_layout
from .inventory_geometry import POWER_ATOL
from .inventory_packets import OPERATION_NAMES, SCALE_FLOOR, evaluate as evaluate_legacy
from . import multiregion_operations as legacy
from .spatial_conditions import (
    FACTOR_MASK, XY, SpatialCondition, SpatialRow, SpatialTerm, compile_condition, condition_values,
    fitting_allowed, legacy_functional, linear_row, native_observations, row_levels,
)
from .spatial_templates import BANDS, REGRESSION_PAIR, SEED, rectangle_reservations, training_templates, withheld_templates


R8 = ("docs/reports/Inverse_Design/"
      "2026-12-19_Round-8_Hypergraph_Conditioned_Self_Assembly__query-guided-self-assembly/"
      "forward_only/bank/forward_train")
_TEMPLATE_QUOTAS = {"point": 16, "signed_pair": 16, "rectangle": 40, "contrast": 40,
                    "opposed": 40, "guarded_patch": 48, "guarded_opposed": 56}
_TASK_STRATUM = {"point": "simple", "rectangle": "simple", "signed_pair": "contrast", "contrast": "contrast",
                "opposed": "contrast", "guarded_patch": "joint_guard", "guarded_opposed": "joint_guard"}


@dataclass(frozen=True, slots=True)
class Group:
    source: int
    stratum: str
    task: str
    bands: tuple
    answers: tuple[int, ...]
    clearance: tuple[int, ...] = ()
    replay: int | None = None


def load_authority(path):
    """Verify the literal ordered 351 IDs, 556 reverse pairs and exact holds."""
    path = Path(path)
    membership = json.loads((path / "membership.json").read_text())
    sources, edits = read_rows(path / "sources.jsonl"), read_rows(path / "edits.jsonl")
    case_ids = membership["train_case_ids"]
    diagnostic_ids = set(membership["diagnostic_case_ids"])
    if (len(case_ids) != len(set(case_ids)) or len(case_ids) != 351 or len(diagnostic_ids) != 35
            or not diagnostic_ids <= set(case_ids) or len(sources) != 351 or len(edits) != 1463):
        raise ValueError("Round 8 final Forward TRAIN authority has changed membership")
    by_id = {}
    for index, source in enumerate(sources):
        case = case_ids[index]
        if (source["source_id"] != f"train_{case}:bounded" or source["capture_id"] != f"train_{case}"
                or source["role"] != "forward_train" or source["monitor"] != (case in diagnostic_ids)):
            raise ValueError(f"Round 8 source ownership differs at {case}")
        by_id[source["source_id"]] = index
    by_case = {case: idx for idx, case in enumerate(case_ids)}
    dataset = membership["original_packed_dataset"]
    edge_begin, edge_end, outgoing = [], [], defaultdict(list)
    pairs, holds = {}, set()
    for idx, edit in enumerate(edits):
        start, end = edit["source_reference"], edit["child_reference"]
        if start[0] != dataset or end[0] != dataset or start[1] not in by_case or end[1] not in by_case:
            raise ValueError(f"Unauthorized physical reference on {edit['edit_id']}")
        left, right = by_case[start[1]], by_case[end[1]]
        child = sources[right]
        if (by_id[edit["source_id"]] != left or edit["child_id"] != child["capture_id"]
                or edit["members"] != child["members"] or edit["final_count"] != len(child["members"])
                or sources[left]["reynolds"] != child["reynolds"] or (left, right) in pairs):
            raise ValueError(f"An edge changes the literal endpoint or its owner: {edit['edit_id']}")
        if left == right:
            if edit["origin"] != "hold" or edit["mechanism"] != "hold" or any(map(any, edit["active_axes"])):
                raise ValueError(f"Invalid exact hold {edit['edit_id']}")
            holds.add(left)
        elif edit["origin"] != "weak_layout_pair" or edit["matching_rule"] != "normalized_XY_Hungarian":
            raise ValueError(f"An original physical comparison is missing its weak assignment: {edit['edit_id']}")
        pairs[left, right] = edit
        edge_begin.append(left)
        edge_end.append(right)
        outgoing[left].append(idx)
    if len(holds) != len(sources):
        raise ValueError("Every authorized source requires its original exact hold")
    for (left, right), edit in pairs.items():
        reverse = pairs[right, left]
        survivor = edit["survivor_map"]
        inverse = reverse["survivor_map"]
        if {(i, j) for i, j in enumerate(survivor) if j >= 0} != {(i, j) for j, i in enumerate(inverse) if i >= 0}:
            raise ValueError(f"Weak correspondence changes between directions: {edit['edit_id']}")
    return membership, sources, edits, np.array(edge_begin), np.array(edge_end), outgoing


def read_native_train(membership, sources, begin, end):
    """Read only original supported physical TRAIN arrays, in memory."""
    dataset = membership["original_packed_dataset"]
    fields, masks, controls, cropped = [], [], [], []
    with h5py.File(dataset, "r") as archive:
        roster = defaultdict(set)
        for cid, split in zip(archive["case_ids"].asstr()[:], archive["splits"].asstr()[:], strict=True):
            roster[cid].add(split)
        if tuple(archive["channel_order"].asstr()[:]) != legacy.CHANNELS:
            raise ValueError("Original physical field channels have changed")
        for cid, source in zip(membership["train_case_ids"], sources, strict=True):
            if roster[cid] != {"train"}:
                raise ValueError(f"Physical field {cid} is not exclusively original Forward TRAIN")
            layout = read_native_layout(archive, cid)
            if not np.array_equal(layout.members, source["members"]) or layout.reynolds != source["reynolds"]:
                raise ValueError(f"Physical controls or ordered members changed for {cid}")
            case = _case(archive, cid)
            xy = np.column_stack((case["x_grid"][:].ravel(), case["y_grid"][:].ravel()))
            solid = case["module_mask"][:]
            raw = case["steady_field"][:].astype(np.float64)
            if not np.array_equal(xy, XY) or not np.isin(solid, (0, 1)).all() or not np.isfinite(raw).all():
                raise ValueError(f"Native coordinate, material or field conventions changed for {cid}")
            field, valid = native_observations(raw, solid == 0, layout.members)
            fields.append(field)
            masks.append(valid)
            controls.append(layout.settings)
            cropped.append((raw.reshape(-1, 5)[legacy.CELLS], (solid.ravel()[legacy.CELLS] == 0)[:, None]))
    if any(controls[a] != controls[b] for a, b in zip(begin, end, strict=True)):
        raise ValueError("An original weak edge crosses physical solver controls")
    fields, masks = np.stack(fields), np.stack(masks)
    old_field, old_valid = [np.stack(item) for item in zip(*cropped, strict=True)]
    old_valid = np.broadcast_to(old_valid, old_field.shape).copy()
    old_valid[:, :32] &= masks[:, legacy.CELLS[:32]].any(-1)[..., None]
    old = evaluate_legacy(old_field, old_valid)
    native = np.stack([row_levels(legacy_functional(name), fields, masks) for name in OPERATION_NAMES], axis=-1)
    shared = np.isfinite(old) & np.isfinite(native)
    error = np.max(np.abs(old[shared] - native[shared]), initial=0.0)
    if error > 1e-10 or np.any(np.isfinite(native) & ~np.isfinite(old)):
        raise ValueError(f"Legacy physical operation parity failed with absolute error {error}")
    return fields, masks, {"operation_names": list(OPERATION_NAMES), "shared_finite_levels": int(shared.sum()),
                           "maximum_absolute_level_error": float(error),
                           "removed_levels_after_full_clearance": int((np.isfinite(old) & ~np.isfinite(native)).sum()),
                           "valid_cells": int(masks.any(axis=-1).sum()), "valid_factors": masks.sum((0, 1)).tolist()}


def _source_scales(changes, eligible, outgoing):
    medians = []
    for indices in outgoing.values():
        selected = np.where(eligible[indices, None], changes[indices], np.nan)
        valid = np.isfinite(selected).any(axis=0)
        medians.append(np.full(selected.shape[1], np.nan))
        medians[-1][valid] = np.nanmedian(abs(selected[:, valid]), axis=0)
    medians = np.stack(medians)
    details = []
    for column in medians.T:
        available = column[np.isfinite(column)]
        details.append({"sources": len(available), "quantiles": (np.quantile(available, [.1, .5, .9]).tolist()
                                                                if len(available) else None)})
    return details


def _family_key(dimension, measure, width, height):
    return f"{dimension}|{measure}|{width}x{height}"


def family_scale(scales, dimension, width, height, measure="mean"):
    """Choose the frozen same-size rule or nearest trained area/aspect for unseen supports."""
    families = scales["families"]
    key = _family_key(dimension, measure, width, height)
    if key in families:
        return families[key]
    candidates = []
    for name, scale in families.items():
        quantity, rule, shape = name.split("|")
        if quantity == dimension and rule == measure:
            w, h = map(int, shape.split("x"))
            if w * h:
                candidates.append((abs(np.log((width * height) / (w * h)))
                                   + 0.25 * abs(np.log((width / height) / (w / h))), name, scale))
    if not candidates:
        raise ValueError(f"No trained scale family for {dimension} with {measure} measure")
    return min(candidates)[-1]


def _fit_scales(fields, masks, levels, row_families, legacy_rows, begin, end, outgoing, sources):
    counts = np.array([len(source["members"]) for source in sources])
    valid_edge = (begin != end) & (counts[begin] == counts[end])
    stats = _source_scales(levels[end] - levels[begin], valid_edge, outgoing)
    usable = defaultdict(list)
    for family, detail in zip(row_families, stats, strict=True):
        if detail["sources"] >= 12 and detail["quantiles"][1] >= SCALE_FLOOR:
            usable[family].append(detail["quantiles"][1])
    families = {_family_key(*family): float(np.median(items)) for family, items in usable.items()}
    rule = {"families": families}
    row_scales = []
    for family, detail in zip(row_families, stats, strict=True):
        midpoint = detail["quantiles"][1] if detail["quantiles"] else 0.0
        details_available = detail["sources"] >= 12 and midpoint >= SCALE_FLOOR
        if details_available:
            value, fallback = midpoint, None
        else:
            try:
                value, fallback = family_scale(rule, *[family[i] for i in (0, 2, 3, 1)]), "family"
            except ValueError:
                value, fallback = max(midpoint, SCALE_FLOOR), "weak_or_floor"
        row_scales.append(value)
        detail.update(scale=float(value), fallback=fallback, family=list(family))
    field_mean, field_std = [], []
    for factor in range(fields.shape[-1]):
        visible = fields[..., factor][masks[..., factor]]
        field_mean.append(float(visible.mean()) if visible.size else 0.0)
        field_std.append(max(float(visible.std()), SCALE_FLOOR) if visible.size else 1.0)
    scales = {name: float(row_scales[idx]) for name, idx in legacy_rows.items()}
    numerator, flow = levels[:, legacy_rows["transport"]], levels[:, legacy_rows["flow"]]
    positive = np.isfinite(numerator) & np.isfinite(flow) & (flow > 0)
    flow_median = float(np.median(flow[positive]))
    ratio_median = float(np.median(numerator[positive] / flow[positive]))
    return np.array(row_scales), {"field_mean": field_mean, "field_std": field_std, "operations": scales,
                                 "families": families, "floor": SCALE_FLOOR, "rows": stats,
                                 "flow_positive_median": flow_median, "ratio_median": ratio_median,
                                 "ratio_scale": (scales["transport"] + abs(ratio_median) * scales["flow"]) / flow_median,
                                 "flow_floor": 0.1 * flow_median}


def _bands(ids, task, values, row_scales):
    guarded = task.startswith("guarded")
    n_active = len(ids) - guarded
    signs = (1, -1)[:n_active]
    active_row_scales = row_scales[list(ids[:n_active])]
    choices = set()
    for direction, (lo, hi) in product((-1, 1), BANDS):
        bands = tuple(tuple(sorted((direction * sign * lo, direction * sign * hi))) for sign in signs)
        choices.add(bands)
    # Fixed-lattice bands use all eligible archived changes, never a chosen child.
    for change in values[:, :n_active] / active_row_scales:
        if not np.isfinite(change).all():
            continue
        center = np.rint(2.0 * change) / 2.0
        if np.all(np.abs(center) > 0.5):
            choices.add(tuple((float(value - 0.5), float(value + 0.5)) for value in center))
    for active in sorted(choices):
        for width in (0.5, 1.0) if guarded else (0.0,):
            bands = tuple((idx, lo * row_scales[idx], hi * row_scales[idx], "demand")
                          for idx, (lo, hi) in zip(ids[:n_active], active, strict=True))
            if guarded:
                idx = ids[-1]
                bands = (*bands, (idx, -width * row_scales[idx], width * row_scales[idx], "guard"))
            yield bands


def _row_band(template, scale, low, high, role):
    factor = template.physical_multiplier
    scale /= abs(factor)
    if factor < 0:
        low, high = high, low
    return replace(template, scale=scale, low=None if low is None else low / factor,
                   high=None if high is None else high / factor, role=role, roles=(role,),
                   low_closed=low is not None, high_closed=high is not None)


@lru_cache(maxsize=8192)
def _condition_support(row_keys, extra):
    sites = tuple(sorted(set(extra).union(*(set(sites) for sites, _ in row_keys))))
    factors = tuple(sorted(set().union(*(set(factors) for _, factors in row_keys))))
    return sites, factors


def _condition(group, templates, scales):
    rows = tuple(sorted((_row_band(templates[i], scales[i], low, high, role) for i, low, high, role in group.bands),
                        key=lambda row: row.functional_key))
    sites, factors = _condition_support(tuple((row.required_sites, row.required_factors) for row in rows), group.clearance)
    return SpatialCondition(rows, sites, False, factors)


def _allowed_answers(bands, changes, allowed):
    compatible = allowed.copy()
    for j, (_, low, high, _) in enumerate(bands):
        values = changes[:, j]
        compatible &= np.isfinite(values)
        if low is not None:
            compatible &= values >= low
        if high is not None:
            compatible &= values <= high
    return compatible


def _decision(edit):
    return (edit["mechanism"], edit["final_count"], tuple(i >= 0 for i in edit["survivor_map"]),
            tuple(map(tuple, edit["active_axes"])))


def _pair_labels(edits, outgoing):
    pairs = {}
    for edges in outgoing.values():
        for a, b in combinations(edges, 2):
            first, second = edits[a], edits[b]
            pairs[a, b] = (matched_distance(first["members"], second["members"]) > 0.05,
                           _decision(first) == _decision(second), first["final_count"] != second["final_count"])
    return pairs


def _audit_groups(groups, funnel, edits, sources, pair_labels, templates, row_scales, raw_levels, end):
    coverage = defaultdict(Counter)
    owner_counts, source_counts, edit_counts = defaultdict(set), defaultdict(set), defaultdict(Counter)
    signs, sizes, slacks = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    count_paths = defaultdict(Counter)
    for group in groups:
        table = coverage[group.task]
        answers = group.answers
        table["groups_with_answers"] += 1
        table["answer_assignments"] += len(answers)
        table["single"] += len(answers) == 1
        table["multiple"] += len(answers) > 1
        table["hold_only"] += all(edits[i]["mechanism"] == "hold" for i in answers)
        table["has_count_change"] += any(edits[i]["final_count"] != len(sources[group.source]["members"]) for i in answers)
        table["has_hold"] += any(edits[i]["mechanism"] == "hold" for i in answers)
        flags = [pair_labels[min(a, b), max(a, b)] for a, b in combinations(answers, 2)]
        table["separated"] += any(separated for separated, _, _ in flags)
        table["shared_decision"] += any(shared for _, shared, _ in flags)
        table["separated_shared_decision"] += any(separated and shared for separated, shared, _ in flags)
        table["differing_inventory"] += any(different for _, _, different in flags)
        if len(answers) > 1:
            for count in sorted({edits[index]["final_count"] for index in answers}):
                count_paths[group.task][count] += 1
        source_counts[group.task].add(group.source)
        source = sources[group.source]
        owner_counts[group.task].add(physical_key(source["reynolds"], source["members"])[1])
        edit_counts[group.task].update(answers)
        sites = set(group.clearance)
        for idx, low, high, role in group.bands:
            sites.update(templates[idx].required_sites)
            if role == "demand":
                signs[group.task]["positive" if low is not None and low > 0
                                  else "negative" if high is not None and high < 0 else "contains_zero"] += 1
            else:
                change = raw_levels[end[list(answers)], idx] - raw_levels[group.source, idx]
                slack = np.minimum(change - (-np.inf if low is None else low), (np.inf if high is None else high) - change)
                slacks[group.task].extend(slack / row_scales[idx])
        sizes[group.task][len(sites)] += 1
    return {task: {**base, **coverage[task], "sources": len(source_counts[task]), "geometries": len(owner_counts[task]),
                   "unique_directed_transitions": len(edit_counts[task]),
                   "max_occurrences_of_one_transition": max(edit_counts[task].values(), default=0),
                   "multiple_answer_groups_by_final_count": dict(sorted(count_paths[task].items())),
                   "guard_slack_scale_quantiles": (np.quantile(slacks[task], [.1, .5, .9]).tolist() if slacks[task] else None),
                   "row_signs": dict(signs[task]), "support_size_counts": dict(sorted(sizes[task].items()))}
            for task, base in sorted(funnel.items())}


def _group_rows(group):
    return [group.source, group.stratum, group.task, group.bands, group.answers, group.clearance, group.replay]


def _load_group(record):
    source, stratum, task, bands, answers, clearance, replay = record
    return Group(source, stratum, task, tuple(map(tuple, bands)), tuple(answers), tuple(clearance), replay)


def _fixed_templates(tasks, source_id):
    random = np.random.default_rng([SEED, source_id])
    selected = []
    for name, quota in _TEMPLATE_QUOTAS.items():
        choices = tasks[name]
        selected.extend((name, choices[idx]) for idx in random.permutation(len(choices))[:quota])
    return selected


def _build_direct(sources, edits, templates, tasks, legacy_rows, raw_levels, row_scales, begin, end, outgoing, empty):
    groups, layouts = [], {}
    funnel = defaultdict(Counter)
    named = [("legacy", (idx,)) for idx in legacy_rows.values()]
    named.extend(("guarded_named", tuple(legacy_rows[name] for name in names)) for names in (
        ("upper_temperature", "lower_velocity", "flow"),
        ("lower_temperature", "upper_velocity", "pressure_drop"),
        ("lower_transport", "upper_transport", "flow"),
        ("temperature_mean", "flow"), ("transport", "pressure_drop"),
    ))
    for source_index, edges in sorted(outgoing.items()):
        chosen = _fixed_templates(tasks, source_index)
        layouts[source_index] = tuple(chosen)
        nonhold = begin[edges] != end[edges]
        by_site = raw_levels[end[edges]] - raw_levels[source_index]
        seen = set()
        supported = {}
        for task, ids in [*named, *chosen, ("exact_hold", (legacy_rows["flow"],))]:
            stratum = "joint_guard" if task == "guarded_named" else _TASK_STRATUM.get(task, "simple")
            values = by_site[:, ids]
            valid_source = bool(np.isfinite(raw_levels[source_index, list(ids)]).all())
            valid_edges = np.isfinite(values).all(axis=1)
            bands = (((ids[0], 0.0, 0.0, "guard"),),) if task == "exact_hold" else _bands(ids, task, values, row_scales)
            for band in bands:
                if band in seen:
                    continue
                seen.add(band)
                table = funnel[task]
                table["proposed"] += 1
                table["source_valid"] += valid_source
                table["some_pair_valid"] += bool(valid_edges.any())
                table["some_nonhold_pair_valid"] += bool((valid_edges & nonhold).any())
                success = valid_edges.copy()
                for idx, low, high, role in band:
                    key = (idx, low, high)
                    if key not in supported:
                        supported[key] = _allowed_answers(((idx, low, high, role),), by_site[:, idx:idx + 1],
                                                         np.isfinite(by_site[:, idx]))
                    success &= supported[key]
                hit = tuple(edges[idx] for idx in np.flatnonzero(success))
                group = Group(source_index, stratum, task, band, hit)
                if hit:
                    groups.append(group)
                else:
                    table["empty"] += 1
                    empty.write(json.dumps(_group_rows(group), separators=(",", ":"), allow_nan=False) + "\n")
    return groups, layouts, funnel


def _switch_regression(membership, fields, masks):
    """Reproduce the recorded 0154 example, including the common clearance support."""
    from .spatial_conditions import rectangle_sites

    indices = [membership["train_case_ids"].index(key) for key in ("0154", "0156", "0157")]
    windows = [rectangle_sites(x, 3.0, x + 0.75, 3.75) for x in (3.75, 6.0)]
    scale = 3.77383396078886
    clearance = sorted(set().union(*windows))
    flow_tolerance = 0.09629155292532232
    guard = replace(legacy_functional("flow"), scale=2 * flow_tolerance, low=-flow_tolerance, high=flow_tolerance,
                    role="guard")
    audit = []
    for window in windows:
        target = linear_row(window, 4, scale=scale, low=0.5 * scale, high=1.5 * scale)
        condition = compile_condition((target, guard), clearance)
        values = condition_values(condition, fields[indices], masks[indices], initial=fields[indices[0]],
                                  initial_valid=masks[indices[0]])
        audit.append({"pass": passes(condition, values).tolist(),
                      "target_changes": (row_levels(target, fields[indices], masks[indices])
                                         - row_levels(target, fields[indices[0]], masks[indices[0]])).tolist()})
    if [row["pass"] for row in audit] != [[False, True, False], [False, False, True]]:
        raise ValueError("Physical position switch 0154 changed its archived answer sets")
    return audit


def _monitor_groups(groups, templates, row_scales, fields, masks, begin, end, outgoing, sources, legacy_rows, scales):
    familiar = defaultdict(list)
    for index, group in enumerate(groups):
        if sources[group.source]["monitor"]:
            familiar[group.source].append(index)
    chosen_familiar, chosen_withheld = [], []
    by_shape = defaultdict(list)
    monitor_funnel = Counter()
    for task, sites, width, height, clearance in withheld_templates():
        if not FACTOR_MASK[list(sites), 4].all():
            continue
        row = linear_row(sites, 4)
        idx = len(templates)
        templates.append(canonical_row(row))
        row_scales.append(family_scale(scales, "temperature", width, height))
        by_shape[task].append((idx, row, clearance))
    for source, indices in sorted(familiar.items()):
        rng = np.random.default_rng([SEED, source, 2])
        rng.shuffle(indices)
        priorities = [next((idx for idx in indices if groups[idx].stratum == stratum), indices[0])
                      for stratum in ("simple", "contrast", "joint_guard")]
        fixed_familiar = tuple(dict.fromkeys([*priorities, *indices]))[:8]
        chosen_familiar.extend(fixed_familiar[k % len(fixed_familiar)] for k in range(8))
        edges = np.array(outgoing[source])
        children = end[edges]
        guard_idx = legacy_rows["flow"]
        guard = legacy_functional("flow")
        flow = row_levels(guard, fields[children], masks[children]) - row_levels(guard, fields[source], masks[source])
        selected, fallback = [], []
        for task, footprints in sorted(by_shape.items()):
            picked, hold = None, None
            for index in rng.permutation(len(footprints)):
                idx, row, clearance = footprints[index]
                ok_source = masks[source, clearance, :].any(-1).all() if clearance else True
                source_level = row_levels(row, fields[source], masks[source])
                if not ok_source or not np.isfinite(source_level):
                    monitor_funnel[f"{task}:unavailable_source"] += 1
                    continue
                delta = row_levels(row, fields[children], masks[children]) - source_level
                allowed = (masks[children[:, None], clearance, :].any(-1).all(-1)
                           if clearance else np.ones(len(edges), dtype=bool))
                first_hold = edges[np.flatnonzero(allowed & np.isfinite(delta) & (children == source))]
                if len(first_hold) and hold is None:
                    band = ((idx, 0.0, 0.0, "guard"),)
                    hold = Group(source, "simple", f"{task}_hold", band, tuple(map(int, first_hold)), clearance)
                values = np.column_stack((delta, flow))
                for sign in (1, -1):
                    low, high = sorted((sign * 0.5 * row_scales[idx], sign * 1.5 * row_scales[idx]))
                    width = 0.5 * row_scales[guard_idx]
                    band = ((idx, low, high, "demand"), (guard_idx, -width, width, "guard"))
                    answers = edges[_allowed_answers(band, values, allowed)]
                    if len(answers):
                        picked = Group(source, "joint_guard", task, band, tuple(map(int, answers)), clearance)
                        break
                    monitor_funnel[f"{task}:no_answer"] += 1
                if picked is not None:
                    break
            if picked is not None:
                selected.append(picked)
            if hold is not None:
                fallback.append(hold)
        available = [*selected, *fallback]
        if not available:
            raise ValueError(f"No withheld physical support is clear on FIT monitor {sources[source]['source_id']}")
        for k in range(8):
            chosen_withheld.append(len(groups))
            groups.append(available[k % len(available)])
    return {"familiar": chosen_familiar, "withheld": chosen_withheld}, dict(monitor_funnel)


def _read_frozen(capture_root, sources):
    from .spatial_reader import SpatialCapture

    capture = SpatialCapture(capture_root)
    keys = {row["capture_id"]: idx for idx, row in enumerate(sources)}
    if capture.rows.keys() != keys.keys():
        raise ValueError("Round 9 source capture differs from the exact Forward TRAIN ownership")
    fields = np.empty((len(sources), 8192, 5), dtype=np.float32)
    masks = np.empty(fields.shape, dtype=bool)
    for shard in capture.shards:
        with np.load(shard, allow_pickle=False) as arrays:
            rows = json.loads(arrays["metadata"].item())["rows"]
            indices = [keys[row["capture_id"]] for row in rows]
            for row, idx in zip(rows, indices, strict=True):
                if any(row[key] != sources[idx][key] for key in ("capture_id", "members", "member_ids", "reynolds")):
                    raise ValueError(f"Frozen observation changes source identity at {row['capture_id']}")
            fields[indices], masks[indices] = arrays["fields"], arrays["valid"]
    if (masks & ~FACTOR_MASK).any():
        raise ValueError("Frozen capture exposes an embargoed factor")
    return fields, masks, capture.teacher


def _inside_envelope(members, envelope):
    total = float(np.asarray(members)[:, 2].sum())
    low, high = envelope["power_bounds"]
    return (len(members) in envelope["allowed_counts"]
            and max(float(len(members)), low) - POWER_ATOL <= total <= min(1.5 * len(members), high) + POWER_ATOL)


def replay_source(original, incoming, current):
    """Carry the original identities, locks and power/count envelope to the second source."""
    if not _inside_envelope(current["members"], original):
        raise ValueError("Archived replay current source violates the original envelope")
    original_by_id = {key: idx for idx, key in enumerate(original["member_ids"])}
    ids, lock_survival, lock_axes = [], [], []
    for idx, key in enumerate(incoming["member_ids"]):
        previous = original_by_id.get(key)
        identity = key if previous is not None else f"archive_replay:{incoming['edit_id']}:birth:{idx}"
        ids.append(identity)
        lock_survival.append(bool(current["locked_survival"][idx] or
                                  (previous is not None and original["locked_survival"][previous])))
        lock_axes.append((np.asarray(current["locked_axes"][idx]) |
                          (False if previous is None else np.asarray(original["locked_axes"][previous]))).tolist())
    return {**current, "member_ids": ids, "allowed_counts": sorted(set(current["allowed_counts"]) & set(original["allowed_counts"])),
            "power_bounds": original["power_bounds"], "locked_axes": lock_axes, "locked_survival": lock_survival,
            "required_public": sorted(set(current["required_public"]) | set(original["required_public"])),
            "episode_initial_source_id": original["source_id"]}


def replay_edit(source, edge):
    if not _inside_envelope(edge["members"], source):
        return None
    member_ids = [f"archive_replay:{source['episode_initial_source_id']}:{edge['edit_id']}:birth:{i}"
                  for i in range(edge["final_count"])]
    for previous, after in enumerate(edge["survivor_map"]):
        if after < 0:
            if source["locked_survival"][previous]:
                return None
        elif np.any(np.asarray(source["locked_axes"][previous]) & np.asarray(edge["active_axes"][previous])):
            return None
        else:
            member_ids[after] = source["member_ids"][previous]
    source_ids = set(source["member_ids"])
    return {**edge, "member_ids": member_ids, "birth_ids": [key for key in member_ids if key not in source_ids]}


def _step_bands(goal, condition, templates):
    by_key = {row.functional_key: row for row in condition.rows}
    bands = []
    for idx, _, _, role in goal.bands:
        template = templates[idx]
        row = by_key[template.functional_key]
        factor = template.physical_multiplier
        low, high = (row.low, row.high) if factor > 0 else (row.high, row.low)
        bands.append((idx, None if low is None else low * factor, None if high is None else high * factor, role))
    return tuple(bands)


def _spatial_replay(groups, templates, row_scales, layouts, fields, masks, frozen, frozen_masks, sources, edits,
                    begin, end, outgoing):
    from .spatial_feedback import residual

    audit = Counter()
    for incoming in np.flatnonzero(begin != end):
        original, current = int(begin[incoming]), int(end[incoming])
        envelope = replay_source(sources[original], edits[incoming], sources[current])
        outgoing_current = tuple(index for index in outgoing[current] if replay_edit(envelope, edits[index]) is not None)
        children = end[list(outgoing_current)]
        rng = np.random.default_rng([SEED, int(incoming), 3])
        candidates = [(task, ids) for task, ids in layouts[original]
                      if task in {"guarded_opposed", "guarded_patch", "rectangle"}]
        first_hold = None
        generated = False
        for at in rng.permutation(len(candidates))[:16]:
            task, ids = candidates[at]
            bands = list(_bands(ids, task, np.empty((0, len(ids))), row_scales))
            goal = Group(original, "reconditioning", task, bands[int(rng.integers(len(bands)))], ())
            condition = _condition(goal, templates, row_scales)
            audit["proposed"] += 1
            public = condition_values(condition, frozen[current], frozen_masks[current], initial=frozen[original],
                                      initial_valid=frozen_masks[original])
            physical = condition_values(condition, fields[current], masks[current], initial=fields[original],
                                        initial_valid=masks[original])
            if not np.isfinite(public).all() or not np.isfinite(physical).all():
                audit["missing_initial_or_current_support"] += 1
                continue
            if passes(condition, public) or passes(condition, physical):
                audit["no_residual_demand"] += 1
                continue
            step = residual(condition, frozen[original], frozen[current])
            step_bands = _step_bands(goal, step, templates)
            step_values = condition_values(step, fields[children], masks[children], initial=fields[current],
                                           initial_valid=masks[current])
            goal_values = condition_values(condition, fields[children], masks[children], initial=fields[original],
                                           initial_valid=masks[original])
            eligible = passes(step, step_values) & np.isfinite(goal_values).all(axis=-1)
            answers = tuple(idx for idx, ok in zip(outgoing_current, eligible, strict=True) if ok)
            if not answers:
                audit["no_outgoing_answer"] += 1
                continue
            result = Group(current, "reconditioning", f"reconditioning_{task}", step_bands, answers,
                           replay=int(incoming))
            if all(edits[index]["mechanism"] == "hold" for index in answers):
                audit["hold_only"] += 1
                if first_hold is None:
                    first_hold = result
                continue
            audit["with_nonhold_answer"] += 1
            audit["with_original_goal_answer"] += bool((eligible & passes(condition, goal_values)).any())
            groups.append(result)
            generated = True
            break
        if not generated and first_hold is not None:
            groups.append(first_hold)
        audit["fallback_incoming_edges"] += not generated and first_hold is None
    return dict(audit)


def _preference_variant(condition, direction, strength, field_std):
    from .spatial_feedback import tile_keys

    changes = {(site, factor): value * field_std[factor]
               for (factor, sites), value in zip(tile_keys(condition), direction, strict=True) for site in sites}
    rows = tuple(replace(row, terms=tuple(replace(term, preference=tuple(changes[term.site, factor]
                                                                       for factor in term.factors))
                                         for term in row.terms), hint_strength=strength) for row in condition.rows)
    return replace(condition, rows=rows)


def mechanism_distribution(answers, edits, start_count):
    by_inventory = defaultdict(lambda: defaultdict(list))
    for index, edge in enumerate(answers):
        edit = edits[edge]
        by_inventory[edit["final_count"] != start_count][edit["mechanism"]].append(index)
    base = np.zeros(len(answers), dtype=np.float64)
    for by_mechanism in by_inventory.values():
        for indices in by_mechanism.values():
            base[indices] = 1.0 / (len(by_inventory) * len(by_mechanism) * len(indices))
    return base


def preference_distribution(base, discrepancy):
    weights = base * np.exp(-2.0 * np.clip(discrepancy, 0.0, 1.0))
    return 0.5 * base + 0.5 * weights / weights.sum()


_PREFERENCE_INPUT = None


def _build_preference(index):
    from .spatial_feedback import allocate, tile_keys

    groups, templates, scales, fields, frozen, frozen_masks, field_std, end, edits, sources = _PREFERENCE_INPUT
    group = groups[index]
    source = group.source
    condition = _condition(group, templates, scales)
    factors = condition.required_factors
    if not factors:
        return index, {}, ()
    sites, columns = zip(*factors, strict=True)
    if not frozen_masks[source, sites, columns].all() or not frozen_masks[source, condition.required_sites, :].any(-1).all():
        return index, {}, ()
    children = end[list(group.answers)]
    tiles = tile_keys(condition)
    actual = np.column_stack([(fields[children[:, None], tile, factor] - fields[source, tile, factor]).mean(-1)
                              / field_std[factor] for factor, tile in tiles])
    base = mechanism_distribution(group.answers, edits, len(sources[source]["members"]))
    options, effects = {}, []
    for bias in (-1, 1):
        _, record = allocate(condition, frozen[source], field_std, bias=bias)
        strength = record["amplitude"]
        if strength > 0:
            direction = record["standardized"]
            discrepancy = np.minimum(1.0, np.square(actual - direction).mean(axis=-1))
            tilted = preference_distribution(base, discrepancy)
            shift = float(0.5 * np.abs(base - tilted).sum())
            options[str(bias)] = [strength, direction, discrepancy.tolist()]
            effects.append(shift)
    return index, options, effects


def _write_preferences(path, size, groups, templates, row_scales, fields, frozen, frozen_masks,
                       scales, end, edits, sources, workers):
    global _PREFERENCE_INPUT
    _PREFERENCE_INPUT = (groups, templates, row_scales, fields, frozen, frozen_masks, scales["field_std"], end, edits, sources)
    eligible = tuple(index for index in range(size) if len(groups[index].answers) > 1)
    shifts, active_groups = [], 0
    started = perf_counter()
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream, ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for index, options, effects in pool.map(_build_preference, eligible, chunksize=16):
            if options:
                active_groups += 1
                stream.write(json.dumps([index, options], separators=(",", ":"), allow_nan=False) + "\n")
                shifts.extend(effects)
    temporary.replace(path)
    _PREFERENCE_INPUT = None
    return {"multiple_answer_candidate_groups": len(eligible), "groups_with_active_options": active_groups,
            "active_bias_options": len(shifts), "options_with_positive_shift": sum(x > 1e-10 for x in shifts),
            "options_with_material_shift": sum(x >= 0.01 for x in shifts),
            "mean_total_variation": float(np.mean(shifts)) if shifts else 0.0,
            "max_total_variation": max(shifts, default=0.0), "seconds": perf_counter() - started}


def _template_record(row):
    return [row.dimension, row.physical_multiplier, row.required_sites, row.required_factors,
            [(term.site, term.factors, term.weight, term.reference) for term in row.terms]]


def _restore_template(record):
    dimension, factor, sites, factors, atoms = record
    terms = tuple(SpatialTerm(site, tuple(channels), weight, reference, dimension)
                  for site, channels, weight, reference in atoms)
    return SpatialRow(terms, dimension, 1.0, 0.0, 0.0, required_sites=tuple(sites),
                      required_factors=tuple(map(tuple, factors)), physical_multiplier=factor)


class SpatialBank:
    """Sparse question definitions and private answer indices, shared by all fits."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.inventory = json.loads((self.path / "inventory.json").read_text())
        self.sources = tuple(read_rows(self.path / "sources.jsonl"))
        self.edits = tuple(read_rows(self.path / "edits.jsonl"))
        self.scales = json.loads((self.path / "scales.json").read_text())
        self.field_mean = np.asarray(self.scales["field_mean"], dtype=np.float64)
        self.field_std = np.asarray(self.scales["field_std"], dtype=np.float64)
        self.monitor_indices = np.array([idx for idx, source in enumerate(self.sources) if source["monitor"]])
        self.groups = tuple(map(_load_group, read_rows(self.path / "groups.jsonl")))
        self.fit_group_count = self.inventory["fit_groups"]
        self.monitors = json.loads((self.path / "monitors.json").read_text())
        self.templates = tuple(map(_restore_template, read_rows(self.path / "terms.jsonl")))
        self.row_scales = tuple(self.scales["template_scales"])
        self.preferences = dict(read_rows(self.path / "preferences.jsonl"))
        self._condition = lru_cache(maxsize=None)(self._build_condition)
        self.replay_source = lru_cache(maxsize=2048)(self._build_replay_source)
        source_by_case = {source["capture_id"]: idx for idx, source in enumerate(self.sources)}
        self.incoming_original = tuple(source_by_case[edge["source_id"].removesuffix(":bounded")] for edge in self.edits)

    def _build_condition(self, index, bias):
        condition = _condition(self.groups[index], self.templates, self.row_scales)
        if bias:
            strength, direction, _ = self.preferences[index][str(bias)]
            return _preference_variant(condition, direction, strength, self.field_std)
        return condition

    def condition(self, index, bias=0):
        return self._condition(int(index), int(bias))

    def _build_replay_source(self, index):
        group = self.groups[index]
        original = self.incoming_original[group.replay]
        return replay_source(self.sources[original], self.edits[group.replay], self.sources[group.source])


def load_bank(path):
    return SpatialBank(path)


def _error_scales(groups, monitor, templates, fields, masks, frozen, frozen_masks, outgoing, end):
    """Paired frozen errors on the fixed familiar FIT monitor sources and their archived outgoing edges."""
    levels = defaultdict(lambda: defaultdict(list))
    changes = defaultdict(lambda: defaultdict(list))
    seen = set()
    for index in monitor:
        group = groups[index]
        for idx, _, _, _ in group.bands:
            source = group.source
            if (source, idx) in seen:
                continue
            seen.add((source, idx))
            children = end[outgoing[source]]
            nodes = np.r_[source, children]
            row = templates[idx]
            physical = row_levels(row, fields[nodes], masks[nodes]) * row.physical_multiplier
            public = row_levels(row, frozen[nodes], frozen_masks[nodes]) * row.physical_multiplier
            error = public - physical
            terms = len(row.terms)
            size = "point" if terms <= 2 else "small" if terms <= 36 else "medium" if terms <= 144 else "large"
            key = f"{row.dimension}|{size}"
            if np.isfinite(error[0]):
                levels[key][source].append(abs(error[0]))
            paired = abs(error[1:] - error[0])
            changes[key][source].extend(paired[np.isfinite(paired) & (children != source)])
    result = {}
    for key in sorted(set(levels) | set(changes)):
        by_family = {"level": levels[key], "paired_change": changes[key]}
        result[key] = {}
        for label, values in by_family.items():
            medians = [np.median(source) for source in values.values() if len(source)]
            result[key][label] = {"source_count": len(medians),
                                  "q90": max(float(np.quantile(medians, 0.9)), SCALE_FLOOR) if medians else None}
    return result


def build_bank(authority, capture, output, *, workers=4):
    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    membership, sources, edits, begin, end, outgoing = load_authority(authority)
    fields, masks, parity = read_native_train(membership, sources, begin, end)
    frozen, frozen_masks, teacher = _read_frozen(capture, sources)
    templates_raw, families, tasks, legacy_rows, retained = training_templates()
    reserved, switched = rectangle_reservations()
    if set(retained) & reserved:
        raise ValueError("A reserved exact rectangle entered the fitting templates")
    templates = [canonical_row(row) for row in templates_raw]
    raw_levels = np.column_stack([row_levels(row, fields, masks) for row in templates_raw])
    row_scales, scales = _fit_scales(fields, masks, raw_levels, families, legacy_rows, begin, end, outgoing, sources)
    switch = _switch_regression(membership, fields, masks)
    print(f"Native TRAIN authority and {len(templates)} physical functionals loaded in {perf_counter() - started:.1f}s",
          flush=True)
    empty_path = output / "empty.tmp"
    with empty_path.open("w") as empty:
        groups, layouts, funnel = _build_direct(sources, edits, templates, tasks, legacy_rows, raw_levels, row_scales,
                                               begin, end, outgoing, empty)
    empty_path.replace(output / "empty.jsonl")
    print(f"Joined {len(groups)} direct answer groups at {perf_counter() - started:.1f}s", flush=True)
    replay_start = len(groups)
    replay = _spatial_replay(groups, templates, row_scales, layouts, fields, masks, frozen, frozen_masks,
                             sources, edits, begin, end, outgoing)
    fit_size = len(groups)
    print(f"Joined {fit_size - replay_start} reconditioned groups at {perf_counter() - started:.1f}s", flush=True)
    for group in groups[replay_start:]:
        funnel[group.task]["accepted_replay_proposals"] += 1
    cover_recipes = {tuple(idx for idx, *_ in group.bands): group for group in groups}
    if any(not fitting_allowed(_condition(group, templates, row_scales)) for group in cover_recipes.values()
           if len(group.bands) >= 3):
        raise ValueError("A reserved coefficient composition entered the fitting bank")
    coverage = _audit_groups(groups, funnel, edits, sources, _pair_labels(edits, outgoing), templates,
                             row_scales, raw_levels, end)
    row_scales = row_scales.tolist()
    monitor, monitor_funnel = _monitor_groups(groups, templates, row_scales, fields, masks, begin, end, outgoing, sources,
                                               legacy_rows, scales)
    errors = _error_scales(groups, monitor["familiar"], templates, fields, masks, frozen, frozen_masks,
                           outgoing, end)
    scales.update(template_scales=row_scales, frozen_error_scales=errors)
    write_rows(output / "sources.jsonl", sources)
    write_rows(output / "edits.jsonl", edits)
    write_rows(output / "groups.jsonl", map(_group_rows, groups))
    write_rows(output / "terms.jsonl", map(_template_record, templates))
    write_json(output / "scales.json", scales)
    write_json(output / "monitors.json", monitor)
    write_json(output / "reservation.json", {"seed": SEED, "excluded_origins": sorted(reserved),
                                              "switched_pairs": {f"{w}x{h}": rows for (w, h), rows in switched.items()},
                                              "compiler_regression_pair": REGRESSION_PAIR,
                                              "training_origins": sorted(set(retained)), "exact_intersection_count": 0,
                                              "fit_row_tuples_checked": len(cover_recipes),
                                              "withheld_sizes": [[10, 10], [16, 12]],
                                              "withheld_single_masks": ["L-shaped", "disconnected"],
                                              "assessment_coefficient_locks": ["pressure and a rank-two half-section transport span",
                                                                               "flow-weighted ratio inequalities"]})
    print(f"Building preferences for {sum(len(group.answers) > 1 for group in groups[:fit_size])} multi-answer groups",
          flush=True)
    preferences = _write_preferences(output / "preferences.jsonl", fit_size, groups, templates, row_scales, fields,
                                     frozen, frozen_masks, scales, end, edits, sources, workers)
    summary = {"authority": str(Path(authority).resolve()), "source_count": len(sources), "directed_records": len(edits),
               "unaltered_original_edges": int((begin != end).sum()), "exact_holds": int((begin == end).sum()),
               "owner_geometries": len({physical_key(s["reynolds"], s["members"])[1] for s in sources}),
               "source_templates_before_band_expansion": sum(_TEMPLATE_QUOTAS.values()),
               "sources_by_stratum": {key: len({g.source for g in groups[:fit_size] if g.stratum == key})
                                      for key in ("simple", "contrast", "joint_guard", "reconditioning")},
               "sources_with_repeated_answers": len({g.source for g in groups[:fit_size] if len(g.answers) > 1}),
               "fit_groups": fit_size, "fit_direct_groups": replay_start, "fit_reconditioning_groups": fit_size - replay_start,
               "monitor_counts": {key: len(rows) for key, rows in monitor.items()}, "monitor_funnel": monitor_funnel,
               "frozen_reader": teacher, "physical_legacy_parity": parity, "train_0154_location_switch": switch,
               "coverage": coverage, "reconditioning": replay, "preference": preferences,
               "bytes_before_inventory": sum(path.stat().st_size for path in output.iterdir() if path.is_file()),
               "seconds": perf_counter() - started}
    write_json(output / "inventory.json", summary)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--authority", type=Path, default=Path(R8))
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    summary = build_bank(args.authority, args.capture, args.output, workers=args.workers)
    print({key: summary[key] for key in ("fit_groups", "monitor_counts", "fit_reconditioning_groups", "seconds")})


if __name__ == "__main__":
    main()
