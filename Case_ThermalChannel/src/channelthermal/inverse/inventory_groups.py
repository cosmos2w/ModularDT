"""Fit-only scales, full empirical answer sets and selected Thermal request panels."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from . import multiregion_operations as native
from .inventory_bank import matched_distance, physical_key, read_measured, write_json, write_rows
from .inventory_packets import (
    NEUTRAL_SUPPORT, OPERATIONS, OPERATION_INDEX, OPERATION_NAMES, SCALE_FLOOR,
    check_packet, compatible, request_row,
)
from .multiregion_geometry import LOCAL_RADIUS


SEED = 2026121908
SEPARATION = 0.05
ACTIVE_REGIONS = frozenset(("upper_temperature", "lower_temperature", "upper_velocity", "lower_velocity"))
PRESCRIBED_REGIONS = ("upper_temperature", "lower_velocity")
TRANSPORT_GUARDS = ("flow", "pressure_drop")
SMALL_POWER_RADIUS = 0.10
DISTANCE_FLOOR = 0.025


def fit_scales(datasets):
    """One maximum absolute small-edit change per fitting family and power law."""
    maxima = {}
    for sources, edits, changes in datasets:
        source_by_id = {row["source_id"]: row for row in sources}
        for row, change in zip(edits, changes, strict=True):
            source = source_by_id[row["source_id"]]
            if (source["role"] not in {"learning", "fit_continuous"} or not source["original_source"]
                    or row["origin"] != "observed" or row["mechanism"] in {"net_increase", "net_decrease", "replacement"}
                    or row["position_radius"] > LOCAL_RADIUS + 1e-10 or row["power_radius"] > SMALL_POWER_RADIUS):
                continue
            key = source["power_mode"], source["family_id"]
            previous = maxima.setdefault(key, np.full(len(OPERATIONS), np.nan))
            np.fmax(previous, np.abs(change), out=previous)
    scales, details = {}, {}
    for mode in ("fixed", "bounded"):
        values = [value for (power_mode, _), value in maxima.items() if power_mode == mode]
        if not values:
            raise RuntimeError(f"No FIT small-motion physical values for the {mode} resource law")
        values = np.stack(values)
        scales[mode], details[mode] = {}, {}
        for column, name in enumerate(OPERATION_NAMES):
            observed = values[np.isfinite(values[:, column]), column]
            median = float(np.median(observed)) if len(observed) else None
            scales[mode][name] = max(median or 0, SCALE_FLOOR)
            details[mode][name] = {"families": int(len(observed)), "median": median, "unit": OPERATIONS[name].unit}
    scales["socket"] = scales["fixed"]
    return scales, {
        "scales": scales, "details": details, "floor_in_operation_units": SCALE_FLOOR,
        "maximum_normalized_position_radius": LOCAL_RADIUS,
        "maximum_normalized_power_radius": SMALL_POWER_RADIUS,
        "socket_scale_rule": "fixed total, shared continuous fitting scales",
    }


def forward_train_scales(dataset):
    """Set one unit per observable from native TRAIN changes at unchanged count."""
    sources, edits, changes = dataset
    counts = {row["source_id"]: len(row["members"]) for row in sources}
    groups = defaultdict(list)
    for edit, values in zip(edits, changes, strict=True):
        if edit["origin"] == "weak_layout_pair" and edit["final_count"] == counts[edit["source_id"]]:
            groups[edit["source_id"]].append(np.abs(values))
    results, details = {}, {}
    for j, op in enumerate(OPERATION_NAMES):
        medians = []
        for values in groups.values():
            observed = np.asarray(values)[:, j]
            if np.isfinite(observed).any():
                medians.append(float(np.nanmedian(observed)))
        if not medians:
            raise ValueError(f"No same-count native TRAIN differences available for {op}")
        results[op] = max(float(np.median(medians)), SCALE_FLOOR)
        details[op] = dict(families=len(medians), unit=OPERATIONS[op].unit)
    return results, details


def build_forward_groups(bank, *, workers=1):
    """Build labels and FIT diagnostics without opening any simulation or evaluation bank."""
    bank = Path(bank)
    train = read_measured(bank / "forward_train")
    if any(s["role"] != "forward_train" for s in train[0]):
        raise ValueError("Expected native Forward TRAIN records")
    scale, details = forward_train_scales(train)
    scales = {"bounded": scale, "fixed": scale}
    write_json(bank / "scales.json", dict(scales=scales, details=details, floor=SCALE_FLOOR,
                                          statistic="median of per-source same-count median absolute changes"))
    diagnostic = _subset(train, lambda s: s["monitor"])
    write_rows(bank / "fit_diagnostic/sources.jsonl", diagnostic[0])
    write_rows(bank / "fit_diagnostic/private/edits.jsonl", diagnostic[1])
    summaries = {}
    for role, dataset in (("forward_train", train), ("fit_diagnostic", diagnostic)):
        by_source, summary = _table_rows(bank / role, workers, _tasks(role, dataset, scales))
        summary["bank_composition"] = _bank_composition(dataset)
        summary["families"] = len(by_source)
        summary["families_with_multiple_counts"] = sum(bool(s.get("joint_multiple_counts")) for s in by_source.values())
        summaries[role] = summary
    write_json(bank / "groups.json", summaries)
    return summaries


def _signed(name, scales, sign, center=1.0, width=0.5):
    scale = scales[name]
    low, high = sorted((sign * (center - width) * scale, sign * (center + width) * scale))
    return request_row(name, scale, low, high)


def _threshold(name, scales, sign, threshold):
    scale = scales[name]
    return request_row(name, scale, threshold * scale if sign > 0 else None,
                       -threshold * scale if sign < 0 else None)


def _guard(name, scales, width=1.0, *, upper_only=False):
    scale = scales[name]
    return request_row(name, scale, None if upper_only else -width * scale, width * scale, kind="guard")


def _observed_demand(name, scales, values, width):
    value = values[OPERATION_INDEX[name]] / scales[name]
    if not np.isfinite(value):
        return None
    center = 0.25 * int(np.rint(abs(value) * 4))
    return None if center <= width else _signed(name, scales, np.sign(value), center=center, width=width)


def _key(rows):
    return tuple((row["op"], row["kind"], row["low"], row["high"], row["low_closed"], row["high_closed"])
                 for row in rows)


def _positive(row):
    return row["low"] is not None and row["low"] > 0


def _pattern(edit):
    return (edit["final_count"], tuple(i >= 0 for i in edit["survivor_map"]),
            tuple(map(tuple, edit["active_axes"])), tuple(sorted(edit["child_occupancy"])))


def _rank(source, edit):
    if source["power_mode"] == "socket" or edit["mechanism"] == "hold":
        return 0
    activity = np.asarray(edit["active_axes"], dtype=bool)
    births = len(edit["birth_ids"])
    powers = int(activity[:, 2].sum()) + births
    positions = int(activity[:, :2].sum()) + 2 * births
    if source["power_mode"] == "fixed" and powers:
        powers -= 1
    return positions + powers


def _fixed_record(source, edit):
    return {
        "hold": edit["mechanism"] == "hold", "final_count": edit["final_count"],
        "survivor_ids": [key for i, key in enumerate(source["member_ids"]) if edit["survivor_map"][i] >= 0],
        "active_axes": edit["active_axes"], "birth_count": len(edit["birth_ids"]),
        "socket_occupancy": edit["child_occupancy"], "free_rank": _rank(source, edit),
    }


class SourceAnswers:
    def __init__(self, source, indices, edits, changes):
        self.source = source
        self.indices = np.asarray(indices, dtype=np.int64)
        self.edits = [edits[index] for index in indices]
        self.changes = changes[self.indices]
        self.has_support = np.isfinite(self.changes).any(axis=0)
        self.distances = {}

    def check(self, rows):
        return np.flatnonzero(compatible(rows, self.changes)).tolist()

    def separation(self, first, second):
        key = tuple(sorted((first, second)))
        if key not in self.distances:
            left, right = (self.edits[index]["members"] for index in key)
            self.distances[key] = matched_distance(left, right)
        return self.distances[key]

    def opportunity(self, answers):
        classes, counts, records = Counter(), Counter(), Counter()
        for i in answers:
            edit = self.edits[i]
            if edit["mechanism"] != "hold":
                classes[edit["mechanism"]] += 1
                counts[edit["final_count"]] += 1
                records[_pattern(edit)] += 1
        separated = different_class = same_record = False
        fixed = None
        for left, right in combinations(answers, 2):
            a, b = self.edits[left], self.edits[right]
            if "hold" in (a["mechanism"], b["mechanism"]) or self.separation(left, right) <= SEPARATION:
                continue
            separated = True
            different_class |= a["mechanism"] != b["mechanism"]
            if _pattern(a) == _pattern(b) and _rank(self.source, a) > 0:
                same_record, fixed = True, left
            if same_record and different_class:
                break
        if fixed is None:
            fixed = next((i for i in answers if _rank(self.source, self.edits[i]) > 0), None)
        return {
            "witnesses": len(answers), "non_hold_witnesses": sum(classes.values()),
            "classes": dict(classes), "final_counts": dict(counts),
            "answers_per_discrete_record": dict(Counter(records.values())),
            "separated": separated, "different_class": different_class, "same_record": same_record,
            "fixed_record": None if fixed is None else _fixed_record(self.source, self.edits[fixed]),
            "already_satisfied": any(self.edits[i]["mechanism"] == "hold" for i in answers),
            "known_local_answer": any(self.edits[i]["mechanism"] not in {"hold", "net_increase", "net_decrease", "replacement"}
                                      and self.edits[i]["position_radius"] <= LOCAL_RADIUS + 1e-10
                                      and self.edits[i]["power_radius"] <= SMALL_POWER_RADIUS for i in answers),
        }

    def finite_information(self, rows, answers):
        supported = np.ones(len(self.edits), dtype=bool)
        violations = np.zeros(len(self.edits), dtype=np.float64)
        for row in rows:
            x = self.changes[:, OPERATION_INDEX[row["op"]]]
            supported &= np.isfinite(x)
            if row["low"] is not None:
                violations = np.maximum(violations, (row["low"] - x) / row["scale"])
            if row["high"] is not None:
                violations = np.maximum(violations, (x - row["high"]) / row["scale"])
        counts = sorted({self.edits[i]["final_count"] for i in answers})
        deficit = {}
        for count in self.source["allowed_counts"]:
            excluded = [i for i, row in enumerate(self.edits) if row["final_count"] == count and i not in answers and supported[i]]
            deficit[count] = float(min(violations[excluded])) if excluded else None
        exhaustive = len(self.edits) == 29 and bool(supported.all())
        return {
            "exhaustive": exhaustive, "possible_counts": counts,
            "change_necessary": bool(counts and len(self.source["members"]) not in counts) if exhaustive else None,
            "nearest_failing_max_scaled_violation_by_count": deficit,
            "passing_occupations": [self.edits[i]["child_occupancy"] for i in answers],
        }


def _prescribed(scales, local_name):
    for sign in (1, -1):
        upper = _signed(PRESCRIBED_REGIONS[0], scales, sign)
        lower = _signed(PRESCRIBED_REGIONS[1], scales, -sign)
        yield [upper, lower]
        for guard_width in (0.25, 0.5, 1.0):
            yield [upper, _guard(PRESCRIBED_REGIONS[1], scales, guard_width)]
            yield [lower, _guard(PRESCRIBED_REGIONS[0], scales, guard_width)]
        yield [_signed("split", scales, sign), _guard("flow", scales)]
        yield [_signed("split", scales, sign), _guard("pressure_drop", scales)]
        yield [_signed("transport", scales, sign), _guard("pressure_drop", scales)]
        yield [_signed("transport", scales, sign), _guard("flow", scales)]
        yield [_signed(local_name, scales, sign)]
        for width in (0.25, 0.5, 1.0):
            yield [_threshold(local_name, scales, sign, width)]
    yield [_guard("upper_temperature", scales, 0.25), _guard("lower_velocity", scales, 0.25)]
    yield [_guard("split", scales, 0.25), _guard("flow", scales, 0.25)]


def _achieved(scales, values, local):
    for width in (0.25, 0.5):
        names = (*PRESCRIBED_REGIONS, "split", "transport", "pressure_drop", "flow", local)
        demand = {name: _observed_demand(name, scales, values, width) for name in names}
        upper, lower = (demand[name] for name in PRESCRIBED_REGIONS)
        if upper and lower and _positive(upper) != _positive(lower):
            yield [upper, lower]
        for row, protected in ((upper, PRESCRIBED_REGIONS[1]), (lower, PRESCRIBED_REGIONS[0])):
            if row:
                yield [row]
                for guard in (0.25, 0.5, 1.0):
                    yield [row, _guard(protected, scales, guard)]
        for name in ("split", "transport"):
            row = demand[name]
            if row:
                for protected in TRANSPORT_GUARDS:
                    for guard in (0.25, 0.5, 1.0):
                        yield [row, _guard(protected, scales, guard)]
                    if demand[protected]:
                        yield [row, demand[protected]]
        if demand["split"]:
            yield [demand["split"], _guard("flow", scales), _guard("pressure_drop", scales)]
        if demand[local]:
            yield [demand[local]]
            yield [demand[local], _guard("flow", scales, 0.5)]


def training_candidates(table, scales, ordinal):
    local_choices = ["anchor", "upper_pair", "lower_pair", *(name for name in OPERATION_NAMES if "_q" in name)]
    local = local_choices[ordinal % len(local_choices)]
    candidates = {}
    for rows in _prescribed(scales, local):
        candidates[_key(rows)] = (rows, "prescribed_grid")
    for change, edit in zip(table.changes, table.edits, strict=True):
        if edit["origin"] not in {"observed", "weak_layout_pair"}:
            continue
        for rows in _achieved(scales, change, local):
            candidates.setdefault(_key(rows), (rows, "quantized_achievement"))
    yield from candidates.values()


def _continuous_panel(table, scales, ordinal, role):
    sign = (-1, 1)[ordinal % 2]
    for side, named in ((1, "opposed_positive"), (-1, "opposed_negative")):
        yield [_signed(PRESCRIBED_REGIONS[0], scales, side), _signed(PRESCRIBED_REGIONS[1], scales, -side)], named, None
    grid = [[_signed("split", scales, direction, center, width), _guard(guard, scales, cap)]
            for direction, center, width, guard, cap in product(
                (-1, 1), (0.5, 0.75, 1., 1.5, 2., 3., 4.), (0.25, 0.5), TRANSPORT_GUARDS, (0.25, 0.5, 1.)
            ) if center > width]
    rng = np.random.default_rng(np.random.SeedSequence((SEED, ordinal)))
    choices = rng.permutation(len(grid))
    first = grid[choices[0]]
    first_witnessed = first_multiple = preferred = None
    prefer = "same_record" if ordinal % 2 == 0 else "different_class"
    for index in choices:
        rows = grid[index]
        answers = table.check(rows)
        if not answers:
            continue
        if first_witnessed is None:
            first_witnessed = rows
        opportunity = table.opportunity(answers)
        if opportunity["non_hold_witnesses"] >= 2 and first_multiple is None:
            first_multiple = rows
        if opportunity[prefer]:
            preferred = rows
            break
    chosen = preferred or first_multiple or first_witnessed or first
    yield chosen, "shared_multi_answer", {
        "preference_category": prefer,
        "opportunity_category": prefer if preferred else "multiple" if first_multiple else "witnessed" if first_witnessed else "prescribed_unwitnessed",
        "grid_candidates": len(grid),
    }
    if role == "development_continuous":
        yield [_signed("split", scales, sign), _guard("flow", scales), _guard("pressure_drop", scales, upper_only=True)], "permitted_composition", None
    else:
        yield [_signed("split", scales, sign), _guard("transport", scales), _guard("pressure_drop", scales, upper_only=True)], "held_composition", None


def _finite_grid(scales, independent):
    for direction, center, width in product((-1, 1), (0.5, 0.75, 1., 1.5, 2., 3., 4.), (0.25, 0.5)):
        if center <= width:
            continue
        start = _signed("split", scales, direction, center, width)
        yield [_signed(PRESCRIBED_REGIONS[0], scales, direction, center, width),
               _signed(PRESCRIBED_REGIONS[1], scales, -direction, center, width)]
        yield [start, _guard("flow", scales)]
        yield [start, _guard("pressure_drop", scales)]
        yield [_signed("transport", scales, direction, center, width), _guard("pressure_drop", scales)]
        if independent:
            yield [start, _guard("transport", scales), _guard("pressure_drop", scales, upper_only=True)]


def _finite_panel(table, scales, ordinal, independent):
    order = ("finite_increase_only", "finite_decrease_only", "finite_same_only", "finite_multiple_counts")
    if len(table.edits) != 29:
        return [], list(order)
    grid = list(_finite_grid(scales, independent))
    rng = np.random.default_rng(np.random.SeedSequence((SEED, ordinal, 7)))
    names = {5: "finite_decrease_only", 6: "finite_same_only", 7: "finite_increase_only"}
    found = {}
    for index in rng.permutation(len(grid)):
        rows = grid[index]
        if not all(np.isfinite(table.changes[:, OPERATION_INDEX[row["op"]]]).all() for row in rows):
            continue
        answers = table.check(rows)
        counts = {table.edits[i]["final_count"] for i in answers}
        if not counts:
            continue
        label = names[next(iter(counts))] if len(counts) == 1 else "finite_multiple_counts"
        found.setdefault(label, rows)
        if len(found) == 4:
            break
    return [(found[label], label, None) for label in order if label in found], [label for label in order if label not in found]


def _monitor(table, scales):
    for sign, label in ((1, "opposed_positive"), (-1, "opposed_negative")):
        yield [_signed(PRESCRIBED_REGIONS[0], scales, sign), _signed(PRESCRIBED_REGIONS[1], scales, -sign)], label, None
    yield [_guard("upper_temperature", scales, 0.25), _guard("lower_velocity", scales, 0.25)], "monitor_preservation", None
    for index, edit in enumerate(table.edits):
        if edit["mechanism"] == "power_only" and edit["origin"] == "observed":
            change = table.changes[index]
            for op in ("transport", "upper_temperature", "split"):
                demand = _observed_demand(op, scales, change, 0.25)
                rows = [demand, _guard("flow", scales)] if demand else None
                if rows and compatible(rows, change):
                    yield rows, "monitor_power_only", {"witness_mechanism": "power_only"}
                    return
    yield [_signed("transport", scales, 1), _guard("flow", scales)], "monitor_power_only", {"witness_mechanism": None}


def _training_packet(table, rows, answers, opportunity):
    active = [row for row in rows if row["kind"] == "demand"]
    if not active:
        return "preservation"
    if opportunity["non_hold_witnesses"] >= 2:
        return "multi_answer"
    if (any(table.edits[index]["mechanism"] in {"net_increase", "net_decrease", "replacement"} for index in answers)
            or any(max(abs(row["low"] or 0), abs(row["high"] or 0)) > 2.0 * row["scale"] for row in active)):
        return "less_frequent"
    return "witnessed_grid"


def _neutral(source, rows):
    required = {int(i) for row in rows for i in OPERATIONS[row["op"]].support}
    candidates = [index for index in NEUTRAL_SUPPORT if index not in required]
    centres = np.asarray(source["members"])[:, :2]
    difference = centres[:, None] - native.XY[candidates][None]
    valid = np.all(np.linalg.norm(difference, axis=-1) >= 0.45001, axis=0)
    return [i for i, accepted in zip(candidates, valid, strict=True) if accepted]


def _compile_source(task):
    role, ordinal, source, indices, edits, changes, scales = task
    table = SourceAnswers(source, list(range(len(edits))), edits, changes)
    fitting = role in {"inherited", "fit_continuous", "fit_socket", "forward_train"}
    missing_categories = []
    if role in {"monitor", "fit_diagnostic"}:
        candidates = _monitor(table, scales)
    elif role in {"fit_socket_monitor", "fresh_socket"}:
        candidates, missing_categories = _finite_panel(table, scales, ordinal, role == "fresh_socket")
    elif fitting:
        candidates = ((rows, origin, None) for rows, origin in training_candidates(table, scales, ordinal))
    else:
        candidates = _continuous_panel(table, scales, ordinal, role)
    packet_rows, opportunities, answer_indices = [], [], []
    summary = Counter()
    for rows, label, private in candidates:
        check_packet(rows, fitting=fitting)
        summary["proposed_packets"] += 1
        summary[f"proposed_{label}"] += 1
        if fitting and not all(table.has_support[OPERATION_INDEX[row["op"]]] for row in rows):
            summary["unidentifiable_support"] += 1
            continue
        local_answers = table.check(rows)
        if not local_answers:
            summary["unwitnessed_packets"] += 1
            summary[f"unwitnessed_{label}"] += 1
        if fitting and not local_answers:
            continue
        opportunity = table.opportunity(local_answers)
        if fitting and label == "quantized_achievement" and opportunity["non_hold_witnesses"] >= 2:
            label = "joined_shared_bin"
        if source["power_mode"] == "socket" and not fitting:
            opportunity["finite"] = table.finite_information(rows, local_answers)
        active = [row["op"] for row in rows if row["kind"] == "demand"]
        stratum = _training_packet(table, rows, local_answers, opportunity) if fitting else label
        packet_id = f"{source['source_id']}:{role}:{len(packet_rows):04d}"
        packet = {"packet_id": packet_id, "source_id": source["source_id"], "rows": rows, "stratum": stratum,
                  "neutral_support": _neutral(source, rows), "active_count": len(active),
                  "active_regions": sum(op in ACTIVE_REGIONS for op in active), "preference": None}
        packet_rows.append(packet)
        opportunities.append({"packet_id": packet_id, "construction_provenance": label, **opportunity, **(private or {})})
        answer_indices.append([indices[index] for index in local_answers])
        summary[f"stratum_{stratum}"] += 1
        summary[f"realized_{label}"] += 1
        summary[f"active_rows_{len(active)}"] += 1
        summary["guard_rows"] += len(rows) - len(active)
        summary["positive_demand_rows"] += sum(_positive(row) for row in rows if row["kind"] == "demand")
        summary["negative_demand_rows"] += sum(not _positive(row) for row in rows if row["kind"] == "demand")
        summary["multiple_active_regions"] += packet["active_regions"] >= 2
        summary["compatible_records"] += len(local_answers)
        summary["joint_separated_classes"] += len(rows) >= 2 and opportunity["different_class"]
        summary["joint_separated_same_record"] += len(rows) >= 2 and opportunity["same_record"]
        summary["joint_multiple_counts"] += len(rows) >= 2 and len(opportunity["final_counts"]) >= 2
    return source["source_id"], packet_rows, opportunities, answer_indices, dict(summary), missing_categories


def _table_rows(path, workers, tasks):
    path.mkdir(parents=True, exist_ok=True)
    fit = path.name in {"inherited", "fit_continuous", "fit_socket", "forward_train"}
    opportunities_path = path / "private"
    opportunities_path.mkdir(exist_ok=True)
    files = (path / "packets.jsonl", opportunities_path / "opportunities.jsonl")
    part = [target.with_suffix(target.suffix + ".tmp") for target in files]
    counts, source_summaries, missing = Counter(), {}, {}
    offsets, indices = [0], []
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
            results = pool.map(_compile_source, tasks, chunksize=4)
        else:
            results = map(_compile_source, tasks)
        streams = [stack.enter_context(target.open("w")) for target in part]
        for source_id, packets, opportunities, answers, summary, absent in results:
            for group, stream in zip((packets, opportunities), streams, strict=True):
                for row in group:
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            for members in answers:
                indices.extend(members)
                offsets.append(len(indices))
            counts.update(summary)
            source_summaries[source_id] = summary
            if absent:
                missing[source_id] = absent
    target_dir = path if fit else opportunities_path
    pending = target_dir / "answers.tmp.npz"
    np.savez_compressed(pending, offsets=np.asarray(offsets, dtype=np.int64), indices=np.asarray(indices, dtype=np.int64))
    pending.replace(target_dir / "answers.npz")
    part[1].replace(files[1])
    part[0].replace(files[0])
    counts.update({"packets": len(offsets) - 1, "source_conditions": len(source_summaries)})
    write_json(opportunities_path / "packet_coverage.json", {
        "totals": dict(counts), "by_source": source_summaries, "absent_finite_categories": missing,
        "sign_and_widths_in_physical_units_in": "packets.jsonl", "fit_only_selection": fit,
    })
    return source_summaries, dict(counts)


def _tasks(role, dataset, scales):
    sources, edits, changes = dataset
    edit_indices = defaultdict(list)
    for index, edit in enumerate(edits):
        edit_indices[edit["source_id"]].append(index)
    for ordinal, source in enumerate(sources):
        indices = edit_indices[source["source_id"]]
        if not indices:
            continue
        yield role, ordinal, source, indices, [edits[index] for index in indices], changes[indices], scales[source["power_mode"]]


def _subset(dataset, selected):
    sources, edits, changes = dataset
    sources = [row for row in sources if selected(row)]
    keys = {row["source_id"] for row in sources}
    indices = [index for index, row in enumerate(edits) if row["source_id"] in keys]
    return sources, [edits[index] for index in indices], changes[indices]


def _bank_composition(dataset):
    sources, edits, _ = dataset
    by_id = {row["source_id"]: row for row in sources}
    layouts = set()
    movements = Counter()
    for edit in edits:
        source = by_id[edit["source_id"]]
        layouts.add(physical_key(source["reynolds"], edit["members"]))
        motion = "local" if edit["position_radius"] <= LOCAL_RADIUS + 1e-10 else "longer"
        movements[(source["power_mode"], edit["final_count"], edit["mechanism"], motion)] += 1
    permissions = Counter((source["power_mode"], ",".join(map(str, source["allowed_counts"]))) for source in sources)
    return {
        "unique_physical_ends": len(layouts), "unique_source_captures": len({row["capture_id"] for row in sources}),
        "source_conditions_by_law_and_allowed_counts": [
            {"power_mode": law, "allowed_counts": [int(count) for count in allowed.split(",")], "conditions": size}
            for (law, allowed), size in sorted(permissions.items())
        ],
        "edits_by_law_count_class_and_distance": [
            {"power_mode": law, "count": count, "mechanism": mechanism, "normalized_motion": motion, "edits": size}
            for (law, count, mechanism, motion), size in sorted(movements.items())
        ],
        "edits_by_provenance": dict(Counter(edit["origin"] for edit in edits)),
    }


def _sealed_audit(datasets):
    training_groups = ("inherited", "fit_continuous", "fit_socket")
    panel_groups = ("development_continuous", "fresh_continuous", "fresh_socket", "familiar_probe")
    fitting = {physical_key(source["reynolds"], edit["members"]): (source["family_id"], name, edit["child_id"])
               for name in training_groups for sources, edits, _ in (datasets[name],)
               for mapping in ({row["source_id"]: row for row in sources},)
               for edit in edits for source in (mapping[edit["source_id"]],)}
    panel_keys = {}
    for name in panel_groups:
        sources, edits, _ = datasets[name]
        mapping = {row["source_id"]: row for row in sources}
        for edit in edits:
            source = mapping[edit["source_id"]]
            key = physical_key(source["reynolds"], edit["members"])
            if key in fitting and not (name == "familiar_probe" and edit["origin"] == "hold"
                                       and fitting[key][0] == source["family_id"]):
                raise ValueError(f"Fitting and independent inputs meet at {edit['child_id']}")
            earlier = panel_keys.setdefault(key, name)
            if earlier != name:
                raise ValueError(f"Independent inputs overlap across {earlier}, {name}")
    near = []
    groups = defaultdict(list)
    for (reynolds, members), (family, role, child) in fitting.items():
        groups[reynolds, len(members)].append((members, family, role, child))
    for name in panel_groups:
        sources, _, _ = datasets[name]
        if name == "familiar_probe":
            continue
        for source in sources:
            reference = np.asarray(source["members"], dtype=np.float64)
            candidates = groups[source["reynolds"], len(reference)]
            if not candidates:
                continue
            candidate_x = np.asarray([np.asarray(members)[:, 0] for members, *_ in candidates])
            lower_bound = np.sqrt(np.square((candidate_x - np.sort(reference[:, 0])) / 9.1).mean(axis=1))
            for i in np.flatnonzero(lower_bound < DISTANCE_FLOOR):
                members, family, role, child = candidates[i]
                distance = matched_distance(reference, members)
                if distance < DISTANCE_FLOOR:
                    near.append({"panel_source_id": source["source_id"], "fitting_family_id": family,
                                 "fitting_bank": role, "fitting_child_id": child, "distance": distance})
    return {"exact_fitting_identities": len(fitting), "panel_physical_identities": len(panel_keys),
            "ancestor_overlap": 0, "familiar_source_overlap_by_design": len(datasets["familiar_probe"][0]),
            "near_duplicate_fresh_source_to_fitting_layout": near, "near_distance": DISTANCE_FLOOR}


def build_groups(bank, construction, *, workers=1, inherited_only=False):
    bank, construction = Path(bank), Path(construction)
    role_groups = ("inherited", "fit_continuous", "fit_socket", "development_continuous",
                   "fresh_continuous", "familiar_probe", "fresh_socket")
    inherited = read_measured(bank / "inherited")
    output = bank / "qualification" if inherited_only else bank
    if inherited_only:
        datasets = {"inherited": inherited}
        write_rows(output / "inherited/sources.jsonl", inherited[0])
        write_rows(output / "inherited/edits.jsonl", inherited[1])
    else:
        datasets = {"inherited": inherited, **{group: read_measured(bank / group) for group in role_groups[1:]}}
        write_json(output / "source_family_overlap.json", _sealed_audit(datasets))
    scales, scale_receipt = fit_scales([datasets[group] for group in ("inherited", "fit_continuous") if group in datasets])
    scale_receipt["qualification_inherited_only"] = inherited_only
    write_json(output / "scales.json", scale_receipt)
    datasets["monitor"] = _subset(inherited, lambda row: row["monitor"] and row["power_mode"] == "fixed")
    if "fit_socket" in datasets:
        manifest = json.loads((construction / "panels.json").read_text())
        selected = set(manifest["panels"]["fit_socket_monitor"]["selected"])
        datasets["fit_socket_monitor"] = _subset(
            datasets["fit_socket"], lambda row: row["family_id"] in selected and row["default_occupation"],
        )
    summaries = {}
    for role, dataset in datasets.items():
        if role in {"monitor", "fit_socket_monitor"}:
            write_rows(output / role / "sources.jsonl", dataset[0])
            write_rows(output / role / "private/edits.jsonl", dataset[1])
        source_receipts, counts = _table_rows(output / role, workers, _tasks(role, dataset, scales))
        sources = {row["source_id"]: row for row in dataset[0]}
        for name in ("joint_separated_classes", "joint_separated_same_record", "joint_multiple_counts"):
            counts[f"families_with_{name}"] = len({sources[key]["family_id"] for key, row in source_receipts.items() if row.get(name)})
        counts["families"] = len({row["family_id"] for row in sources.values()})
        counts["bank_composition"] = _bank_composition(dataset)
        summaries[role] = counts
        if role not in {"inherited", "fit_continuous", "fit_socket", "monitor", "fit_socket_monitor"}:
            # Keep independent edits and their physical values in the same private location as their answer sets.
            for artifact in ("edits.jsonl", "operations.npz"):
                path = output / role / artifact
                if path.exists():
                    path.replace(path.parent / "private" / path.name)
    write_json(output / "groups.json", summaries)


def _main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("construction", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--inherited-only", action="store_true")
    args = parser.parse_args()
    build_groups(args.bank, args.construction, workers=args.workers, inherited_only=args.inherited_only)


if __name__ == "__main__":
    _main()
