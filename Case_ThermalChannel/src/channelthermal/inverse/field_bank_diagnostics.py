"""Count supported answers and preference contrasts on the fixed 35 exposed FIT starts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from honf_inverse_core.assembly.field_bank import FieldAlternative, FieldChangeMargins, FieldExampleJoin, total_variation
from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldPreference, FieldRequest

from .field_bank_capture import child_fields, child_slots, source_fields, thermal_authority
from .inventory_bank import write_json
from .inventory_geometry import POWER_ATOL, RANGE, separation
from .inventory_solver import physical_identity
from .joint_bank_teacher import owner
from .spatial_bank import family_scale, read_native_train
from .spatial_conditions import AREA, XY, compile_condition, legacy_functional, linear_row
from .spatial_response_pairs import _window_pool


def measured_panel(authority, indices):
    """Admit the existing authorized same-count directed changes and exact holds."""
    indices = tuple(indices)
    selected = tuple(edge for index in indices for edge in authority.outgoing[index]
                     if authority.edits[edge]["final_count"] == len(authority.sources[index]["members"]))
    endpoints = sorted(set(indices) | {int(authority.end[edge]) for edge in selected})
    offsets = {idx: at for at, idx in enumerate(endpoints)}
    membership = {**authority.membership, "train_case_ids": [authority.membership["train_case_ids"][i] for i in endpoints]}
    begin = np.array([offsets[int(authority.begin[edge])] for edge in selected], int)
    end = np.array([offsets[int(authority.end[edge])] for edge in selected], int)
    measured, valid, _ = read_native_train(membership, [authority.sources[i] for i in endpoints], begin, end)
    return endpoints, offsets, selected, begin, end, measured, valid


def training_margins(authority, capture):
    endpoints, _, _, begin, end, physical, valid = measured_panel(authority, authority.monitor)
    frozen = source_fields(authority, endpoints, capture)
    changed = begin != end
    return FieldChangeMargins(physical, valid, np.stack([frozen[idx][0] for idx in endpoints]),
                              np.stack([frozen[idx][1] for idx in endpoints]), begin[changed], end[changed],
                              [owner(authority.sources[idx]) for idx in endpoints])


def physical_observation(fields, valid, source):
    return FieldObservation(fields, valid, XY, np.full(len(XY), AREA), frame="Thermal native cell centers",
                            scenario=(float(source["reynolds"]),))


def class_key(left, right):
    change = (np.asarray(right) - left) / RANGE
    moved = bool(np.any(np.abs(change[:, :2]) > 1e-9))
    redistributed = bool(np.any(np.abs(change[:, 2]) > 1e-9))
    mechanism = ("position_and_power" if moved and redistributed else "position_only" if moved
                 else "power_only" if redistributed else "hold")
    distance = separation(left, right)
    if moved:
        size = distance["spatial"]
    else:
        size = float(np.abs(change[:, 2]).max())
    band = "small" if size < .04 else "medium" if size <= .10 else "wide"
    return mechanism, band


def eligible_child(source, child, law):
    parent = np.asarray(source["members"], float)
    if child.shape != parent.shape or np.any(child[np.asarray(source["locked_axes"], bool)]
                                               != parent[np.asarray(source["locked_axes"], bool)]):
        return False
    total = float(child[:, 2].sum())
    low, high = source["power_bounds"]
    if not low - POWER_ATOL <= total <= high + POWER_ATOL:
        return False
    if law in {"conserved", "fixed"} or source["power_mode"] == "fixed":
        return abs(total - float(parent[:, 2].sum())) <= POWER_ATOL
    return True


def build_diagnostics(authority, capture, coverage, output):
    started = perf_counter()
    coverage = Path(coverage)
    endpoints, offsets, selected, _, _, physical, physical_valid = measured_panel(authority, authority.monitor)
    frozen = source_fields(authority, endpoints, capture)
    margins = training_margins(authority, capture)
    slots = defaultdict(list)
    for row in child_slots(coverage):
        if row["source_index"] in authority.monitor and row["legal"]:
            slots[row["source_index"]].append(row)
    windows = _window_pool()[0]
    available_slots = {row["slot"] for rows in slots.values() for row in rows}
    groups = {"first16": lambda slot: slot < 16, "first32": lambda slot: slot < 32}
    if any(slot >= 32 for slot in available_slots):
        groups["first32_and_balanced"] = lambda slot: slot < 48
    if any(slot >= 48 for slot in available_slots):
        groups.update(first32_and_targeted=lambda slot: slot < 32 or slot >= 48, final=lambda slot: True)
    totals, distinct, owners = defaultdict(Counter), defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set))
    guard_scale = authority.scales["operations"]["flow"]
    guard = replace(legacy_functional("flow"), scale=guard_scale, low=-.5 * guard_scale, high=.5 * guard_scale, role="guard")
    questions = []
    for sites in windows:
        ramp = XY[sites, 0] - XY[sites, 0].mean()
        ramp /= np.linalg.norm(ramp) / np.sqrt(len(ramp))
        for factor, name in ((0, "velocity"), (4, "temperature")):
            scale = family_scale(authority.scales, name, 8, 8)
            hints = tuple(FieldPreference(tuple(sites), factor, sign * .5 * scale * ramp, 1., scale)
                          for sign in (-1, 1))
            for sign in (-1, 1):
                low, high = sorted((sign * .5 * scale, sign * 1.5 * scale))
                mean = linear_row(sites, factor, low=low, high=high, scale=scale)
                for guarded in (False, True):
                    condition = compile_condition((mean, guard) if guarded else (mean,), fitting=True)
                    questions.append((sites, factor, guarded, FieldRequest(condition, (hints[0],)),
                                      FieldRequest(condition, (hints[1],)), ramp, scale))
    saved = child_fields(coverage)
    for ordinal in authority.monitor:
        source = authority.sources[ordinal]
        origin = np.asarray(source["members"], float)
        geom_owner = owner(source)
        physical_alternatives, physical_layouts = [], []
        for edge in authority.outgoing[ordinal]:
            if edge not in selected:
                continue
            dest = int(authority.end[edge])
            edit = authority.edits[edge]
            layout = np.asarray(edit["members"], float)[np.asarray(edit["survivor_map"], int)]
            if not eligible_child(source, layout, "bounded"):
                continue
            physical_layouts.append(layout)
            idx = offsets[dest]
            physical_alternatives.append(FieldAlternative(edit["edit_id"], physical[idx], physical_valid[idx],
                                                          class_key(origin, layout), ordinal == dest))
        frozen_alternatives, frozen_layouts, frozen_slots = [], [], []
        parent = physical_observation(*frozen[ordinal], source)
        exact_hold = physical_identity(origin, source["reynolds"], unordered=True)
        for row in slots[ordinal]:
            if row["attempt_id"] not in saved:
                continue
            layout = np.asarray(row["members"], float)
            if not eligible_child(source, layout, "bounded"):
                raise ValueError("A recorded weak candidate violates the input permissions")
            frozen_layouts.append(layout)
            frozen_slots.append(row["slot"])
            frozen_alternatives.append(FieldAlternative(row["physical_id"], *saved[row["attempt_id"]], class_key(origin, layout)))
        frozen_alternatives.append(FieldAlternative(exact_hold, parent.values, parent.valid, ("hold", "small"), True))
        frozen_layouts.append(origin)
        frozen_slots.append(-1)
        original = physical_observation(physical[offsets[ordinal]], physical_valid[offsets[ordinal]], source)
        measured = FieldExampleJoin(original, physical_alternatives)
        weak = FieldExampleJoin(parent, frozen_alternatives, margin=margins, excluded_owners=(geom_owner,))
        for label, join, layouts, families in (("measured", measured, physical_layouts, {"original": lambda _: True}),
                                                ("weak", weak, frozen_layouts, groups)):
            distance = np.zeros((len(layouts), len(layouts)))
            lo, hi = np.triu_indices(len(layouts), 1)
            distance[lo, hi] = [separation(layouts[a], layouts[b])["distance"] for a, b in zip(lo, hi, strict=True)]
            distance[hi, lo] = distance[lo, hi]
            for family, use_slot in families.items():
                allowed = np.array([use_slot(slot) for slot in frozen_slots], bool) if label == "weak" else np.ones(len(layouts), bool)
                for law in ("bounded", "conserved"):
                    law_mask = allowed & [eligible_child(source, layout, law) for layout in layouts]
                    for sites, factor, guarded, negative, positive, ramp, scale in questions:
                        if not parent.valid[sites, factor].all():
                            continue
                        key = f"{label}/{family}/{law}/{'guarded' if guarded else 'unguarded'}"
                        stats, witnesses, contributors = totals[key], distinct[key], owners[key]
                        stats["source_valid_questions"] += 1
                        unhinted = join.join(FieldRequest(negative.hard), eligible=law_mask)
                        indices = unhinted.indices
                        stats["answered"] += bool(len(indices))
                        stats["multiple_answers"] += len(indices) > 1
                        stats["eligible_answers"] += len(indices)
                        stats["sum_effective_sample_size"] += unhinted.effective_sample_size
                        stats["sum_question_mass"] += unhinted.weight
                        if len(indices) <= 1:
                            continue
                        levels, _, _ = join.row_scores(negative)
                        mean_row = next(i for i, row in enumerate(negative.hard.rows) if row.role == "demand")
                        values = levels[indices, mean_row] / negative.hard.rows[mean_row].scale
                        delta = (join.fields[indices[:, None], sites, factor] - join.observation.values[sites, factor]) / scale
                        pattern = delta @ ramp / len(sites)
                        a, b = np.triu_indices(len(indices), 1)
                        separated = distance[indices[a], indices[b]] > .05
                        similar = separated & (np.abs(values[a] - values[b]) <= .25) & (np.abs(pattern[a] - pattern[b]) <= .25)
                        clear = separated & (pattern[a] * pattern[b] < 0.) & (np.abs(pattern[a] - pattern[b]) >= .25)
                        for tag, mask in (("separated_comparable", similar), ("opposite_pattern", clear)):
                            if mask.any():
                                stats[tag] += 1
                                contributors[tag].add((ordinal, geom_owner))
                                witnesses[tag].update((ordinal, join.alternatives[i].identity, join.alternatives[j].identity)
                                                      for i, j in zip(indices[a[mask]], indices[b[mask]], strict=True))
                        pair = join.pair(negative, positive, eligible=law_mask, preference_only=True)
                        if pair is not None:
                            shift = total_variation(*pair)
                            stats["paired_preference_questions"] += 1
                            stats["sum_preference_total_variation"] += shift
                            if shift >= .1:
                                stats["paired_preference_tv_at_least_point_one"] += 1
                                contributors["paired_preference_tv_at_least_point_one"].add((ordinal, geom_owner))
        print(f"Scored familiar FIT source {len([idx for idx in authority.monitor if idx <= ordinal])}/35", flush=True)
    result = {}
    for label, totals_here in totals.items():
        result[label] = {**totals_here, "distinct_pairs": {tag: len(pairs) for tag, pairs in distinct[label].items()},
                         "starts": {tag: len(starts) for tag, starts in owners[label].items()},
                         "geometry_owners": {tag: len({geom for _, geom in starts}) for tag, starts in owners[label].items()}}
    write_json(output, {"inventory": result, "paid_children_available": len(saved), "seconds": perf_counter() - started,
                        "original_physical_sources": len(authority.monitor), "calibration_endpoints": len(endpoints),
                        "diagnostic_pattern": "Horizontal ramp, amplitude 0.5, 8 × 8 mean interval [0.5, 1.5] or its reversal"})
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_diagnostics(thermal_authority(args.r9), args.capture, args.coverage, args.output)


if __name__ == "__main__":
    main()
