"""Join one input-defined teacher pool to fixed physical questions under two trust policies."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from .inventory_bank import read_rows, write_json
from .joint_bank_labels import (FAMILIES, interval_outcomes, lattice_bounds, lattice_radii, lattice_values,
                                qualified_order)
from .joint_bank_physical import common_actions
from .joint_bank_teacher import TEACHER_CLASSES, teacher_edit, training_window_pairs
from .spatial_bank import load_authority
from .spatial_templates import BANDS


WEAK_POSITIVE = np.dtype([("group", "i2"), ("family", "i1"), ("pair", "i2"), ("band", "i1"),
                         ("request", "i1"), ("guarded", "u1"), ("nominal", "u1"), ("stress", "u1")])
WEAK_ORDER = np.dtype([("group", "i2"), ("family", "i1"), ("pair", "i2"), ("band", "i1"),
                      ("first", "i2"), ("second", "i2"), ("guarded", "?"), ("stress", "?"),
                      ("scores", "f8", (2, 2)), ("lower", "f8", (2, 2)), ("upper", "f8", (2, 2))])


def _read_pool(root):
    records, levels, seen = [], [], set()
    for tranche in ("primary", "recovery"):
        attempts = root / f"{tranche}_attempts.jsonl"
        if not attempts.is_file():
            continue
        rows = {row["attempt_id"]: row for row in read_rows(attempts) if row["legal"]}
        with np.load(root / f"{tranche}_levels.npz", allow_pickle=False) as result:
            ids = result["ids"].tolist()
            if len(ids) != len(rows) or set(ids) != rows.keys():
                raise ValueError("Reduced teacher rows do not exhaust the legal, unique pool")
            for ident in ids:
                record = rows[ident]
                if record["physical_id"] in seen:
                    raise ValueError("Teacher child duplicated across interventions or tranches")
                seen.add(record["physical_id"])
                records.append(record)
            levels.append(result["levels"])
    return tuple(records), np.concatenate(levels)


def _positive(group, family, band, pairs, nominal, guarded, stress):
    bits = (1 << np.arange(nominal.shape[1], dtype=np.uint8))[None, :, None]
    yes, safe, stronger = ((match * bits).sum(axis=1, dtype=np.uint8) for match in (nominal, guarded, stress))
    request, index = np.nonzero(yes)
    rows = np.empty(len(index), dtype=WEAK_POSITIVE)
    rows["group"], rows["family"], rows["band"] = group, family, band
    rows["request"], rows["pair"] = request, pairs[index]
    rows["guarded"], rows["nominal"], rows["stress"] = (mask[request, index] for mask in (safe, yes, stronger))
    return rows


def _ordered(group, family, band, pairs, indices, first, second, scores, lower, upper, stress_lo, stress_up, use):
    hold = np.stack([interval_outcomes(np.zeros(bounds.shape[0]), 0, bounds)[1]
                     for _, bounds in (lattice_bounds(family, band, request) for request in range(2))])
    first, second = np.r_[first, second], np.r_[second, first]
    applicable = use[first] & use[second]
    nominal = qualified_order(scores, scores, hold, first, second) & applicable
    guarded = qualified_order(lower, upper, hold, first, second) & applicable
    stress = qualified_order(stress_lo, stress_up, hold, first, second) & applicable
    which, windows = np.nonzero(nominal)
    a, b = first[which], second[which]
    rows = np.empty(len(which), dtype=WEAK_ORDER)
    rows["group"], rows["family"], rows["band"] = group, family, band
    rows["pair"], rows["first"], rows["second"] = pairs[windows], indices[a], indices[b]
    rows["guarded"], rows["stress"] = guarded[which, windows], stress[which, windows]
    for name, value in (("scores", scores), ("lower", lower), ("upper", upper)):
        rows[name][:, :, 0] = value[:, a, windows].T
        rows[name][:, :, 1] = value[:, b, windows].T
    return rows


def build_weak(r9, output):
    t0 = perf_counter()
    r9, output = Path(r9), Path(output)
    inventory = json.loads((r9 / "bank/inventory.json").read_text())
    _, sources, _, _, _, _ = load_authority(inventory["authority"])
    with np.load(output / "teacher_margins.npz", allow_pickle=False) as risk:
        radii = lattice_radii(risk["radii"])
        source_keys = risk["source_ids"].tolist()
    with np.load(output / "teacher_source_levels.npz", allow_pickle=False) as teacher:
        if source_keys != teacher["ids"].tolist() or source_keys != [source["source_id"] for source in sources]:
            raise ValueError("Teacher row, margin and physical source provenance differ")
        original = teacher["levels"]
    children, child_levels = _read_pool(output / "teacher")
    grouped = defaultdict(list)
    for index, record in enumerate(children):
        src = record["source_index"]
        if sources[src]["source_id"] != record["source_id"]:
            raise ValueError("Teacher child has an unauthorized source identity")
        grouped[src, record["kind"], record["tranche"]].append(index)
    caps, positive, ordered = [], [], []
    strata, reached = defaultdict(Counter), defaultdict(set)
    eligible_sources, pairings = set(), {}
    for group, ((src, kind, tranche), indices_list) in enumerate(grouped.items()):
        indices = np.asarray(indices_list, dtype=np.intp)
        caps.append(dict(source=src, kind=kind, tranche=tranche, children=indices_list))
        poses = training_window_pairs(sources[src], src)
        if not len(poses):
            continue
        changes = lattice_values(child_levels[indices] - original[src], poses)
        support = np.isfinite(changes[..., :4]).all(axis=-1)
        edits = [teacher_edit(sources[src], children[index])[1] for index in indices]
        first, second = common_actions(sources[src], edits)
        policy_name = f"{tranche}/{kind}"
        ledger = strata[policy_name]
        ledger["teacher_children"] += len(indices)
        ledger["known_common_child_supports"] += int(support.sum())
        ledger["unknown_common_child_supports"] += int(support.size - support.sum())
        finite = np.isfinite(changes) & np.isfinite(radii[src]) & support[..., None]
        ledger["row_sign_only_or_stronger"] += int((finite & (abs(changes) > radii[src])).sum())
        ledger["unknown_quantity_or_margin"] += int((~finite).sum())
        families = range(8, len(FAMILIES)) if tranche == "recovery" else range(len(FAMILIES))
        for family in families:
            for band in range(len(BANDS)):
                if tranche == "recovery" and band == 0:
                    continue
                results = [[], [], []]
                for request in range(2):
                    columns, bounds = lattice_bounds(family, band, request)
                    items = changes[..., columns]
                    for column, multiple in enumerate((0., 1., 1.5)):
                        radius = 0. if not multiple else multiple * radii[src, list(columns)]
                        results[column].append(interval_outcomes(items, radius, bounds))
                nominal, guarded, stress = [np.stack([part[0] for part in result]) & support for result in results]
                if nominal.any():
                    positive.append(_positive(group, family, band, poses, nominal, guarded, stress))
                for name, hits in (("nominal", nominal), ("guarded", guarded), ("radius_1_5", stress)):
                    ledger[f"{name}_compatible"] += int(hits.sum())
                    if hits.any():
                        reached[policy_name, f"{name}_compatible"].add(src)
                if len(first):
                    midpoint = np.stack([part[1] for part in results[0]])
                    minimum, maximum = [np.stack([part[k] for part in results[1]]) for k in (1, 2)]
                    stress_min, stress_max = [np.stack([part[k] for part in results[2]]) for k in (1, 2)]
                    comparisons = _ordered(group, family, band, poses, indices, first, second, midpoint, minimum,
                                            maximum, stress_min, stress_max, support)
                    if len(comparisons):
                        ordered.append(comparisons)
                    ledger["nominal_order"] += len(comparisons)
                    ledger["guarded_order"] += int(comparisons["guarded"].sum())
                    ledger["radius_1_5_order"] += int(comparisons["stress"].sum())
                    if comparisons["guarded"].any():
                        reached[policy_name, "guarded_order"].add(src)
                    if comparisons["stress"].any():
                        reached[policy_name, "radius_1_5_order"].add(src)
                if guarded.any():
                    kept = np.flatnonzero(guarded.any(axis=(0, 2)))
                    for child in indices[kept]:
                        pairings[int(child)] = src
    positive = np.concatenate(positive) if positive else np.empty(0, dtype=WEAK_POSITIVE)
    ordered = np.concatenate(ordered) if ordered else np.empty(0, dtype=WEAK_ORDER)
    for (kind, label), sources_for_label in reached.items():
        strata[kind][f"{label}_sources"] = len(sources_for_label)
        if label in ("guarded_compatible", "guarded_order"):
            eligible_sources.update(sources_for_label)
    with (output / "weak_labels.npz").open("wb") as stream:
        np.savez(stream, positive=positive, ordered=ordered)
    write_json(output / "weak_groups.json", caps)
    report = dict(children=len(children), strata=strata, kind_order=TEACHER_CLASSES,
                  sources_with_guarded_examples=len(eligible_sources),
                  sources_with_guarded_compatible_children=len(set(pairings.values())),
                  unique_guarded_compatible_children=len(pairings), recovery_needed=len(eligible_sources) < 35,
                  present_tranches=sorted({child["tranche"] for child in children}),
                  nominal_positive_groups=int(len(positive)), guarded_positive_groups=int(np.count_nonzero(positive["guarded"])),
                  nominal_order_records=int(len(ordered)), guarded_order_records=int(ordered["guarded"].sum()),
                  seconds=perf_counter() - t0)
    write_json(output / "weak_summary.json", report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_weak(args.r9, args.output), indent=2))


if __name__ == "__main__":
    main()
