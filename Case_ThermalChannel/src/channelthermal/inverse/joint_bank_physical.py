"""Rebuild Round 10 positive and ordered supervision on the authorized physical graph."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import json

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import condition_values, passes

from .inventory_bank import physical_key, write_json, write_rows
from .inventory_geometry import POWER_ATOL, RANGE, separation
from .joint_bank_labels import (FAMILIES, JUNCTIONS, MARGIN_NAMES, interval_outcomes, lattice_bounds, lattice_condition,
                                lattice_values, monitor_errors, qualified_order, source_radii)
from .joint_bank_teacher import SEED, _batch_file, owner, window_levels
from .spatial_bank import _read_frozen, load_authority, read_native_train, replay_edit, replay_source
from .spatial_feedback import residual
from .spatial_response_pairs import _window_pool
from .spatial_templates import BANDS


LATTICE_BAND = BANDS.index((.5, 1.5))
POSITIVE_DTYPE = np.dtype([("source", "i2"), ("family", "i1"), ("pair", "i2"), ("band", "i1"),
                           ("request", "i1"), ("answers", "u8")])
COMPARISON_DTYPE = np.dtype([("source", "i2"), ("family", "i1"), ("pair", "i2"), ("band", "i1"),
                             ("strict", "?"), ("first", "i2"), ("second", "i2"), ("scores", "f8", (2, 2))])


def common_actions(source, edges):
    """Use common incumbent identities and activity, without solving survivor assignment again."""
    count = len(source["members"])
    aligned = []
    for edit in edges:
        if (edit["final_count"] != count or edit["birth_ids"] or edit["mechanism"] == "hold"
                or set(edit["survivor_map"]) != set(range(count))):
            aligned.append(None)
        else:
            order = np.asarray(edit["survivor_map"], dtype=np.intp)
            aligned.append(np.asarray(edit["members"])[order] / RANGE)
    left, right = np.triu_indices(len(edges), k=1)
    result = np.asarray([
        aligned[a] is not None and aligned[b] is not None
        and edges[a]["active_axes"] == edges[b]["active_axes"]
        and np.linalg.norm(aligned[a] - aligned[b]) > 1e-8
        for a, b in zip(left, right, strict=True)
    ], dtype=bool)
    return left[result], right[result]


def _positive_rows(source, family, band, hit):
    bits = np.uint64(1) << np.arange(hit.shape[1], dtype=np.uint64)
    answers = (hit * bits[None, :, None]).sum(axis=1, dtype=np.uint64)
    request, site_pair = np.nonzero(answers)
    records = np.empty(len(site_pair), dtype=POSITIVE_DTYPE)
    records["source"], records["family"], records["band"] = source, family, band
    records["request"], records["pair"], records["answers"] = request, site_pair, answers[request, site_pair]
    return records


def _order_rows(source, family, band, edges, first, second, hit, scores, use, rng):
    # One deterministic random witness per question and category. The physical
    # score matrix follows its actual request polarity, whichever action wins.
    both_ways = np.concatenate((first, second)), np.concatenate((second, first))
    first, second = both_ways
    hold = np.stack([interval_outcomes(np.zeros(bounds.shape[0]), 0, bounds)[1]
                     for _, bounds in (lattice_bounds(family, band, request) for request in range(2))])
    qualified = qualified_order(scores, scores, hold, first, second) & use[first] & use[second]
    strict = hit[0, first] & hit[1, second] & ~hit[0, second] & ~hit[1, first]
    order = rng.permutation(len(first))
    records = []
    for category in (False, True):
        available = qualified & (strict == category)
        if not available.any():
            continue
        site_pair = np.flatnonzero(available.any(axis=0))
        chosen = order[available[order, :][:, site_pair].argmax(axis=0)]
        a, b = first[chosen], second[chosen]
        output = np.empty(len(site_pair), dtype=COMPARISON_DTYPE)
        output["source"], output["family"], output["band"], output["strict"] = source, family, band, category
        output["pair"], output["first"], output["second"] = site_pair, edges[a], edges[b]
        output["scores"][:, :, 0] = scores[:, a, site_pair].T
        output["scores"][:, :, 1] = scores[:, b, site_pair].T
        records.append(output)
    return records, qualified


def _physical_lattice(sources, edits, begin, end, outgoing, physical, public):
    windows, left, right, excluded = _window_pool()
    if len(windows) != 50 or len(left) != 1200 or excluded:
        raise ValueError("Round 10 physical supervision requires the exact permitted window lattice")
    source_pairs = np.arange(len(left))
    count = np.asarray([len(source["members"]) for source in sources])
    positives, comparisons = [], []
    overlap, comparator = defaultdict(Counter), defaultdict(Counter)
    positive_edges = set()
    for index, edge_indices in outgoing.items():
        edges = np.asarray(edge_indices)
        if len(edges) > 64:
            raise ValueError("Answer-bit inventory is too small for the authorized graph")
        difference = lattice_values(physical[end[edges]] - physical[index], source_pairs)
        supported = np.isfinite(difference[..., :4]).all(axis=-1)
        supported &= np.isfinite(lattice_values(public[index], source_pairs)[..., :4]).all(axis=-1)
        nonhold = begin[edges] != end[edges]
        same_count = count[index] == count[end[edges]]
        same_left, same_right = np.triu_indices(len(edges), k=1)
        use_same = supported & (nonhold & same_count)[:, None]
        first, second = common_actions(sources[index], [edits[edge] for edge in edges])
        for family, name in enumerate(FAMILIES):
            for band in range(len(BANDS)):
                hit, scores = [], []
                for request in range(2):
                    columns, bounds = lattice_bounds(family, band, request)
                    passed, violation, _ = interval_outcomes(difference[..., columns], 0, bounds)
                    hit.append(passed & supported)
                    scores.append(violation)
                hit, scores = np.stack(hit), np.stack(scores)
                answer_rows = _positive_rows(index, family, band, hit)
                if len(answer_rows):
                    positives.append(answer_rows)
                    positive_edges.update(edges[np.any(hit, axis=(0, 2))].tolist())
                if len(first):
                    rng = np.random.default_rng([SEED, index, family, band])
                    labels, qualified = _order_rows(index, family, band, edges, first, second, hit, scores,
                                                    supported, rng)
                    comparisons.extend(labels)
                    if band == LATTICE_BAND:
                        comparator[name]["aligned_order_questions"] += int(qualified.any(axis=0).sum())
                        comparator[name]["aligned_order_sources"] += int(qualified.any())
                        comparator[name]["aligned_order_candidates"] += int(qualified.sum())
                if band != LATTICE_BAND:
                    continue
                use = supported & nonhold[:, None]
                present = hit & use
                both = present.any(axis=1).all(axis=0)
                strict = both & ~present.all(axis=0).any(axis=0)
                equal_count = strict & (present & same_count[None, :, None]).any(axis=1).all(axis=0)
                overlap[name].update(source_window_pairs=int(use.any(axis=0).sum()),
                                     at_least_one_request=int(present.any(axis=(0, 1)).sum()),
                                     both_requests=int(both.sum()), disjoint=int(strict.sum()),
                                     disjoint_same_count=int(equal_count.sum()),
                                     disjoint_same_count_sources=int(equal_count.any()))
                # Keep comparable planning counts before the additional aligned-record rule.
                raw_score = scores[:, same_left] - scores[:, same_right]
                reversed_score = ((raw_score[0] >= .25) & (raw_score[1] <= -.25)) | (
                    (raw_score[0] <= -.25) & (raw_score[1] >= .25))
                reversed_score &= use_same[same_left] & use_same[same_right]
                improves = reversed_score & (np.minimum(scores[:, same_left], scores[:, same_right]) < .5).all(axis=0)
                comparator[name].update(raw_reversed_questions=int(reversed_score.any(0).sum()),
                                        improve_hold_questions=int(improves.any(0).sum()),
                                        improve_hold_sources=int(improves.any()),
                                        improve_missing_complete=int((improves.any(0) & ~both).sum()))
    return (np.concatenate(positives), np.concatenate(comparisons), overlap, comparator, positive_edges)


def _feedback(sources, edits, begin, end, outgoing, scales, fields, masks, frozen, frozen_masks):
    """Reissue the goals after actual frozen observations and join local real outgoing answers."""
    windows, a, b, _ = _window_pool()
    valid = np.logical_and.reduce([(masks & frozen_masks)[:, windows, factor].all(axis=-1)
                                   for factor in (0, 1, 2, 4)])
    records, counts = [], Counter()
    for incoming in np.flatnonzero(begin != end):
        original, current = int(begin[incoming]), int(end[incoming])
        try:
            policy = replay_source(sources[original], edits[incoming], sources[current])
        except ValueError:
            counts["incoming_envelope"] += 1
            continue
        ids = tuple(edge for edge in outgoing[current] if replay_edit(policy, edits[edge]) is not None)
        if not ids:
            counts["no_legal_outgoing_edge"] += 1
            continue
        children = end[list(ids)]
        clear = valid[original] & valid[current]
        pairs = np.flatnonzero(clear[a] & clear[b])
        if not len(pairs):
            counts["no_common_clear_window_pair"] += 1
            continue
        rng = np.random.default_rng([SEED, int(incoming), 26])
        for family, pair in zip(rng.choice(tuple(sorted(JUNCTIONS)), 8), rng.permutation(pairs)[:8]):
            band, request = LATTICE_BAND, int(rng.integers(2))
            goal = lattice_condition(scales, int(family), int(pair), band, request)
            public_change = condition_values(goal, frozen[current], frozen_masks[current], initial=frozen[original],
                                             initial_valid=frozen_masks[original])
            counts["requested"] += 1
            if not np.isfinite(public_change).all():
                counts["missing_current_full_packet"] += 1
                continue
            if passes(goal, public_change):
                counts["already_met_frozen_observation"] += 1
                continue
            step = residual(goal, frozen[original], frozen[current])
            local = condition_values(step, fields[children], masks[children], initial=fields[current],
                                     initial_valid=masks[current])
            total = condition_values(goal, fields[children], masks[children], initial=fields[original],
                                     initial_valid=masks[original])
            good = passes(step, local) & np.isfinite(total).all(axis=-1)
            if not good.any():
                counts["no_local_measured_answer"] += 1
                continue
            cumulative = passes(goal, total)
            answers = np.flatnonzero(good)
            records.append(dict(source=current, original=original, incoming=int(incoming), family=int(family),
                                pair=int(pair), band=band, request=request, frozen_change=public_change.tolist(),
                                step_bounds=[(row.low, row.high, row.low_closed, row.high_closed) for row in step.rows],
                                answers=[ids[pos] for pos in answers], local_change=local[answers].tolist(),
                                cumulative_change=total[answers].tolist(), cumulative_pass=cumulative[answers].tolist()))
            counts["accepted"] += 1
            counts["accepted_with_cumulative_answer"] += bool(np.any(cumulative & good))
    return records, dict(counts)


def build_physical(r9, output):
    t0 = perf_counter()
    r9, output = Path(r9), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((r9 / "bank/inventory.json").read_text())
    scales = json.loads((r9 / "bank/scales.json").read_text())
    membership, sources, edits, begin, end, outgoing = load_authority(inventory["authority"])
    fields, masks, parity = read_native_train(membership, sources, begin, end)
    frozen, frozen_masks, teacher = _read_frozen(r9 / "capture", sources)
    if teacher != inventory["frozen_reader"]:
        raise ValueError("Teacher pilot does not use the saved Round 9 observer")
    pilot, observations = monitor_errors(sources, begin, end, fields, masks, frozen, frozen_masks, scales)
    radii, evidence = source_radii(sources, observations)
    pooled = {name: float(np.nanquantile(observations[-1][name], .90)) for name in MARGIN_NAMES}
    write_json(output / "teacher_margins.json", dict(**pilot, pooled_q90=pooled, teacher=teacher,
                                                    source_excluded="unordered source centers at either physical endpoint",
                                                    admissible_geometry_count=12))
    with (output / "teacher_margins.npz").open("wb") as stream:
        np.savez(stream, source_ids=[source["source_id"] for source in sources], radii=radii, support_count=evidence,
                 quantities=MARGIN_NAMES)
    public = window_levels(frozen, frozen_masks, scales)
    _batch_file(output / "teacher_source_levels.npz", [source["source_id"] for source in sources], public)
    print(f"Replayed 35-source teacher pilot and exact archive in {perf_counter() - t0:.1f}s", flush=True)
    physical = window_levels(fields, masks, scales)
    positive, ordered, overlap, order_counts, positive_edges = _physical_lattice(
        sources, edits, begin, end, outgoing, physical, public,
    )
    with (output / "physical_lattice.npz").open("wb") as stream:
        np.savez(stream, positive=positive, ordered=ordered, begin=begin, end=end)
    print(f"Rejoined {len(positive)} positive questions and {len(ordered)} directional comparisons in "
          f"{perf_counter() - t0:.1f}s", flush=True)
    feedback, feedback_counts = _feedback(sources, edits, begin, end, outgoing, scales, fields, masks, frozen, frozen_masks)
    write_rows(output / "physical_feedback.jsonl", feedback)
    nonhold = begin != end
    count = np.array([len(source["members"]) for source in sources])
    equal_count = (count[begin] == count[end]) & nonhold
    heat = np.array([np.asarray(source["members"])[:, 2].sum() for source in sources])
    geo = np.asarray([separation(sources[a]["members"], sources[b]["members"])["spatial"]
                      for a, b in zip(begin, end, strict=True)])
    report = dict(sources=len(sources), geometry_owners=len({owner(source) for source in sources}),
                  inherited_owner_labels=len({physical_key(s["reynolds"], s["members"])[1] for s in sources}),
                  directed_physical_changes=int(nonhold.sum()), exact_holds=int((~nonhold).sum()),
                  hold_only_sources=sum(len(edges) == 1 for edges in outgoing.values()),
                  same_count_changes=int(equal_count.sum()), count_changes=int((nonhold & ~equal_count).sum()),
                  exact_fixed_total_nonholds=int((nonhold & (np.abs(heat[end] - heat[begin]) <= POWER_ATOL)).sum()),
                  same_count_spatial_over_0_10=int((equal_count & (geo > .10)).sum()),
                  same_count_total_within_1_percent=int((equal_count & (np.abs(heat[end] - heat[begin]) <= .01 * heat[begin])).sum()),
                  native_measure_parity=parity, fit_positive_questions=len(positive),
                  physical_edits_in_new_positive_questions=len(positive_edges),
                  comparisons=len(ordered), strict_comparisons=int(ordered["strict"].sum()),
                  aligned_order_sources=len(set(ordered["source"])),
                  fixed_band_rollup=overlap, order_rollup=order_counts, feedback=feedback_counts,
                  feedback_sources=len({row["source"] for row in feedback}),
                  frozen_source_capture=str((r9 / "capture").resolve()), archive=inventory["authority"],
                  teacher=teacher, seconds=perf_counter() - t0)
    write_json(output / "physical_join.json", report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_physical(args.r9, args.output), indent=2))


if __name__ == "__main__":
    main()
