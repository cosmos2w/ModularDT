"""Summarize matched Thermal response services from completed physical-read receipts."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from .local_assembly_assessment import design_distance, nearest_factual
from .response_service_accounting import (
    BALANCED,
    HISTORICAL_CONTROLS,
    draws,
    historical_attempts,
    index_services,
    initial_measurement,
    pay_attempts,
    prefix_audit,
)
from .transport_metrics import _cluster_intervals, _diversity, _flips, _joint_counterparts, _pairs_summary, _summary

TREATMENTS = ("Field_Response", "Read_Mass_Response", "Aligned_Member_Response")
EXTRA_QUERIES = ("Eight_Query_Stability", "Eight_Query_Covariance", "Public_Query_Covariance")


def _label(treatment, seed, method):
    return f"{treatment}/seed_{seed}/{method}"


def _specs(panels):
    magnitude = [key for pair in panels.magnitude_pairs for key in (pair["near"], pair["far"])]
    reserved = [key for pair in panels.reserved_pairs for key in (pair["near"], pair["far"])]
    return {
        "magnitude": ("magnitude", magnitude, panels.magnitude_pairs, ("near", "far")),
        "broad": ("broad", panels.broad_ids, panels.pairs, ("low", "high")),
        "broad_primary": ("broad", panels.primary_ids, (), ()),
        "joint": ("joint", panels.joint_ids, (), ()),
        "reserved": ("reserved", reserved, panels.reserved_pairs, ("near", "far")),
    }


def _series(index, spec, count):
    family, keys, _, _ = spec
    return {key: draws(index, family, key, count) for key in keys}


def _fork_series(primary, second, spec):
    family, keys, _, _ = spec
    return {key: [primary.get((family, key, 0, None)), second.get((family, key, 1, None))] for key in keys}


def _measurement(row):
    return (row or {}).get("measurement") or {}


def _failure(row):
    return row.get("failure") or (row.get("repair") or {}).get("failure")


def _observed_states(row):
    if row["method"] == "repair":
        return [state for attempt in (*row["prefix"], row.get("repair") or {}) for state in attempt.get("states", ())]
    return row.get("states", ())


def _usable_terminal(row):
    return bool(
        row and row.get("terminal_members") is not None and not _failure(row) and _measurement(row).get("measurable")
    )


def _source(row):
    return ((row or {}).get("start") or {}).get("members")


def _side_value(measurement):
    return (measurement.get("terms") or [{}])[0].get("value")


def _pick(rows):
    if hit := next((row for row in rows if row["success"]), None):
        return hit
    measured = [row for row in rows if _measurement(row).get("worst_normalized_miss") is not None]
    return (
        min(measured, key=lambda row: _measurement(row)["worst_normalized_miss"])
        if measured
        else next(iter(rows), None)
    )


def _hold(row):
    states = row.get("states") or []
    root = states[0] if states else {}
    measurement = root.get("measurement")
    return {
        "method": "hold",
        "start": row.get("start"),
        "states": states[:1],
        "draw": row["draw"],
        "measurement": measurement,
        "success": bool(measurement and measurement["success"]),
        "terminal_members": root.get("members"),
        "calls": root.get("calls", 0),
        "seconds": root.get("seconds", row["seconds"]),
        "failure": None if root else row.get("failure"),
    }


def _step_details(row, request):
    if row["method"] == "repair":
        row = row.get("repair") or {}
    steps = []
    for stage, action in enumerate(row.get("actions", ())):
        audit, outcome = action.get("audit", {}), action.get("outcome", {})
        before = audit.get("before", {}).get("terms", ())
        terms = []
        for index, (term, old, measured, predicted) in enumerate(
            zip(
                request.terms,
                before,
                outcome.get("actual_change", ()),
                outcome.get("predicted_change", ()),
            )
        ):
            scale = old["scale"]
            cut = 0.01 * scale
            actual_sign = None if measured is None else int(np.sign(measured)) if abs(measured) > cut else 0
            predicted_sign = None if predicted is None else int(np.sign(predicted)) if abs(predicted) > cut else 0
            terms.append(
                {
                    "index": index,
                    "channel": term.channel,
                    "actual_change": measured,
                    "predicted_change": predicted,
                    "prior_value": old.get("value"),
                    "fit_scale": scale,
                    "sign_dead_zone": cut,
                    "actual_sign": actual_sign,
                    "predicted_sign": predicted_sign,
                }
            )
        optional = audit.get("auxiliary", {})
        aux_outcome = action.get("auxiliary", {})
        motion = audit.get("accepted_normalized_motion")
        steps.append(
            {
                "stage": stage,
                "status": action.get("status"),
                "radius": action.get("radius"),
                "terms": terms,
                "predicted_gain": outcome.get("predicted_gain", audit.get("accepted_predicted_gain")),
                "realized_gain": outcome.get("realized_gain"),
                "absolute_scaled_response_error": outcome.get("scaled_response_error"),
                "predicted_gain_exceeds_error": outcome.get("predicted_gain_exceeds_error"),
                "newly_violated_rows": outcome.get("newly_violated_rows", []),
                "power_motion": None if motion is None else any(abs(member[2]) > 1e-9 for member in motion),
                "solves": audit.get("solves", 0),
                "mode_response_leakage": audit.get("mode", {}).get("solve", {}).get("scaled_response_leakage"),
                "scaled_decode_correction": audit.get("scaled_prediction_correction"),
                "unchanged_by_optional_queries": optional.get("unchanged_motion"),
                "optional_query_cell_ids": optional.get("selected_cell_ids", []),
                "vanished_optional_cells": aux_outcome.get("vanished_cell_ids", []),
                "common_optional_rows": aux_outcome.get("common_rows", 0),
                "optional_scaled_rmse": aux_outcome.get("weighted_scaled_response_rmse"),
                "decision_seconds": action.get("decision_seconds"),
            }
        )
    return steps


def _source_groups(panels, keys, pairs, sides):
    """Resample linked owners together, retaining each owner's own weighting unit."""
    paired = {pair[side]: pair for pair in pairs for side in sides}
    owners = {}
    parents = {}
    seeds = {}

    def root(group):
        while group in parents:
            group = parents[group]
        return group

    for key in keys:
        meta = panels.metadata[key]
        groups = meta.get("held_groups") or paired.get(key, {}).get("held_groups")
        owners[key] = tuple(groups or (meta.get("geometry_group") or f"public_request_{key}",))
        seed = panels.requests[key].seed
        first = seeds.setdefault(seed, owners[key][0])
        linked = sorted({root(group) for group in (*owners[key], first, *paired.get(key, {}).get("held_groups", ()))})
        for group in linked[1:]:
            parents[group] = linked[0]
    return {key: (root(groups[0]), groups) for key, groups in owners.items()}


def _view(panels, spec, sequences, *, share_root=False):
    _family, keys, pairs, sides = spec
    groups = _source_groups(panels, keys, pairs, sides)
    details = {}
    for key in keys:
        sequence = sequences[key]
        rows = [row for row in sequence if row is not None]
        chosen = _pick(rows)
        measured = _measurement(chosen)
        initial = initial_measurement(sequence[0]) if sequence else None
        if initial is not None and not initial.get("measurable"):
            initial = None
        meta = panels.metadata[key]
        _, whole = pay_attempts(sequence, share_root=share_root)
        _, early = pay_attempts(sequence, share_root=share_root, stop_on_pass=True)
        terms = measured.get("terms", [])
        details[key] = {
            "unit_id": key,
            "cluster": groups[key][0],
            "held_groups": groups[key][1],
            "stencil": meta.get("stencil"),
            "fit_stratum": "has_fit_answer" if meta.get("fit_answers") else "no_fit_answer",
            "scheduled_attempts": len(sequence),
            "recorded_attempts": len(rows),
            "complete": len(rows) == len(sequence),
            "passed": bool(chosen and chosen["success"]),
            "measurable": bool(measured.get("measurable")),
            "missing_support": (
                bool(chosen) and not measured.get("measurable") and bool(chosen.get("states") or measured)
            ),
            "missing_operation_terms": sum(term.get("value") is None for term in terms)
            if terms
            else (len(panels.requests[key].request.terms) if chosen else 0),
            "worst_normalized_miss": measured.get("worst_normalized_miss"),
            "terms": terms,
            "initial_pass": None if initial is None else bool(initial["success"]),
            "initial_value": _side_value(initial or {}),
            "selected_draw": (chosen or {}).get("draw"),
            "failed_attempts": sum(bool(_failure(row)) for row in rows),
            "source_failures": sum(bool((row.get("start") or {}).get("failure")) for row in rows),
            "geometrically_accepted_observations": sum(
                state.get("members") is not None
                for index, row in enumerate(rows)
                for state in _observed_states(row)[1 if share_root and index else 0:]
            ),
            "valid_terminal_layouts": sum(row.get("terminal_members") is not None for row in rows),
            "native_calls": whole["reads"],
            "scoring_attempts": whole["reads"],
            "seconds": whole["seconds"],
            "standalone_timing": whole["standalone_timing"],
            "early_stop": early,
            "source_restored": ((chosen or {}).get("start") or {}).get("status") == "repaired",
            "source_members": _source(chosen),
            "terminal_members": (chosen or {}).get("terminal_members"),
            "steps": [] if chosen is None else _step_details(chosen, panels.requests[key].request),
        }
    summary = _summary(list(details.values()))
    summary.update(
        {
            "source_failures": sum(row["source_failures"] for row in details.values()),
            "missing_operation_terms": sum(row["missing_operation_terms"] for row in details.values()),
            "geometrically_accepted_observations": sum(
                row["geometrically_accepted_observations"] for row in details.values()
            ),
            "valid_terminal_layouts": sum(row["valid_terminal_layouts"] for row in details.values()),
            "persistent_misses": sum(row["initial_pass"] is False and not row["passed"] for row in details.values()),
            "worst_measurable_normalized_miss": max(
                (row["worst_normalized_miss"] for row in details.values() if row["worst_normalized_miss"] is not None),
                default=None,
            ),
            "boundary_margins": _margins(panels, details),
            "selected_steps": _step_summary(details),
        }
    )
    if pairs:
        # Pair-only contrasts exclude links through directions outside this subset.
        pair_groups = _source_groups(panels, [pair[side] for pair in pairs for side in sides], pairs, sides)
        pairs = [dict(pair, cluster=pair_groups[pair[sides[0]]][0]) for pair in pairs]
        paired = _pairs_summary(panels, details, pairs, sides)
        for pair, row in zip(pairs, paired["details"], strict=True):
            left, right = (details[pair[side]] for side in sides)
            scores = [row[side] for side in sides]
            scales = [((item["terms"] or [{}])[0].get("scale")) for item in (left, right)]
            both = all(scale and score["value"] is not None for scale, score in zip(scales, scores))
            correct = sum(score["distance"] / scale for scale, score in zip(scales, scores)) if both else None
            swapped = (
                sum(score["distance_to_other_interval"] / scale for scale, score in zip(scales, scores))
                if both
                else None
            )
            source_distance = design_distance(left["source_members"], right["source_members"])
            row.update(
                {
                    "correct_scaled_gap": correct,
                    "swapped_scaled_gap": swapped,
                    "swapped_minus_correct_scaled_gap": swapped - correct if both else None,
                    "same_source": None if source_distance is None else source_distance["state_exact"],
                    "terminal_layout_difference": design_distance(left["terminal_members"], right["terminal_members"]),
                }
            )
            for side, detail in zip(sides, (left, right)):
                start_value = detail["initial_value"]
                row[side]["source_value"] = start_value
                value = row[side]["value"]
                row[side]["operation_change"] = None if start_value is None or value is None else value - start_value
        summary["pairs"] = paired
    return summary


def _margins(panels, details):
    margins = defaultdict(list)
    for key, detail in details.items():
        if detail["passed"]:
            for term, score in zip(panels.requests[key].request.terms, detail["terms"]):
                if score.get("margin") is not None:
                    margins[term.channel].append((abs(score["margin"]), score.get("scale")))
    return {
        channel: {
            "measured": len(values),
            "minimum_native_margin": min(margin for margin, _ in values),
            "median_native_margin": float(np.median([margin for margin, _ in values])),
            "within_one_percent_fit_iqr": sum(bool(scale and margin <= 0.01 * scale) for margin, scale in values),
        }
        for channel, values in margins.items()
    }


def _step_summary(details):
    steps = [step for row in details.values() for step in row["steps"]]
    measured = [step for step in steps if step["realized_gain"] is not None]
    channels = defaultdict(list)
    for step in measured:
        for term in step["terms"]:
            if term["actual_sign"] is not None and term["predicted_sign"] is not None:
                channels[term["channel"]].append(term)
    signs = {}
    for channel, terms in channels.items():
        totals = {sign: sum(term["actual_sign"] == sign for term in terms) for sign in (-1, 0, 1)}
        correct = {
            sign: sum(term["actual_sign"] == term["predicted_sign"] == sign for term in terms) for sign in (-1, 0, 1)
        }
        signs[channel] = {
            "negative": totals[-1],
            "positive": totals[1],
            "neutral": totals[0],
            "negative_correct": correct[-1],
            "positive_correct": correct[1],
            "neutral_correct": correct[0],
            "balanced_sign_accuracy": (correct[-1] / totals[-1] + correct[1] / totals[1]) / 2
            if totals[-1] and totals[1]
            else None,
            "native_mae": mean(abs(term["actual_change"] - term["predicted_change"]) for term in terms),
        }
    return {
        "status_counts": dict(Counter(step["status"] for step in steps)),
        "paid_moves_with_outcomes": len(measured),
        "mean_predicted_gain": mean(step["predicted_gain"] for step in measured) if measured else None,
        "mean_realized_gain": mean(step["realized_gain"] for step in measured) if measured else None,
        "mean_scaled_response_error": mean(step["absolute_scaled_response_error"] for step in measured)
        if measured
        else None,
        "positive_realized_gain": sum(step["realized_gain"] > 0 for step in measured),
        "power_motion_steps": sum(step["power_motion"] is True for step in steps),
        "predicted_gain_exceeds_error": sum(step["predicted_gain_exceeds_error"] is True for step in measured),
        "unchanged_by_optional_queries": sum(step["unchanged_by_optional_queries"] is True for step in steps),
        "selected_optional_cells": sum(len(step["optional_query_cell_ids"]) for step in steps),
        "vanished_optional_cells": sum(len(step["vanished_optional_cells"]) for step in steps),
        "solves": sum(step["solves"] for step in steps),
        "signs_by_channel": signs,
    }


def _ensemble(panels, data, sequences, *, share_root=False):
    details = []
    for key, sequence in sequences.items():
        rows, paid = pay_attempts(sequence, share_root=share_root)
        accepted = [
            {"row": row, "members": row["terminal_members"]}
            for row in rows
            if row["success"] and row.get("terminal_members") is not None
        ]
        distinct, qualifying, distances = _diversity(accepted)
        request = panels.requests[key].request
        fit_states = data.fit_by_condition.get((request.count, request.re), ()) if data is not None else ()
        designs = []
        for item in accepted:
            row, members = item["row"], item["members"]
            designs.append(
                {
                    "draw": row["draw"],
                    "source": design_distance(members, _source(row)),
                    "nearest_fit": nearest_factual(request, members, fit_states) if data is not None else None,
                }
            )
        source_only = bool(designs) and all(item["source"] and item["source"]["state_exact"] for item in designs)
        first_steps = [row["actions"][0] for row in rows if row.get("actions")]
        normalized_motion = [step.get("audit", {}).get("accepted_normalized_motion") for step in first_steps]
        mode_leakage = [
            step.get("audit", {}).get("mode", {}).get("solve", {}).get("scaled_response_leakage")
            for step in first_steps
        ]
        initial_outcomes = [step.get("outcome", {}).get("actual_change") for step in first_steps]
        exact = len(distinct["exact"])
        details.append(
            {
                "unit_id": key,
                "cluster": panels.metadata[key].get("geometry_group") or f"public_request_{key}",
                "scheduled": len(sequence),
                "complete": len(rows) == len(sequence),
                "passed": bool(accepted),
                "passing_draws": [item["row"]["draw"] for item in accepted],
                "distinct_draws": distinct,
                "qualifying_pairs": qualifying,
                "pair_distances": distances,
                "passing_designs": designs,
                "exact_copies": len(accepted) - exact,
                "all_success_from_initial_layout": source_only,
                "first_step_mode_response_leakage": mode_leakage,
                "first_step_realized_operation_changes": initial_outcomes,
                "first_step_same_normalized_motion_pairs": sum(
                    a == b for a, b in combinations(normalized_motion, 2) if a is not None and b is not None
                ),
                **paid,
            }
        )
    levels = ("exact", "1pct", "5pct")
    return {
        "requests": len(details),
        "complete_requests": sum(row["complete"] for row in details),
        "recorded_attempts": sum(row["completed_attempts"] for row in details),
        "any_success": sum(row["passed"] for row in details),
        "two_distinct_successes": {
            level: sum(row["qualifying_pairs"][level] > 0 for row in details) for level in levels
        },
        "distinct_successes": {level: sum(len(row["distinct_draws"][level]) for row in details) for level in levels},
        "exact_copies": sum(row["exact_copies"] for row in details),
        "all_success_from_initial_layout": sum(row["all_success_from_initial_layout"] for row in details),
        "reads": sum(row["reads"] for row in details),
        "seconds": sum(row["seconds"] for row in details),
        "details": details,
    }


def _matched_rows(candidate, reference):
    right = {row["unit_id"]: row for row in reference}
    return [
        {
            "unit_id": row["unit_id"],
            "cluster": row["cluster"],
            "held_groups": row.get("held_groups", ()),
            "candidate_passed": row["passed"],
            "reference_passed": right[row["unit_id"]]["passed"],
        }
        for row in candidate
        if row["complete"] and right.get(row["unit_id"], {}).get("complete")
    ]


def _comparison(candidate, reference):
    result = {}
    for panel in candidate.keys() & reference.keys():
        left, right = candidate[panel], reference[panel]
        if "details" not in left or "details" not in right:
            continue
        views = (
            (panel, left["details"], right["details"]),
            (f"{panel}_pairs", left.get("pairs", {}).get("details", []), right.get("pairs", {}).get("details", [])),
        )
        for name, first, second in views:
            if not first or not second:
                continue
            matched = _matched_rows(first, second)
            result[name] = {"scheduled_units": len(first), **_flips(matched), "intervals": _cluster_intervals(matched)}
            if name.endswith("_pairs"):
                comparable = {row["unit_id"] for row in matched}
                result[name]["candidate_one_sided"] = sum(
                    row["one_passed"] for row in first if row["unit_id"] in comparable
                )
                result[name]["reference_one_sided"] = sum(
                    row["one_passed"] for row in second if row["unit_id"] in comparable
                )
    return result


def _matched_deadlines(candidate, reference, pairs, *, sides=("near", "far"), share_root=False, alternatives=False):
    def distinct(receipt, returned):
        accepted = [
            {"row": row, "members": row["terminal_members"]}
            for row in returned
            if row["success"] and row.get("terminal_members") is not None
        ]
        kept, qualifying, _ = _diversity(accepted)
        receipt.update(distinct=len(kept["5pct"]), two_distinct=bool(qualifying["5pct"]))

    details = []
    for key, sequence in candidate.items():
        baseline = reference[key]
        if any(row is None for row in (*sequence, *baseline)):
            continue
        candidate_rows, paid = pay_attempts(sequence, share_root=share_root, stop_on_pass=not alternatives)
        reference_rows, full = pay_attempts(baseline, stop_on_pass=not alternatives)
        on_time_rows, deadline = pay_attempts(baseline, stop_on_pass=not alternatives, deadline=paid["seconds"])
        if alternatives:
            for receipt, returned in ((paid, candidate_rows), (full, reference_rows), (deadline, on_time_rows)):
                distinct(receipt, returned)
        details.append({"request_id": key, "candidate": paid, "reference": full, "reference_at_deadline": deadline})
    keyed = {row["request_id"]: row for row in details}
    selected_pairs = [(pair[sides[0]], pair[sides[1]]) for pair in pairs if all(pair[side] in keyed for side in sides)]
    outcomes = {}
    for name in ("candidate", "reference", "reference_at_deadline"):
        receipts = [row[name] for row in details]
        outcomes[name] = {
            "hits": sum(item["hit"] for item in receipts),
            "reads": sum(item["reads"] for item in receipts),
            "seconds": sum(item["seconds"] for item in receipts),
            "completed_attempts": sum(item["completed_attempts"] for item in receipts),
            "zero_completed_attempts": sum(not item["completed_attempts"] for item in receipts),
            "complete_pairs": sum(keyed[near][name]["hit"] and keyed[far][name]["hit"] for near, far in selected_pairs),
        }
        if alternatives:
            outcomes[name].update(
                distinct=sum(item["distinct"] for item in receipts),
                two_distinct=sum(item["two_distinct"] for item in receipts),
            )
    standalone = bool(details) and all(
        row["candidate"]["standalone_timing"] and row["reference"]["standalone_timing"] for row in details
    )
    saved_seconds = outcomes["reference"]["seconds"] - outcomes["candidate"]["seconds"]
    return {
        "matched_directions": len(details),
        "matched_pairs": len(selected_pairs),
        **outcomes,
        "details": details,
        "standalone_timing": standalone,
        "seconds_saved_per_direction": saved_seconds / len(details) if standalone else None,
    }


def _repair(panels, service, independent, historical):
    family, keys, pairs, _ = _specs(panels)["magnitude"]
    detail = []
    against_five, against_saved = [], []
    for key in keys:
        row = draws(service, family, key, 1)[0]
        fresh = draws(independent, family, key, 5)
        previous = draws(historical, family, key, 5)
        prefix = [] if row is None else row["prefix"]
        for draw in range(4):
            first = prefix[draw] if draw < len(prefix) else None
            against_five.append(((key, draw), first, fresh[draw]))
            against_saved.append(((key, draw), first, previous[draw]))
        if row is None or any(record is None for record in fresh):
            continue
        prefixed = any(part["success"] for part in prefix)
        base = any(part["success"] for part in fresh[:4])
        fifth = fresh[4]["success"]
        chosen = _pick(prefix)
        expected_selection = chosen.get("draw") if chosen and _measurement(chosen).get("measurable") else None
        repair = row.get("repair")
        detail.append(
            {
                "request_id": key,
                "prefix_hit": prefixed,
                "independent_prefix_hit": base,
                "fifth_only": not base and fifth,
                "repaired": not prefixed and row["success"],
                "candidate_passed": row["success"],
                "reference_passed": base or fifth,
                "abstained": not prefixed and repair is None,
                "failure": _failure(row),
                "fifth_verification_spent": row.get("fifth_verification_spent", bool(repair and repair.get("calls"))),
                "selected_draw": row.get("selected"),
                "expected_selected_draw": expected_selection,
                "selection_matches": len(prefix) == 4 and row.get("selected") == expected_selection,
                "kept_passing_prefix": not prefixed or row["success"] and row.get("repair") is None,
                "calls": row["calls"],
                "seconds": row["seconds"],
            }
        )
    live = prefix_audit(against_five)
    prior = prefix_audit(against_saved)
    profiles = {key: [service.get((family, key, 0, None))] for key in keys}
    outcomes = {row["request_id"]: row for row in detail}
    paired = []
    for pair in pairs:
        if pair["near"] in outcomes and pair["far"] in outcomes:
            near, far = (outcomes[pair[side]] for side in ("near", "far"))
            paired.append(
                {
                    "unit_id": f"{pair['near']}/{pair['far']}",
                    "cluster": pair["cluster"],
                    "held_groups": pair.get("held_groups", ()),
                    "candidate_passed": near["candidate_passed"] and far["candidate_passed"],
                    "reference_passed": near["reference_passed"] and far["reference_passed"],
                    "passed_prefix": near["prefix_hit"] and far["prefix_hit"],
                    "candidate_one_sided": near["candidate_passed"] != far["candidate_passed"],
                    "reference_one_sided": near["reference_passed"] != far["reference_passed"],
                }
            )
    return {
        "prefix_vs_matched_independent": live,
        "prefix_vs_saved_round4": prior,
        "matched_directions": len(detail),
        "preserved_prefix_hits": sum(row["prefix_hit"] for row in detail),
        "common_rescues": sum(row["repaired"] and row["fifth_only"] for row in detail),
        "newly_solved_directions": sum(row["repaired"] and not row["reference_passed"] for row in detail),
        "lost_to_independent_fifth": sum(row["fifth_only"] and not row["candidate_passed"] for row in detail),
        "prefix_selection_mismatches": sum(not row["selection_matches"] for row in detail),
        "lost_passing_prefix": sum(not row["kept_passing_prefix"] for row in detail),
        "abstentions": sum(row["abstained"] for row in detail),
        "fifth_verifications": sum(row["fifth_verification_spent"] for row in detail),
        "directions": detail,
        "pairs": {
            **_flips(paired),
            "intervals": _cluster_intervals(paired),
            "prefix_pairs": sum(row["passed_prefix"] for row in paired),
            "newly_solved_pairs": sum(row["candidate_passed"] and not row["passed_prefix"] for row in paired),
            "candidate_one_sided": sum(row["candidate_one_sided"] for row in paired),
            "reference_one_sided": sum(row["reference_one_sided"] for row in paired),
            "details": paired,
        },
        "deadlines": _matched_deadlines(profiles, _series(independent, (family, keys, pairs, ()), 5), pairs),
    }


def _joint(panels, primary, counterpart):
    adapted = {}
    source_checks = []
    compound_receipts = {}
    for key in panels.joint_ids:
        compound = primary.get(("joint", key, 0, None))
        compound_receipts[key] = compound
        usable_compound = _usable_terminal(compound)
        if usable_compound:
            adapted["joint", key, 0, None] = dict(
                compound,
                seed_entropy=tuple(compound.get("seed_entropy", panels.requests[key].seed)),
            )
        for public in panels.joint_counterparts(key):
            single = counterpart.get(("counterpart", public.request_id, 0, key))
            if single is None:
                continue
            usable_single = _usable_terminal(single)
            if usable_single:
                adapted["joint_single", public.request_id, 0, key] = dict(
                    single,
                    seed_entropy=tuple(single.get("seed_entropy", public.seed)),
                )
            distance = design_distance(_source(compound), _source(single))
            source_checks.append(
                {
                    "joint": key,
                    "counterpart": public.request_id,
                    "same_source": None if distance is None else distance["state_exact"],
                    "same_mode": None if compound is None else compound.get("mode") == single.get("mode"),
                    "compound_terminal_measurable": usable_compound,
                    "counterpart_terminal_measurable": usable_single,
                }
            )
    result = _joint_counterparts(panels, adapted)
    for detail in result["details"]:
        receipt = compound_receipts[detail["unit_id"]]
        detail["terminal_measurable"] = detail["recorded"]
        detail["recorded"] = receipt is not None
        detail["failure"] = None if receipt is None else _failure(receipt)
    return dict(result, source_checks=source_checks)


def _mode_contrast(panels, primary, fixed, zero):
    details = []
    for key in panels.small_ids:
        original = draws(primary, "broad", key, 1)[0]
        randomized = [original, *draws(fixed, "broad", key, 4)[1:]]
        deterministic = draws(zero, "broad", key, 1)[0]
        if deterministic is None or any(row is None for row in randomized):
            continue
        reference = deterministic.get("actions") or [{}]
        zero_change = reference[0].get("outcome", {}).get("actual_change")
        for row in randomized:
            action = (row.get("actions") or [{}])[0]
            change = action.get("outcome", {}).get("actual_change")
            difference = None
            if change is not None and zero_change is not None and None not in (*change, *zero_change):
                difference = [varied - baseline for varied, baseline in zip(change, zero_change, strict=True)]
            distance = design_distance(_source(row), _source(deterministic))
            details.append(
                {
                    "request_id": key,
                    "draw": row["draw"],
                    "same_source": None if distance is None else distance["state_exact"],
                    "varied_pass": row["success"],
                    "zero_mode_pass": deterministic["success"],
                    "first_move_native_change_minus_zero_mode": difference,
                    "first_move_scaled_predicted_leakage": action.get("audit", {})
                    .get("mode", {})
                    .get("solve", {})
                    .get("scaled_response_leakage"),
                }
            )
    return {
        "matched_draws": len(details),
        "same_source": sum(row["same_source"] is True for row in details),
        "details": details,
    }


def summarize_services(rows, data, panels, round4_assessment):
    """Compute response-service counts, read and time comparisons, and pair-preserving contrasts."""
    indexed = index_services(rows)
    historical, historical_audit = historical_attempts(round4_assessment, panels)
    specs = _specs(panels)
    methods, ensembles, comparisons, timing, repairs, joint, work, modes = {}, {}, {}, {}, {}, {}, {}, {}
    ensemble_series = {}
    for (treatment, seed, method), index in indexed.items():
        label = _label(treatment, seed, method)
        work[label] = {
            "rows": len(index),
            "executed_calls": sum(row.get("executed_calls", row["calls"]) for row in index.values()),
            "executed_seconds": sum(row.get("executed_seconds", row["seconds"]) for row in index.values()),
            "standalone_timing_rows": sum(bool(row.get("standalone_timing")) for row in index.values()),
        }
        if method == "counterpart":
            joint[label] = _joint(panels, indexed.get((treatment, seed, "primary"), {}), index)
            continue
        primary = indexed.get((treatment, seed, "primary"), {})
        count = 5 if method == "independent" else 1
        names = tuple(specs) if method in ("primary", "independent") and seed == 0 else ("magnitude",)
        if method in ("fixed_mode", "zero_mode"):
            names = ()
        attempts = {name: _series(index, specs[name], count) for name in names}
        if method == "second_path":
            attempts["magnitude"] = {key: series[1:] for key, series in _series(index, specs["magnitude"], 2).items()}
        methods[label] = {name: _view(panels, specs[name], attempts[name]) for name in names}
        if (method == "primary" and seed == 0) or method in ("independent", "fixed_mode", "zero_mode"):
            alternative_count = {"primary": 4, "independent": 20, "fixed_mode": 4, "zero_mode": 1}[method]
            sequences = {key: draws(index, "broad", key, alternative_count) for key in panels.small_ids}
            if method == "fixed_mode":
                for key, sequence in sequences.items():
                    sequence[0] = draws(primary, "broad", key, 1)[0]
            ensemble_series[label] = sequences
            ensembles[label] = {
                "declared_budget": _ensemble(panels, data, sequences, share_root=method == "fixed_mode")
            }
            if method == "independent":
                ensembles[label]["four_draws"] = _ensemble(
                    panels, data, {key: seq[:4] for key, seq in sequences.items()}
                )
            if method == "fixed_mode":
                modes[label] = _mode_contrast(panels, primary, index, indexed.get((treatment, seed, "zero_mode"), {}))
        if method == "independent":
            methods[label]["magnitude_nine_attempts"] = _view(
                panels, specs["magnitude"], _series(index, specs["magnitude"], 9)
            )
        elif method == "repair":
            repairs[label] = _repair(
                panels, index, indexed.get((BALANCED, 0, "independent"), {}), historical.get(BALANCED, {})
            )
        elif method == "second_path":
            combined = _fork_series(primary, index, specs["magnitude"])
            methods[_label(treatment, seed, "fork")] = {
                "magnitude": _view(panels, specs["magnitude"], combined, share_root=True)
            }
        elif method == "primary":
            roots = {key: _hold(row) for key, row in index.items() if row["draw"] == 0}
            methods[_label(treatment, seed, "hold")] = {
                name: _view(panels, specs[name], _series(roots, specs[name], 1)) for name in names
            }
    controls, historical_ensembles = {}, {}
    for name, index in historical.items():
        _, size, small_size = HISTORICAL_CONTROLS[name]
        controls[name] = {panel: _view(panels, spec, _series(index, spec, size)) for panel, spec in specs.items()}
        historical_ensembles[name] = _ensemble(
            panels, data, {key: draws(index, "broad", key, small_size) for key in panels.small_ids}
        )

    balanced_label = _label(BALANCED, 0, "independent")
    balanced = indexed.get((BALANCED, 0, "independent"), {})
    live_prefix = None
    if balanced and BALANCED in historical:
        live_prefix = prefix_audit(
            (
                (key, draw),
                balanced.get((spec[0], key, draw, None)),
                historical[BALANCED].get((spec[0], key, draw, None)),
            )
            for name, spec in specs.items()
            if name != "broad_primary"
            for key in spec[1]
            for draw in range(5)
        )
    for candidate, current in methods.items():
        treatment, seed_label, method = candidate.split("/")
        if method in ("counterpart", "independent", "zero_mode", "fixed_mode", "second_path", "hold"):
            continue
        seed = int(seed_label.removeprefix("seed_"))
        primary_label = _label(treatment, seed, "primary")
        refs = [balanced_label]
        if method == "primary":
            refs.extend(_label(other, seed, "primary") for other in TREATMENTS if treatment != other)
            refs.append(_label(treatment, seed, "hold"))
            refs.extend(controls)
        else:
            refs.append(primary_label)
        if method == "Eight_Query_Covariance":
            refs.append(_label(treatment, seed, "Eight_Query_Stability"))
        comparisons[candidate] = {
            ref: _comparison(current, methods[ref] if ref in methods else controls[ref])
            for ref in refs
            if ref in methods or ref in controls
        }
        if not balanced or method == "repair":
            continue
        source = indexed.get((treatment, seed, method), {})
        depth = method in ("extended", "fork")
        current_series = _series(source, specs["magnitude"], 1)
        if method == "fork":
            primary = indexed.get((treatment, seed, "primary"), {})
            second = indexed[treatment, seed, "second_path"]
            current_series = _fork_series(primary, second, specs["magnitude"])
        if depth:
            comparisons[candidate][f"{balanced_label}/nine_attempts"] = _comparison(
                current,
                {"magnitude": methods[balanced_label]["magnitude_nine_attempts"]},
            )
        timing[candidate] = _matched_deadlines(
            current_series,
            _series(balanced, specs["magnitude"], 9 if depth else 5),
            panels.magnitude_pairs,
            share_root=method == "fork",
        )
        if method == "primary" and seed == 0:
            timing[candidate]["other_panels"] = {}
            for name in ("broad", "broad_primary", "joint", "reserved"):
                spec = specs[name]
                timing[candidate]["other_panels"][name] = _matched_deadlines(
                    _series(source, spec, 1),
                    _series(balanced, spec, 5),
                    spec[2],
                    sides=spec[3],
                )
    alternative_timing = {}
    if balanced_label in ensemble_series:
        for label, sequence in ensemble_series.items():
            if label.endswith(("/primary", "/fixed_mode")):
                alternative_timing[label] = _matched_deadlines(
                    sequence,
                    ensemble_series[balanced_label],
                    (),
                    share_root=label.endswith("/fixed_mode"),
                    alternatives=True,
                )
    paired_seeds = {}
    for treatment, reference in (
        (TREATMENTS[2], TREATMENTS[0]),
        (TREATMENTS[2], TREATMENTS[1]),
        (TREATMENTS[1], TREATMENTS[0]),
    ):
        matches = []
        for seed in (0, 1):
            left_label, right_label = (_label(name, seed, "primary") for name in (treatment, reference))
            if left_label not in methods or right_label not in methods:
                break
            left = methods[left_label]["magnitude"].get("pairs", {}).get("details", [])
            right = methods[right_label]["magnitude"].get("pairs", {}).get("details", [])
            matches.append(_matched_rows(left, right))
        if len(matches) == 2:
            common = {item["unit_id"] for item in matches[0]} & {item["unit_id"] for item in matches[1]}
            if common:
                pooled = [row for seed_rows in matches for row in seed_rows if row["unit_id"] in common]
                paired_seeds[f"{treatment}/{reference}"] = {
                    "pairs_per_seed": len(common),
                    **_flips(pooled),
                    "intervals": _cluster_intervals(pooled),
                }
    return {
        "methods": methods,
        "ensembles": ensembles,
        "comparisons": comparisons,
        "paired_seed_comparisons": paired_seeds,
        "timing": timing,
        "alternative_timing": alternative_timing,
        "repair": repairs,
        "joint_counterparts": joint,
        "fixed_source_modes": modes,
        "work": work,
        "historical_controls": {
            "panels": controls,
            "ensembles": historical_ensembles,
            "audit": historical_audit,
            "balanced_prefix_equivalence": live_prefix,
            "historical_timing_used": False,
        },
    }
