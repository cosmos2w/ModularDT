"""Paired comparisons of previously recorded Thermal candidates and native scores."""

from collections import Counter, defaultdict
from itertools import combinations, pairwise
from math import isfinite

import numpy as np

from .local_assembly_assessment import EVALUATION_SEED, design_distance
from .local_assembly_panels import _distance_summary, _distribution

_BALANCED = "Balanced_Field_Assembly"
_RESIDUAL = "Residual_Field_Assembly"
_PROTECTED = "protected"
_LEGAL = ("Legal_Start", "legal_start")
_FROZEN = ("Frozen_Assembly", "protected")


def _number(value):
    return float(value) if value is not None and isfinite(value) else None


def _records_for(records, method, ids, index=0):
    return {request_id: records.get((*method, request_id, index), {}) for request_id in ids}


def _available_outcomes(rows):
    return {
        "attempts": len(rows),
        "recorded": sum(bool(row) for row in rows),
        "legal": sum(bool(row.get("valid_geometry")) for row in rows),
        "measurable": sum(bool(row.get("measurable")) for row in rows),
        "hits": sum(bool(row.get("success")) for row in rows),
    }


def _description(row):
    request = row.get("request", {})
    terms = request.get("terms", ())
    return terms[0] if terms else {}, request.get("query_support", {}).get("channel_units", {})


def _first_measurement(row):
    terms = row.get("terms", ())
    return terms[0] if row.get("measurable") and terms else {}


def _interval(row):
    term, units = _description(row)
    return {
        "lower": _number(term.get("lower")),
        "upper": _number(term.get("upper")),
        "lower_closed": term.get("lower_closed"),
        "upper_closed": term.get("upper_closed"),
        "channel": term.get("channel"),
        "native_units": units.get(term.get("channel")),
        "supports": [support["name"] for support in term.get("supports", ())],
    }


def _measure(row, metadata):
    score = _first_measurement(row)
    return {
        **_interval(row),
        "value": _number(score.get("value")),
        "margin": _number(score.get("margin")),
        "distance_to_interval": _number(score.get("native_violation")),
        "normalized_violation": _number(score.get("normalized_violation")),
        "open_boundary_failure": bool(score.get("open_boundary_failure")),
        "zero_iqr": score.get("zero_iqr"),
        "legal": bool(row.get("valid_geometry")),
        "measurable": bool(row.get("measurable")),
        "passed": bool(row.get("success")),
        "first_failure": row.get("first_failure") if row else "record_missing",
        "fit_answers": len(metadata["fit_answers"]),
        "compatible_fit_geometries": len(metadata["compatible_groups"]),
        "closest_fit_interval_distance": _number(metadata.get("closest_violation")),
    }


def _match_start(rows, request_ids):
    """Verify the actual random state wherever it was retained."""
    complete = True
    for key in ("seed_entropy", "base_members_encoded", "base_fields_encoded", "source_ids"):
        saved = [row[key] for row in rows if row.get(key) is not None]
        if any(value != saved[0] for value in saved[1:]):
            raise ValueError(f"Matched requests differ in {key} for {request_ids}")
        if key != "source_ids" and len(saved) != len(rows):
            complete = False
    return True if complete else None


def _movement(left, right):
    if left.get("valid_geometry") and right.get("valid_geometry"):
        return design_distance(left.get("members"), right.get("members"))
    return None


def _within(value, interval):
    if value is None or interval["lower"] is None and interval["upper"] is None:
        return False
    lo, hi = interval["lower"], interval["upper"]
    return (lo is None or value > lo or value == lo and interval["lower_closed"]) and (
        hi is None or value < hi or value == hi and interval["upper_closed"]
    )


def _interval_distance(value, interval):
    lo, hi = interval["lower"], interval["upper"]
    if value is None or lo is None and hi is None:
        return None
    below = lo - value if lo is not None else 0.0
    above = value - hi if hi is not None else 0.0
    return max(0.0, below, above)


def _groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def _pair_outcomes(pairs, first, second, shift):
    return {
        "expected_pairs": len(pairs),
        "both_measurable": sum(row[shift] is not None for row in pairs),
        "positive_shifts": sum(row[shift] is not None and row[shift] > 0 for row in pairs),
        "one_or_both_passed": sum(row[first]["passed"] or row[second]["passed"] for row in pairs),
        "both_passed": sum(row[first]["passed"] and row[second]["passed"] for row in pairs),
    }


def _paired_fit_answers(first, second, first_name, second_name):
    first_fit, second_fit = bool(first["fit_answers"]), bool(second["fit_answers"])
    if first_fit and second_fit:
        return "both_have_fit_answers"
    if first_fit:
        return f"{first_name}_has_fit_answer"
    if second_fit:
        return f"{second_name}_has_fit_answer"
    return "neither_has_fit_answer"


def sign_summary(panel, records, configuration, variant):
    """Report paired opposite demands on the full declared denominator."""
    pairs = []
    for pair in panel["pairs"]:
        low_id, high_id = pair["low"], pair["high"]
        low_row, high_row = (records.get((configuration, variant, key, 0), {}) for key in (low_id, high_id))
        low, high = (_measure(row, panel["requests"][key]) for row, key in ((low_row, low_id), (high_row, high_id)))
        attained = high["value"] - low["value"] if None not in (high["value"], low["value"]) else None
        required = high["lower"] - low["upper"] if None not in (high["lower"], low["upper"]) else None
        ratio = attained / required if attained is not None and required is not None and required > 0 else None
        pairs.append(
            {
                **pair,
                "low": {"request_id": low_id, **low},
                "high": {"request_id": high_id, **high},
                "matched_start": _match_start((low_row, high_row), (low_id, high_id)),
                "required_span": required,
                "attained_shift": attained,
                "span_ratio": ratio,
                "low_in_high_interval": _within(low["value"], high),
                "high_in_low_interval": _within(high["value"], low),
                "movement": _movement(low_row, high_row),
            }
        )

    def counts(rows):
        result = _pair_outcomes(rows, "low", "high", "attained_shift")
        reached = sum(row["span_ratio"] is not None and row["span_ratio"] >= 1 for row in rows)
        return {
            **result,
            "required_span_reached": reached,
            "one_or_both_passed_fraction": result["one_or_both_passed"] / len(rows) if rows else None,
            "both_passed_fraction": result["both_passed"] / len(rows) if rows else None,
            "span_ratio": _distribution(row["span_ratio"] for row in rows),
            "movement": _distance_summary(row["movement"] for row in rows),
        }

    fit_groups = _groups(pairs, lambda row: _paired_fit_answers(row["low"], row["high"], "low", "high"))
    return {
        **counts(pairs),
        "by_fit_answers": {key: counts(rows) for key, rows in fit_groups.items()},
        "by_stencil": {
            str(stencil): {**counts(rows), "native_shift": _distribution(row["attained_shift"] for row in rows)}
            for stencil, rows in _groups(pairs, lambda row: row["stencil"]).items()
        },
        "pairs": pairs,
    }


def _distance_improved(before, after):
    return before is not None and after is not None and after < before


def _magnitude_summary(panel, records, configuration, family):
    pairs = []
    for pair in panel["magnitudes"]:
        if pair["family"] != family:
            continue
        near_id, far_id = pair["near"], pair["far"]
        near_row, far_row = (records.get((configuration, _PROTECTED, key, 0), {}) for key in (near_id, far_id))
        near, far = (_measure(row, panel["requests"][key]) for row, key in ((near_row, near_id), (far_row, far_id)))
        near_value, far_value = near["value"], far["value"]
        change = pair["sign"] * (far_value - near_value) if near_value is not None and far_value is not None else None
        pairs.append(
            {
                **pair,
                "near": {"request_id": near_id, **near},
                "far": {"request_id": far_id, **far},
                "matched_start": _match_start((near_row, far_row), (near_id, far_id)),
                "attained_magnitude_change": change,
                "toward_far_interval": _distance_improved(
                    _interval_distance(near_value, far),
                    far["distance_to_interval"],
                ),
                "toward_near_interval": _distance_improved(
                    _interval_distance(far_value, near),
                    near["distance_to_interval"],
                ),
                "movement": _movement(near_row, far_row),
            }
        )

    def counts(rows):
        return {
            **_pair_outcomes(rows, "near", "far", "attained_magnitude_change"),
            "toward_far_interval": sum(row["toward_far_interval"] for row in rows),
            "toward_near_interval": sum(row["toward_near_interval"] for row in rows),
            "movement": _distance_summary(row["movement"] for row in rows),
        }

    fit_groups = _groups(pairs, lambda row: _paired_fit_answers(row["near"], row["far"], "near", "far"))
    return {
        **counts(pairs),
        "by_fit_answers": {key: counts(rows) for key, rows in fit_groups.items()},
        "by_stencil": {
            str(stencil): {
                **counts(rows),
                "attained_magnitude_change": _distribution(row["attained_magnitude_change"] for row in rows),
                "near_interval_miss": _distribution(row["near"]["distance_to_interval"] for row in rows),
                "far_interval_miss": _distribution(row["far"]["distance_to_interval"] for row in rows),
            }
            for stencil, rows in _groups(pairs, lambda row: row["stencil"]).items()
        },
        "pairs": pairs,
    }


def _threshold_summary(panel, records, configuration):
    curves = []
    for curve in panel["curves"]:
        ids, sign = curve["keys"], curve["sign"]
        rows = [records.get((configuration, _PROTECTED, key, 0), {}) for key in ids]
        levels = []
        for index, (key, row) in enumerate(zip(ids, rows, strict=True)):
            metadata = panel["requests"][key]
            score = _measure(row, metadata)
            bound = score["lower"] if sign > 0 else score["upper"]
            threshold = sign * bound if bound is not None else None
            signed_value = sign * score["value"] if score["value"] is not None else None
            distance = abs(signed_value - threshold) if signed_value is not None and threshold is not None else None
            levels.append(
                {
                    "request_id": key,
                    "threshold_percent": metadata["level"],
                    **score,
                    "threshold": threshold,
                    "signed_value": signed_value,
                    "distance_to_bound": distance,
                    "movement_from_lowest_threshold": _movement(rows[0], row) if index else None,
                    "movement_from_preceding_threshold": _movement(rows[index - 1], row) if index else None,
                }
            )
        values = [level["signed_value"] for level in levels]
        complete = all(value is not None for value in values)
        curves.append(
            {
                "stencil": curve["stencil"],
                "sign": sign,
                "levels": levels,
                "matched_start": _match_start(rows, ids),
                "all_measurable": complete,
                "all_passed": all(level["passed"] for level in levels),
                "nondecreasing": all(a <= b for a, b in pairwise(values)) if complete else None,
                "constant_attainment": len(set(values)) == 1 if complete else None,
            }
        )

    levels = [level for curve in curves for level in curve["levels"]]
    return {
        "attempts": len(levels),
        "curves": len(curves),
        "complete_curves": sum(curve["all_measurable"] for curve in curves),
        "all_passed_curves": sum(curve["all_passed"] for curve in curves),
        "nondecreasing_complete_curves": sum(curve["nondecreasing"] is True for curve in curves),
        "constant_attainment_complete_curves": sum(curve["constant_attainment"] is True for curve in curves),
        "by_threshold_percent": {
            str(level): {
                "attempts": len(rows),
                "legal": sum(row["legal"] for row in rows),
                "measurable": sum(row["measurable"] for row in rows),
                "hits": sum(row["passed"] for row in rows),
                "with_fit_answer": sum(row["fit_answers"] > 0 for row in rows),
                "movement": _distance_summary(row["movement_from_lowest_threshold"] for row in rows),
            }
            for level, rows in _groups(levels, lambda row: row["threshold_percent"]).items()
        },
        "curve_details": curves,
    }


def _native_replay(row):
    return bool(row.get("work") or row.get("timing_seconds", {}).get("native_replay", 0))


def _ensemble_summary(metadata, records, ids, method):
    details, all_attempts = [], []
    for key in ids:
        attempts = [records.get((*method, key, index), {}) for index in range(4)]
        all_attempts.extend(attempts)
        passed = [index for index, row in enumerate(attempts) if row.get("success")]
        distances = []
        for left, right in combinations(passed, 2):
            distance = design_distance(attempts[left].get("members"), attempts[right].get("members"))
            if distance is not None:
                distances.append({"left_draw": left, "right_draw": right, **distance})
        details.append(
            {
                "request_id": key,
                "fit_answers": len(metadata[key]["fit_answers"]),
                "attempts": [
                    {
                        "draw_index": index,
                        **_measure(row, metadata[key]),
                        "native_replay": _native_replay(row),
                        "fit_proximity": row.get("fit_proximity") if row.get("success") else None,
                    }
                    for index, row in enumerate(attempts)
                ],
                "passing_draw_indices": passed,
                "successful_pair_distances": distances,
                "missing_successful_pair_distances": len(passed) * (len(passed) - 1) // 2 - len(distances),
                "two_distinct_exact": any(not row["state_exact"] for row in distances),
                "two_distinct_at_1pct": any(max(row["position_rms"], row["attribute_rms"]) > 0.01 for row in distances),
                "two_distinct_at_5pct": any(max(row["position_rms"], row["attribute_rms"]) > 0.05 for row in distances),
            }
        )
    outcomes = _available_outcomes(all_attempts)
    replays = sum(_native_replay(row) for row in all_attempts)
    any_hits = sum(bool(row["passing_draw_indices"]) for row in details)
    factual = [
        attempt["fit_proximity"]
        for row in details
        for attempt in row["attempts"]
        if attempt["fit_proximity"] is not None
    ]
    pair_distances = [distance for row in details for distance in row["successful_pair_distances"]]
    margins_by_stencil = _groups(details, lambda row: metadata[row["request_id"]]["stencil"])
    elapsed = {}
    for clock in ("base_seconds", "generation_seconds", "scoring_seconds"):
        values = [value for row in all_attempts if (value := _number(row.get(clock))) is not None]
        elapsed[clock] = {"recorded_draws": len(values), "sum_recorded_seconds": sum(values) if values else None}
    return {
        **outcomes,
        "requests": len(ids),
        "first_draw_success": sum(0 in row["passing_draw_indices"] for row in details),
        "any_of_four_success": any_hits,
        "legal_fraction": outcomes["legal"] / outcomes["attempts"] if outcomes["attempts"] else None,
        "requests_with_two_or_more_successes": sum(len(row["passing_draw_indices"]) >= 2 for row in details),
        "requests_with_two_distinct_exact": sum(row["two_distinct_exact"] for row in details),
        "requests_with_two_distinct_at_1pct": sum(row["two_distinct_at_1pct"] for row in details),
        "requests_with_two_distinct_at_5pct": sum(row["two_distinct_at_5pct"] for row in details),
        "successful_pair_distances": _distance_summary(pair_distances),
        "exact_successful_pair_copies": sum(distance["state_exact"] for distance in pair_distances),
        "successful_draws_with_fit_proximity": len(factual),
        "successful_exact_fit_state_copies": sum(bool(fit.get("exact_state_case_ids")) for fit in factual),
        "successful_exact_fit_layout_copies": sum(bool(fit.get("exact_layout_case_ids")) for fit in factual),
        "successful_nearest_fit_distances": _distance_summary(fit.get("nearest_joint") for fit in factual),
        "native_margin_by_stencil": {
            str(stencil): _distribution(attempt["margin"] for row in rows for attempt in row["attempts"])
            for stencil, rows in margins_by_stencil.items()
        },
        "recorded_cost_seconds": elapsed,
        "native_replays": replays,
        "replays_per_passing_draw": replays / outcomes["hits"] if outcomes["hits"] else None,
        "replays_per_request_with_success": replays / any_hits if any_hits else None,
        "details": details,
    }


def _scaled_violation(row):
    if not row.get("measurable") or not row.get("terms"):
        return None
    values = [_number(term.get("normalized_violation")) for term in row["terms"]]
    return max(values) if None not in values else None


def _missing_support(row):
    return bool(row.get("missing_support")) or row.get("first_failure") in (
        "support",
        "native_support",
        "source_unavailable",
        "source_support",
    )


def _paired_counts(rows):
    gains = sum(row["candidate_passed"] and not row["reference_passed"] for row in rows)
    losses = sum(row["reference_passed"] and not row["candidate_passed"] for row in rows)
    return {
        "attempts": len(rows),
        "candidate_hits": sum(row["candidate_passed"] for row in rows),
        "reference_hits": sum(row["reference_passed"] for row in rows),
        "both_passed": sum(row["candidate_passed"] and row["reference_passed"] for row in rows),
        "both_failed": sum(not (row["candidate_passed"] or row["reference_passed"]) for row in rows),
        "both_measurable": sum(row["both_measurable"] for row in rows),
        "candidate_missing_support": sum(row["candidate_missing_support"] for row in rows),
        "reference_missing_support": sum(row["reference_missing_support"] for row in rows),
        "gained": gains,
        "lost": losses,
        "net": gains - losses,
    }


def _geometry_counts(rows):
    unique = _groups((row for row in rows if row["held_geometry"] is not None), lambda row: row["held_geometry"])
    shared = _groups((row for row in rows if row["held_geometry"] is None), lambda row: row["condition"])
    per_geometry = {geometry: _paired_counts(group) for geometry, group in unique.items()}
    n = len(per_geometry)
    uncertainty = None
    if n:
        sizes = np.asarray([counts["attempts"] for counts in per_geometry.values()], dtype=np.int64)
        net = np.asarray([counts["net"] for counts in per_geometry.values()], dtype=np.int64)
        uncertainty = {
            "geometries": n,
            "requests": int(sizes.sum()),
            "net": int(net.sum()),
            "request_weighted_rate_difference": float(net.sum() / sizes.sum()),
            "geometry_weighted_rate_difference": float(np.mean(net / sizes)),
            "request_weighted_95_percentile_interval": None,
        }
        if n > 1:
            resamples = np.random.default_rng(EVALUATION_SEED).integers(n, size=(2000, n))
            rates = net[resamples].sum(axis=1) / sizes[resamples].sum(axis=1)
            uncertainty["request_weighted_95_percentile_interval"] = np.quantile(rates, (0.025, 0.975)).tolist()
            uncertainty["resamples"] = len(resamples)
            uncertainty["seed"] = EVALUATION_SEED
    return {
        "unique_held_geometries": per_geometry,
        "paired_held_geometry_resampling": uncertainty,
        "without_unique_held_geometry_by_condition": {
            condition: dict(_paired_counts(group), request_ids=[row["request_id"] for row in group])
            for condition, group in shared.items()
        },
    }


def _paired_comparison(metadata, ids, candidate, reference, *, check_start=False):
    rows = []
    for key in ids:
        meta, proposed, original = metadata[key], candidate[key], reference[key]
        held = meta.get("held_groups", [])
        owner = None
        if len(held) == 1:
            owner = held[0]
        elif not held:
            owner = meta.get("geometry_group")
        closest = _number(meta.get("closest_violation"))
        condition = f"modules_{meta['count']}_reynolds_{meta['re']:g}_stencil_{meta['stencil']}"
        rows.append(
            {
                "request_id": key,
                "held_geometry": owner,
                "held_groups": held,
                "condition": condition,
                "module_count": meta["count"],
                "stencil": meta["stencil"],
                "compatible_fit_geometries": len(meta["compatible_groups"]),
                "fit_answers": len(meta["fit_answers"]),
                "fit_answer_geometries": len(meta["answer_groups"]),
                "closest_fit_interval_distance": closest,
                "fit_missing_or_unscaled": meta.get("missing_or_unscaled"),
                "candidate_passed": bool(proposed.get("success")),
                "reference_passed": bool(original.get("success")),
                "candidate_recorded": bool(proposed),
                "reference_recorded": bool(original),
                "both_measurable": bool(proposed.get("measurable") and original.get("measurable")),
                "candidate_missing_support": _missing_support(proposed),
                "reference_missing_support": _missing_support(original),
                "candidate_normalized_violation": _scaled_violation(proposed),
                "reference_normalized_violation": _scaled_violation(original),
                "matched_start": _match_start((proposed, original), (key, key)) if check_start else None,
                "movement": _movement(proposed, original),
            }
        )
    facets = {
        "fit_answer_availability": lambda row: "with_fit_answer" if row["fit_answers"] else "without_fit_answer",
        "compatible_fit_geometries": lambda row: row["compatible_fit_geometries"],
        "fit_answers": lambda row: row["fit_answers"],
        "fit_answer_geometries": lambda row: row["fit_answer_geometries"],
        "module_count": lambda row: row["module_count"],
        "stencil": lambda row: row["stencil"],
        "closest_fit_interval_distance": lambda row: (
            "unavailable"
            if row["closest_fit_interval_distance"] is None
            else "zero"
            if row["closest_fit_interval_distance"] == 0
            else "positive"
        ),
    }
    intersection = [
        (row["candidate_normalized_violation"], row["reference_normalized_violation"])
        for row in rows
        if row["candidate_normalized_violation"] is not None and row["reference_normalized_violation"] is not None
    ]
    return {
        **_paired_counts(rows),
        "normalized_violation_intersection": {
            "count": len(intersection),
            "candidate": _distribution(value for value, _ in intersection),
            "reference": _distribution(value for _, value in intersection),
            "candidate_minus_reference": _distribution(value - ref for value, ref in intersection),
        },
        "closest_fit_interval_distance": _distribution(row["closest_fit_interval_distance"] for row in rows),
        "movement": _distance_summary(row["movement"] for row in rows),
        "support_strata": {
            name: {str(key): _paired_counts(group) for key, group in _groups(rows, facet).items()}
            for name, facet in facets.items()
        },
        **_geometry_counts(rows),
        "details": rows,
    }


def _two_candidate_outcomes(ids, first, second):
    outcomes = {}
    for key in ids:
        rows = (first[key], second[key])
        if any(rows):
            counts = _available_outcomes(rows)
            outcomes[key] = {
                "success": counts["hits"] > 0,
                "measurable": counts["measurable"] > 0,
                "valid_geometry": counts["legal"] > 0,
                "recorded_candidates": counts["recorded"],
                "passing_candidates": counts["hits"],
                "missing_support": any(_missing_support(row) for row in rows),
            }
        else:
            outcomes[key] = {}
    return outcomes


def _policy_summary(rows):
    rows = list(rows.values())
    return {
        **_available_outcomes(rows),
        "both_candidates_recorded": sum(row.get("recorded_candidates") == 2 for row in rows),
        "both_candidates_passed": sum(row.get("passing_candidates") == 2 for row in rows),
        "requests_with_missing_support": sum(_missing_support(row) for row in rows),
    }


def _guidance(panel, records, legal, directional, primary):
    metadata = panel["requests"]
    direct = _records_for(records, (_RESIDUAL, _PROTECTED), primary)
    controls = {
        "two_independent_legal_starts": _two_candidate_outcomes(
            primary,
            legal,
            _records_for(records, _LEGAL, primary, 1),
        ),
        "original_and_direct_proposal": _two_candidate_outcomes(primary, legal, direct),
        "two_independent_direct_proposals": _two_candidate_outcomes(
            primary,
            direct,
            _records_for(records, (_RESIDUAL, _PROTECTED), primary, 1),
        ),
    }
    revisions, standalone, unions = {}, {}, {}
    for variant in ("field_revision", "member_revision"):
        outputs = _records_for(records, (_RESIDUAL, variant), directional)
        standalone[variant] = outputs
        paired = _paired_comparison(metadata, directional, outputs, legal, check_start=True)
        union = _two_candidate_outcomes(directional, legal, outputs)
        revisions[variant] = {
            "standalone": _available_outcomes(list(outputs.values())),
            "failures": dict(
                Counter(
                    row.get("first_failure") or row.get("status") or "record_missing"
                    for row in outputs.values()
                    if not row.get("success")
                )
            ),
            "starts_passed": paired["reference_hits"],
            "successful_starts_retained": paired["both_passed"],
            "successful_starts_lost": paired["lost"],
            "start_failures_converted": paired["gained"],
            "versus_legal_start": paired,
            "union": _policy_summary(union),
            "sign": sign_summary(panel, records, _RESIDUAL, variant),
        }
        unions[f"original_and_{variant}"] = {key: union[key] for key in primary}
    return {
        "revisions": revisions,
        "member_versus_field": _paired_comparison(
            metadata,
            directional,
            standalone["member_revision"],
            standalone["field_revision"],
            check_start=True,
        ),
        "equal_budget_primary": {
            "policies": {name: _policy_summary(rows) for name, rows in (controls | unions).items()},
            "paired": {
                name: {
                    alternative: _paired_comparison(metadata, primary, outputs, reference)
                    for alternative, reference in controls.items()
                }
                for name, outputs in unions.items()
            },
            "member_union_versus_field_union": _paired_comparison(
                metadata,
                primary,
                unions["original_and_member_revision"],
                unions["original_and_field_revision"],
            ),
        },
    }


def summarize_comparisons(panel, records):
    """Summarize terminal direct, diversity and one-revision comparisons."""
    metadata = panel["requests"]
    directional = [key for key, row in metadata.items() if row["family"] == "contrast"]
    primary = [key for key in directional if metadata[key]["primary"]]
    ensemble_ids = [key for key in primary if metadata[key]["small_panel"]]
    legal = _records_for(records, _LEGAL, directional)
    frozen = _records_for(records, _FROZEN, primary)
    direct, protected = {}, {}
    for configuration in (_BALANCED, _RESIDUAL):
        protected[configuration] = outputs = _records_for(records, (configuration, _PROTECTED), primary)
        raw = _records_for(records, (configuration, "raw"), primary)
        direct[configuration] = {
            "sign": sign_summary(panel, records, configuration, _PROTECTED),
            "magnitude": {
                label: _magnitude_summary(panel, records, configuration, family)
                for label, family in (("original", "magnitude"), ("reserved", "reserved"))
            },
            "thresholds": _threshold_summary(panel, records, configuration),
            "ensemble": _ensemble_summary(metadata, records, ensemble_ids, (configuration, _PROTECTED)),
            "paired": {
                "versus_legal_start": _paired_comparison(metadata, primary, outputs, legal, check_start=True),
                "versus_frozen_assembly": _paired_comparison(metadata, primary, outputs, frozen),
                "protected_versus_raw": _paired_comparison(metadata, primary, outputs, raw, check_start=True),
            },
        }
    return {
        "direct": direct,
        "legal_start_ensemble": _ensemble_summary(metadata, records, ensemble_ids, _LEGAL),
        "residual_versus_balanced": _paired_comparison(
            metadata,
            primary,
            protected[_RESIDUAL],
            protected[_BALANCED],
            check_start=True,
        ),
        "guidance": _guidance(panel, records, legal, directional, primary),
    }
