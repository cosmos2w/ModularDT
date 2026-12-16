"""Summarize saved matched assessment records without running an inverse model or teacher."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .local_assembly import FIELD_CHANNELS
from .local_assembly_assessment import EVALUATION_SEED, design_distance, nearest_factual

_FIXED = ("broad", "magnitude", "reserved", "joint")
_INDEPENDENT = ("matched_direct", "legal_protected")
_TRAJECTORY = ("transport", "bounded_search")
_DISTINCT_THRESHOLDS = (("exact", 0.0), ("1pct", 0.01), ("5pct", 0.05))


def load_assessment_records(paths):
    """Read independently completed plain or gzip JSONL work units."""
    if isinstance(paths, (str, Path)):
        paths = (paths,)
    records = []
    for path in map(Path, paths):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    return records


def assessment_method(row):
    """Distinguish matched direct proposals, unchanged historical draws and operational reads."""
    label = f"{row['configuration']}/{row['method']}"
    return f"{label}/operational" if row.get("operational") else label


def _index(rows):
    indexed = defaultdict(dict)
    for row in rows:
        identity = (row["family"], row["request_id"], row["draw"], row.get("related_request_id"))
        label = assessment_method(row)
        if identity in indexed[label]:
            raise ValueError(f"Duplicate assessment result in {label}: {identity}")
        indexed[label][identity] = row
    return indexed


def _start(row):
    if row is None:
        return None
    for key in ("trajectory", "direct", "search"):
        if row.get(key):
            return row[key]["start"]
    return row.get("start")


def _initial(row, common):
    """Use an observed stage-zero result, including a verified identical shared start."""
    if row is None:
        return None
    states = row.get("trajectory", {}).get("states", [])
    if states:
        first = states[0]
        return first if first["stage"] == 0 else None
    trials = row.get("search", {}).get("trials", [])
    if trials:
        return trials[0].get("score")
    if row["method"] in ("legal_raw", "legal_protected"):
        return row.get("measurement")
    if row["method"] == "matched_direct" and common is not None:
        source, reference = _start(row), _start(common)
        if (
            source is not None
            and reference is not None
            and source["members"] is not None
            and source["members"] == reference["members"]
            and row["seed_entropy"] == common["seed_entropy"]
        ):
            return common.get("measurement")
    return None


def _returned(row, selection):
    measurement, members, stage = row.get("measurement") or {}, row.get("terminal_members"), None
    if selection in ("visited", "policy_observed"):
        available = row.get("trajectory", {}).get("states", ())
        if selection == "policy_observed" and row.get("first_observable_passing_stage") is None:
            available = ()
        for state in available:
            if state["success"] and (selection == "visited" or state["stage"] == row["first_observable_passing_stage"]):
                measurement, members, stage = state, state["members"], state["stage"]
                break
    return {"row": row, "measurement": measurement, "members": members, "stage": stage}


def _select(attempts, selection):
    candidates = [_returned(row, selection) for row in attempts if row is not None]
    for candidate in candidates:
        if candidate["measurement"].get("success"):
            return candidate
    return min(
        candidates,
        key=lambda candidate: (
            candidate["measurement"].get("worst_normalized_miss") is None,
            candidate["measurement"].get("worst_normalized_miss") or 0.0,
        ),
        default=None,
    )


def _detail(key, attempts, selection, metadata, common):
    chosen = _select(attempts, selection)
    row, measured, stage = (
        (None, {}, None) if chosen is None else (chosen["row"], chosen["measurement"], chosen["stage"])
    )
    initial = _initial(attempts[0], common)
    retained = [attempt for attempt in attempts if attempt is not None]
    passed = bool(measured.get("success", False))
    missing = any(term.get("value") is None for term in measured.get("terms", ())) or (
        measured.get("failure") == "required_support_unavailable"
        or bool(measured.get("read", {}).get("missing_support"))
    )
    source = _start(row)
    return {
        "unit_id": key,
        "cluster": metadata.get("geometry_group") or f"public_request_{key}",
        "stencil": metadata.get("stencil"),
        "fit_stratum": "has_fit_answer" if metadata.get("fit_answers") else "no_fit_answer",
        "scheduled_attempts": len(attempts),
        "recorded_attempts": len(retained),
        "complete": len(retained) == len(attempts),
        "passed": passed,
        "measurable": bool(measured.get("measurable", False)),
        "missing_support": bool(missing),
        "worst_normalized_miss": measured.get("worst_normalized_miss"),
        "terms": measured.get("terms", []),
        "initial_pass": None if initial is None else bool(initial["success"]),
        "initial_measurable": None if initial is None else bool(initial.get("measurable")),
        "selected_draw": None if row is None else row["draw"],
        "selected_stage": stage,
        "failed_attempts": sum(bool(attempt.get("failure")) for attempt in retained),
        "native_calls": sum(attempt["calls"] for attempt in retained),
        "scoring_attempts": sum(attempt.get("scoring_attempts", attempt["calls"]) for attempt in retained),
        "seconds": sum(attempt.get("elapsed_seconds", 0.0) for attempt in retained),
        "source_restored": None if source is None else source.get("status") == "repaired",
    }


def _summary(details):
    count = len(details)
    hits = sum(row["passed"] for row in details)
    measured = sum(row["measurable"] for row in details)
    known = [row for row in details if row["initial_pass"] is not None and row["complete"]]
    return {
        "scheduled_requests": count,
        "complete_requests": sum(row["complete"] for row in details),
        "scheduled_attempts": sum(row["scheduled_attempts"] for row in details),
        "recorded_attempts": sum(row["recorded_attempts"] for row in details),
        "hits": hits,
        "unconditional_rate": hits / count if count else None,
        "measurable": measured,
        "measurable_rate": sum(row["passed"] and row["measurable"] for row in details) / measured if measured else None,
        "missing_support": sum(row["missing_support"] for row in details),
        "initial_observed": len(known),
        "initial_passes": sum(row["initial_pass"] for row in known),
        "passes_kept": sum(row["initial_pass"] and row["passed"] for row in known),
        "passes_lost": sum(row["initial_pass"] and not row["passed"] for row in known),
        "misses_rescued": sum(not row["initial_pass"] and row["passed"] for row in known),
        "failed_attempts": sum(row["failed_attempts"] for row in details),
        "sources_restored": sum(row["source_restored"] is True for row in details),
        "native_calls": sum(row["native_calls"] for row in details),
        "scoring_attempts": sum(row["scoring_attempts"] for row in details),
        "seconds": sum(row["seconds"] for row in details),
        "fit_strata": {
            stratum: {"requests": len(rows), "hits": sum(row["passed"] for row in rows)}
            for stratum, rows in _by(details, "fit_stratum").items()
        },
        "details": details,
    }


def _by(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def _side(value, term, sign):
    if value is None:
        return {"value": None, "distance": None, "inside": False, "status": "unavailable"}
    lower, upper = term.lower, term.upper
    lower_distance = lower - value if lower is not None else 0.0
    upper_distance = value - upper if upper is not None else 0.0
    distance = max(0.0, lower_distance, upper_distance)
    if value == lower and not term.lower_closed or value == upper and not term.upper_closed:
        status = "open_boundary"
    elif distance == 0:
        status = "inside"
    elif sign * value < 0:
        status = "wrong_side"
    elif (upper_distance > 0 and sign > 0) or (lower_distance > 0 and sign < 0):
        status = "overshoot"
    else:
        status = "undershoot"
    return {"value": value, "distance": distance, "inside": status == "inside", "status": status}


def _pairs_summary(panels, indexed, pairs, sides):
    left_name, right_name = sides
    details = []
    for pair in pairs:
        left_id, right_id = pair[left_name], pair[right_name]
        left, right = indexed[left_id], indexed[right_id]
        left_term, right_term = (panels.requests[key].request.terms[0] for key in (left_id, right_id))
        left_value, right_value = ((row["terms"] or [{}])[0].get("value") for row in (left, right))
        magnitude = left_name == "near"
        sign = pair.get("sign", 1)
        left_score = _side(left_value, left_term, sign if magnitude else -1)
        right_score = _side(right_value, right_term, sign)
        shift = None if left_value is None or right_value is None else sign * (right_value - left_value)
        strata = (left["fit_stratum"] == "has_fit_answer", right["fit_stratum"] == "has_fit_answer")
        fit_stratum = {
            (True, True): "both_have_fit_answers",
            (False, False): "no_fit_answer",
            (True, False): f"{left_name}_has_fit_answer",
            (False, True): f"{right_name}_has_fit_answer",
        }[strata]
        details.append(
            {
                "unit_id": f"{left_id}/{right_id}",
                "cluster": pair["cluster"],
                "held_groups": pair["held_groups"],
                "stencil": pair["stencil"],
                "fit_stratum": fit_stratum,
                "complete": left["complete"] and right["complete"],
                "passed": left["passed"] and right["passed"],
                "one_passed": left["passed"] != right["passed"],
                "signed_shift": shift,
                "span_over_twice_threshold": None if magnitude or shift is None else shift / (2 * right_term.lower),
                left_name: dict(
                    left_score,
                    request_id=left_id,
                    passed=left["passed"],
                    selected_draw=left["selected_draw"],
                    distance_to_other_interval=_side(left_value, right_term, sign)["distance"],
                    inside_other_interval=_side(left_value, right_term, sign)["inside"],
                ),
                right_name: dict(
                    right_score,
                    request_id=right_id,
                    passed=right["passed"],
                    selected_draw=right["selected_draw"],
                    distance_to_other_interval=_side(right_value, left_term, sign)["distance"],
                    inside_other_interval=_side(right_value, left_term, sign)["inside"],
                ),
            }
        )
    return {
        "scheduled_pairs": len(details),
        "complete_pairs": sum(row["complete"] for row in details),
        "both_passed": sum(row["passed"] for row in details),
        "one_passed": sum(row["one_passed"] for row in details),
        "both_measurable": sum(row["signed_shift"] is not None for row in details),
        "positive_shift": sum(row["signed_shift"] is not None and row["signed_shift"] > 0 for row in details),
        "unchanged": sum(row["signed_shift"] == 0 for row in details),
        "directions": {side: dict(Counter(row[side]["status"] for row in details)) for side in sides},
        "fit_strata": {
            stratum: {"pairs": len(rows), "both_passed": sum(row["passed"] for row in rows)}
            for stratum, rows in _by(details, "fit_stratum").items()
        },
        "by_stencil": {
            index: {"pairs": len(rows), "both_passed": sum(row["passed"] for row in rows)}
            for index, rows in _by(details, "stencil").items()
        },
        "details": details,
    }


def _record_attempts(records, family, key, count):
    return [records.get((family, key, draw, None)) for draw in range(count)]


def _fixed_summary(panels, indexed, common, epoch, method, size, selection):
    operational = bool(next(iter(indexed.values())).get("operational"))
    small = epoch == 100 or operational
    primary = panels.small_ids if small else panels.primary_ids
    broad = panels.small_ids if small else panels.broad_ids
    families = {"broad": broad}
    if epoch == 1000 or (epoch == 500 and not operational):
        families["magnitude"] = tuple(pair[side] for pair in panels.magnitude_pairs for side in ("near", "far"))
        if not operational and method != "historical_direct":
            families["joint"] = panels.joint_ids
    if epoch == 1000 and not operational:
        families["reserved"] = tuple(pair[side] for pair in panels.reserved_pairs for side in ("near", "far"))
    results = {}
    for family, ids in families.items():
        details = {
            key: _detail(
                key,
                _record_attempts(indexed, family, key, size),
                selection,
                panels.metadata[key],
                common.get((family, key, 0, None)),
            )
            for key in ids
        }
        results[family] = _summary(list(details.values()))
        if family == "broad":
            results["primary"] = _summary([details[key] for key in primary])
            if not small:
                results["reversal"] = _pairs_summary(panels, details, panels.pairs, ("low", "high"))
        if family in ("magnitude", "reserved"):
            pairs = panels.magnitude_pairs if family == "magnitude" else panels.reserved_pairs
            results[family]["pairs"] = _pairs_summary(panels, details, pairs, ("near", "far"))
    return results


def _distance_exceeds(distance, threshold):
    if threshold == 0.0:
        return not distance["state_exact"]
    return max(distance["position_rms"], distance["attribute_rms"]) > threshold


def _diversity(accepted):
    distances = {
        (left, right): design_distance(a["members"], b["members"])
        for left, a in enumerate(accepted)
        for right, b in enumerate(accepted[left + 1 :], start=left + 1)
    }
    retained, qualifying = {}, {}
    for level, threshold in _DISTINCT_THRESHOLDS:
        chosen = []
        for i, item in enumerate(accepted):
            if all(distances[j, i] is not None and _distance_exceeds(distances[j, i], threshold) for j in chosen):
                chosen.append(i)
        retained[level] = [accepted[i]["row"]["draw"] for i in chosen]
        qualifying[level] = sum(
            distance is not None and _distance_exceeds(distance, threshold) for distance in distances.values()
        )
    return (
        retained,
        qualifying,
        [
            {"left_draw": accepted[i]["row"]["draw"], "right_draw": accepted[j]["row"]["draw"], **distance}
            for (i, j), distance in distances.items()
            if distance is not None
        ],
    )


def _ensemble(panels, indexed, data, size, selection):
    details, fit = [], Counter()
    for key in panels.small_ids:
        attempts = _record_attempts(indexed, "broad", key, size)
        candidates = [_returned(row, selection) for row in attempts if row is not None]
        passes = [candidate for candidate in candidates if candidate["measurement"].get("success")]
        accepted = [candidate for candidate in passes if candidate["members"] is not None]
        kept, qualifying, distances = _diversity(accepted)
        designs = []
        for candidate in accepted:
            row, members = candidate["row"], candidate["members"]
            request = panels.requests[key].request
            learned = (
                None
                if data is None
                else nearest_factual(request, members, data.fit_by_condition[request.count, request.re])
            )
            start = _start(row)
            source = None if start is None else design_distance(members, start.get("members"))
            if learned is not None:
                fit.update(
                    exact_state=int(bool(learned["exact_state_case_ids"])),
                    exact_positions=int(bool(learned["exact_layout_case_ids"])),
                    within_1pct=int(bool(learned["near_1pct_case_ids"])),
                    within_5pct=int(bool(learned["near_5pct_case_ids"])),
                    computed=1,
                )
            if source is not None:
                fit.update(
                    source_exact_state=int(source["state_exact"]),
                    source_exact_positions=int(source["position_exact"]),
                    source_within_1pct=int(not _distance_exceeds(source, 0.01)),
                    source_within_5pct=int(not _distance_exceeds(source, 0.05)),
                    source_computed=1,
                )
            designs.append({"draw": row["draw"], "stage": candidate["stage"], "nearest_fit": learned, "source": source})
        available = [row for row in attempts if row is not None]
        details.append(
            {
                "unit_id": key,
                "cluster": panels.metadata[key]["geometry_group"],
                "complete": len(available) == size,
                "recorded_attempts": len(available),
                "passing_draws": [item["row"]["draw"] for item in passes],
                "passed": bool(passes),
                "fit_stratum": "has_fit_answer" if panels.metadata[key]["fit_answers"] else "no_fit_answer",
                "distinct_draws": kept,
                "qualifying_distinct_pairs": qualifying,
                "passing_designs": designs,
                "pair_distances": distances,
                "native_calls": sum(row["calls"] for row in available),
                "elapsed_by_draw_seconds": [None if row is None else row.get("elapsed_seconds") for row in attempts],
            }
        )
    hits = sum(len(row["passing_draws"]) for row in details)
    scheduled = len(details) * size
    return {
        "scheduled_requests": len(details),
        "complete_requests": sum(row["complete"] for row in details),
        "scheduled_attempts": scheduled,
        "recorded_attempts": sum(row["recorded_attempts"] for row in details),
        "successful_attempts": hits,
        "successful_attempt_rate": hits / scheduled if scheduled else None,
        "any_success": sum(row["passed"] for row in details),
        "two_distinct_successes": {
            level: sum(row["qualifying_distinct_pairs"][level] > 0 for row in details)
            for level, _ in _DISTINCT_THRESHOLDS
        },
        "distinct_successes": {
            level: sum(len(row["distinct_draws"][level]) for row in details) for level, _ in _DISTINCT_THRESHOLDS
        },
        "native_calls": sum(row["native_calls"] for row in details),
        "fit_and_source_proximity": dict(fit),
        "details": details,
    }


def _joint_counterparts(panels, indexed):
    details = []
    for key in panels.joint_ids:
        row = indexed.get(("joint", key, 0, None))
        joint = {} if row is None else row.get("measurement") or {}
        joint_terms = {
            term.channel: bool(score["met"])
            for term, score in zip(panels.requests[key].request.terms, joint.get("terms", ()))
        }
        terms = []
        for counterpart in panels.joint_counterparts(key):
            individual = indexed.get(("joint_single", counterpart.request_id, 0, key))
            channel = counterpart.request.terms[0].channel
            single_pass = None if individual is None else individual["success"]
            joint_pass = None if row is None else joint_terms.get(channel, False)
            if row is not None and individual is not None and row["seed_entropy"] != individual["seed_entropy"]:
                raise ValueError(f"Mismatched compound and single-term random streams for {key}")
            terms.append(
                {
                    "channel": channel,
                    "counterpart": counterpart.request_id,
                    "single_passed": single_pass,
                    "compound_marginal_passed": joint_pass,
                    "broken": single_pass is True and joint_pass is False,
                    "rescued": single_pass is False and joint_pass is True,
                }
            )
        details.append(
            {
                "unit_id": key,
                "passed": bool(joint.get("success")),
                "terms": terms,
                "recorded": row is not None,
                "common_fit_answer": bool(panels.metadata[key]["fit_answers"]),
            }
        )
    channels = sorted({term["channel"] for row in details for term in row["terms"]})
    result = {}
    for channel in channels:
        rows = [term for row in details for term in row["terms"] if term["channel"] == channel]
        result[channel] = {
            "scheduled": len(rows),
            "paired": sum(
                row["single_passed"] is not None and row["compound_marginal_passed"] is not None for row in rows
            ),
            "marginal_passes": sum(row["compound_marginal_passed"] is True for row in rows),
            "single_passes": sum(row["single_passed"] is True for row in rows),
            "broken": sum(row["broken"] for row in rows),
            "rescued": sum(row["rescued"] for row in rows),
        }
    return {
        "compound_passes": sum(row["passed"] for row in details),
        "passes_without_common_fit_answer": sum(row["passed"] and not row["common_fit_answer"] for row in details),
        "channels": result,
        "details": details,
    }


def _recovery(panels, indexed, family):
    details = []
    for key in panels.small_ids:
        row = indexed.get((family, key, 0, None))
        detail = _detail(key, [row], "terminal", panels.metadata[key], None)
        start = _start(row)
        raw_measurement = {} if row is None else (row.get("unrestored", {}).get("measurement") or {})
        detail.update(
            raw_valid=None if start is None else not start["raw_failures"],
            protected_valid=None if start is None else start["members"] is not None,
            raw_pass=raw_measurement.get("success"),
            raw_protection_displacement=None if start is None else start.get("displacement_rms"),
            held_source_id=None if row is None else row.get("held_source_id"),
        )
        details.append(detail)
    return dict(
        _summary(details),
        raw_valid=sum(row["raw_valid"] is True for row in details),
        protected_valid=sum(row["protected_valid"] is True for row in details),
        raw_hits=sum(row["raw_pass"] is True for row in details),
    )


def _count_choice(panels, indexed):
    details = []
    for choice in panels.count_choices:
        attempts = []
        for draw, row in enumerate(_record_attempts(indexed, "count_choice", choice.request_id, 4)):
            if row is None:
                attempts.append({"draw": draw, "recorded": False})
                continue
            members = row.get("terminal_members")
            attempts.append(
                {
                    "draw": draw,
                    "recorded": True,
                    "count": row["request"]["count"],
                    "seed_entropy": row["seed_entropy"],
                    "quantile": row["count_choice"]["quantile"],
                    "passed": row["success"],
                    "total_power": None if members is None else sum(m[2] for m in members),
                    "calls": row["calls"],
                }
            )
        known = [attempt for attempt in attempts if attempt["recorded"]]
        successful = sorted({attempt["count"] for attempt in known if attempt["passed"]})
        details.append(
            {
                "unit_id": choice.request_id,
                "complete": len(known) == len(attempts),
                "lookup_available": panels.count_metadata[choice.request_id]["lookup_available"],
                "passed": bool(successful),
                "passing_counts": successful,
                "attempts": attempts,
            }
        )
    known = [attempt for row in details for attempt in row["attempts"] if attempt["recorded"]]
    return {
        "scheduled_keys": len(details),
        "complete_keys": sum(row["complete"] for row in details),
        "scheduled_attempts": 4 * len(details),
        "recorded_attempts": len(known),
        "any_success": sum(row["passed"] for row in details),
        "two_different_passing_counts": sum(len(row["passing_counts"]) >= 2 for row in details),
        "lookup_available": sum(row["lookup_available"] for row in details),
        "native_calls": sum(row["calls"] for row in known),
        "chosen_counts": dict(Counter(row["count"] for row in known)),
        "successful_counts": dict(Counter(row["count"] for row in known if row["passed"])),
        "details": details,
    }


def _same_layout_witnesses(rows):
    result = {}
    for family, population in _by(rows, "family").items():
        channels = {}
        for field in FIELD_CHANNELS:
            summaries = [row["physical_errors"][field] for row in population]
            count = sum(item["valid"] for item in summaries)
            squared = sum(item["sum_squared_error"] for item in summaries)
            reference = sum(item["sum_squared_reference"] for item in summaries)
            channels[field] = {
                "valid_values": count,
                "pooled_rmse": float(np.sqrt(squared / count)) if count else None,
                "pooled_relative_l2": float(np.sqrt(squared / reference)) if reference else None,
            }
        checks = [check for row in population for check in row["request_checks"]]
        result[family] = {
            "recorded_states": len(population),
            "checked_request_labels": len(checks),
            "scheduled_states": 39 if family == "held_witness" else 35,
            "states_with_a_pass_flip": sum(
                any(check["pass_flip"] for check in row["request_checks"]) for row in population
            ),
            "factual_pass_became_miss": sum(
                check["factual_measurement"]["success"] and check["pass_flip"] for check in checks
            ),
            "factual_miss_became_pass": sum(
                not check["factual_measurement"]["success"] and check["pass_flip"] for check in checks
            ),
            "field_errors_on_common_valid_values": channels,
        }
    return result


def summarize_assessment(panels, records, epoch, *, data=None):
    """Return matched, age-specific summaries by literal configuration and generation method."""
    if epoch not in (100, 500, 1000):
        raise ValueError("Use one of the declared Thermal review ages: 100, 500, 1000")
    by_method = _index(row for row in records if row["epoch"] == epoch)
    common = next((rows for rows in by_method.values() if next(iter(rows.values()))["method"] == "legal_protected"), {})
    methods = {}
    for label, indexed in by_method.items():
        first = next(iter(indexed.values()))
        method = first["method"]
        result = {
            "method": method,
            "configuration": first["configuration"],
            "operational": bool(first.get("operational")),
            "records": len(indexed),
        }
        methods[label] = result
        if method in ("count_uniform", "count_empirical"):
            result["count_choice"] = _count_choice(panels, indexed)
            continue
        if method == "witness":
            result["diagnostics"] = _same_layout_witnesses(list(indexed.values()))
            continue
        if method == "member_read_intervention":
            result["diagnostics"] = {
                family: len(rows) for family, rows in _by(list(indexed.values()), "family").items()
            }
            continue
        for (family, key, draw, counterpart), row in indexed.items():
            if family not in _FIXED:
                continue
            expected = panels.requests[key]
            if row["request"] != expected.request.to_record() or tuple(row["seed_entropy"]) != expected.seed_for(draw):
                raise ValueError(f"Stored request or paired seed differs from the declared panel for {key} in {label}")
        budgets = {"terminal_first": _fixed_summary(panels, indexed, common, epoch, method, 1, "terminal")}
        result["budgets"] = budgets
        if method == "transport":
            budgets["visited_first"] = _fixed_summary(panels, indexed, common, epoch, method, 1, "visited")
            if any("first_observable_passing_stage" in row for row in indexed.values()):
                budgets["policy_observed_first"] = _fixed_summary(
                    panels, indexed, common, epoch, method, 1, "policy_observed"
                )
        if epoch == 1000 and not result["operational"] and method in (*_INDEPENDENT, *_TRAJECTORY):
            independent = method in _INDEPENDENT
            budgets["five_read_allowance"] = (
                _fixed_summary(panels, indexed, common, epoch, method, 5, "terminal")
                if independent
                else budgets["terminal_first"]
            )
            # Each learned/search draw consumes up to five scheduled reads. Independent starts each consume one.
            ensembles = {"four_draws": _ensemble(panels, indexed, data, 4, "terminal")}
            ensembles["twenty_read_allowance"] = (
                _ensemble(panels, indexed, data, 20, "terminal") if independent else ensembles["four_draws"]
            )
            if method == "transport":
                ensembles["twenty_read_visited"] = _ensemble(panels, indexed, data, 4, "visited")
                if any("first_observable_passing_stage" in row for row in indexed.values()):
                    ensembles["twenty_read_policy_observed"] = _ensemble(panels, indexed, data, 4, "policy_observed")
                result["joint_counterparts"] = _joint_counterparts(panels, indexed)
                result["recovery"] = {
                    family: _recovery(panels, indexed, family) for family in ("raw_repair", "local_recovery")
                }
            result["ensembles"] = ensembles
    return {"epoch": epoch, "methods": methods}


def _flips(details):
    left = sum(row["candidate_passed"] for row in details)
    right = sum(row["reference_passed"] for row in details)
    both = sum(row["candidate_passed"] and row["reference_passed"] for row in details)
    return {
        "complete_units": len(details),
        "candidate_passes": left,
        "reference_passes": right,
        "gains": left - both,
        "losses": right - both,
        "ties": len(details) - left - right + 2 * both,
        "both_pass": both,
        "both_fail": len(details) - left - right + both,
        "net": left - right,
    }


def _cluster_intervals(details):
    groups = _by(details, "cluster")
    if not groups:
        return None
    sizes = np.array([len(rows) for rows in groups.values()], dtype=float)
    differences = np.array([_flips(rows)["net"] for rows in groups.values()], dtype=float)
    # Shared reversal labels connect geometries for resampling. Within each
    # component give each represented geometry one vote, even if it has fewer labels.
    geometry_totals, geometry_counts = [], []
    for cluster, rows in groups.items():
        by_owner = defaultdict(list)
        for row in rows:
            for owner in row.get("held_groups") or (cluster,):
                by_owner[owner].append(row)
        geometry_totals.append(sum(_flips(items)["net"] / len(items) for items in by_owner.values()))
        geometry_counts.append(len(by_owner))
    totals = np.array(geometry_totals)
    counts = np.array(geometry_counts)
    request_weighted = differences.sum() / sizes.sum()
    geometry_weighted = totals.sum() / counts.sum()
    take = np.random.default_rng(EVALUATION_SEED).integers(len(sizes), size=(2000, len(sizes)))
    request_samples = differences[take].sum(axis=1) / sizes[take].sum(axis=1)
    geometry_samples = totals[take].sum(axis=1) / counts[take].sum(axis=1)
    return {
        "clusters": len(groups),
        "weighting_units": int(counts.sum()),
        "public_request_or_pair_clusters": sum(key.startswith("public_") for key in groups),
        "replicates": len(take),
        "seed": EVALUATION_SEED,
        "request_weighted_rate_difference": float(request_weighted),
        "geometry_weighted_rate_difference": float(geometry_weighted),
        "request_weighted_95_percentile_interval": np.quantile(request_samples, (0.025, 0.975)).tolist(),
        "geometry_weighted_95_percentile_interval": np.quantile(geometry_samples, (0.025, 0.975)).tolist(),
        "cluster_counts": {name: _flips(rows) for name, rows in groups.items()},
    }


def _outcome_rows(method, panel, budget):
    if panel == "count_choice":
        return method["count_choice"]["details"]
    if panel in ("ensemble", "ensemble_5pct"):
        rows = method["ensembles"][budget]["details"]
        if panel == "ensemble_5pct":
            return [dict(row, passed=row["qualifying_distinct_pairs"]["5pct"] > 0) for row in rows]
        return rows
    result = method["budgets"][budget][panel]
    return result["pairs"]["details"] if panel in ("magnitude", "reserved") else result["details"]


def compare_assessment(
    summary, candidate, reference, panel="magnitude", budget="terminal_first", reference_budget=None
):
    """Compare exact pass bits on the same scheduled units and bootstrap whole geometry groups."""
    reference_budget = budget if reference_budget is None else reference_budget
    proposed = _outcome_rows(summary["methods"][candidate], panel, budget)
    baseline = _outcome_rows(summary["methods"][reference], panel, reference_budget)
    if [row["unit_id"] for row in proposed] != [row["unit_id"] for row in baseline]:
        raise ValueError("Paired methods must describe the same scheduled cohort and order")
    details = []
    for left, right in zip(proposed, baseline, strict=True):
        if not (left["complete"] and right["complete"]):
            continue
        cluster = left.get("cluster", f"public_request_{left['unit_id']}")
        if cluster != right.get("cluster", cluster):
            raise ValueError(f"Paired methods disagree on the held cluster for {left['unit_id']}")
        details.append(
            {
                "unit_id": left["unit_id"],
                "cluster": cluster,
                "held_groups": left.get("held_groups"),
                "fit_stratum": left.get("fit_stratum"),
                "stencil": left.get("stencil"),
                "candidate_passed": left["passed"],
                "reference_passed": right["passed"],
            }
        )
    return {
        "candidate": candidate,
        "reference": reference,
        "panel": panel,
        "candidate_budget": budget,
        "reference_budget": reference_budget,
        "scheduled_units": len(proposed),
        "units_missing_a_complete_record": len(proposed) - len(details),
        **_flips(details),
        "cluster_bootstrap": _cluster_intervals(details),
        "by_fit_stratum": {stratum: _flips(rows) for stratum, rows in _by(details, "fit_stratum").items()},
        "by_stencil": {stencil: _flips(rows) for stencil, rows in _by(details, "stencil").items()},
        "details": details,
    }
