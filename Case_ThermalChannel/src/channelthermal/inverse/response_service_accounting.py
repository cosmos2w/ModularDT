"""Use paid Thermal observations and whole returned attempts to compare service costs."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

import numpy as np

from .transport_geometry import MEMBER_RANGE
from .transport_metrics import _start, load_assessment_records

BALANCED = "Balanced_Field_Assembly"
HISTORICAL_CONTROLS = {
    BALANCED: ("matched_direct", 5, 20),
    "Residual_Field_Assembly": ("matched_direct", 5, 20),
    "Protected_Start": ("legal_protected", 5, 20),
    "Local_Search": ("bounded_search", 1, 4),
    "Measured_FIT": ("factual_lookup", 1, 1),
    "Refreshed_Member_Transport": ("transport", 1, 4),
}


def index_services(rows):
    indexed = defaultdict(dict)
    for row in rows:
        label = row["treatment"], row["seed"], row["method"]
        key = row["family"], row["request_id"], row["draw"], row.get("related_request_id")
        if key in indexed[label]:
            raise ValueError(f"Duplicate response attempt for {label}: {key}")
        if type(row["draw"]) is not int or row["draw"] < 0:
            raise ValueError(f"Invalid draw index for {label}: {key}")
        for name in ("calls", "seconds", "executed_calls", "executed_seconds"):
            if name in row and (not isfinite(row[name]) or row[name] < 0):
                raise ValueError(f"Invalid {name} for {label}: {key}")
        indexed[label][key] = row
    return indexed


def draws(index, family, key, count):
    return [index.get((family, key, draw, None)) for draw in range(count)]


def initial_measurement(row):
    if row is None:
        return None
    if row["method"] == "repair":
        return next((part.get("measurement") for part in row["prefix"] if part.get("success")), None)
    if row["method"] == "independent":
        return None
    states = row.get("states")
    return states[0].get("measurement") if states else row.get("initial_measurement")


def root_calls(row):
    states = row.get("states") or []
    return row.get("root_calls", states[0]["calls"] if states else 0)


def pay_attempts(rows, *, share_root=False, stop_on_pass=False, deadline=None):
    """Count whole completed attempts available by the deadline of this direction."""
    calls = 0
    seconds = 0.0
    completed = []
    first_calls = first_seconds = None
    standalone = True
    for row in rows:
        if row is None:
            break
        next_calls, next_seconds = row["calls"], row["seconds"]
        if share_root and completed:
            next_calls -= root_calls(row)
            next_seconds -= row.get("root_seconds", 0.0)
        if row.get("method") == "repair" and stop_on_pass and row.get("initial_pass"):
            for index, attempt in enumerate(row["prefix"]):
                if attempt["success"]:
                    next_calls = sum(part["calls"] for part in row["prefix"][: index + 1])
                    next_seconds = row["first_pass_seconds"]
                    break
        if next_calls < 0 or next_seconds < -1e-9:
            raise ValueError(f"Invalid charge for {row.get('request_id')} draw {row.get('draw')}")
        next_seconds = max(next_seconds, 0.0)
        if deadline is not None and seconds + next_seconds > deadline:
            break
        seconds += next_seconds
        calls += next_calls
        completed.append(row)
        standalone &= bool(row.get("standalone_timing", False))
        if row["success"] and first_calls is None:
            first_calls, first_seconds = calls, seconds
            if stop_on_pass:
                break
    return completed, {
        "completed_attempts": len(completed),
        "returned_designs": sum(row.get("terminal_members") is not None for row in completed),
        "hit": any(row["success"] for row in completed),
        "reads": calls,
        "seconds": seconds,
        "reads_to_first_hit": first_calls,
        "seconds_to_first_hit": first_seconds,
        "standalone_timing": bool(completed) and standalone,
    }


def _layout_delta(left, right):
    if left is None or right is None:
        return 0.0 if left is right else None
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    return float(np.abs((left - right) / MEMBER_RANGE).max(initial=0.0))


def prefix_difference(candidate, reference):
    """Check protected draw equivalence, including exact native pass bits and actual layout."""
    start = _layout_delta((candidate.get("start") or {}).get("members"), (reference.get("start") or {}).get("members"))
    terminal = _layout_delta(candidate.get("terminal_members"), reference.get("terminal_members"))
    left = (candidate.get("measurement") or {}).get("terms", ())
    right = (reference.get("measurement") or {}).get("terms", ())
    values = []
    same_support = len(left) == len(right)
    same_pass = candidate["success"] == reference["success"]
    for a, b in zip(left, right):
        first, second = a.get("value"), b.get("value")
        same_support &= (first is None) == (second is None)
        same_pass &= a.get("met") == b.get("met")
        if first is not None and second is not None:
            values.append(abs(first - second) / (b.get("scale") or 1.0))
    operation = max(values, default=0.0)
    issues = []
    if start is None or start > 1e-9 or candidate.get("member_ids") != reference.get("member_ids"):
        issues.append("protected_source")
    if terminal is None or terminal > 2e-6:
        issues.append("decoded_layout")
    if not same_support:
        issues.append("observation_support")
    if operation > 2e-6:
        issues.append("operation_precision")
    if not same_pass:
        issues.append("exact_pass")
    if candidate["calls"] != reference["calls"] or bool(candidate.get("failure")) != bool(reference.get("failure")):
        issues.append("charged_attempt")
    return {
        "issues": issues,
        "source_range_fraction_max": start,
        "terminal_range_fraction_max": terminal,
        "operation_iqr_fraction_max": operation,
    }


def prefix_audit(comparisons):
    compared = unavailable = 0
    issues = Counter()
    different = []
    maxima = defaultdict(float)
    for identity, candidate, reference in comparisons:
        if candidate is None or reference is None:
            unavailable += 1
            continue
        compared += 1
        difference = prefix_difference(candidate, reference)
        for measure, value in difference.items():
            if measure != "issues" and value is not None:
                maxima[measure] = max(maxima[measure], value)
        if difference["issues"]:
            issues.update(difference["issues"])
            different.append(dict(request_id=identity[0], draw=identity[1], **difference))
    return {
        "compared": compared,
        "unavailable": unavailable,
        "mismatched": len(different),
        "issues": dict(issues),
        "maxima": dict(maxima),
        "differences": different,
        "tolerances": {"source_range_fraction": 1e-9, "terminal_range_fraction": 2e-6, "operation_iqr_fraction": 2e-6},
        "equivalent": bool(compared) and not (unavailable or different),
    }


def historical_attempts(directory, panels):
    """Read archived R4 count controls and reject any row outside its matched saved seed law."""
    if directory is None:
        return {}, {}
    controls, audits = {}, {}
    for name, (kind, _, _) in HISTORICAL_CONTROLS.items():
        shards = sorted((Path(directory) / name).glob("shard_*.jsonl*"))
        shards = [shard for shard in shards if shard.name.endswith((".jsonl", ".jsonl.gz"))]
        expected_families = {"broad", "magnitude", "reserved", "joint"}
        indexed = {}
        mismatched = []
        for path in shards:
            for row in load_assessment_records(path):
                if row["method"] != kind or row.get("operational") or row["family"] not in expected_families:
                    continue
                family, request, draw = row["family"], row["request_id"], row["draw"]
                public = panels.requests.get(request)
                if public is None or row["epoch"] != 1000 or tuple(row["seed_entropy"]) != public.seed_for(draw):
                    mismatched.append({"request_id": request, "draw": draw, "family": family})
                    continue
                key = family, request, draw, None
                if key in indexed:
                    raise ValueError(f"Duplicate historical response control row for {name}: {key}")
                initial = None
                if row.get("trajectory", {}).get("states"):
                    initial = row["trajectory"]["states"][0]
                elif row.get("search", {}).get("trials"):
                    initial = row["search"]["trials"][0].get("score")
                elif kind == "legal_protected":
                    initial = row.get("measurement")
                indexed[key] = {
                    **{
                        key: row[key]
                        for key in (
                            "request_id",
                            "family",
                            "draw",
                            "member_ids",
                            "terminal_members",
                            "measurement",
                            "success",
                            "calls",
                            "failure",
                        )
                        if key in row
                    },
                    "method": kind,
                    "start": _start(row),
                    "initial_measurement": initial,
                    "seconds": row.get("elapsed_seconds", 0.0),
                }
        if indexed:
            controls[name] = indexed
        audits[name] = {"matched_rows": len(indexed), "unmatched_rows": mismatched, "shards": len(shards)}
    return controls, audits
