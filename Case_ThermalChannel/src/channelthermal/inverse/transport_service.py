"""Service budgets from actual dense attempt receipts, without free replacement attempts."""

import itertools
from collections import defaultdict

import numpy as np

from .transport_metrics import _diversity, assessment_method

DIRECT = ("matched_direct", "legal_protected")
POLICIES = ("transport", "bounded_search")


def _prefix(rows, allowance):
    """Keep only whole returned attempts available by the corresponding deadline."""
    seconds = 0.0
    for row in rows:
        seconds += row["elapsed_seconds"]
        if seconds > allowance:
            break
        yield row


def _distinct(rows):
    accepted = [{"row": row, "members": row["terminal_members"]} for row in rows if row["success"]]
    kept, qualifying, _ = _diversity(accepted)
    return len(kept["5pct"]), bool(qualifying["5pct"])


def _account(indexed, keys, pair_keys, size, reference=None, *, alternatives=False):
    """Per-side costs are matched separately so unused work cannot move across requests."""
    successes = {}
    counts, distinct_pairs = [], []
    times, calls, returned = [], [], []
    for key in keys:
        rows = indexed[key][:size]
        if len(rows) != size:
            raise ValueError(f"Missing attempts on {key} for the declared budget")
        if reference is not None:
            rows = list(_prefix(rows, sum(r["elapsed_seconds"] for r in reference[key][: 4 if alternatives else 1])))
        successes[key] = any(row["success"] for row in rows)
        if alternatives:
            count, qualifying = _distinct(rows)
            counts.append(count)
            distinct_pairs.append(qualifying)
        times.append(sum(row["elapsed_seconds"] for row in rows))
        calls.append(sum(row["calls"] for row in rows))
        returned.append(len(rows))
    total = sum(counts)
    return {
        "scheduled": len(keys),
        "attempts": sum(returned),
        "zero_returned": returned.count(0),
        "hits": sum(successes.values()),
        "complete_pairs": sum(successes[a] and successes[b] for a, b in pair_keys),
        "two_distinct": sum(distinct_pairs),
        "distinct": total,
        "seconds": sum(times),
        "reads": sum(calls),
        "reads_per_distinct": sum(calls) / total if total else None,
        "seconds_per_distinct": sum(times) / total if total else None,
    }


def service_profiles(panels, records):
    """Compare like returned sets under fixed caps and measured per-request time."""
    by_method = defaultdict(lambda: defaultdict(list))
    kinds = {}
    two_read = set()
    for row in records:
        method = row["method"]
        if (
            row["epoch"] != 1000
            or method not in DIRECT + POLICIES
            or row["family"] not in ("broad", "magnitude", "joint", "reserved")
        ):
            continue
        label = assessment_method(row)
        by_method[label][row["request_id"]].append(row)
        kinds[label] = method
        if row.get("operational"):
            two_read.add(label)
    for groups in by_method.values():
        for key, rows in groups.items():
            rows.sort(key=lambda row: row["draw"])
            if [row["draw"] for row in rows] != list(range(len(rows))):
                raise ValueError(f"Repeated or missing attempt in the measured prefix for {key}")
    pairs = [(p["near"], p["far"]) for p in panels.magnitude_pairs]
    contrasts = [(p["low"], p["high"]) for p in panels.pairs]
    demand = [key for pair in pairs for key in pair]
    sections = {
        "magnitude": (demand, pairs),
        "primary": (panels.primary_ids, ()),
        "reversal": (panels.broad_ids, contrasts),
        "joint": (panels.joint_ids, ()),
        "alternatives": (panels.small_ids, ()),
        "small": (panels.small_ids, ()),
    }
    result = {}
    for label, groups in by_method.items():
        independent = kinds[label] in DIRECT
        result[label] = {}
        for section, (keys, pair_keys) in sections.items():
            timed_subset = section in ("magnitude", "small")
            if label in two_read and not timed_subset:
                continue
            alternatives = section == "alternatives"
            size = (5 if independent else 1) * (4 if alternatives else 1)
            caps = [_account(groups, keys, pair_keys, n, alternatives=alternatives) for n in range(1, size + 1)]
            matched = {}
            for policy, reference in by_method.items():
                if kinds[policy] == "transport" and (policy not in two_read or timed_subset):
                    matched[policy] = _account(groups, keys, pair_keys, size, reference, alternatives=alternatives)
            result[label][section] = {"by_attempt": caps, "within_policy_time": matched}
    return result


def stage_response(paths, field_std):
    """Score the next measurement against the *old* proposed field on its requested coordinates.

    Current terms are independent differences; use equal cell measures. This analysis
    uses each actual field even for the control that cannot observe the intermediate stages.
    """
    from .assembly_bank import FIELD_CHANNELS

    details = []
    for row in paths:
        states = row["trajectory"]["states"]
        for old, new in itertools.pairwise(states):
            if (
                new["stage"] != old["stage"] + 1
                or not old["measurable"]
                or not new["measurable"]
                or "fields" not in old
            ):
                continue
            before = after = 0.0
            terms = []
            for term, previous, current in zip(row["request"]["terms"], old["terms"], new["terms"], strict=True):
                indices = [int(support["name"][1:]) for support in term["supports"]]
                if term["reducer"] != "difference" or len(indices) != 2:
                    raise ValueError("Phase diagnostics require the declared two-point differences")
                channel = FIELD_CHANNELS.index(term["channel"])
                observed = np.array([old["fields"][i][channel] for i in indices])
                updated = np.array([new["fields"][i][channel] for i in indices])
                correction = previous["correction"]
                proposed = observed + np.array([0.5, -0.5]) * correction
                scale = previous["scale"]
                measure = row["request"]["query_support"]["representative_area"] / field_std[channel] ** 2
                before += float(measure * np.sum((observed - proposed) ** 2))
                after += float(measure * np.sum((updated - proposed) ** 2))
                cutoff = 32 * np.finfo(np.float32).eps * scale
                ratio = (current["value"] - previous["value"]) / correction if abs(correction) > cutoff else None
                estimate = float(proposed[0] - proposed[1])
                violation = (
                    max(
                        0.0,
                        term["lower"] - estimate if term["lower"] is not None else 0.0,
                        estimate - term["upper"] if term["upper"] is not None else 0.0,
                    )
                    / scale
                )
                terms.append(
                    {
                        "channel": term["channel"],
                        "was_passing": previous["met"],
                        "now_passing": current["met"],
                        "correction": correction,
                        "ratio": ratio,
                        "proposed_violation": violation,
                    }
                )
            details.append(
                {
                    "request_id": row["request_id"],
                    "stage": old["stage"],
                    "initial_pass": states[0]["success"],
                    "final_pass": row["success"],
                    "before": before**0.5,
                    "after": after**0.5,
                    "terms": terms,
                    "cost_of_projection": row["trajectory"]["actions"][old["stage"]]["correction"],
                }
            )
    return details
