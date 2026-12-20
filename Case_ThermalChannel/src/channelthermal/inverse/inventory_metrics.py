"""Score complete verified ensembles and paired differences at source-family resolution."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from .inventory_geometry import separation


def discrete_record(draw):
    """Ignore arbitrary newborn names and retain survivor correspondence and exact activity."""
    return (tuple(sorted(draw["survivors"])), tuple(sorted(draw["deleted"])), len(draw["births"]),
            tuple(map(tuple, draw["active"])))


def score_draws(draws, *, threshold=.05):
    """Compute success and off-diagonal events inside one fixed input and seed."""
    if len(draws) != 8 or [d["index"] for d in draws] != list(range(8)):
        raise ValueError("An ensemble must contain eight ordered, unscreened draws")
    passes = [d for d in draws if d["legal"] and d["pass"]]
    pairs = []
    for first, second in combinations(passes, 2):
        distance = separation(first["members"], second["members"], left_ids=first["member_ids"],
                              right_ids=second["member_ids"])
        pairs.append(dict(indices=(first["index"], second["index"]), **distance,
                          same_count=len(first["members"]) == len(second["members"]),
                          same_record=discrete_record(first) == discrete_record(second),
                          different_class=first["kind"] != second["kind"]))
    separated = [pair for pair in pairs if pair["distance"] > threshold and not pair["duplicate"]]
    legal = [d for d in draws if d["legal"]]
    unique = {tuple(sorted(map(tuple, draw["members"]))) for draw in legal}
    distinct_passes = {tuple(sorted(map(tuple, draw["members"]))) for draw in passes}
    unknown = sum(d["verification_status"] == "unverified_solver" for d in draws)
    metrics = dict(
        P1=len(passes) / 8, first=int(draws[0]["legal"] and draws[0]["pass"]), H8=int(bool(passes)),
        D8=int(bool(separated)), M8=int(any(p["different_class"] for p in separated)),
        same_record=int(any(p["same_record"] for p in separated)),
        same_count=int(any(p["same_count"] for p in separated)),
        spatial=int(any(p["spatial"] > threshold for p in pairs)),
        spatial_same_count=int(any(p["same_count"] and p["spatial"] > threshold for p in pairs)),
        separated_025=int(any(p["distance"] > .025 for p in pairs)),
        separated_100=int(any(p["distance"] > .10 for p in pairs)),
        raw_legal=sum(d["raw_legal"] for d in draws) / 8,
        legal=len(legal) / 8, repair=sum(not d["raw_legal"] for d in legal) / 8,
        held=sum(d["kind"] == "hold" for d in draws) / 8,
        duplicate=(len(legal) - len(unique)) / 8, unique_success=len(distinct_passes),
        hits=len(passes), two_pass=int(len(passes) >= 2), two_distinct=int(len(distinct_passes) >= 2),
        any_edit=int(any(d["kind"] != "hold" for d in legal)),
        addition=int(any(d["kind"] == "net_increase" for d in passes)),
        removal=int(any(d["kind"] == "net_decrease" for d in passes)),
        replacement=int(any(d["kind"] == "replacement" for d in passes)),
        raw_pass=sum(d["raw_legal"] for d in passes) / 8, repaired_pass=sum(not d["raw_legal"] for d in passes) / 8,
        unknown=unknown, optimistic_P1=(len(passes) + unknown) / 8,
    )
    if unknown:
        possible = [dict(d, **{"pass": True}, verification_status="optimistic") if
                    d["verification_status"] == "unverified_solver" else d for d in draws]
        optimistic, _ = score_draws(possible, threshold=threshold)
        metrics.update(optimistic_D8=optimistic["D8"], optimistic_H8=optimistic["H8"])
    else:
        metrics.update(optimistic_D8=metrics["D8"], optimistic_H8=metrics["H8"])
    return metrics, pairs


def aggregate_roots(rows, columns):
    """Equal request-family weights. Keep independent physical source clusters intact."""
    values = defaultdict(dict)
    for row in rows:
        key = row["panel"], row["family_id"], row["model_seed"]
        if row["stratum"] in values[key]:
            raise ValueError("Duplicate packet in root summary")
        values[key][row["stratum"]] = np.array([row[k] for k in columns])
    output = {}
    for key, items in values.items():
        if len(items) == 1:
            output[key] = next(iter(items.values()))
        else:
            composition = "held_composition" if "held_composition" in items else "permitted_composition"
            if set(items) != {"opposed_positive", "opposed_negative", "shared_multi_answer", composition}:
                raise ValueError("Missing matched request")
            pair = (items["opposed_positive"] + items["opposed_negative"]) * .5
            output[key] = (pair + items["shared_multi_answer"] + items[composition]) / 3
    return output


def paired_summary(first, second, columns, *, draws=2000, seed=20261219):
    """Bootstrap whole roots inside each stratum, preserving requests and three model seeds."""
    left, right = aggregate_roots(first, columns), aggregate_roots(second, columns)
    if left.keys() != right.keys() or not left:
        raise ValueError("Mismatched source families, panels or seeds")
    rng = np.random.default_rng(seed)
    strata, resamples, effects, by_seed = {}, [], [], []
    for panel in sorted({k[0] for k in left}):
        families = sorted({k[1] for k in left if k[0] == panel})
        difference = np.stack([[left[panel, root, s] - right[panel, root, s] for s in range(3)]
                               for root in families])
        roots = difference.mean(1)
        by_seed.append(difference.mean(0))
        effects.append(roots.mean(0))
        resamples.append(roots[rng.integers(0, len(roots), (draws, len(roots)))].mean(1))
        strata[panel] = dict(n=len(roots), gained=(roots > 1e-12).sum(0), lost=(roots < -1e-12).sum(0),
                             by_seed_gained=(difference > 1e-12).sum(0), by_seed_lost=(difference < -1e-12).sum(0),
                             effect=effects[-1], seed_effect=by_seed[-1],
                             interval=np.percentile(resamples[-1], [2.5, 97.5], axis=0))
    return dict(columns=list(columns), strata=strata, effect=np.mean(effects, axis=0), seed_effect=np.mean(by_seed, axis=0),
                interval=np.percentile(np.mean(resamples, axis=0), [2.5, 97.5], axis=0))


def solver_budget(draws, *, threshold=.05):
    """Replay one unscreened request under matched proposal and independent solve caps.

    Each request starts with the allowed source and reference archive. Submitted
    retries cost an attempt each. Charge a shared new solve once per request even
    if another treatment issued the same design. A failed or exhausted stream
    can never earn a time saving by censoring its misses.
    """
    if [draw["index"] for draw in draws] != list(range(8)):
        raise ValueError("Budget comparison requires eight draws in issue order")
    seen_jobs, passed = set(), {}
    calls = 0
    first = separated = None
    metrics = {}
    for slot, draw in enumerate(draws, 1):
        solver = draw.get("solver")
        if draw["legal"] and solver and not draw.get("physical_hold"):
            key = draw["physical_id"]
            if key not in seen_jobs:
                seen_jobs.add(key)
                attempts = sum(entry["event"] == "submitted" for entry in solver.get("attempts", ()))
                if not attempts and solver["status"] != "reused":
                    raise ValueError("New physical design lacks its solver attempt ledger")
                calls += attempts
            if draw["pass"]:
                design = tuple(sorted(map(tuple, draw["members"])))
                if design not in passed:
                    if first is None:
                        first = calls
                    if separated is None and any(
                        separation(previous, design)["distance"] > threshold for previous in passed
                    ):
                        separated = calls
                    passed[design] = calls
        if slot in (1, 2, 4, 8):
            metrics[f"distinct_slot_{slot}"] = len(passed)
            metrics[f"hit_slot_{slot}"] = int(bool(passed))
            metrics[f"separated_slot_{slot}"] = int(separated is not None)
    for cap in (1, 2, 4, 8):
        metrics[f"distinct_at_{cap}"] = sum(n <= cap for n in passed.values())
        metrics[f"hit_at_{cap}"] = int(first is not None and first <= cap)
        metrics[f"separated_at_{cap}"] = int(separated is not None and separated <= cap)
    metrics.update(attempts=calls, restricted_first=min(first if first is not None else 8, 8),
                   restricted_separated=min(separated if separated is not None else 8, 8))
    return metrics
