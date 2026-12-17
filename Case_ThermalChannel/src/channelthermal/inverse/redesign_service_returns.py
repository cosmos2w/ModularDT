"""Exact return policies and held-calibration summaries for Thermal redesign."""

from collections import defaultdict

import numpy as np

from .local_assembly_assessment import design_distance

RETURN_POLICIES = ("first_honf", "interior_honf", "interior_corrected")


def layout_distance(members, reference):
    result = design_distance(members, reference)
    if result is not None:
        result["power_rms"] = result["attribute_rms"]
        result["legacy_rms"] = max(result["position_rms"], result["power_rms"])
    return result


def inward_margin(values, bands):
    return np.min(np.minimum(values - bands.lower, bands.upper - values) / bands.scales, axis=-1)


def is_eligible(state, policy):
    if state is None or not state["distance_eligible"]:
        return False
    key = "corrected_honf_pass" if policy == "interior_corrected" else "raw_honf_pass"
    return state[key]


def _margin_key(state, policy):
    key = "corrected_margin" if policy == "interior_corrected" else "raw_margin"
    margin = state[key]
    return float("-inf") if margin is None else margin


def stops_on(state, policy, allowance):
    if not is_eligible(state, policy):
        return False
    if policy == "first_honf":
        return True
    # Strict separation from the error bound protects open endpoints, too.
    return allowance is not None and _margin_key(state, policy) > allowance


def return_at_reads(row, cap, *, policy=None, stop_margin=None, truncate_stopping=None):
    """Use the actual measured candidates and the specified cap's return rule.

    A one-path run can be truncated under a different stopping rule only when
    its actions used the same fixed planning law. Branch and multi-source
    allocations have their own caps, which must have been executed.
    """
    config = row["configuration"]
    if not 1 <= cap <= config["read_limit"]:
        raise ValueError("The return cap must be within the recorded service allowance")
    if cap < config["read_limit"] and (
        config["branches"] > 1 or config["source_policy"] in ("restart", "fixed_modes")
        or config["scorer"] == "successor"
    ):
        raise ValueError("This cap changes the recorded action policy and needs an independent execution")
    policy = config["return_policy"] if policy is None else policy
    if policy not in RETURN_POLICIES:
        raise ValueError(f"Unknown return policy {policy}")
    allowance = config["stop_margin"] if stop_margin is None else stop_margin
    if allowance is not None and (not np.isfinite(allowance) or allowance < 0.0):
        raise ValueError("The stopping error allowance must be finite and nonnegative")
    if truncate_stopping is None:
        truncate_stopping = config["source_policy"] in ("feedback", "unchanged", "balanced") and config["branches"] == 1
    states = [state for state in row["states"] if state["read"] <= cap]
    if truncate_stopping:
        first = next((index for index, state in enumerate(states) if stops_on(state, policy, allowance)), None)
        if first is not None:
            states = states[: first + 1]
    readable = [state for state in states if state["measurement"] and state["measurement"]["measurable"]]
    eligible = [state for state in readable if is_eligible(state, policy)]
    if policy == "first_honf":
        selected = eligible[0] if eligible else readable[-1] if readable else None
    else:
        selected = max(eligible or readable, key=lambda state: _margin_key(state, policy), default=None)
    # Preserve a failed dense attempt's submitted input for offline verification
    # when this is the only available design.
    if selected is None and states:
        selected = states[-1]
    last = states[-1] if states else None
    at_cap = last is not None and (last["read"] == cap or len(states) < len(row["states"]))
    elapsed = last["seconds"] if at_cap else row["seconds"]
    tried = sum(state["attempted"] for state in states)
    declared = bool(eligible)
    protected = declared and policy != "first_honf" and stops_on(selected, policy, allowance)
    first_hit = eligible[0] if eligible else None
    distinct = []
    for state in eligible:
        if not any(layout_distance(state["members"], prior["members"])["state_exact"] for prior in distinct):
            distinct.append(state)
    robust_interior_empty = False
    if allowance is not None and policy != "first_honf" and selected and selected["measurement"]:
        robust_interior_empty = any(
            (term["value"] is not None and term["tolerance"] <= allowance * score["scale"]) or (
                term["value"] is None and term["lower"] is not None and term["upper"] is not None
                and (term["upper"] - term["lower"]) <= 2 * allowance * score["scale"]
            )
            for term, score in zip(row["request"]["terms"], selected["measurement"]["terms"], strict=True)
        )
    return {
        "allowance": cap,
        "policy": policy,
        "stop_margin": allowance,
        "success": declared,
        "declared": declared,
        "raw_honf_pass": bool(selected and selected["raw_honf_pass"]),
        "corrected_honf_pass": bool(selected and selected["corrected_honf_pass"]),
        "initial_pass": row["initial_pass"],
        "rescued": declared and not row["initial_pass"],
        "low_confidence": policy != "first_honf" and declared and not protected,
        "robust_interior": protected,
        "robust_interior_empty": robust_interior_empty,
        "abstained": not declared and (policy != "first_honf" or not readable),
        "failure": None if declared else selected["failure"] if selected and selected["failure"] else (
            row["failure"] if not at_cap else None
        ),
        "calls": sum(state["calls"] for state in states),
        "dense_attempts": tried,
        "attempted_reads": tried,
        "sparse_calls": 0,
        "seconds": elapsed,
        "terminal_members": selected["members"] if selected is not None else None,
        "measurement": selected["measurement"] if selected is not None else None,
        "corrected_measurement": selected["corrected_measurement"] if selected is not None else None,
        "selected_read": selected["read"] if selected is not None else None,
        "selected_branch": selected["branch"] if selected is not None else None,
        "distance": selected["distance"] if selected is not None else None,
        "first_pass_calls": None if first_hit is None else sum(
            state["calls"] for state in states if state["read"] <= first_hit["read"]
        ),
        "first_pass_seconds": None if first_hit is None else first_hit["seconds"],
        "declaration_seconds": elapsed if declared else None,
        "retained_candidate_count": len(eligible),
        "eligible_reads": [state["read"] for state in eligible],
        "distinct_eligible_reads": [state["read"] for state in distinct],
    }


def calibration_paths(rows, physical_values, *, corrected=False, quantile=0.9):
    """Estimate a higher empirical quantile of complete held-path residual maxima.

    Each row is an untruncated calibration service. The independent-label map
    uses (request_id, one-based paid read) and contains native operation values.
    A missing or unavailable term leaves its whole path out of this estimate.
    """
    if not 0 < quantile < 1:
        raise ValueError("The calibration quantile must lie strictly inside (0, 1)")
    paths = []
    measurements = []
    path_law = None
    for row in rows:
        config = row["configuration"]
        if config["early_stop"] or config["stop_margin"] is not None:
            raise ValueError("Calibrate from a fixed action law with early stopping disabled")
        if row.get("data_role") != "calibration":
            raise ValueError("Calibration requires rows reserved for the calibration role")
        current_law = {
            **{key: value for key, value in config.items() if key not in ("return_policy", "return_caps")},
            "model_configuration": row["model_configuration"], "model_epoch": row["model_epoch"], "seed": row["seed"],
        }
        if path_law is not None and current_law != path_law:
            raise ValueError("Fit a separate error allowance for each model and fixed action law")
        path_law = current_law
        request_id = row["request_id"]
        terms = row["request"]["terms"]
        observations = []
        for state in row["states"]:
            measured = state["corrected_measurement"] if corrected else state["measurement"]
            observed = None if measured is None else measured["terms"]
            reference = physical_values.get((request_id, state["read"]))
            if observed is None or reference is None or len(reference) != len(terms):
                break
            current = np.asarray([term["value"] for term in observed], dtype=float)
            target = np.asarray(reference, dtype=float)
            scales = np.asarray([term.get("scale") for term in observed], dtype=float)
            if not (np.isfinite(current).all() and np.isfinite(target).all() and (scales > 0).all()):
                break
            for term, error in zip(terms, np.abs(current - target) / scales, strict=True):
                observations.append({
                    "request_id": request_id, "read": state["read"], "channel": term["channel"],
                    "movement_rms": state["step_rms"], "error": float(error),
                })
        complete = bool(observations) and len(observations) == len(row["states"]) * len(terms)
        maximum = max((item["error"] for item in observations), default=None) if complete else None
        paths.append({"request_id": request_id, "max_error": maximum, "paid_attempts": row["dense_attempts"]})
        if complete:
            measurements.extend(observations)
    maxima = [item["max_error"] for item in paths if item["max_error"] is not None]
    margin = float(np.quantile(maxima, quantile, method="higher")) if maxima else None
    return {
        "method": "higher empirical quantile of per-request path maxima",
        "quantile": quantile,
        "corrected": corrected,
        "path_law": path_law,
        "margin": margin,
        "paths": paths,
        "complete_paths": len(maxima),
        "incomplete_paths": len(paths) - len(maxima),
        "paid_attempts": sum(item["paid_attempts"] for item in paths),
        "measurements": measurements,
    }


def calibration_coverage(calibration, allowance):
    """Summarize a predeclared allowance on separately supplied measured paths."""
    if allowance is None:
        return None
    paths = [row["max_error"] for row in calibration["paths"] if row["max_error"] is not None]
    groups = defaultdict(list)
    for item in calibration["measurements"]:
        size = item["movement_rms"]
        movement = "hold_or_source" if not size else "at_most_3pct" if size <= 0.03 else "over_3pct"
        for stratum, key in (("channel", item["channel"]), ("read", str(item["read"])), ("movement", movement)):
            groups[stratum, key].append(item["error"])
    counts = {"paths": {"covered": sum(error <= allowance for error in paths), "total": len(paths)}}
    for (stratum, key), errors in groups.items():
        counts.setdefault(stratum, {})[key] = {"covered": sum(error <= allowance for error in errors), "total": len(errors)}
    return counts
