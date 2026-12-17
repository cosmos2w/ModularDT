"""Choose and validate one Thermal motion from a current signed response tensor."""

from dataclasses import dataclass
from hashlib import blake2b
from math import fsum
from time import perf_counter

import numpy as np

from honf_inverse_core.assembly.response_covariance import ChangeCovariance, fit_change_covariance, lift_change
from honf_inverse_core.assembly.response_solver import (
    MotionRegion,
    auxiliary_motion,
    mode_motion,
    nearest_joint_increment,
    predicted_opportunity,
    primary_motion,
)

from .assembly_bank import FIELD_CHANNELS
from .response_motion_terms import ResponseTerms, compile_response_terms, field_validity
from .transport_geometry import MEMBER_RANGE

REQUIRED_QUERIES = "Required_Queries"
EIGHT_QUERY_STABILITY = "Eight_Query_Stability"
EIGHT_QUERY_COVARIANCE = "Eight_Query_Covariance"
PUBLIC_QUERY_COVARIANCE = "Public_Query_Covariance"
QUERY_VARIANTS = (REQUIRED_QUERIES, EIGHT_QUERY_STABILITY, EIGHT_QUERY_COVARIANCE, PUBLIC_QUERY_COVARIANCE)


@dataclass(frozen=True)
class ResponseMotion:
    members: np.ndarray | None
    status: str
    terms: ResponseTerms
    predicted_change: np.ndarray | None
    audit: dict


def persistent_mode(member_ids, free, seed):
    """Sample exchangeable persistent normals keyed by original member and free axis."""
    free = np.asarray(free, dtype=bool)
    if free.shape != (len(member_ids), 3):
        raise ValueError("A persistent Thermal mode needs the free axes of every original member")
    mode = np.zeros_like(free, dtype=float)
    for member, axis in np.argwhere(free):
        member_id = member_ids[member]
        if isinstance(member_id, np.generic):
            member_id = member_id.item()
        key = repr((int(seed), member_id, int(axis))).encode("utf-8")
        hashed = int.from_bytes(blake2b(key, digest_size=16).digest(), "little")
        mode[member, axis] = np.random.default_rng(hashed).standard_normal()
    if free.any():
        mode[free] /= np.sqrt(fsum(mode[free] ** 2) / np.count_nonzero(free))
    return mode


def fit_response_covariance(bank) -> ChangeCovariance:
    """Use the signed bank's FIT finite changes and declared response eligibility."""
    edits = [edit for edit in bank.edits if edit.family != "hold" and bank.base_by_id[edit.base_id].partition == "FIT"]
    mask = np.asarray(bank.field_label_mask, dtype=bool)
    changes = np.stack([edit.field_delta for edit in edits]) if edits else np.empty((0, *mask.shape))
    valid = np.stack([edit.label_valid for edit in edits]) & mask if edits else np.empty_like(changes, dtype=bool)
    return fit_change_covariance(changes, valid, (edit.base_id for edit in edits), bank.field_scales)


def _region(geometry, members, step_fraction):
    planes = geometry.current_planes(members)
    # Leave room for native float64 decoding at interior bounds while retaining hold on an active face.
    slack = planes.slack - np.clip(planes.slack, 0.0, 1e-10)
    return MotionRegion(
        planes.matrix * MEMBER_RANGE, slack, planes.labels, planes.power_rows, geometry.free, step_fraction
    )


def _auxiliary(region, terms, response, primary, observations, fields, valid, jacobian, variant, covariance):
    if covariance.supported.shape != terms.rows.shape[1:]:
        raise ValueError("FIT covariance must follow the same public positions and field channels")
    valid = field_validity(fields, valid)
    eligible = covariance.supported & valid
    required_positions = terms.rows.any(axis=(0, 2))
    available = eligible.any(axis=1) & ~required_positions
    compiler = observations.compiler
    cells = compiler.cell_indices
    extra = {
        "status": "no_valid_extra_rows",
        "rows": [],
        "required_cell_ids": cells[required_positions].tolist(),
        "unavailable_optional_cell_ids": cells[
            covariance.supported.any(axis=1) & ~eligible.any(axis=1) & ~required_positions
        ].tolist(),
        "ineligible_current_channel_rows": int(
            np.count_nonzero(covariance.supported & ~valid & ~required_positions[:, None])
        ),
    }
    if not available.any():
        return primary, extra
    rows = terms.rows.reshape(len(terms.values), -1)
    desired, nearest = nearest_joint_increment(terms.planning, rows)
    extra["joint_increment_solve"] = nearest
    if desired is None:
        extra["status"] = "joint_planning_increment_failed"
        return primary, extra
    lift, leakage = lift_change(covariance, rows, desired, terms.planning.scales)
    extra["desired_required_change"] = desired.tolist()
    extra["scaled_lift_reproduction_error"] = leakage.tolist()
    if not np.isfinite(lift).all() or np.abs(leakage).max(initial=0.0) > 1e-8:
        extra["status"] = "covariance_lift_did_not_reproduce_required_rows"
        return primary, extra
    magnitude = np.linalg.norm(np.where(eligible, lift, 0.0), axis=1)
    indices = np.flatnonzero(available)
    indices = indices[np.lexsort((cells[indices], -magnitude[indices]))]
    if variant != PUBLIC_QUERY_COVARIANCE:
        indices = indices[: max(0, 8 - np.count_nonzero(required_positions))]
    if not len(indices):
        return primary, extra
    position_rows = [(pos, channel) for pos in indices for channel in np.flatnonzero(eligible[pos])]
    positions, channels = np.asarray(position_rows).T
    channel_scales = covariance.channel_scale[channels]
    standardized = lift[positions, channels]
    target = np.zeros_like(standardized) if variant == EIGHT_QUERY_STABILITY else standardized
    extra_response = jacobian[positions, channels] / channel_scales[:, None, None]
    query_measure = compiler.domain["lx"] * compiler.domain["ly"] / len(compiler.query_ids)
    measures = np.full(len(positions), query_measure)
    extra["rows"] = [
        {
            "query_index": int(pos),
            "query_id": compiler.query_ids[pos],
            "cell_id": int(cells[pos]),
            "channel_index": int(ch),
            "channel": FIELD_CHANNELS[ch],
            "measure": float(measure),
            "scale": float(scale),
            "standardized_lift": float(lift_value),
            "target_change": float(goal * scale),
        }
        for pos, ch, measure, scale, lift_value, goal in zip(
            positions,
            channels,
            measures,
            channel_scales,
            standardized,
            target,
            strict=True,
        )
    ]
    extra["total_measure"] = float(measures.sum())
    extra["selected_cell_ids"] = cells[indices].tolist()
    if not np.isfinite(extra_response[:, region.free]).all():
        extra["status"] = "nonfinite_optional_response"
        return primary, extra
    fit = auxiliary_motion(region, response, terms.planning, primary, extra_response, target, measures)
    extra["solve"] = fit.audit
    extra["status"] = "applied" if fit.motion is not None else "auxiliary_solver_failed"
    return (primary if fit.motion is None else fit.motion), extra


def _auxiliary_predictions(extra, jacobian, free, primary, refined, intended, accepted):
    if not extra["rows"] or extra["status"] == "nonfinite_optional_response":
        return
    estimates = {"primary": primary, "auxiliary": refined, "intended": intended, "accepted": accepted}
    for stage, motion in estimates.items():
        if motion is None:
            continue
        errors = []
        weights = []
        for row in extra["rows"]:
            change = float(jacobian[row["query_index"], row["channel_index"]][free] @ motion[free])
            row[f"predicted_{stage}_change"] = change
            errors.append(((change - row["target_change"]) / row["scale"]) ** 2)
            weights.append(row["measure"])
        extra[f"weighted_mse_{stage}"] = float(np.average(errors, weights=weights))


def response_step(
    geometry,
    members,
    observations,
    fields,
    valid,
    jacobian,
    *,
    step_fraction=0.03,
    mode=None,
    variant=REQUIRED_QUERIES,
    covariance=None,
    opportunity=False,
    roundtrip=None,
):
    """Choose a single motion and validate the decoded physical records before their next read."""
    started = perf_counter()
    if variant not in QUERY_VARIANTS or (variant != REQUIRED_QUERIES and covariance is None):
        raise ValueError("A supported query variant and its FIT covariance are required")
    members = np.asarray(members, dtype=float)
    terms = compile_response_terms(observations, geometry.request, fields, valid)
    margins, failures = geometry.check(members)
    audit = {
        "variant": variant,
        "step_fraction": float(step_fraction),
        "before": terms.to_record(),
        "start_margins": margins,
        "start_geometry_failures": failures,
        "solves": 0,
        "failed_optional_solves": 0,
        "charged_slot": False,
    }

    def finish(status, result_members, change=None, failure=None):
        audit.update(status=status, failure=failure, seconds=perf_counter() - started)
        return ResponseMotion(result_members, status, terms, change, audit)

    if failures:
        return finish("failed", None, failure="infeasible_move_start")
    if not terms.measurable:
        return finish("failed", None, failure="required_observation_unavailable")
    if terms.success:
        return finish("hold", members, np.zeros(len(terms.values)))

    audit["charged_slot"] = True
    jacobian = np.asarray(jacobian, dtype=float)
    region = _region(geometry, members, step_fraction)
    response = terms.response_rows(jacobian, region.free)
    if not np.isfinite(response[:, region.free]).all():
        return finish("failed", None, failure="nonfinite_required_response")
    primary = primary_motion(region, response, terms.planning)
    audit["primary"] = primary.audit
    audit["solves"] += int(primary.audit["evaluations"] > 0)
    if primary.motion is None:
        return finish("failed", None, failure="primary_solver_failed")

    refined = primary.motion
    extra = {"status": "required_only", "rows": []}
    if variant != REQUIRED_QUERIES:
        refined, extra = _auxiliary(
            region, terms, response, refined, observations, fields, valid, jacobian, variant, covariance
        )
        for key in ("joint_increment_solve", "solve"):
            if extra.get(key) is not None:
                audit["solves"] += int(extra[key]["evaluations"] > 0)
                audit["failed_optional_solves"] += int(not extra[key]["success"])
    extra["unchanged_motion"] = bool(np.array_equal(refined, primary.motion))
    audit["auxiliary"] = extra
    intended = refined
    mode_record = {"status": "disabled"}
    if mode is not None:
        mode = np.asarray(mode, dtype=float)
        if mode.shape != region.free.shape:
            raise ValueError("The mode must follow original member and axis order")
        if not np.any(mode[region.free]):
            mode_record["status"] = "zero_mode"
        elif not np.any(refined):
            mode_record["status"] = "zero_motion"
        else:
            varied = mode_motion(region, response, terms.planning, refined, mode)
            audit["solves"] += int(varied.audit["evaluations"] > 0)
            audit["failed_optional_solves"] += int(varied.motion is None)
            mode_record = {
                "status": "applied" if varied.motion is not None else "mode_solver_failed",
                "solve": varied.audit,
            }
            if varied.motion is not None:
                intended = varied.motion
    audit["mode"] = mode_record

    proposed = members + intended * MEMBER_RANGE
    move = geometry.move(members, proposed, step_fraction=step_fraction, roundtrip=roundtrip)
    audit["geometry"] = move.to_record()
    audit["solves"] += move.solves
    audit["primary_normalized_motion"] = primary.motion.tolist()
    audit["intended_normalized_motion"] = intended.tolist()
    intended_change = response[:, region.free] @ intended[region.free]
    audit["intended_prediction"] = terms.gaps(terms.values + intended_change)
    audit["intended_predicted_change"] = intended_change.tolist()
    audit["aggregate_power"] = {
        "interval": list(geometry.request.budget),
        "before": float(members[:, 2].sum()),
        "intended": float(proposed[:, 2].sum()),
        "accepted": None if move.members is None else float(move.members[:, 2].sum()),
    }
    if move.members is None:
        return finish("failed", None, failure=move.failure)
    accepted = move.accepted_increment / MEMBER_RANGE
    accepted_change = response[:, region.free] @ accepted[region.free]
    audit["accepted_normalized_motion"] = accepted.tolist()
    audit["accepted_predicted_change"] = accepted_change.tolist()
    audit["accepted_prediction"] = terms.gaps(terms.values + accepted_change)
    accepted_margins = region.slack + region.matrix[:, region.free] @ accepted[region.free]
    audit["accepted_active_planning_planes"] = [
        list(region.labels[i]) for i in np.flatnonzero(accepted_margins <= 1e-7)
    ]
    audit["intended_predicted_gain"] = terms.distance() - audit["intended_prediction"]["exact_distance"]
    audit["accepted_predicted_gain"] = terms.distance() - audit["accepted_prediction"]["exact_distance"]
    audit["predicted_gain_lost_on_validation"] = audit["intended_predicted_gain"] - audit["accepted_predicted_gain"]
    audit["scaled_prediction_correction"] = float(
        np.linalg.norm((accepted_change - intended_change) / terms.exact.scales)
    )
    _auxiliary_predictions(extra, jacobian, region.free, primary.motion, refined, intended, accepted)
    result = finish("stalled" if move.zero else "move", move.members, accepted_change)
    if opportunity:
        diagnostic_start = perf_counter()
        audit["opportunity"] = predicted_opportunity(region, response, terms.planning)
        audit["opportunity"]["seconds"] = perf_counter() - diagnostic_start
    return result


def response_opportunity(geometry, members, observations, fields, valid, jacobian, *, step_fraction=0.03):
    """Compare prediction-only power opportunity on a verified current layout."""
    started = perf_counter()
    members = np.asarray(members, dtype=float)
    terms = compile_response_terms(observations, geometry.request, fields, valid)
    if geometry.check(members)[1] or not terms.measurable:
        return {"status": "invalid_diagnostic_source", "seconds": perf_counter() - started}
    response = terms.response_rows(jacobian, geometry.free)
    if not np.isfinite(response[:, geometry.free]).all():
        return {"status": "nonfinite_required_response", "seconds": perf_counter() - started}
    result = predicted_opportunity(_region(geometry, members, step_fraction), response, terms.planning)
    return dict(result, status="measured_prediction_only", seconds=perf_counter() - started)


def auxiliary_outcome(step, before_fields, before_valid, after_fields, after_valid):
    """Score optional changes on common support and count vanished auxiliary locations."""
    rows = step.audit.get("auxiliary", {}).get("rows", [])
    if not rows:
        return {"vanished_cell_ids": [], "common_rows": 0, "rows": []}
    before, after = np.asarray(before_fields, dtype=float), np.asarray(after_fields, dtype=float)
    shared = field_validity(before, before_valid) & field_validity(after, after_valid)
    lost, present, entries = set(), set(), []
    for row in rows:
        position, channel = row["query_index"], row["channel_index"]
        available = bool(shared[position, channel])
        (present if available else lost).add(row["cell_id"])
        change = float(after[position, channel] - before[position, channel]) if available else None
        entries.append(dict(row, common=available, realized_change=change))
    common = [row for row in entries if row["common"]]
    error = None
    if common and all("predicted_accepted_change" in row for row in common):
        error = float(
            np.sqrt(
                np.average(
                    [
                        ((row["realized_change"] - row["predicted_accepted_change"]) / row["scale"]) ** 2
                        for row in common
                    ],
                    weights=[row["measure"] for row in common],
                )
            )
        )
    return {
        "vanished_cell_ids": sorted(lost - present),
        "common_rows": len(common),
        "lost_rows": len(entries) - len(common),
        "weighted_scaled_response_rmse": error,
        "rows": entries,
    }
