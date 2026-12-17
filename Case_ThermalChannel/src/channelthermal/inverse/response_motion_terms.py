"""Compile Thermal field changes and score their realized operation gains."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog

from honf_inverse_core.assembly.response_solver import SOLVER_ITERATIONS, OperationBands


def number_records(values):
    return np.where(np.isfinite(values), values, None).tolist()


def field_validity(fields, valid):
    fields, valid = np.asarray(fields, dtype=float), np.asarray(valid, dtype=bool)
    if valid.shape == fields.shape[:1]:
        valid = valid[:, None]
    return np.broadcast_to(valid, fields.shape) & np.isfinite(fields)


@dataclass(frozen=True)
class ResponseTerms:
    """Signed observation algebra and native acceptance for one dated public read."""

    rows: np.ndarray
    exact: OperationBands
    planning: OperationBands
    scores: tuple[dict, ...]

    @property
    def values(self):
        return self.exact.values

    @property
    def success(self):
        return all(score["met"] for score in self.scores)

    @property
    def measurable(self):
        return bool(np.isfinite(self.values).all())

    def distance(self, values=None, planning=False):
        values = self.values if values is None else np.asarray(values)
        if not np.isfinite(values).all():
            return None
        return (self.planning if planning else self.exact).distance(values)

    def response_rows(self, jacobian, free):
        jacobian = np.asarray(jacobian, dtype=float)
        if jacobian.shape != (*self.rows.shape[1:], *free.shape):
            raise ValueError("Expected a physical response for each public position, channel, member and axis")
        required = np.any(self.rows != 0, axis=0)
        return np.einsum("tr,rma->tma", self.rows[:, required], np.where(free, jacobian[required], 0.0))

    def to_record(self):
        return {
            "terms": [
                dict(score, scale=float(scale)) for score, scale in zip(self.scores, self.exact.scales, strict=True)
            ],
            "exact_lower": number_records(self.exact.lower),
            "exact_upper": number_records(self.exact.upper),
            "planning_lower": number_records(self.planning.lower),
            "planning_upper": number_records(self.planning.upper),
            **self.gaps(self.values),
            "success": self.success,
            "measurable": self.measurable,
            "boundary_only_failure": self.measurable and not self.success and self.distance() == 0.0,
        }

    def gaps(self, values):
        return {
            "operation_values": number_records(values),
            "exact_lower_margin": number_records(values - self.exact.lower),
            "exact_upper_margin": number_records(self.exact.upper - values),
            "planning_lower_margin": number_records(values - self.planning.lower),
            "planning_upper_margin": number_records(self.planning.upper - values),
            "exact_distance": self.distance(values),
            "planning_distance": self.distance(values, planning=True),
        }


@lru_cache(maxsize=4096)
def _definition(terms, supported_rows, query_shape):
    rows = np.zeros((len(terms), *query_shape))
    lower, upper, lower_open, upper_open = [], [], [], []
    for index, (term, (channel, indices, _)) in enumerate(zip(terms, supported_rows, strict=True)):
        for role, position in enumerate(indices):
            rows[index, position, channel] += 1 if role == 0 else -1
        if term.value is not None:
            lower.append(term.value - term.tolerance)
            upper.append(term.value + term.tolerance)
            lower_open.append(False)
            upper_open.append(False)
        else:
            lower.append(-np.inf if term.lower is None else term.lower)
            upper.append(np.inf if term.upper is None else term.upper)
            lower_open.append(term.lower is not None and not term.lower_closed)
            upper_open.append(term.upper is not None and not term.upper_closed)
    lower, upper = np.asarray(lower), np.asarray(upper)
    lower_open, upper_open = np.asarray(lower_open), np.asarray(upper_open)
    scales = np.array([row[-1] for row in supported_rows], dtype=float)
    if np.any(lower > upper) or np.any((lower == upper) & (lower_open | upper_open)):
        raise ValueError("Contradictory Thermal response bounds")
    _check_joint_intervals(
        rows.reshape(len(rows), -1), (lower / scales, upper / scales), lower_open, upper_open, scales
    )
    for value in (rows, lower, upper, lower_open, upper_open, scales):
        value.setflags(write=False)
    return rows, lower, upper, lower_open, upper_open, scales


def _check_joint_intervals(rows, bounds, lower_open, upper_open, scales):
    """Detect inconsistent original requests even when signed operation rows repeat."""
    left, singular, _ = np.linalg.svd(rows / scales[:, None], full_matrices=False)
    rank = int(np.count_nonzero(singular > singular.max() * max(rows.shape) * np.finfo(float).eps))
    if rank == len(rows):
        return
    lower, upper = bounds
    lo, hi = np.isfinite(lower), np.isfinite(upper)
    strict = bool(lower_open.any() or upper_open.any())
    matrix = np.vstack((-left[lo, :rank], left[hi, :rank]))
    objective = np.zeros(rank)
    variable_bounds = [(None, None)] * rank
    if strict:
        matrix = np.column_stack((matrix, np.r_[lower_open[lo], upper_open[hi]]))
        objective = np.r_[objective, -1.0]
        variable_bounds.append((0.0, 1.0))
    if not len(objective):
        if (np.r_[-lower[lo], upper[hi]] < 0).any():
            raise ValueError("Contradictory Thermal response bounds")
        return
    choice = linprog(
        objective,
        A_ub=matrix,
        b_ub=np.r_[-lower[lo], upper[hi]],
        bounds=variable_bounds,
        method="highs",
        options={"maxiter": SOLVER_ITERATIONS},
    )
    if choice.status == 2 or (choice.success and strict and choice.x[-1] <= 0.0):
        raise ValueError("Contradictory Thermal response bounds on shared observation rows")
    if not choice.success:
        raise ValueError(f"Thermal response bounds could not be checked ({choice.message})")


def compile_response_terms(observations, request, fields, valid):
    """Use the original Thermal compiler for native values and exact pass bits."""
    row_specs = observations.rows(request)
    shape = len(observations.compiler.query_ids), len(observations.scale)
    rows, lower, upper, lower_open, upper_open, scales = _definition(request.terms, row_specs, shape)
    valid = field_validity(fields, valid)
    scores = tuple(observations.compiler.score_terms(request, fields, valid, {}, iqrs=scales.tolist()))
    values = np.asarray([score["value"] for score in scores], dtype=float)
    width = (upper - lower) / 4.0
    pass_bit = np.asarray([score["met"] for score in scores])
    # Native exact point scoring can round a boundary difference either way.
    lower_miss = ~pass_bit & (values <= lower)
    upper_miss = ~pass_bit & (values >= upper)
    planning_lower = lower + np.minimum(width, np.where(lower_miss, 0.02 * scales, 1e-4 * scales * lower_open))
    planning_upper = upper - np.minimum(width, np.where(upper_miss, 0.02 * scales, 1e-4 * scales * upper_open))
    return ResponseTerms(
        rows,
        OperationBands(values, lower, upper, scales),
        OperationBands(values, planning_lower, planning_upper, scales),
        scores,
    )


def response_outcome(before, after, predicted_change, step_fraction):
    """Score one accepted displacement on the next observation and update its radius."""
    predicted_change = np.asarray(predicted_change, dtype=float)
    if predicted_change.shape != before.values.shape or not np.isfinite(predicted_change).all():
        raise ValueError("One finite predicted change is required for every original operation")
    predicted = before.values + predicted_change
    result = {
        "actual_change": number_records(after.values - before.values),
        "predicted_change": predicted_change.tolist(),
        "predicted_gain": None,
        "realized_gain": None,
        "scaled_response_error": None,
        "finite_gain_bound_excess": None,
        "predicted_gain_exceeds_error": None,
        "newly_violated_rows": [
            i
            for i, (old, new) in enumerate(zip(before.scores, after.scores, strict=True))
            if old["met"] and new["value"] is not None and not new["met"]
        ],
        "unavailable_rows": np.flatnonzero(~np.isfinite(after.values)).tolist(),
        "next_step_fraction": float(step_fraction),
        "radius_reduction_reason": None,
    }
    if not before.measurable:
        return result
    gain = before.distance() - before.distance(predicted)
    result["predicted_gain"] = gain
    result["planning_predicted_gain"] = before.distance(planning=True) - before.distance(predicted, planning=True)
    if not after.measurable:
        return result
    actual_change = after.values - before.values
    scaled_actual = actual_change / before.exact.scales
    scaled_predicted = predicted_change / before.exact.scales
    error = float(np.linalg.norm(scaled_actual - scaled_predicted))
    actual_gain = before.distance() - before.distance(after.values)
    excess = abs(actual_gain - gain) - error
    if excess > 1e-10 * (1.0 + before.distance() + after.distance() + error):
        raise ArithmeticError("Realized response violates the finite interval-gain bound")
    old_miss = before.exact.violation() > 0
    new_miss = before.exact.violation(after.values) > 0
    overstep = ((before.values < before.exact.lower) & (after.values > before.exact.upper)) | (
        (before.values > before.exact.upper) & (after.values < before.exact.lower)
    )
    wrong_sign = (
        (scaled_actual * scaled_predicted < 0.0) & (np.abs(scaled_actual) > 1e-10) & (np.abs(scaled_predicted) > 1e-10)
    )
    result.update(
        realized_gain=actual_gain,
        planning_realized_gain=before.distance(planning=True) - before.distance(after.values, planning=True),
        scaled_response_error=error,
        finite_gain_bound_excess=max(0.0, excess),
        predicted_gain_exceeds_error=gain > error,
        positive_realized_gain=actual_gain > 0,
        wrong_sign_rows=np.flatnonzero(wrong_sign).tolist(),
        nearly_zero_predicted_change_rows=np.flatnonzero(np.abs(scaled_predicted) <= 1e-8).tolist(),
        overstep_rows=np.flatnonzero(overstep).tolist(),
        insufficient_motion_rows=np.flatnonzero(old_miss & new_miss & ~overstep & ~wrong_sign).tolist(),
        boundary_only_failure=not after.success and after.distance() == 0.0,
    )
    if actual_gain < 0.0 or (gain > 0.0 and error > gain):
        result["next_step_fraction"] = max(0.01, step_fraction / 2.0)
        result["radius_reduction_reason"] = "negative_realized_gain" if actual_gain < 0.0 else "response_error"
    return result
