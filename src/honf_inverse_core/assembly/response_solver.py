"""Finite response optimization in range-normalized motion coordinates."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

SOLVER_ITERATIONS = 80
MOVEMENT_PENALTY = 1e-3
PRIMAL_TOLERANCE = 1e-8


def interval_violation(values, lower, upper, scales):
    """Per-operation distances to the interval closures, in scaled units."""
    return np.maximum(np.maximum(lower - values, values - upper), 0.0) / scales


@dataclass(frozen=True)
class OperationBands:
    values: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    scales: np.ndarray

    def violation(self, values=None):
        values = self.values if values is None else np.asarray(values, dtype=float)
        return interval_violation(values, self.lower, self.upper, self.scales)

    def distance(self, values=None):
        return float(np.linalg.norm(self.violation(values)))

    def relative_bounds(self):
        return (self.lower - self.values) / self.scales, (self.upper - self.values) / self.scales


@dataclass(frozen=True)
class MotionRegion:
    """The complete native planes in range coordinates, fixed axes and radius."""

    matrix: np.ndarray
    slack: np.ndarray
    labels: tuple
    power_rows: np.ndarray
    free: np.ndarray
    step_fraction: float

    def __post_init__(self):
        if (
            not np.isfinite(self.step_fraction)
            or self.step_fraction <= 0
            or self.matrix.shape != (len(self.slack), *self.free.shape)
            or len(self.labels) != len(self.slack)
            or self.power_rows.shape != self.slack.shape
            or not np.isfinite(self.matrix).all()
            or not np.isfinite(self.slack).all()
        ):
            raise ValueError("Invalid normalized motion region")

    def coordinates(self, fractions):
        motion = np.zeros(self.free.shape)
        motion[self.free] = self.step_fraction * fractions
        return motion

    def constraints(self, dimensions, *, include_power=True, origin=None, motion_scale=1.0):
        coefficients = self.matrix[:, self.free] * self.step_fraction
        slack = self.slack if origin is None else self.slack + coefficients @ origin
        included = np.ones(len(self.slack), dtype=bool) if include_power else ~self.power_rows
        # Fixed-only rows retain their original value and are checked after the solve.
        rows = included & np.any(coefficients != 0, axis=1)
        matrix = np.zeros((rows.sum(), dimensions))
        matrix[:, : coefficients.shape[1]] = coefficients[rows] / motion_scale
        return _lower_constraints(matrix, -slack[rows])


@dataclass(frozen=True)
class MotionSolution:
    motion: np.ndarray | None
    audit: dict


def _lower_constraints(matrix, rhs):
    if not len(rhs):
        return ()
    scale = np.maximum(1.0, np.abs(matrix).max(axis=1, initial=0.0))
    return (LinearConstraint(matrix / scale[:, None], rhs / scale, np.inf),)


def _solve(objective, initial, lower, upper, constraints):
    started = perf_counter()
    if len(initial) == 0:
        fit = {
            "status": 0,
            "success": True,
            "message": "No free variables",
            "iterations": 0,
            "iteration_cap": SOLVER_ITERATIONS,
            "evaluations": 0,
            "seconds": perf_counter() - started,
        }
        return initial, fit
    result = minimize(
        objective,
        initial,
        jac=True,
        method="SLSQP",
        bounds=Bounds(lower, upper),
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": SOLVER_ITERATIONS},
    )
    fit = {
        "status": int(result.get("status", 0 if result.success else 1)),
        "success": bool(result.success),
        "message": str(result.message),
        "iterations": int(result.get("nit", 0)),
        "iteration_cap": SOLVER_ITERATIONS,
        "evaluations": int(result.get("nfev", 0)),
        "seconds": perf_counter() - started,
    }
    return result.x, fit


def interval_step(values, jacobian, lower, upper, basis, *, damping=0.025, radius=0.55):
    """One damped step toward joint bands in an orthonormal free-coordinate basis.

    Rows enter the objective if the trial motion crosses their bounds, including
    guards already in range. The trust box applies in the original standardized
    coordinates. Its intersection with the tangent space is solved jointly.
    """
    values, jacobian, lower, upper, basis = map(np.asarray, (values, jacobian, lower, upper, basis))
    rank = basis.shape[1]
    residual = values - np.clip(values, lower, upper)
    zero = np.zeros(basis.shape[0])
    if not rank or not np.any(residual):
        return MotionSolution(zero, dict(success=True, evaluations=0, iterations=0,
                                         status=0, trust_violation=0.))

    projected = jacobian @ basis

    def objective(coordinates):
        predicted = values + projected @ coordinates
        gap = predicted - np.clip(predicted, lower, upper)
        return (0.5 * (gap @ gap + damping * (coordinates @ coordinates)),
                gap @ projected + damping * coordinates)

    active = np.any(np.abs(basis) > 1e-12, axis=1)
    box = LinearConstraint(basis[active], -radius, radius)
    coordinates, audit = _solve(objective, np.zeros(rank), -np.inf, np.inf, (box,))
    motion = basis @ coordinates
    peak = float(np.max(np.abs(motion), initial=0.))
    audit["trust_violation"] = max(0., peak - radius)
    if not np.isfinite(motion).all() or audit["trust_violation"] > PRIMAL_TOLERANCE:
        audit.update(success=False, failure="invalid_interval_step")
    elif not audit["success"]:
        audit["failure"] = "interval_solver_unsuccessful"
    return MotionSolution(motion if audit["success"] else None, audit)


def _finish(
    region, fractions, fit, *, band_violation=0.0, response_leakage=0.0, additional_violation=0.0, include_power=True
):
    motion = region.coordinates(fractions)
    fit["solver_success"] = fit["success"]
    fit["included_aggregate_power"] = include_power
    if not np.isfinite(motion).all() or not np.isfinite((band_violation, response_leakage, additional_violation)).all():
        fit.update(success=False, failure="nonfinite_solution")
        return MotionSolution(None, fit)
    margins = region.slack + region.matrix[:, region.free] @ motion[region.free]
    enforced = np.ones(len(margins), dtype=bool) if include_power else ~region.power_rows
    native_violation = float(np.maximum(-margins[enforced], 0).max(initial=0.0))
    trust_violation = float(np.maximum(np.abs(motion) - region.step_fraction, 0).max(initial=0.0))
    fit.update(
        native_plane_violation=native_violation,
        trust_violation=trust_violation,
        scaled_band_constraint_violation=float(band_violation),
        scaled_response_leakage=float(response_leakage),
        additional_constraint_violation=float(additional_violation),
        active_constraints=[list(region.labels[i]) for i in np.flatnonzero(enforced & (margins <= 1e-7))],
        active_trust_axes=np.argwhere(region.free & (np.abs(motion) >= region.step_fraction * (1.0 - 1e-7))).tolist(),
        aggregate_power_margins=margins[region.power_rows].tolist(),
    )
    feasible = max(native_violation, trust_violation, band_violation, response_leakage, additional_violation) <= (
        PRIMAL_TOLERANCE
    )
    fit["success"] = bool(fit["solver_success"] and feasible)
    fit["failure"] = None if fit["success"] else "primal_violation" if not feasible else "solver_unsuccessful"
    return MotionSolution(motion if fit["success"] else None, fit)


def _scaled_response(region, response, bands):
    response = np.asarray(response, dtype=float)
    if response.shape != (len(bands.values), *region.free.shape):
        raise ValueError("Expected one response row per operation and one column per member axis")
    if (
        not np.isfinite(response[:, region.free]).all()
        or not np.isfinite(bands.values).all()
        or not np.isfinite(bands.scales).all()
        or (bands.scales <= 0).any()
        or np.isnan(bands.lower).any()
        or np.isnan(bands.upper).any()
        or (bands.lower > bands.upper).any()
    ):
        raise ValueError("Expected finite active responses and ordered planning bounds with positive scales")
    return region.step_fraction * response[:, region.free] / bands.scales[:, None]


def primary_motion(region, response, bands, *, movement_penalty=MOVEMENT_PENALTY, include_power=True):
    """Minimize squared planning slacks and mean squared range-normalized motion."""
    if not np.isfinite(movement_penalty) or movement_penalty < 0:
        raise ValueError("The movement penalty must be finite and nonnegative")
    coefficients = _scaled_response(region, response, bands)
    lower, upper = bands.relative_bounds()
    low, high = np.isfinite(lower), np.isfinite(upper)
    moves, terms = coefficients.shape[1], len(lower)
    weight = movement_penalty / region.free.size
    # In these coordinates the positive-penalty Hessian is the identity.
    motion_scale = np.sqrt(weight) if weight else 1.0
    scaled = coefficients / motion_scale
    initial = np.r_[np.zeros(moves), bands.violation()]
    identity = np.eye(terms)
    sides = _lower_constraints(
        np.vstack((np.column_stack((scaled[low], identity[low])), np.column_stack((-scaled[high], identity[high])))),
        np.r_[lower[low], -upper[high]],
    )

    def objective(state):
        gradient = np.r_[float(weight > 0) * state[:moves], state[moves:]]
        return 0.5 * float(state @ gradient), gradient

    # With no free axis the minimum planning slack is known exactly.
    if moves:
        fit, audit = _solve(
            objective,
            initial,
            np.r_[np.full(moves, -motion_scale), np.zeros(terms)],
            np.r_[np.full(moves, motion_scale), np.full(terms, np.inf)],
            region.constraints(len(initial), include_power=include_power, motion_scale=motion_scale) + sides,
        )
    else:
        _, audit = _solve(objective, np.empty(0), 0.0, 0.0, ())
        fit = initial
    fractions = fit[:moves] / motion_scale
    violation = interval_violation(coefficients @ fractions, lower, upper, 1.0)
    slack_violation = float(np.maximum(violation - fit[moves:], 0.0).max(initial=0.0))
    solution = _finish(region, fractions, audit, band_violation=slack_violation, include_power=include_power)
    if solution.motion is not None:
        audit.update(
            planning_violation=violation.tolist(),
            planning_distance=float(np.linalg.norm(violation)),
            planning_slack=fit[moves:].tolist(),
            objective=objective(fit)[0],
        )
    return solution


def auxiliary_motion(
    region, response, bands, primary, extra_response, target, weights, *, movement_penalty=MOVEMENT_PENALTY
):
    """Prefer the optional field changes within each primary planning slack plus 0.005."""
    coefficients = _scaled_response(region, response, bands)
    extra = region.step_fraction * extra_response[:, region.free]
    weights = np.asarray(weights, dtype=float)
    target = np.asarray(target, dtype=float)
    if not (
        len(weights) > 0
        and weights.shape == target.shape == (len(extra),)
        and np.isfinite(extra).all()
        and np.isfinite(target).all()
        and np.isfinite(weights).all()
        and np.all(weights > 0)
    ):
        raise ValueError("Auxiliary responses need finite targets and positive measures")
    weights = weights / weights.sum()
    initial = primary[region.free] / region.step_fraction
    lower, upper = bands.relative_bounds()
    allowed = interval_violation(coefficients @ initial, lower, upper, 1.0) + 0.005
    low, high = np.isfinite(lower), np.isfinite(upper)
    sides = _lower_constraints(
        np.vstack((coefficients[low], -coefficients[high])),
        np.r_[lower[low] - allowed[low], -upper[high] - allowed[high]],
    )
    weight = movement_penalty / region.free.size

    def objective(fractions):
        diff = extra @ fractions - target
        value = 0.5 * (diff @ (weights * diff) + weight * (fractions @ fractions))
        return float(value), extra.T @ (weights * diff) + weight * fractions

    fractions, audit = _solve(
        objective,
        initial,
        -1.0,
        1.0,
        region.constraints(len(initial)) + sides,
    )
    violation = interval_violation(coefficients @ fractions, lower, upper, 1.0)
    solution = _finish(region, fractions, audit, band_violation=np.maximum(violation - allowed, 0.0).max(initial=0.0))
    if solution.motion is not None:
        audit.update(
            allowed_planning_violation=allowed.tolist(),
            planning_violation=violation.tolist(),
            weighted_mse_primary=float(np.dot(weights, (extra @ initial - target) ** 2)),
            weighted_mse_auxiliary=float(np.dot(weights, (extra @ fractions - target) ** 2)),
            correction_rms=float(np.sqrt(np.mean((solution.motion - primary) ** 2))),
        )
    return solution


def _rank(singular, shape):
    return int(np.count_nonzero(singular > singular.max(initial=0.0) * max(shape) * np.finfo(float).eps))


def mode_motion(region, response, bands, primary, mode):
    """Vary the feasible motion while preserving every original predicted operation."""
    coefficients = _scaled_response(region, response, bands)
    initial = primary[region.free] / region.step_fraction
    target = 0.25 * mode[region.free]
    if not np.isfinite(target).all():
        raise ValueError("Mode values must be finite on free axes")
    _, singular, right = np.linalg.svd(coefficients, full_matrices=False)
    rank = _rank(singular, coefficients.shape)
    equality = (LinearConstraint(right[:rank], 0.0, 0.0),) if rank else ()

    def objective(fractions):
        diff = fractions - target
        return 0.5 * float(diff @ diff), diff

    variation, audit = _solve(
        objective,
        np.zeros_like(initial),
        np.maximum(-0.5, -1.0 - initial),
        np.minimum(0.5, 1.0 - initial),
        region.constraints(len(initial), origin=initial) + equality,
    )
    leakage = float(np.abs(coefficients @ variation).max(initial=0.0))
    solution = _finish(
        region,
        initial + variation,
        audit,
        response_leakage=leakage,
        additional_violation=float(np.maximum(np.abs(variation) - 0.5, 0.0).max(initial=0.0)),
    )
    audit.update(
        response_rank=rank,
        target_fraction=region.coordinates(target).tolist(),
        variation=region.coordinates(variation).tolist() if solution.motion is not None else None,
    )
    return solution


def predicted_opportunity(region, response, bands):
    """Measure planning opportunity with and without the budget in prediction only."""
    hold_distance = bands.distance()
    coefficients = _scaled_response(region, response, bands)
    result = {}
    for name, include_power in (("with_aggregate_power", True), ("without_aggregate_power", False)):
        primary = primary_motion(region, response, bands, movement_penalty=0.0, include_power=include_power)
        score = primary.audit.get("planning_distance")
        entry = {"distance": score, "gain": None if score is None else hold_distance - score, "solve": primary.audit}
        if len(bands.values) == 1:
            row = coefficients[0]
            for label, sign in (("minimum", 1), ("maximum", -1)):
                gradient = sign * row
                fractions, fit = _solve(
                    lambda x, gradient=gradient: (float(gradient @ x), gradient),
                    np.zeros(len(row)),
                    -1.0,
                    1.0,
                    region.constraints(len(row), include_power=include_power),
                )
                extrema = _finish(region, fractions, fit, include_power=include_power)
                value = float(bands.values[0] + (row @ fractions) * bands.scales[0])
                entry[label] = {"value": value if extrema.motion is not None else None, "solve": fit}
        result[name] = entry
    constrained = result["with_aggregate_power"]["distance"]
    relaxed = result["without_aggregate_power"]["distance"]
    result["hold_distance"] = hold_distance
    result["aggregate_power_opportunity_loss"] = (
        None if constrained is None or relaxed is None else max(0.0, constrained - relaxed)
    )
    return result


def nearest_joint_increment(bands, rows):
    """Find the nearest planning change in scaled operation space consistent with the rows."""
    scaled = rows / bands.scales[:, None]
    left, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    basis = left[:, : _rank(singular, scaled.shape)]
    lower, upper = bands.relative_bounds()
    closest = np.clip(0.0, lower, upper)
    if np.max(np.abs(closest - basis @ (basis.T @ closest)), initial=0.0) <= PRIMAL_TOLERANCE:
        return closest * bands.scales, None

    def objective(coordinates):
        return 0.5 * float(coordinates @ coordinates), coordinates

    fit, audit = _solve(
        objective,
        basis.T @ closest,
        -np.inf,
        np.inf,
        (LinearConstraint(basis, lower, upper),),
    )
    result = basis @ fit
    error = interval_violation(result, lower, upper, 1.0).max(initial=0.0)
    audit["scaled_planning_violation"] = float(error)
    audit["success"] = bool(audit["success"] and np.isfinite(result).all() and error <= PRIMAL_TOLERANCE)
    return (result * bands.scales if audit["success"] else None), audit
