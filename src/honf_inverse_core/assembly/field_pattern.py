"""Physical field preferences and low-dimensional projections of public finite changes."""

from dataclasses import dataclass

import numpy as np

from .field_encoding import FieldPreference


def pattern_similarity(increments, desired, measure):
    """Weighted agreement of full increments, including any change in mean level."""
    values, goal, weights = (np.asarray(x, dtype=float) for x in (increments, desired, measure))
    if (goal.ndim != 1 or values.shape[-1:] != goal.shape or weights.shape != goal.shape
            or not all(np.isfinite(x).all() for x in (values, goal, weights))
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("Expected finite, aligned increments, a target and physical measures")
    denominator = values**2 @ weights + goal**2 @ weights
    # A completely satisfied local target may request zero further change.
    return np.divide(2 * (values @ (weights * goal)), denominator,
                     out=np.ones_like(denominator), where=denominator > 0).clip(-1., 1.)


@dataclass(frozen=True)
class PatternProjection:
    """One basis shared by the anchors, challengers and correction at this parent."""

    preference: FieldPreference
    weights: np.ndarray
    basis: np.ndarray

    def project(self, increments):
        """Return coefficients in preference-scale units, with sites in preference order."""
        values = np.asarray(increments, dtype=float)
        if values.shape[-1:] != self.weights.shape:
            raise ValueError("Field increments do not match the preference support")
        return (values * self.weights) @ self.basis / self.preference.scale

    @property
    def target(self):
        return self.project(self.preference.desired)

    def residuals(self, increments):
        """Full, retained and omitted squared errors in the same physical measure."""
        delta = np.asarray(increments, dtype=float) - self.preference.desired
        error = (delta / self.preference.scale) ** 2 @ self.weights
        represented = np.sum(self.project(delta) ** 2, axis=-1)
        return error, represented, np.maximum(0., error - represented)


def project_preference(preference, increments, measure, *, max_directions=8):
    """Fit leading weighted right singular vectors, reserving room for the local request.

    Each row is one predicted field change at the same valid sites in physical units.
    Column order follows the preference. No realized outcome enters this basis.
    """
    values = np.asarray(increments, dtype=float)
    mass = np.asarray(measure, dtype=float)
    if (preference.projection != 'full' or values.ndim != 2 or values.shape[1:] != preference.desired.shape
            or mass.shape != preference.desired.shape or not np.isfinite(values).all()
            or not np.isfinite(mass).all() or (mass < 0).any() or type(max_directions) is not int or max_directions < 1):
        raise ValueError("Expected complete physical increments and a positive projection rank")
    weights = mass * preference.importance
    if weights.sum() <= 0.:
        raise ValueError("A measured pattern requires positive physical support")
    weights /= weights.sum()
    root = np.sqrt(weights)
    weighted = values * root
    _, singular, vectors = np.linalg.svd(weighted, full_matrices=False)
    tolerance = np.finfo(float).eps * max(weighted.shape)
    rank = int(np.sum(singular > tolerance * singular.max(initial=0.)))
    target = preference.desired * root
    columns = vectors[:min(rank, max_directions)].T
    residual = target - columns @ (columns.T @ target)
    if np.linalg.norm(residual) > tolerance * np.linalg.norm(target):
        columns = columns[:, :max_directions - 1]
        residual = target - columns @ (columns.T @ target)
        # Reorthogonalize when the target is close to the span of the public probes.
        residual -= columns @ (columns.T @ residual)
        columns = np.column_stack((columns, residual / np.linalg.norm(residual)))
    basis = np.divide(columns, root[:, None], out=np.zeros_like(columns), where=root[:, None] > 0)
    return PatternProjection(preference, weights, basis)


def pattern_step(values, jacobian, lower, upper, basis, n_guards, *, damping, radius):
    """Protect the guard rows while moving toward the projected field target.

    Preserve the corrector's per-coordinate trust box and damping. The shared
    solver uses .01 for its motion penalty, so rescale the shape term to give
    the same minimizer. An infeasible problem first minimizes guard damage.
    """
    from time import perf_counter

    from .field_interval import solve_interval
    from .response_solver import MotionSolution

    if (not 0 < n_guards <= len(values) or not np.array_equal(lower[n_guards:], upper[n_guards:])
            or not 0 < damping < np.inf or not 0 < radius < np.inf):
        raise ValueError("Expected guard bands followed by projected targets with finite damping and trust radius")
    started = perf_counter()
    factor = np.sqrt(.01 / damping)
    result = solve_interval(
        jacobian[:n_guards].T, values[:n_guards], np.column_stack((lower, upper))[:n_guards],
        np.ones(n_guards, dtype=bool), basis=basis, radius=None,
        offset_bounds=np.tile([-radius, radius], (len(basis), 1)),
        shape_response=factor * jacobian[n_guards:].T,
        shape_residual=factor * (values[n_guards:] - lower[n_guards:]),
    )
    audit = dict(success=result.success, status=result.status, iterations=result.iterations,
                 seconds=perf_counter() - started, guard_violation=result.guard_violation,
                 projected_rows=len(values) - n_guards)
    if not result.success:
        audit.update(failure='pattern_solver_unsuccessful', message=result.message)
    return MotionSolution(result.offset if result.success else None, audit)
