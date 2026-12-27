"""Local inverse design from signed finite effects on a common realized chart."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize, nnls


def fit_response(actions, effects, *, anchor=None):
    """Fit the historical weighted secant map on aligned, supported rows.

    With an anchor index, rebase *both* arrays on that probe and include
    the original parent as a neighbor. No ranking or intercept is inferred.
    """
    x, y = (np.asarray(a, float) for a in (actions, effects))
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Expected finite paired action and effect matrices")
    if anchor is not None:
        if not isinstance(anchor, (int, np.integer)) or not 0 <= anchor < len(x):
            raise ValueError("Invalid local anchor")
        x = np.vstack((x, np.zeros(x.shape[1]))) - x[anchor]
        y = np.vstack((y, np.zeros(y.shape[1]))) - y[anchor]
    weight = 1. / np.maximum(np.square(x).sum(1), .25 ** 2)
    cross = x.T * weight
    return np.linalg.solve(cross @ x + .01 * np.eye(x.shape[1]), cross @ y)


def midpoint_offsets(response, anchor_effects, bounds, priors):
    """Unclipped legacy adjustment. All inputs use normalized signed units."""
    low, high = bounds.T
    target = np.clip(anchor_effects, low, high)
    both = np.isfinite(low) & np.isfinite(high)
    target[:, both] = (low[both] + high[both]) / 2
    residual = target - anchor_effects - priors @ response
    system = response.T @ response + .01 * np.eye(response.shape[1])
    return priors + np.linalg.solve(system, residual.T).T @ response.T


def free_basis(locks, conservation=None):
    """Orthonormal columns of executable movement after locks and equalities."""
    locked = np.asarray(locks, bool).ravel()
    basis = np.eye(len(locked))[:, ~locked]
    if conservation is None:
        return basis
    rows = np.atleast_2d(np.asarray(conservation, float))
    if rows.ndim != 2 or rows.shape[1] != len(locked) or not np.isfinite(rows).all():
        raise ValueError("Expected homogeneous conservation rows in the motion chart")
    return basis @ null_space(rows @ basis)


@dataclass(frozen=True)
class IntervalSolution:
    """An unsuccessful solve returns zero innovation, preserving the anchor."""

    offset: np.ndarray
    status: str
    objective: float
    guard_violation: float
    iterations: int
    stationarity: float
    primal_error: float
    active: tuple[str, ...]
    message: str

    @property
    def success(self):
        return self.status != 'failed'


def _bands(values, count):
    bands = np.asarray(values, float)
    if (bands.shape != (count, 2) or np.isnan(bands).any() or np.any(bands[:, 0] > bands[:, 1])
            or np.isposinf(bands[:, 0]).any() or np.isneginf(bands[:, 1]).any()):
        raise ValueError("Expected ordered lower and upper limits")
    return bands


def _solve_stage(matrix, upper, labels, initial, objective, radius, max_iter):
    """Minimize one convex epigraph problem and check its KKT residuals."""
    # All planes are matrix @ [v, slack] <= upper, including slack >= 0.
    constraints = [dict(type='ineq', fun=lambda x: upper - matrix @ x, jac=lambda x: -matrix)]
    if radius is not None:
        constraints.append(dict(type='ineq', fun=lambda x: radius**2 - x[:-1] @ x[:-1],
                                jac=lambda x: np.append(-2 * x[:-1], 0.)))
    result = minimize(objective, initial, method='SLSQP', jac=True, constraints=constraints,
                      options=dict(ftol=1.e-12, maxiter=max_iter))
    point = result.x
    distances = upper - matrix @ point
    if radius is not None:
        distances = np.append(distances, radius**2 - point[:-1] @ point[:-1])
        matrix = np.vstack((matrix, np.append(2 * point[:-1], 0.)))
        labels = (*labels, 'radius')
    active = distances <= 1.e-7
    gradient = objective(point)[1]
    stationarity = float(np.linalg.norm(gradient))
    ball_multiplier = 0.
    if active.any() and np.isfinite(point).all():
        # NNLS permits dependent active normals, e.g. opposite point-band
        # faces or a saturated coordinate already removed by the free chart.
        try:
            multipliers, stationarity = nnls(matrix[active].T, -gradient, maxiter=10 * len(matrix))
            if radius is not None and active[-1]:
                ball_multiplier = multipliers[-1]
        except RuntimeError:
            stationarity = np.inf
    primal = float(max(0., -distances.min()))
    valid = (np.isfinite(point).all() and primal <= 1.e-8
             and stationarity <= 1.e-5 * max(1., np.linalg.norm(gradient)))
    names = tuple(name for name, live in zip(labels, active, strict=True) if live)
    return point, int(result.nit), valid, names, float(stationarity), primal, str(result.message), ball_multiplier


def solve_interval(response, anchor_effect, bounds, guards, *, prior=None, basis=None,
                   offset_bounds=None, linear=None, shape_response=None, shape_residual=None,
                   allowance=0., radius=.5, max_iter=100):
    """Minimize worst demand miss squared, prior distance and optional shape loss.

    The returned offset is relative to the *realized* anchor. The orthonormal
    basis has one row per normalized coordinate. Box limits constrain the
    offset and optional (matrix, limits) constrain matrix @ offset. Each
    column of response (shape_response) maps it to a signed measurement
    (projected shape coefficient). shape_residual is anchor minus target.

    If the anchor violates guards, first minimize their worst violation.
    Keep that minimum in the demand solve and label a positive relaxation.
    Neither the chart nor the original assessment bands are ever relaxed.
    max_iter bounds total SLSQP iterations over both stages. radius=None
    removes the norm constraint for the radial-clipping diagnostic.
    """
    response = np.asarray(response, float)
    if response.ndim != 2:
        raise ValueError("Expected a matrix from actions to measurements")
    dim, count = response.shape
    anchor = np.asarray(anchor_effect, float)
    guards = np.asarray(guards, bool)
    limits = _bands(bounds, count)
    margin = np.broadcast_to(np.asarray(allowance, float), (count,))
    q = np.eye(dim) if basis is None else np.asarray(basis, float)
    prior = np.zeros(dim) if prior is None else np.asarray(prior, float)
    shape = np.empty((dim, 0)) if shape_response is None else np.asarray(shape_response, float)
    error = np.empty(0) if shape_residual is None else np.asarray(shape_residual, float)
    if (anchor.shape != (count,) or guards.shape != (count,) or prior.shape != (dim,)
            or q.ndim != 2 or len(q) != dim or not np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1.e-8)
            or shape.shape != (dim, error.size) or error.ndim != 1
            or not all(np.isfinite(a).all() for a in (anchor, prior, response, shape, error, margin))
            or (margin < 0).any() or (radius is not None and not 0 < radius < np.inf)
            or not isinstance(max_iter, (int, np.integer)) or max_iter < 1):
        raise ValueError("Inconsistent chart, measurements, priors or solver parameters")

    # A signed row contributes one plane per finite face. Only demands
    # share the epigraph variable in the final optimization.
    planes, slacks, roles, names = [], [], [], []

    def add_rows(matrix, bands, kinds):
        for sign, index, face in [(-1, 0, 'lower'), (1, 1, 'upper')]:
            finite = np.isfinite(bands[:, index])
            planes.append(sign * matrix[finite])
            slacks.append(sign * bands[finite, index])
            for i in np.flatnonzero(finite):
                roles.append(kinds[i])
                names.append(f'{kinds[i]}_{i}_{face}')

    relative = limits - anchor[:, None] + (margin * guards)[:, None] * [1., -1.]
    add_rows(response.T @ q, relative, np.where(guards, 'guard', 'demand'))
    if offset_bounds is not None:
        add_rows(q, _bands(offset_bounds, dim), ['box'] * dim)
    if linear is not None:
        rows, bands = linear
        rows = np.atleast_2d(np.asarray(rows, float))
        if rows.ndim != 2 or rows.shape[1] != dim or not np.isfinite(rows).all():
            raise ValueError("Expected resource constraints in the normalized chart")
        add_rows(rows @ q, _bands(bands, len(rows)), ['resource'] * len(rows))
    matrix, upper = np.vstack(planes), np.concatenate(slacks)
    guard = np.asarray(roles, str) == 'guard'
    demand = np.asarray(roles, str) == 'demand'
    if (upper[~(guard | demand)] < -1.e-8).any():
        raise ValueError("Anchor outside the given movement chart")
    rank = q.shape[1]
    z, projected = prior @ q, q.T @ shape

    def cost(x):
        motion, eta = x[:-1], x[-1]
        delta = motion - z
        residual = error + motion @ projected
        value = eta**2 + .01 * (delta @ delta) + residual @ residual
        grad = 2 * (.01 * delta + projected @ residual)
        return value, np.append(grad, 2 * eta)

    def stage(mask, selected, relax, v, objective, remaining):
        # Include nonnegative slack even for a guard-only shape problem.
        planes = np.column_stack((matrix[mask], -selected[mask].astype(float)))
        planes = np.vstack((planes, np.append(np.zeros(rank), -1.)))
        rhs = np.append((upper + relax * guard)[mask], 0.)
        labels = [names[i] for i in np.flatnonzero(mask)] + ['slack_lower']
        worst = (matrix[selected] @ v - upper[selected]).max(initial=0.)
        return _solve_stage(planes, rhs, labels, np.append(v, worst), objective, radius, remaining)

    outside = float((-upper[guard]).max(initial=0.))
    initial = np.zeros(rank)
    spent, relaxation = 0, 0.
    all_rows = np.ones(len(roles), bool)
    for feasibility in ([True, False] if outside > 0 else [False]):
        if feasibility:
            direction = np.append(initial, 1.)
            result = stage(~demand, guard, 0., initial, lambda x: (x[-1], direction), max_iter)
        else:
            result = stage(all_rows, demand, relaxation, initial, cost, max_iter - spent)
        point, nit, valid, active, stationarity, primal, message, ball_multiplier = result
        spent += nit
        # If the guard optimum has a positive ball multiplier, its
        # Lagrangian is strictly convex in motion. No *other* motion
        # can attain that optimum. A second solve on this tangent
        # singleton would lack constraint qualification.
        unique = feasibility and point[-1] > 1.e-8 and ball_multiplier > 1.e-6
        if not valid or (feasibility and not unique and spent >= max_iter):
            anchor_miss = (-upper[demand]).max(initial=0.)
            return IntervalSolution(np.zeros(dim), 'failed', float(cost(np.append(np.zeros(rank), anchor_miss))[0]),
                                    outside, spent, stationarity, primal, active, message)
        initial = point[:-1]
        violation = float((matrix[guard] @ initial - upper[guard]).max(initial=0.))
        if feasibility:
            relaxation = violation
            if unique:
                point[-1] = (matrix[demand] @ initial - upper[demand]).max(initial=0.)
                message = 'Unique guard minimizer on the trust sphere'
                break
    status = 'guard_infeasible' if relaxation > 1.e-8 else 'optimal'
    return IntervalSolution(q @ initial, status, float(cost(point)[0]), violation,
                            spent, stationarity, primal, active, message)


def separate_prior(offset, projector, response, anchor, bounds, guards, *,
                   shape_response=None, shape_residual=None):
    """Retain the null component and test the request component against no offset.

    The local test compares guard damage first and then the squared worst
    demand miss, projected shape error and motion cost. The actual constrained
    solve still enforces every guard and the finite check uses realized edits.
    """
    offset = np.asarray(offset, float).ravel()
    free = np.asarray(projector, float) @ offset
    shape = np.empty((len(free), 0)) if shape_response is None else shape_response
    residual = np.empty(0) if shape_residual is None else shape_residual
    limits = _bands(bounds, len(anchor))
    low, high = limits.T
    distance = np.maximum(low - anchor, anchor - high)
    active = np.column_stack((response[:, distance >= -1.e-8], shape))
    directions = projector @ active
    requested = directions @ np.linalg.lstsq(directions, free, rcond=None)[0]
    neutral = free - requested

    def criterion(move):
        value = anchor + move @ response
        miss = np.maximum(low - value, value - high).clip(min=0.)
        pattern = residual + move @ shape
        return (float(miss[guards].max(initial=0.)),
                float(miss[~guards].max(initial=0.) ** 2 + pattern @ pattern + .01 * (move @ move)))

    before, after = criterion(np.zeros_like(requested)), criterion(requested)
    use = after < before
    return (free if use else neutral), dict(requested=requested, neutral=neutral, used_requested=use,
                                            before=before, after=after)
