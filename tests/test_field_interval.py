"""Constrained secant design checked independently of the production optimizer."""

from itertools import combinations

import numpy as np
import pytest

from honf_inverse_core.assembly.field_interval import fit_response, free_basis, midpoint_offsets, solve_interval
from honf_inverse_core.assembly.field_secants import conditional_offsets


def test_rank_deficient_regression_and_rebasing_use_the_actual_parent():
    actions = np.array([[.1, 0], [.2, 0], [-.5, 0], [0., 0]])
    effects = np.array([[.3, .1], [.9, 0], [-.6, -.4], [0., 0]])
    slope = fit_response(actions, effects)
    np.testing.assert_allclose(fit_response(actions[::-1], effects[::-1]), slope, atol=1.e-12)
    np.testing.assert_array_equal(slope[1], [0., 0.])
    # Drop the no-motion observation and compare the rebased calculation
    # to a weighted least squares problem augmented with the ridge rows.
    x = actions - actions[1]
    y = effects - effects[1]
    length = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), .25)
    expected = np.linalg.lstsq(np.vstack((x / length, .1 * np.eye(2))),
                               np.vstack((y / length, np.zeros((2, 2)))), rcond=None)[0]
    np.testing.assert_allclose(fit_response(actions[:-1], effects[:-1], anchor=1), expected, atol=1.e-12)
    np.testing.assert_array_equal(fit_response(np.empty((0, 2)), np.empty((0, 3))), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        fit_response(actions, effects, anchor=-1)


def test_old_midpoint_adjustment_preserves_clipped_actions():
    x = np.array([[.1, .4], [.2, .1], [.3, .5], [.2, .3]])
    y = np.array([[.1, 1.], [.2, -.1], [-.5, .2], [1., -1.]])
    limits = np.array([[.1, np.inf], [-.1, .1]])
    priors = np.array([[.2, -.3], [.5, .1]])
    slope = fit_response(x, y)
    rhs = np.array([[0., -1.], [.6, -.2]]) @ slope.T + .01 * priors
    reference = np.linalg.solve(slope @ slope.T + .01 * np.eye(2), rhs.T).T
    np.testing.assert_allclose(midpoint_offsets(slope, y[[0, 2]], limits, priors), reference)
    clipped = reference * (.5 / np.maximum(.5, np.linalg.norm(reference, axis=1, keepdims=True)))
    np.testing.assert_allclose(conditional_offsets(x, y, limits, [0, 2], priors), clipped)


def _enumerate_active_planes(hessian, rhs, matrix, upper):
    """Independent quadratic-program reference solving all small active sets."""
    solutions = []
    for size in range(len(rhs) + 1):
        for indices in combinations(range(len(upper)), size):
            normals = matrix[list(indices)]
            system = np.block([[hessian, normals.T], [normals, np.zeros((size, size))]])
            try:
                answer = np.linalg.solve(system, np.r_[rhs, upper[list(indices)]])
            except np.linalg.LinAlgError:
                continue
            point = answer[:len(rhs)]
            if np.all(matrix @ point <= upper + 1.e-11) and np.all(answer[len(rhs):] >= -1.e-11):
                solutions.append((point @ hessian @ point - 2 * rhs @ point, point))
    return min(solutions, key=lambda item: item[0])[1]


def test_epigraph_solution_matches_independent_enumeration():
    # e >= .8 - x and e >= y + .35. Guard with allowance bounds
    # x-y <= .26. The realized chart and resource bound are independent.
    prior = np.array([.04, -.1])
    matrix = np.array([[-1., 0., -1.], [0., 1., -1.], [1., -1., 0.], [1., 0., 0.],
                       [0., -1., 0.], [1., 1., 0.], [0., 0., -1.]])
    upper = np.array([-.8, -.35, .26, .4, .1, .42, 0.])
    expected = _enumerate_active_planes(np.diag([.01, .01, 1.]), np.r_[.01 * prior, 0.], matrix, upper)
    solution = solve_interval([[1, 0, 1], [0, 1, -1]], [.1, .35, .04],
                              [[.9, np.inf], [-np.inf, 0.], [-np.inf, .32]], [False, False, True],
                              prior=prior, allowance=.02, offset_bounds=[[-np.inf, .4], [-.1, np.inf]],
                              linear=([[1., 1.]], [[-np.inf, .42]]), radius=None)
    assert solution.status == 'optimal'
    assert solution.guard_violation < 1.e-9
    assert solution.primal_error < 1.e-9 and solution.stationarity < 1.e-7
    assert 'guard_2_upper' in solution.active
    np.testing.assert_allclose(solution.offset, expected[:2], atol=1.e-8)
    assert solution.objective == pytest.approx(expected[2]**2 + .01 * np.sum((expected[:2] - prior)**2), abs=1.e-10)


def test_exact_sphere_matches_multiplier_in_anisotropic_shape_problem():
    response = np.array([[1., .01], [.1, .01], [.3, .01]])
    target = np.array([1., .3])
    prior = np.array([.1, .2, -.1])

    def closed_form(multiplier):
        return np.linalg.solve(response @ response.T + (.01 + multiplier) * np.eye(3),
                               response @ target + .01 * prior)

    low, high = 0., 16.
    for _ in range(80):
        mid = (low + high) / 2
        if np.linalg.norm(closed_form(mid)) > .5:
            low = mid
        else:
            high = mid
    exact = closed_form(high)
    clipped = .5 * closed_form(0) / np.linalg.norm(closed_form(0))

    def objective(offset):
        return np.sum((offset @ response - target)**2) + .01 * np.sum((offset - prior)**2)

    solution = solve_interval(np.empty((3, 0)), [], np.empty((0, 2)), [], prior=prior,
                              shape_response=response, shape_residual=-target)
    assert solution.status == 'optimal' and 'radius' in solution.active
    np.testing.assert_allclose(solution.offset, exact, atol=1.e-7)
    assert solution.objective == pytest.approx(objective(exact), abs=1.e-10)
    assert solution.objective < objective(clipped) - 1.e-3


@pytest.mark.parametrize('sign', [-1., 1.])
def test_zero_prior_holds_feasible_anchor_and_bound_guard_wins_over_shape(sign):
    feasible = solve_interval([[sign]], [.17], [[-.2, .2]], [False])
    np.testing.assert_array_equal(feasible.offset, [0.])
    pressured = solve_interval([[sign]], [.17], [[-.2, .2]], [True],
                               shape_response=[[sign]], shape_residual=[-1.])
    np.testing.assert_allclose(pressured.offset, [.03 * sign], atol=1.e-9)
    assert pressured.objective > .9 and pressured.guard_violation < 1.e-9


def test_inconsistent_guards_are_minimized_before_secondary_demand():
    solution = solve_interval([[1, 1, 0], [0, 0, 1]], [0, 0, 0],
                              [[1, 2], [-2, -1], [.2, .3]], [True, True, False])
    assert solution.success and solution.status == 'guard_infeasible'
    assert solution.guard_violation == pytest.approx(1.)
    np.testing.assert_allclose(solution.offset, [0., .2 / 1.01], atol=1.e-8)
    # A guard exterior to the ball has one nearest point. The contrary
    # demand along the tangent must not displace it.
    tangent = solve_interval(np.eye(2), [0, 0], [[1., 2.], [.3, .4]], [True, False])
    assert tangent.status == 'guard_infeasible' and 'radius' in tangent.active
    np.testing.assert_allclose(tangent.offset, [.5, 0.], atol=1.e-9)
    assert tangent.objective == pytest.approx(.3**2 + .01 * .5**2)
    assert tangent.guard_violation == pytest.approx(.5)


def test_conservation_locked_box_saturation_and_change_of_basis():
    basis = free_basis([False, False, False, True], [[1., 2., 0., 1.], [2., 4., 0., 2.]])
    assert basis.shape == (4, 2)
    np.testing.assert_allclose(np.array([1., 2., 0., 1.]) @ basis, 0., atol=1.e-12)
    box = [[-1., .12], [-.5, .5], [-1., 1.], [0., 0.]]
    slope = np.array([[1., 1.], [-1., -1.], [1.e-10, 2.e-10], [.1, .1]])
    limits = np.array([[.5, .6], [.2, np.inf]])
    reference = solve_interval(slope, [0., 0.], limits, [False, False], basis=basis, offset_bounds=box)
    assert reference.success
    np.testing.assert_allclose(reference.offset, [.12, -.06, 0., 0.], atol=1.e-7)
    rotated = basis @ np.array([[.8, -.6], [.6, .8]])
    equivalent = solve_interval(-slope[:, ::-1], [0., 0.], -limits[::-1, ::-1], [False, False],
                                basis=rotated, offset_bounds=box)
    np.testing.assert_allclose(reference.offset @ slope, equivalent.offset @ slope, atol=1.e-9)
    assert equivalent.objective == pytest.approx(reference.objective, abs=1.e-10)


def test_closed_chart_unreachable_guard_failure_and_malformed_inputs():
    closed = free_basis([True, True], [1., 1.])
    frozen = solve_interval(np.eye(2), [0., 0.], [[.1, .2], [.8, .9]], [True, False], basis=closed)
    assert frozen.status == 'guard_infeasible' and frozen.guard_violation == pytest.approx(.1)
    np.testing.assert_array_equal(frozen.offset, [0., 0.])
    failed = solve_interval([[1]], [0], [[1., 2.]], [False], max_iter=1)
    assert failed.status == 'failed' and failed.iterations == 1
    np.testing.assert_array_equal(failed.offset, [0.])
    with pytest.raises(ValueError):
        solve_interval([[1]], [0], [[.2, .1]], [False])
    with pytest.raises(ValueError):
        solve_interval([[1]], [0], [[.1, .2]], [True], basis=[[2.]])
    with pytest.raises(ValueError):
        solve_interval([[1]], [0], [[.1, .2]], [True], offset_bounds=[[1., 2.]])


def test_local_prior_preserves_null_and_suppresses_damaging_request_motion():
    from honf_inverse_core.assembly.field_interval import separate_prior

    kwargs = dict(projector=np.diag([1., 1., 0.]), response=np.array([[1.], [0.], [5.]]),
                  anchor=np.zeros(1), bounds=np.array([[.25, .5]]), guards=np.array([False]))
    for sign in (1., -1.):
        move, report = separate_prior([.25 * sign, 1., 7.], **kwargs)
        np.testing.assert_allclose(move, [.25 if sign > 0 else 0., 1., 0.])
        np.testing.assert_allclose(report['neutral'], [0., 1., 0.])
        assert report['used_requested'] == (sign > 0)
