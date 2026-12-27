"""A finite field intervention changes the response component of the prior."""

import numpy as np
import pytest

from honf_inverse_core.assembly.field_secants import conditional_offsets
from honf_inverse_core.assembly.field_verification import screen_order


def test_signed_switch_leaves_unobserved_prior_direction_unchanged():
    actions = [[1., 0.], [-1., 0.]]
    effects = [[1.], [-1.]]
    for sign in (-1, 1):
        (offset,) = conditional_offsets(actions, effects, [[sign - .1, sign + .1]], [0], [[0., .2]], radius=3.)
        assert 1. + offset[0] == pytest.approx(sign, abs=.02)
        assert offset[1] == pytest.approx(.2)


def test_guard_and_demand_are_equivariant_to_row_and_chart_permutations():
    motions = np.eye(3)
    influence = np.array([[1., 0.], [0., 1.], [0., 0.]])
    bounds = np.array([[.3, np.inf], [-.05, .05]])
    prior = np.array([[0., .2, .1], [.1, -.1, 0.]])
    actual = conditional_offsets(motions, influence, bounds, [2, 2], prior)
    mirrored = conditional_offsets(motions[:, ::-1], influence[:, ::-1], bounds[::-1],
                                   [2, 2], prior[:, ::-1])
    np.testing.assert_allclose(actual, mirrored[:, ::-1], atol=1.e-12)
    assert (actual[:, 0] > .29).all() and (abs(actual[:, 1]) < .01).all()


def test_small_response_is_bounded_and_invalid_anchors_rejected():
    offsets = conditional_offsets([[1.]], [[.01]], [[100., np.inf]], [0], [[0.]])
    np.testing.assert_allclose(offsets, [[.5]])
    with pytest.raises(ValueError):
        conditional_offsets([[1.]], [[1.]], [[0., 1.]], [-1], [[0.]])


def test_guard_priority_is_opt_in_and_keeps_ties_stable():
    table = [[.1, .05], [.5, 0.], [.2, 0.], [.2, 0.]]
    np.testing.assert_array_equal(screen_order(table), [0, 2, 3, 1])
    np.testing.assert_array_equal(screen_order(table, guard_first=True), [2, 3, 1, 0])
    with pytest.raises(ValueError):
        screen_order(table, {}, guard_first=True)
