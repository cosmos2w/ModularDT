"""Pre-correction ordering and post-correction change verification."""


import numpy as np
import pytest

from honf_inverse_core.assembly.field_feedback_goals import FieldGoalScore
from honf_inverse_core.assembly.field_verification import (
    blend_change, fit_screen, protected_progress, screen_features, screen_order,
)


def test_signed_guard_damage_and_stable_order():
    features = [screen_features(.5, [.2, -.4], 0., .1, True, 1.),
                screen_features(.5, [-.1], 0., .1, True, 1.),
                screen_features(.5, [-.3], 0., .1, True, 1.)]
    np.testing.assert_array_equal(screen_order(features), [1, 2, 0])
    assert features[1][2] == -.1
    np.testing.assert_array_equal(screen_order([]), [])


def test_repeating_one_parent_does_not_change_ridge():
    table = [screen_features(x, [], 0., .1, True, 1.) for x in (1., 2., 3.)]
    first = fit_screen(table, [1., .7, 0.], [0, 0, 1])
    repeated = fit_screen(table + table[:2], [1., .7, 0., 1., .7], [0, 0, 1, 0, 0])
    np.testing.assert_allclose(first["coefficients"], repeated["coefficients"], atol=1.e-14)
    np.testing.assert_array_equal(screen_order(table, repeated), [0, 1, 2])


def test_blend_preserves_native_units_before_products():
    root = np.array([2., 5.])
    change = blend_change(np.array([1., 2.]), np.array([3., 4.]), [0., 1.])
    assert np.prod(root + change) - np.prod(root) == 17.
    with pytest.raises(ValueError):
        blend_change(root, root, [1.5, 0.])


def test_unsafe_unsupported_and_retained_hold():
    initial = FieldGoalScore(True, False, True, deficits=(.4,))
    assert protected_progress(initial, FieldGoalScore(True, False, True, deficits=(.1,))) == .75
    assert protected_progress(initial, FieldGoalScore(True, False, False, deficits=(0.,))) == 0.
    assert protected_progress(initial, FieldGoalScore(False, False, False)) == 0.
    hold = FieldGoalScore(True, True, True, deficits=(0.,))
    assert protected_progress(hold, hold) == 1.
