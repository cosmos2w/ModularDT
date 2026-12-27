"""Check physical projection and guard-preserving soft correction independently of a case."""

import numpy as np
import pytest

from honf_inverse_core.assembly.field_encoding import FieldPreference
from honf_inverse_core.assembly.field_pattern import pattern_similarity, pattern_step, project_preference


def test_weighted_projection_keeps_target_and_omitted_energy():
    rng = np.random.default_rng(14)
    measure = rng.uniform(.1, 2., size=25)
    pref = FieldPreference(tuple(range(25)), 2, rng.normal(size=25), rng.uniform(.1, 1., 25),
                           scale=2., projection='full')
    increments = rng.normal(size=(12, 25))
    shape = project_preference(pref, increments, measure)
    assert shape.basis.shape == (25, 8)
    np.testing.assert_allclose((shape.basis.T * shape.weights) @ shape.basis, np.eye(8), atol=1e-12)
    np.testing.assert_allclose(shape.basis @ shape.target * pref.scale, pref.desired, atol=1e-12)
    full, projected, omitted = shape.residuals(increments)
    np.testing.assert_allclose(full, projected + omitted, atol=1e-12)
    assert np.all(omitted > 0.)
    reduced = project_preference(pref, increments[:2], measure)
    assert reduced.basis.shape == (25, 3)
    np.testing.assert_allclose(reduced.residuals(increments[:2])[2], 0., atol=1e-12)
    np.testing.assert_allclose(project_preference(pref, increments[:0], measure).residuals(pref.desired), 0.)
    with pytest.raises(ValueError):
        project_preference(pref, increments, np.zeros(25))


def test_full_similarity_keeps_constant_offsets_and_sign():
    desired = np.array([-1., 1.])
    result = pattern_similarity([desired, -desired, desired + 1., np.zeros(2)], desired, [1., 1.])
    np.testing.assert_allclose(result, [1., -1., 2/3, 0.])


def test_soft_correction_keeps_guard_and_box_before_improving_shape():
    # The desired first coefficient is ten, but this coordinate also has a guard.
    values = np.array([.4, 0., 0.])
    jac = np.array([[1., 0.], [1., 0.], [0., 1.]])
    lower = np.array([-.5, 10., 1.])
    upper = np.array([.5, 10., 1.])
    fit = pattern_step(values, jac, lower, upper, np.eye(2), 1, damping=.025, radius=.55)
    assert fit.audit['success']
    np.testing.assert_allclose(fit.motion, [.1, .55], atol=1.e-7)
    # An initially unachievable guard still receives the largest possible repair.
    values[0] = 2.
    fit = pattern_step(values, jac, lower, upper, np.eye(2), 1, damping=.025, radius=.55)
    assert fit.audit['status'] == 'guard_infeasible'
    np.testing.assert_allclose(fit.motion, [-.55, .55], atol=1.e-7)
