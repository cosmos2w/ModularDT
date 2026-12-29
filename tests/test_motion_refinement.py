"""Bounded corrections and receiver-preserving pathway interventions."""

import math

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.motion_refinement import feasible_motion, local_ascent, project_motion
from honf_inverse_core.assembly.path_moments import independent_paths, receiver_moments


def test_projection_controls_heading_radius_and_support():
    origin = torch.tensor([[.2, 0.], [.1, 0.], [.3, 0.], [0., 0.]])
    trial = torch.tensor([[2., 0.], [0., 1.], [-2., 0.], [1., 1.]])
    value = project_motion(trial, origin, math.pi / 4)
    torch.testing.assert_close(value, torch.tensor([[1., 0.], [.5, .5], [0., 0.], [0., 0.]]))
    torch.testing.assert_close(project_motion(trial, origin, 0.), torch.tensor(
        [[1., 0.], [0., 0.], [0., 0.], [0., 0.]]))
    with pytest.raises(ValueError):
        project_motion(trial, origin, math.pi)


def test_ascent_retains_best_individually_and_no_new_movers():
    origin = torch.tensor([[[.2, 0.], [0., 0.]], [[.2, 0.], [0., 0.]]])
    target = torch.tensor([[[.7, 0.], [0., 1.]], [[.2, 0.], [0., 1.]]])

    def score(motion):
        return -(motion - target).square().sum((1, 2))

    result = local_ascent(origin, score, angle=0., steps=[.5, .4])
    torch.testing.assert_close(result[:, 0], target[:, 0])
    torch.testing.assert_close(result[:, 1], origin[:, 1])
    assert torch.all(score(result) >= score(origin))


def test_feasibility_is_checked_against_the_joint_move():
    initial = np.array([[[.5, 0.], [.5, 0.], [0., 0.]]])
    force = np.array([[1., 0.], [2., 0.], [4., 0.]])

    def legal(delta):
        return delta[:, 0].sum() <= 1.377

    result = feasible_motion(initial, force, legal, angle=0.)
    np.testing.assert_allclose(result[0, :, 0], [.375, 1., 0.])
    assert legal(result[0])
    fallback = feasible_motion(initial, -force, legal, angle=0.)
    np.testing.assert_array_equal(fallback, initial)


def test_correction_respects_cone_and_avoids_an_obstacle():
    initial = np.array([[[.5, 0.]]])
    result = feasible_motion(initial, [[1., 0.]], lambda x: x[0, 0] <= .9, angle=math.pi / 6)
    np.testing.assert_allclose(result[0, 0], [.890625, 0.])
    result = feasible_motion(initial, [[1., 0.]], lambda x: x[0, 0] <= .3 or x[0, 1] > .4,
                             angle=math.pi / 6)
    np.testing.assert_allclose(result[0, 0], [np.sqrt(.75), .5])


def test_pairing_survives_centering_and_disappears_under_independence():
    mass = np.array([[[1., 0.], [0., 2.]], [[0., 0.], [0., 0.]]])
    xy = np.array([[-3., 0.], [3., 0.]])
    readings = np.zeros((2, 2))
    marginal, moments = receiver_moments(mass, xy, readings)
    assert moments[0, 0, 0] < 0 < moments[0, 1, 0]
    np.testing.assert_allclose(moments.sum(1), 0., atol=1.e-14)
    shuffled = receiver_moments(mass[:, ::-1], xy[::-1], readings)
    np.testing.assert_allclose(shuffled[1], moments)
    null = independent_paths(mass)
    np.testing.assert_allclose(null.sum(1), marginal)
    np.testing.assert_allclose(null.sum(2), mass.sum(2))
    np.testing.assert_allclose(receiver_moments(null, xy, readings)[1], 0., atol=1.e-14)
    with pytest.raises(ValueError):
        independent_paths(-mass)
