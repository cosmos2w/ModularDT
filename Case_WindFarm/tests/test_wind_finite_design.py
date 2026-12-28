"""Fixed physical support, ramped measurement, and finite Wind motion checks."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldPaths
from windfarm.inverse.field_observation import WindFieldObserver
from windfarm.inverse.finite_design import FixedWindVolumes, WindMotionChart


def volumes():
    points = np.array([[1., 0., 1.], [3., 0., 1.], [1., -2., 1.]])
    mass = np.array([5., 5., 1.])
    bounds = np.array([[[0., 4.], [-1., 1.], [0., 2.]], [[0., 4.], [-3., -1.], [0., 2.]]])
    boxes = FixedWindVolumes.from_boxes(points, mass, [0, 0, 1], bounds, [True, False])
    fields = np.array([[1., 0., 0.], [3., 0., 0.], [9., 0., 0.]])
    obs = FieldObservation(fields, np.ones_like(fields, bool), points, mass, (1, 2, 3), "fixed", ())
    return boxes, obs


def test_ramp_is_distinct_from_allocation_and_never_moves():
    boxes, obs = volumes()
    np.testing.assert_allclose(boxes.coverage, [.25, .25, .5])
    np.testing.assert_allclose(boxes.streamwise(obs), [2.25, 9.])
    with pytest.raises(ValueError, match="remain fixed"):
        boxes.streamwise(replace(obs, positions=obs.positions + 1))
    assert boxes.streamwise(replace(obs, valid=np.zeros_like(obs.valid))) is None
    paths = FieldPaths(np.array([[0, 0, 0], [1, 0, 0], [2, 1, 1], [0, 0, 2]]),
                       np.array([.2, .6, .9, .95]))
    scene = SimpleNamespace(paths=paths, observation=obs, member_positions=obs.positions[:2],
                            receivers=obs.positions[[1, 0]])
    mass, distances = boxes.turbine_paths(scene)
    np.testing.assert_allclose(mass, np.diag([.2, .45]))
    np.testing.assert_allclose(distances, np.diag([2., 2.]))


def test_motion_uses_range_and_native_spacing_with_fixed_height():
    _, obs = volumes()
    case = SimpleNamespace(module_present=np.ones(2), n_turbines=2, case="fixture", index=1,
                           wind_direction_deg=270., diameter_m=80., global_context=np.zeros(2),
                           module_centers=obs.positions[:2], module_features=np.full((2, 1), .5),
                           support=SimpleNamespace(lower_D=np.array([-10., -20., 0.]),
                                                   upper_D=np.array([20., 10., 5.])))
    # WindFieldObserver strips any archived reference and receiver bindings.
    from windfarm.data import NativeCase
    native = NativeCase(**vars(case), layout="fixture", layout_index=0, run=None, environment=None)
    bound = WindFieldObserver(None, native, obs.positions, obs.measure, obs.site_ids, 25.)
    chart = WindMotionChart(bound)
    np.testing.assert_allclose(chart.upper - chart.lower, 1.)
    np.testing.assert_array_equal(chart.realize(np.zeros(4)), chart.root)
    assert chart.realize([.08, 0., 0., 0.]) is None
    legal = chart.realize([-.04, 0., 0., 0.])
    np.testing.assert_allclose(chart.motion(legal), [-.04, 0., 0., 0.])
    assert chart.distance(chart.root, legal) == pytest.approx(.02)
    assert bound.case.run is None
