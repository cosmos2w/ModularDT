"""Physical intake quadrature, signed request, and independent mesh checks."""

import numpy as np
import pytest
from channelthermal.inverse.editing import thermal_design_case, thermal_design_limits
from channelthermal.inverse.relocation import INTAKE, INTAKE_PATCH, intake_request, intake_summary
from channelthermal.inverse.spatial_conditions import XY
from channelthermal.inverse.spatial_verification import intake_reference

CENTER = np.isin(np.arange(8), [2, 3, 4, 5])


def test_equal_centroids_preserve_affine_means_but_not_quadratic_contrast():
    x, y = XY[INTAKE].transpose(2, 0, 1)
    assert x.shape == (8, 48)
    np.testing.assert_allclose(y.mean(1), .75 + (np.arange(8) + .5) * 4.5 / 8)
    temp, speed = 2 + x + 3 * y, y / 6
    summary = intake_summary(temp, speed)
    for channel in summary['strips'].reshape(2, 8):
        assert channel[CENTER].mean() == pytest.approx(channel[~CENTER].mean())
    np.testing.assert_allclose(summary['strip_heat'].mean(), (temp * speed).mean())
    assert np.all(summary['strip_heat'] > temp.mean(1) * speed.mean(1))
    assert (y[CENTER]**2).mean() < (y[~CENTER]**2).mean()


def test_changed_priority_preserves_measurements_and_both_speed_protections():
    center, sides = intake_request(CENTER, ~CENTER), intake_request(~CENTER, CENTER)
    initial = np.zeros(19)
    edit = np.r_[np.where(CENTER, -.5, .25), np.zeros(8), .25, 1., .09629155]
    assert center.assess(initial, edit).metrics()['passed']
    assert not sides.assess(initial, edit).metrics()['passed']
    assert not intake_request(CENTER, ~CENTER, device=1).assess(initial, edit).metrics()['passed']
    for index, value in [(0, .251), (16, .251), (8, -.121), (11, -.121), (18, .0963), (18, -.0963)]:
        breach = edit.copy()
        breach[index] = value
        assert center.assess(initial, breach).metrics()['margin'] < 0
    with pytest.raises(ValueError):
        intake_request(CENTER, np.zeros(8))
    with pytest.raises(ValueError):
        intake_request(CENTER, -1. * CENTER)


@pytest.mark.parametrize('scale', (1, 2))
def test_intake_area_material_identity_and_outlet_width(scale):
    members = np.array([[2., 2., 1.4], [5., 2., 1.2], [8., 3., 1.8], [6., 4., 1.1]])
    x, y = np.meshgrid((np.arange(128 * scale) + .5) * .09375 / scale,
                       (np.arange(64 * scale) + .5) * .09375 / scale)
    labels = np.full(x.shape, -1)
    for index, (cx, cy, _) in enumerate(members):
        labels[np.hypot(x - cx, y - cy) <= .45] = index
    field = np.zeros((*x.shape, 5))
    field[..., 0], field[..., 4] = x, 3 * y - x
    observed = intake_reference(field, labels, members, [2, 3])
    expected = 3 * (.75 + (np.arange(8) + .5) * 4.5 / 8) - 11.625
    np.testing.assert_allclose(observed['values'], np.r_[expected, np.full(8, 11.625), 1., 6., 6*(12-.09375/2)])
    support = (x >= 11.25) & (y >= .75) & (y < 5.25)
    assert observed['strip_heat'].mean() == pytest.approx((x * field[..., 4])[support].mean())
    assert max(observed['strip_max']) == field[..., 4][support].max()
    if scale == 1:
        np.testing.assert_array_equal(np.sort(INTAKE.ravel()), np.flatnonzero(support))
    labels[9*scale, 120*scale] = 1
    with pytest.raises(ValueError, match="identity"):
        intake_reference(field, labels, members, [2, 3])


@pytest.mark.parametrize("device", [0, 1])
def test_protecting_two_heaters_keeps_separate_limits(device):
    single = intake_request(CENTER, ~CENTER, device=device)
    double = intake_request(CENTER, ~CENTER, device=device, protect_both=True)
    hold = np.zeros(19)
    candidate = np.r_[np.where(CENTER, -.5, .25), np.zeros(8), .25, .25, .09629155]
    assert double.assess(hold, candidate).metrics()["passed"]
    candidate[16 + (1 - device)] += .001
    assert single.assess(hold, candidate).metrics()["passed"]
    assert double.assess(hold, candidate).metrics()["margin"] < 0.


def test_patch_readback_detects_a_temperature_change_hidden_by_the_old_strip_mean():
    members = np.array([[2., 2., 1.4], [5., 2., 1.2], [8., 3., 1.8], [6., 4., 1.1]])
    physical = XY.reshape(64, 128, 2)
    labels = np.full((64, 128), -1)
    for index, (cx, cy, _) in enumerate(members):
        labels[np.linalg.norm(physical - [cx, cy], axis=-1) <= .45] = index
    field = np.zeros((64, 128, 5))
    field[..., 0] = 1.
    temperature = field.reshape(-1, 5)[:, 4]
    temperature[INTAKE_PATCH[3]] = 5.
    temperature[np.setdiff1d(INTAKE[3], INTAKE_PATCH[3])] = -1.
    reference = intake_reference(field, labels, members, [2, 3], patch=True)
    np.testing.assert_array_equal(reference["values"][:8], np.zeros(8))
    np.testing.assert_array_equal(reference["patch_values"][:8], np.eye(8)[3]*5.)
    np.testing.assert_array_equal(reference["patch_values"][8:], reference["values"][8:])
    assert XY[INTAKE_PATCH[3], 0].max() < XY[INTAKE[3], 0].mean()


def test_temperature_profiles_and_maintenance_preserve_standard_guards():
    standard = thermal_design_limits("lower", "standard")
    profile = thermal_design_limits("lower", "temperature_profile")
    assert len(profile.bound) == 11
    np.testing.assert_array_equal(profile.matrix[:9], standard.matrix)
    np.testing.assert_array_equal(profile.bound[2:9], standard.bound[2:9])
    np.testing.assert_array_equal(profile.protection[:9], standard.protection)
    values = np.r_[np.full(8, 10.), np.full(8, .9), 10., 10., 5.]
    assert standard.measure(values)["exact"] and not profile.measure(values)["exact"]
    case = dict(members=[[1., 1., 2.], [2., 2., 2.], [3., 3., 2.]],
                available=[0, 1], member_ids=["second", "first", "fixed"])
    locked = thermal_design_case(case, "maintenance_lock")
    assert locked["available"] == [0] and locked["lock"] == 1
    assert case["available"] == [0, 1]
