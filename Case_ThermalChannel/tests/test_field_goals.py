"""Synthetic physical arrays for checking signed outlet and paired change reductions."""

from dataclasses import replace

import numpy as np
import pytest

from channelthermal.inverse.field_goals import centroid_condition, centroid_verdict, field_request, outlet_moments
from channelthermal.inverse.spatial_conditions import XY, DY, cell_rectangle, compile_condition, condition_values, passes

SCALES = {"flow_floor": 1.5, "operations": {"flow": .2}, "families": {"temperature|mean|8x8": 1.}}


def _fixture(quantity, shift):
    y = XY[:, 1] - 3.
    values = np.zeros_like(XY)
    values[:, 0] = quantity / 6 * (1 + shift * DY * y / np.mean(y**2))
    return values, np.ones_like(values, dtype=bool)


@pytest.mark.parametrize("orientation", (0, 1))
def test_centroid_uses_current_parent_and_direct_ratio(orientation):
    initial = _fixture(6., .15)
    current = _fixture(6.06, -.4)
    hard = centroid_condition(initial, current, SCALES, orientation)
    assert len(hard.rows) == 3
    equivalent = compile_condition([
        replace(row, terms=tuple(replace(term, weight=term.weight * 2) for term in row.terms for _ in range(2)),
                scale=4 * row.scale, low=None if row.low is None else 4 * row.low,
                high=None if row.high is None else 4 * row.high)
        for row in reversed(hard.rows)])
    for flow in (5.8, 6., 6.05):
        for delta in (-2., -.8, 0., .75, 2.):
            after = _fixture(flow, .15 + delta)
            direct = centroid_verdict(initial, after, SCALES, orientation)
            assert direct["values"][0] == pytest.approx(delta)
            for condition in (hard, equivalent):
                change = condition_values(condition, *after, initial=current[0], initial_valid=current[1])
                assert bool(passes(condition, change)) == direct["passed"]
    assert centroid_verdict(initial, _fixture(1., 0), SCALES, orientation)["reason"] == "denominator"
    with pytest.raises(ValueError, match="floor"):
        centroid_condition(initial, _fixture(1., 0), SCALES, orientation)
    assert len(centroid_condition(_fixture(1.5, 0), _fixture(1.5, 0), SCALES, orientation).rows) == 3
    current[1][127, 0] = False
    with pytest.raises(ValueError, match="support"):
        outlet_moments(*current)


def test_preferences_leave_the_mean_and_guard_unchanged():
    support = dict(sites=(cell_rectangle(32, 16, 8, 8),))
    positive, negative, absent = [
        field_request("temperature_profile", direction, support, SCALES, unhinted=empty)
        for direction, empty in ((0, False), (1, False), (0, True))]
    assert positive.hard == negative.hard == absent.hard
    assert len(positive.hard.rows) == 2 and not absent.preferences
    ramp = positive.preferences[0].desired
    np.testing.assert_array_equal(ramp, -negative.preferences[0].desired)
    assert np.mean(ramp) == pytest.approx(0.)
    assert np.std(ramp) == pytest.approx(.5)


def test_reserved_profile_and_centroid_are_outside_fit():
    from channelthermal.inverse.field_questions import thermal_training_allowed
    from channelthermal.inverse.spatial_templates import rectangle_reservations
    from honf_inverse_core.assembly.field_encoding import FieldRequest

    window = next(spec for spec in sorted(rectangle_reservations()[0]) if spec[2:] == (8, 8))
    reserved = dict(sites=(cell_rectangle(*window),))
    assert not thermal_training_allowed(field_request("temperature_profile", 0, reserved, SCALES))
    source = _fixture(6., 0.)
    assert not thermal_training_allowed(FieldRequest(centroid_condition(source, source, SCALES, 0)))
