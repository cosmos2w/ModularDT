"""Exercise the temperature target, stationary physical support and exact feedback reference."""

from dataclasses import replace

import numpy as np
import pytest

from channelthermal.inverse.field_bank_diagnostics import physical_observation
from channelthermal.inverse.field_correction import projected_condition
from channelthermal.inverse.field_pattern import pattern_goal, pattern_modes, project_pattern
from channelthermal.inverse.field_redistribution import redistribution_request
from channelthermal.inverse.spatial_conditions import XY, cell_rectangle, condition_values
from honf_inverse_core.assembly.field_feedback_goals import FieldSupportUnavailable
from honf_inverse_core.assembly.field_verification import protected_progress

SCALES = {"operations": {"flow": .2}, "families": {"temperature|mean|8x8": 1.}}
SUPPORT = dict(sites=[cell_rectangle(x, y, 8, 8) for x, y in [(80, 24), (24, 8), (8, 16)]])


def test_different_fields_share_guards_and_disjoint_region_means_hide_one_mode():
    sites, basis = pattern_modes(SUPPORT, 7)
    np.testing.assert_allclose(basis.T @ basis / 192, np.eye(2), atol=1.e-12)
    for indices in SUPPORT['sites']:
        assert np.mean(basis[np.searchsorted(sites, indices), 1]) == pytest.approx(0., abs=1.e-12)
    assert not np.allclose(basis[:, 1], pattern_modes(SUPPORT, 8)[1][:, 1])
    targets = []
    for orientation in range(3):
        goal = pattern_goal(SUPPORT, SCALES, orientation, 7)
        assert goal.original.hard == redistribution_request(SUPPORT, SCALES, 0, soft=True).hard
        pref, = goal.original.preferences
        assert tuple(sites) == pref.sites and pref.mandatory
        targets.append(pref.desired / pref.scale)
    np.testing.assert_allclose(np.array(targets) @ np.array(targets).T / 192, 1.5 * np.eye(3) - .5, atol=1.e-12)


def test_total_similarity_after_reobservation_and_projected_correction_change():
    goal = pattern_goal(SUPPORT, SCALES, 1, 7)
    pref, = goal.original.preferences
    sites = list(pref.sites)
    fields = np.zeros((len(XY), 5))
    start = physical_observation(fields, np.ones_like(fields, dtype=bool), {'reynolds': 90.})
    fields[sites, 4] = .25 * pref.desired
    parent = replace(start, values=fields)
    local = goal.compile(start, parent)
    np.testing.assert_allclose(local.preferences[0].desired, .75 * pref.desired)
    fields[sites, 4] = pref.desired
    end = replace(start, values=fields)
    initial = goal.evaluate(start, start)
    assert protected_progress(initial, goal.evaluate(start, parent)) == pytest.approx(.5 / 1.0625)
    assert protected_progress(initial, goal.evaluate(start, end)) == pytest.approx(1.)
    assert goal.evaluate(start, end).passed and not initial.passed
    shape = project_pattern(local, np.zeros((1, len(sites))))
    condition = projected_condition(local.hard, shape)
    change = condition_values(condition, end.values, end.valid, initial=parent.values, initial_valid=parent.valid)
    np.testing.assert_allclose(change[2:] / pref.scale, shape.target)
    fields[sites, 4] += pref.scale
    violated = goal.evaluate(start, replace(end, values=fields))
    assert not violated.guards_preserved and not violated.passed
    assert protected_progress(initial, violated) == 0.
    valid = end.valid.copy()
    valid[sites[0], 4] = False
    missing = replace(end, valid=valid)
    assert not goal.evaluate(start, missing).available
    with pytest.raises(FieldSupportUnavailable):
        goal.compile(start, missing)
