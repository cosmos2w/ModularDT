from dataclasses import replace

import numpy as np
from scipy.ndimage import label

from channelthermal.inverse.field_questions import thermal_training_allowed
from channelthermal.inverse.field_teaching import PAIR_CATEGORIES, spatial_basis, teaching_family
from channelthermal.inverse.spatial_conditions import AREA, FACTOR_MASK, GRID, XY
from honf_inverse_core.assembly.field_encoding import FieldObservation
from honf_inverse_core.assembly.field_feedback_goals import evaluate_field_goal
from honf_inverse_core.assembly.spatial_conditions import compile_rows


def fixture():
    initial = FieldObservation(np.zeros_like(FACTOR_MASK, dtype=float), FACTOR_MASK,
                               XY, np.full(len(XY), AREA))
    changes = np.zeros((4, *initial.values.shape))
    changes[1, :, 4] = np.sin(XY[:, 0])
    changes[2, :, 4] = np.cos(XY[:, 1])
    changes[3, :, 4] = -0.4 * np.sin(XY[:, 0])
    return initial, changes


def build(*, uncertainty=None):
    initial, changes = fixture()
    family, failure = teaching_family(initial, changes, np.broadcast_to(initial.valid, changes.shape),
                                      [("hold", "small"), ("position_only", "close"),
                                       ("position_only", "close"), ("power_only", "close")],
                                      np.ones(5), np.random.default_rng(89), two_regions=True,
                                      factor=4, strength=.8, uncertainty=uncertainty)
    return family, failure


def test_weighted_triplets_and_pure_changes_share_the_same_two_regions():
    family, failure = build()
    assert failure is None
    assert len(family["requests"]) == 6
    assert len(family["pairs"]) == 9
    preferences = [request.preferences[0] for request in family["requests"]]
    mass = preferences[0].importance.copy()
    mass /= mass.sum()
    basis = spatial_basis(XY[list(preferences[0].sites)], mass, np.array([1., .3]))
    np.testing.assert_allclose(basis @ mass, 0, atol=1e-13)
    np.testing.assert_allclose((basis * mass) @ basis.T, np.eye(2), atol=1e-13)
    for request in family["requests"]:
        assert thermal_training_allowed(request)
        mask = np.zeros(GRID.size, bool)
        mask[list(request.preferences[0].sites)] = True
        assert label(mask.reshape(GRID.shape))[1] == 2
        assert request.preferences[0].mandatory
    for pair in family["pairs"]:
        first, second = pair["indices"]
        assert pair["category"] in PAIR_CATEGORIES
        first_pattern, second_pattern = preferences[first].desired, preferences[second].desired
        if pair["change"] == "strength":
            np.testing.assert_allclose(first_pattern / .65, second_pattern / 1.35)
        else:
            np.testing.assert_allclose(mass @ first_pattern**2, mass @ second_pattern**2)
            assert mass @ (first_pattern * second_pattern) < 0.
        np.testing.assert_allclose(np.sum(pair["probabilities"], axis=1), 1.)


def test_equivalent_units_leave_the_public_physical_score_unchanged():
    family, failure = build()
    assert failure is None
    baseline, changes = fixture()
    current = replace(baseline, values=changes[1])
    request = family["requests"][0]
    scaled = replace(request, hard=compile_rows([
        replace(row, scale=row.scale * 1000.,
                low=None if row.low is None else row.low * 1000.,
                high=None if row.high is None else row.high * 1000.)
        for row in request.hard.rows
    ]), preferences=tuple(replace(pref, desired=pref.desired * 1000., scale=pref.scale * 1000.)
                          for pref in request.preferences))
    original_score = evaluate_field_goal(request, baseline, current)
    converted_score = evaluate_field_goal(scaled, baseline, replace(current, values=current.values * 1000.))
    assert (original_score.available, original_score.passed, original_score.guards_preserved) == (
        converted_score.available, converted_score.passed, converted_score.guards_preserved)
    np.testing.assert_allclose(original_score.deficits, converted_score.deficits, atol=1e-13)
    np.testing.assert_allclose(original_score.preference_error, converted_score.preference_error, atol=1e-13)


def test_weak_family_without_calibration_cannot_emit_an_answer_law():
    assert build(uncertainty=lambda *_: None) == (None, "insufficient_calibration_owners")


def test_resolved_preference_conflict_uses_the_same_two_alternatives():
    from channelthermal.inverse.field_teaching import _category, _law

    classes = ("hold", "move left", "move right")
    common = dict(guard=np.zeros(3), threshold=.1, guard_width=.2,
                  target_uncertainty=np.zeros(3), guard_uncertainty=np.zeros(3), classes=classes)
    lower = _law(np.array([0., .1, .9]), **common)
    upper = _law(np.array([0., .9, .1]), **common)
    assert _category(lower, upper) == "conflicting_preferences"
    assert lower[0][1] > lower[0][2]
    assert upper[0][1] < upper[0][2]
