"""Classify native motions and evaluate public scale draws without teaching labels."""

import numpy as np
import pytest

from honf_inverse_core.assembly.field_scale import training_scale_marginal

from channelthermal.inverse.field_scale import THERMAL_SCALE_CLASSES, bank_scales, edit_scale
from channelthermal.inverse.field_scale_evaluation import score_scale_draws
from channelthermal.inverse.inventory_geometry import RANGE


def _edits():
    origin = np.array([[2.5, 2., 1.25], [5., 3., 1.25], [8.5, 4., 1.25]])
    source = dict(members=origin, locked_axes=np.zeros_like(origin, dtype=bool))
    return source, [
        origin[::-1],
        origin + [.07 * RANGE[0], 0., 0.],
        origin + [0., 0., .25 * RANGE[2]],
        origin + [.11 * RANGE[0], 0., 0.],
    ]


def test_thermal_scales_use_unordered_geometry_and_record_control_separately():
    source, edits = _edits()
    labels, control_only = bank_scales(source, edits)
    np.testing.assert_array_equal(labels, [0, 1, 1, 2])
    np.testing.assert_array_equal(control_only, [False, False, True, False])
    assert edit_scale(source, edits[0]).spatial_distance == 0
    assert edit_scale(source, edits[3]).spatial_distance == pytest.approx(.11)
    control = edit_scale(source, edits[2])
    assert control.spatial_distance == 0 and control.control_magnitude == pytest.approx(.25)
    source["locked_axes"][:, :2] = True
    assert edit_scale(source, edits[2]).index == 2
    assert edit_scale(source, edits[0]).index == 0


def test_scale_evaluation_retains_outside_mass_and_the_fixed_training_marginal(tmp_path):
    source, edits = _edits()
    history = tmp_path / "history.csv"
    history.write_text("epoch,scale_target_hold,scale_target_close,scale_target_wide\n"
                       "1,.2,.3,.5\n2,.0,.4,.1\n3,1,0,0\n")
    prior = training_scale_marginal(history, THERMAL_SCALE_CLASSES, epoch=2)
    assert prior == pytest.approx((.2 / 1.5, .7 / 1.5, .6 / 1.5))
    with pytest.raises(ValueError, match="every epoch"):
        training_scale_marginal(history, THERMAL_SCALE_CLASSES, epoch=4)

    intended = ["hold", "wide", "close", "wide"]
    layouts = [edits[i] for i in (0, 1, 1, 3)]
    draws = [dict(initial=dict(members=members, legal=True),
                  scale=dict(intended_class=scale, probabilities=prior, learned_probabilities=[1 / 3] * 3))
             for members, scale in zip(layouts, intended, strict=True)]
    laws = np.array([.1, .25, .15, .5])
    scores = score_scale_draws(source, draws, edits, laws, assigned_answers=[0, 1, -1, 3])
    np.testing.assert_array_equal(laws, [.1, .25, .15, .5])
    assert scores["confusion"] == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    assert scores["target_control_only_mass"] == pytest.approx(.15)
    assert scores["bands"]["close"]["distinct_legal_implementations"] == 1
    close = scores["bands"]["close"]["within_scale"]
    assert close["outside_draws"] == 1
    assert close["assigned_frequency"] == [.5, 0.]
    assert close["ordering"] == dict(eligible=1, correct=1, tied=0)
