import numpy as np
import pytest

from honf_inverse_core.assembly.field_metrics import paired_interval, physical_progress, separated_subset


def test_signed_preference_and_invalid_credit():
    verdict = dict(available=True, passed=False, worst=.25, guards=[False, True], margins=[-.25, .1], values=[.25, 0])
    kwargs = dict(variation=[2., 4.], target=[-1., 1.], measure=[.25, .75])
    score = physical_progress(verdict, .5, **kwargs)
    assert score["utility"] == pytest.approx(.5)
    assert score["relative_rmse"] == 0
    kwargs.update(target=[1., -1.])
    assert physical_progress(verdict, .5, **kwargs)["utility"] == pytest.approx(-.5)
    score = physical_progress({**verdict, "margins": [-.25, -.1]}, .5, **kwargs)
    assert score["progress"] == .5 and score["protected"] == score["utility"] == 0
    assert "gap" not in physical_progress({}, .5)


def test_maximum_pairwise_separation_and_common_start_bootstrap():
    distances = np.array([[0, .05, .02, .04], [.05, 0, .08, .09], [.02, .08, 0, .2], [.04, .09, .2, 0]])
    assert separated_subset(distances, .05) == (1, 2, 3)
    assert separated_subset([], .05) == ()
    mean, interval = paired_interval(np.column_stack((np.arange(30), np.arange(30) + 1)))
    np.testing.assert_allclose(interval[:, 1] - interval[:, 0], 1.)
    assert mean[1] == mean[0] + 1.


def test_direction_and_marginal_order_with_partial_observations():
    from honf_inverse_core.assembly.field_metrics import field_projection, steering_scores

    positive = field_projection([1., -1.], [1., -1.], [1., 1.])
    negative = field_projection([-1., 1.], [1., -1.], [1., 1.])
    assert positive["projection"] == 1 and negative["projection"] == -1
    assert positive["perpendicular_energy"] == positive["rmse_positive"] == 0
    assert field_projection([2., 4.], [-1., 1.], [3., 1.], center=True)["projection"] == 1
    assert field_projection(None, [1], [1]) is None
    with pytest.raises(ValueError):
        field_projection([0.], [1.], [1.], center=True)
    scores = steering_scores([2., 0., None], [-2., 0., 1.])
    assert scores["paired_values"] == [2., 0., None]
    assert scores["paired_score"] == pytest.approx(1 / 3)
    assert scores["observed_direction"] == 1.
    assert scores["negative_only"] == 1
    assert scores["same_noise"]["probability"] == .75
    assert scores["different_noise"] == dict(observed=4, scheduled=6, probability=.75, scheduled_advantage=1/6)
    assert scores["jointly_observed_different_noise"]["probability"] == 1.
    same = steering_scores([1., None, -2., 3.] * 2, [1., None, -2., 3.] * 2)
    assert same["paired_score"] == same["different_noise"]["scheduled_advantage"] == 0.
    assert same["different_noise"]["scheduled"] == 56
    empty = steering_scores([None, None], [1., 1.])
    assert empty["paired_score"] == 0. and empty["observed_direction"] is None
    assert empty["different_noise"]["probability"] is None
    with pytest.raises(ValueError):
        steering_scores([1., np.nan], [0., 0.])


def test_fixed_target_and_already_satisfied_cases():
    from honf_inverse_core.assembly.field_metrics import target_advantage

    assert target_advantage([[.9, .5], [.1, .3]]) == pytest.approx(.3)
    assert target_advantage([[.8, .8], [.3, .3]]) == 0.
    verdict = dict(available=True, worst=0., guards=[True], margins=[.2], values=[0.], passed=True)
    assert physical_progress(verdict, 0.)["protected"] == 1
    assert physical_progress(dict(verdict, passed=False, worst=.3), 0.)["protected"] == 0
