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
