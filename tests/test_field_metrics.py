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


def test_return_is_not_oracle_and_incomplete_batches_do_not_count():
    from honf_inverse_core.assembly.field_metrics import search_outcomes

    scores = {key: dict(available=True, protected=value, passed=value == 1.)
              for key, value in (("root", 0.), ("better", .8), ("hit", 1.), ("worse", .1))}
    scores["missing"] = dict(available=False)
    inputs = dict(initial="root", offers=[["better", "hit"], [None, "better"], ["worse", "missing"]],
                  returns=["better", "better", "worse"], scores=scores,
                  elapsed=[2., 3., 4.], reads=[3, 3, 5], deadlines=[1., 2., 5.], read_limits=[1, 3, 5])
    result = search_outcomes(**inputs)
    assert result["first_offered_hit"] == 2 and result["first_returned_hit"] is None
    assert result["prefix"][-1]["regret"] == pytest.approx(.9)
    assert result["prefix"][1]["unique_edits"] == 2
    assert result["timed"] == [0., .8, .1]
    assert result["read_batches"] == [0, 2, 3]
    assert result["mean_return"] == pytest.approx(1.7 / 3)
    assert result["mean_opportunity"] == 1.
    with pytest.raises(ValueError, match="already offered"):
        search_outcomes(**{**inputs, "returns": ["worse", "better", "hit"]})
    with pytest.raises(ValueError, match="nondecreasing"):
        search_outcomes(**{**inputs, "elapsed": [2., 1., 5.]})


def test_error_identity_uses_common_sites_and_preserves_missing_field():
    from honf_inverse_core.assembly.field_metrics import paired_field_energies

    truth = np.array([[[1., np.nan], [2., 1.]], [[3., 2.], [np.nan, np.nan]]])
    estimates = np.array([[[2., 1.], [100., 1.]], [[2., 1.], [100., 1.]]])
    result = paired_field_energies(estimates, truth, np.isfinite(truth), [.25, .75])
    np.testing.assert_array_equal(result["mass"], [.25, 0.])
    np.testing.assert_array_equal(result["mean_error"], [0., 0.])
    np.testing.assert_array_equal(result["difference_error"], [1., 0.])
    np.testing.assert_allclose(result["single_error"], result["mean_error"] + .25 * result["difference_error"])
    with pytest.raises(ValueError, match="Nonfinite"):
        paired_field_energies(estimates, truth, np.ones_like(truth, bool), [.25, .75])


def test_spatial_steering_removes_common_drift_and_charges_missing_triples():
    from honf_inverse_core.assembly.field_metrics import spatial_response_matrix

    angles = np.deg2rad([15, 135, 255])
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.stack([directions + [1., 3.], directions])
    points[1, 0] = np.nan
    result = spatial_response_matrix(points, directions)
    np.testing.assert_allclose(result["observed"], np.eye(2), atol=1.e-12)
    np.testing.assert_allclose(result["eigenvalues"], [.5, .5])
    np.testing.assert_allclose(result["cross_scores"][1, :, 1], [-.5, 1., -.5])
    assert np.isnan(result["cross_scores"][1, :, 0]).all()
    points[:, :, 1] = 1.
    assert spatial_response_matrix(points, directions)["eigenvalues"][0] <= 1.e-12
    points[:] = np.nan
    assert spatial_response_matrix(points, directions)["observed"] is None
