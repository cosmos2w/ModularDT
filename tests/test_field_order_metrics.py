import numpy as np
import pytest

from honf_inverse_core.assembly.field_multi_request import order_metrics, score_order
from honf_inverse_core.assembly.field_order_metrics import order_transfer, relative_mass_scores


def test_observed_frequency_prior_and_outside_mass():
    prior = [.8, .1, .1]
    relative = relative_mass_scores([[.5, .09, 0], [.4, .01, 0]], prior)
    np.testing.assert_allclose(relative, [.125, .8, 0.])
    assert score_order([0, 1, 2], -relative)[0, 1] == -1
    with pytest.raises(ValueError):
        relative_mass_scores([[1, 1, 0], [0, 0, 0]], prior)
    missing = score_order([0, 1, 2], [np.nan, .2, .2])
    assert order_metrics(score_order([0, 1, 2], [1, 2, 3]), missing)["accuracy"] == 1 / 6


def test_two_orders_and_shared_identity_are_required():
    ids = (0, 8, 11)
    old = score_order(ids, [2, 1, 0])
    expected = score_order(ids, [0, 2, 1])
    flipped = score_order(ids, [0, 1, 2])
    for prediction in (old, flipped, score_order(ids, [0, 0, 0])):
        assert not order_transfer(old, expected, prediction)["both"]
    out = order_transfer(old, expected, score_order(ids[::-1], [1, 2, 0]))
    assert out["both"] and out["switched_count"] == 2 and out["retained_count"] == 1
    assert not order_transfer(old, expected, expected, predicted_reference=flipped)["both"]
    assert order_transfer(old, {(0, 8): 1}, expected)["both"] is None
