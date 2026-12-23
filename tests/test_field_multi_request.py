from dataclasses import replace

import numpy as np
import pytest

from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldPreference, FieldRequest
from honf_inverse_core.assembly.field_multi_request import (
    action_permutation,
    group_key,
    hard_key,
    matched_order,
    order_by_identity,
    order_metrics,
    read_request,
    relocated_support,
    request_keys,
    sign_copyable,
    smooth_preference,
    write_request,
)
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def test_expanded_rows_scaled_bounds_and_sign_twins():
    product = SpatialTerm(0, (0, 1), 2., 3.)
    guard = SpatialRow((product,), "power", 16., -2., 6., role="guard", high_closed=False)
    expanded = replace(guard, terms=(SpatialTerm(0, (0,), -18.), SpatialTerm(0, (1, 0), 6.)),
                       scale=48., low=-6., high=18.)
    left = compile_rows((guard,))
    right = compile_rows((expanded,))
    assert hard_key(left) == hard_key(right)
    changed = compile_rows((replace(expanded, high_closed=True),))
    assert hard_key(left) != hard_key(changed)
    rescaled_error = compile_rows((replace(expanded, scale=22.),))
    assert hard_key(left) != hard_key(rescaled_error)
    first_pref = FieldPreference((0, 1), 0, [-1., 2.], [1., 2.])
    first = FieldRequest(left, (first_pref,))
    reversed_sign = FieldRequest(right, (replace(first_pref, desired=-first_pref.desired, importance=[2., 4.]),))
    exact, antipodal = request_keys(first)
    assert exact != request_keys(reversed_sign)[0]
    assert antipodal == request_keys(reversed_sign)[1]
    assert request_keys(read_request(write_request(first))) == (exact, antipodal)


def test_unequal_measures_and_three_dimensional_profile():
    observation = FieldObservation(np.zeros((6, 1)), np.ones((6, 1), bool),
                                   np.array([[0., 0., 0.], [1., 1., 0.], [0., 0., 2.],
                                             [1., 0., 3.], [2., 0., 3.], [9., 9., 9.]]),
                                   np.array([2., 2., 1., 1., 2., 8.]))
    pref = FieldPreference((0, 1), 0, [-2., 2.], 1.)
    allowed = np.array([False, False, True, True, True, False])
    sites = relocated_support(observation, pref.sites, 0, np.random.default_rng(19), allowed=allowed)
    assert sites == (2, 3, 4)
    rng = np.random.default_rng(32)
    generated = smooth_preference(observation, pref, sites, rng)
    mass = observation.measure[list(sites)]
    assert mass.sum() == observation.measure[list(pref.sites)].sum()
    assert np.dot(mass, generated.desired) == pytest.approx(0., abs=1.e-12)
    assert np.average(generated.desired**2, weights=mass) == pytest.approx(4.)
    unsupported = replace(observation, valid=np.array([[1], [1], [0], [1], [1], [1]], bool))
    assert smooth_preference(unsupported, pref, sites, rng) is None


def test_fixed_offer_identity_and_changed_reliable_dyads():
    ids = ('child-11', 'child-00', 'child-08')
    rows = compile_rows((SpatialRow((SpatialTerm(0, (0,), 1.),), 'pressure', 1., -.1, .1),))
    request = FieldRequest(rows)
    fixed = group_key('parent', (600.,), 'fixed power', request, ids)
    assert fixed == group_key('parent', (600.,), 'fixed power', request, ids[::-1])
    assert fixed != group_key('parent', (600.,), 'bounded power', request, ids)
    forward, inverse = action_permutation(ids)
    assert tuple(np.asarray(ids)[forward][inverse]) == ids
    with pytest.raises(ValueError, match='distinct'):
        action_permutation(('child-00', 'child-00'))
    taught_votes = [(1, 0, 1.), (0, 2, .5)]
    new_votes = [(0, 1, .5), (0, 2, 1.)]
    taught = order_by_identity(ids, taught_votes)
    target = order_by_identity(ids, new_votes)
    retained, reversed_order = matched_order(target, taught)
    assert retained == (('child-08', 'child-11'),)
    assert reversed_order == (('child-00', 'child-11'),)
    canonical = order_by_identity(tuple(np.asarray(ids)[forward]),
                                  [(inverse[i], inverse[j], weight) for i, j, weight in new_votes])
    assert canonical == target
    assert not sign_copyable(target, taught)
    assert not sign_copyable(target, {retained[0]: target[retained[0]]})
    assert sign_copyable(target, {key: -value for key, value in target.items()})
    scores = order_metrics(target, {retained[0]: 0}, retained=retained, switched=reversed_order)
    assert scores == dict(accuracy=.25, retained_accuracy=.5, switched_accuracy=0., both=False, dyads=2, covered=1)


def test_equal_means_do_not_qualify_as_equal_laws():
    actions = np.array([-1., 0., 1.])
    probability = np.array([[.4, .2, .4], [.2, .6, .2]])
    np.testing.assert_array_equal(probability @ actions, [0., 0.])
    assert np.abs(np.diff(probability, axis=0)).sum() / 2. == pytest.approx(.4)
    samples = [np.searchsorted(np.cumsum(side), [(i + .5) / 10 for i in range(10)]) for side in probability]
    np.testing.assert_array_equal([np.bincount(side, minlength=3) for side in samples], [[4, 2, 4], [2, 6, 2]])
