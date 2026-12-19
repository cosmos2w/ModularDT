"""Route controls preserve the intended physical information and identities."""

import numpy as np

from channelthermal.inverse.inventory_reader import InventoryObservation, _interpolate_paths
from channelthermal.inverse.inventory_routes import (
    GEOMETRY, MASS, MEMBER, ROUTED, independent_address_donors, prepare_routes, reassign_donors,
)
from channelthermal.inverse.transport_reader import TransportObservation


def observation():
    members = np.asarray([[3., 2., 1.2], [5., 4., 1.3], [9., 3., 1.4]])
    environment = np.asarray([[1., 1.], [11., 5.]])
    positions = np.asarray([[2., 1.], [11., 5.], [7., 3.]])
    # Query one reads E even though no M path exists. Query two is neutral.
    path = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 3], [0, 1, 1], [0, 1, 4],
                     [1, 1, 3], [2, 0, 2]], dtype=np.uint16)
    weights = np.array([.2, .4, .1, .2, .3, .5, .3], np.float32)
    coalesced = np.zeros((3, 5), np.float32)
    np.add.at(coalesced, (path[:, 0], path[:, 2]), weights)
    field = TransportObservation(
        fields=np.zeros((3, 5), np.float32), valid=np.ones((3, 5), bool), fluid=np.ones(3, bool),
        native_support=np.ones(3, bool), members=members, member_ids=("left", "middle", "right"),
        query_ids=("first", "second", "neutral"), cell_indices=np.arange(3), positions=positions,
        identity={}, timing_seconds={}, work={},
        module_mass=coalesced[:, :3].sum(-1), environment_mass=coalesced[:, 3:].sum(-1),
        module_coefficients=coalesced[:, :3], environment_coefficients=coalesced[:, 3:],
        environment_ids=np.array([101, 79]),
    )
    return InventoryObservation(field, path, weights, np.array([3, 25, 10]), np.array([101, 79]),
                                environment, np.full(2, 36.), {"em": "cycle1/em", "ee": "cycle1/ee"}, {})


def test_signed_readout_keeps_e_only_rows_and_preserves_role_controls():
    obs = observation()
    weights = [[2., -1., 0.]]
    actual = prepare_routes(obs, weights, treatment=ROUTED, schedule=True, geometry_length=.5)
    member = prepare_routes(obs, weights, treatment=MEMBER)
    mass = prepare_routes(obs, weights, treatment=MASS)
    geometry = prepare_routes(obs, weights, treatment=GEOMETRY)
    np.testing.assert_array_equal(actual.group_support, [[2., 1.]])
    np.testing.assert_allclose(actual.member.sum(2), [[[.4, 1.2, 0.], [0., 0., 0.]]])
    np.testing.assert_allclose(actual.environment_mass.sum(2), [[.8, .5]])
    np.testing.assert_allclose(member.member.sum(2), actual.member.sum(2))
    np.testing.assert_allclose(member.environment_mass.sum(2), actual.environment_mass.sum(2))
    np.testing.assert_allclose(mass.member.sum((2, 3)), actual.member.sum((2, 3)), rtol=2e-7)
    np.testing.assert_allclose(mass.environment_mass.sum(2), actual.environment_mass.sum(2), rtol=2e-7)
    np.testing.assert_allclose(geometry.member.sum((2, 3)), [[2., 1.]])
    np.testing.assert_allclose(geometry.environment_mass.sum(2), [[2., 1.]])
    # The neutral member has a real read but makes no schedule contribution.
    np.testing.assert_allclose(actual.schedule_member, [[[.2 * 2/3, 0.], [.4 * 2/3, .2 * 2/3], [0., 0.]]])
    assert actual.schedule_geometry.shape == actual.schedule_member.shape
    assert (actual.environment_features[0, 1, 15, :2] > 0).all()
    assert not np.allclose(actual.member, member.member)


def _coefficient_cube(path, weights):
    coefficients = np.zeros((3, 2, 5), dtype=np.float64)
    np.add.at(coefficients, tuple(path.T), weights)
    return coefficients


def test_matched_reassignment_preserves_lock_roles_path_weights_and_receiver_mass():
    obs = observation()
    locks = [[False, False, False, False], [False, False, False, False], [True, True, True, True]]
    changed, weights, summary = reassign_donors(obs, key="fixture", locks=locks, role="both")
    only_m, _, _ = reassign_donors(obs, key="fixture", locks=locks, role="M")
    only_e, _, _ = reassign_donors(obs, key="fixture", locks=locks, role="E")
    np.testing.assert_array_equal(changed[:, :2], obs.indices[:, :2])
    np.testing.assert_array_equal(weights, obs.coefficients)
    module = obs.indices[:, 2] < 3
    np.testing.assert_array_equal(changed[module], only_m[module])
    np.testing.assert_array_equal(changed[~module], only_e[~module])
    np.testing.assert_array_equal(changed[obs.indices[:, 2] == 2], obs.indices[obs.indices[:, 2] == 2])
    np.testing.assert_array_equal(module, changed[:, 2] < 3)
    assert summary["M"]["changed_mass"] > 0
    assert summary["E"]["changed_mass"] > 0


def test_product_of_marginals_introduces_paths_without_changing_either_marginal():
    obs = observation()
    changed, values, summary = independent_address_donors(obs)
    native = _coefficient_cube(obs.indices, obs.coefficients)
    factored = _coefficient_cube(changed, values)
    np.testing.assert_allclose(native.sum(1), factored.sum(1), atol=1e-9)
    for role in (slice(0, 3), slice(3, 5)):
        np.testing.assert_allclose(native[:, :, role].sum(2), factored[:, :, role].sum(2), atol=1e-9)
    assert native[0, 1, 0] == 0 and factored[0, 1, 0] > 0
    assert summary["M"]["introduced_paths"] >= 1
    assert summary["E"]["introduced_paths"] >= 1


def test_path_interpolation_preserves_receiver_and_donor_slots():
    paths = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 1]], dtype=np.int32)
    values = np.array([.5, .25, .75], dtype=np.float32)
    observed, coefficients = _interpolate_paths(paths, values, np.array([[0, 1]]), np.array([[.25, .75]]),
                                                addresses=2, donors=2, native_count=2)
    order = np.lexsort((observed[:, 2], observed[:, 1], observed[:, 0]))
    np.testing.assert_array_equal(observed[order], [[0, 0, 0], [0, 1, 1]])
    np.testing.assert_allclose(coefficients[order], [.3125, .5625])
