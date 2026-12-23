from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.field_multi_request import Round13FieldOrders, permission_identity, physical_parent
from honf_inverse_core.assembly.field_bank import FieldAlternative, FieldExampleJoin
from honf_inverse_core.assembly.field_encoding import FieldObservation


def source(members):
    return dict(members=members, member_ids=['member:0', 'member:1'], reynolds=50., power_mode='bounded',
                power_bounds=[2., 3.], locked_axes=[[False] * 3] * 2, locked_survival=[True, False],
                allowed_counts=[2], socket_sites=[], required_public=[], source_occupancy=[])


def _bank():
    sources = [source([[.2, .3, 1.2], [.4, .6, 1.4]]), source([[.25, .3, 1.2], [.4, .6, 1.4]])]
    views = []
    for i, parent in enumerate(sources):
        obs = FieldObservation(np.array([[1., 3.], [2., 4.]]), np.ones((2, 2), bool),
                               np.array([[0., 0.], [1., 1.]]), np.array([1., 1.]))
        hold = FieldAlternative(physical_parent(parent), obs.values, obs.valid, ('hold', 'small'), True)
        child = FieldAlternative(physical_parent(sources[1 - i]), np.array([[3., 1.], [4., 9.]]),
                                 np.array([[1, 0], [1, 1]], bool), ('position_only', 'small'))
        join = FieldExampleJoin(obs, (hold, child))
        views.append((join, np.array([parent['members'], sources[1 - i]['members']])))
    orders = Round13FieldOrders.__new__(Round13FieldOrders)
    orders.sources = sources
    orders.field_bank = SimpleNamespace(coordinate_scales=np.array([[.1, .2, .3], [.2, .2, .3]]))
    orders._views = lambda ordinal: (views[ordinal], views[ordinal])
    return orders


def test_effect_uses_common_native_sites_and_standardized_chart():
    orders = _bank()
    edit = orders.effect(0, 'weak', 1)
    assert edit.parent_identity == physical_parent(orders.sources[0])
    assert edit.identity == physical_parent(orders.sources[1])
    np.testing.assert_array_equal(edit.valid, [[True, False], [True, True]])
    np.testing.assert_array_equal(edit.delta, [[2., 0.], [2., 5.]])
    np.testing.assert_array_equal(edit.child_values, [[3., 0.], [4., 9.]])
    np.testing.assert_allclose(edit.action, [[.5, 0., 0.], [0., 0., 0.]])
    assert edit.resource_change == 0. and not edit.hold and edit.permissions == ('bounded', 'fixed')
    assert permission_identity(orders.sources[0], 'fixed') != permission_identity(orders.sources[0], 'bounded')
    hold = orders.effect(0, 'measured', 0)
    assert hold.hold and not hold.delta.any()


def test_held_realized_layout_and_its_reverse_are_excluded_from_all_fidelities():
    orders = _bank()
    hidden = {physical_parent(orders.sources[1])}
    for fidelity in ('weak', 'measured'):
        np.testing.assert_array_equal(orders.effect_mask(0, fidelity, excluded_identities=hidden), [True, False])
        np.testing.assert_array_equal(orders.effect_mask(1, fidelity, excluded_identities=hidden), [False, False])
        assert [effect.index for effect in orders.effects(0, fidelity, excluded_identities=hidden)] == [0]
        with pytest.raises(ValueError, match='Excluded'):
            orders.effect(0, fidelity, 1, excluded_identities=hidden)
        with pytest.raises(ValueError, match='Excluded'):
            orders.effect(1, fidelity, 1, excluded_identities=hidden)
