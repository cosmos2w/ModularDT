"""Confirm physical ordering, duplicate binding, channel units and missing support."""

from types import SimpleNamespace as Record

import numpy as np
import pytest
import torch

from channelthermal.inverse.field_honf_slope import FrozenHONFSlope
from channelthermal.inverse.field_interval import MissingSlopeSupport


def sample():
    ref = np.array([[3., 2., 1.]])
    layouts = np.array([ref, ref + 2., ref + 4., ref + 3., ref + 2.])
    parent = Record(state=dict(members=ref, reynolds=20., member_ids=['heater']),
                    read=Record(identity='current'),
                    observation=Record(values=np.zeros((8, 5)), valid=np.ones((8, 5), bool)))
    hard = Record(required_sites=[2, 5], required_factors=[(2, 0), (2, 4), (5, 4)])
    request = Record(hard=hard, preferences=())
    packet = Record(request=request, source=Record(field_scale=np.arange(1., 6.)),
                    motion_map=Record(binding=Record(reference=ref.copy())), atom_sites=[5, 2])
    table = Record(motions=Record(realized=Record(physical=layouts)), order=[3, 1, 4, 0],
                   changes=torch.full((5, 2, 5), np.nan))
    return parent, packet, table


def query(keys, layouts, controls, labels, sites):
    assert len(keys) == len(set(keys)) == 3
    assert labels == [['heater']] * 3 and controls == [20.] * 3
    np.testing.assert_array_equal(sites, [2, 5])
    values = np.zeros((3, 2, 5))
    values[:, :, 4] = np.asarray(layouts)[:, :, 0]
    valid = np.ones_like(values, bool)
    valid[1, 1, 2] = False  # Unused channel.
    return Record(fields=values, valid=valid, sites=sites, work={}, timing={})


def test_returns_unranked_realized_changes_and_normalizes_once():
    work = {}
    changes = FrozenHONFSlope(Record(read=query))(*sample(), work)
    assert work['unique_reads'] == 3 and work['eligible_probes'] == 4
    assert changes.isfinite().all()
    np.testing.assert_allclose(changes[:, :, 4], np.array([[0., .4, 0., .6, .4]]*2).T)
    assert not changes[:, :, :4].any()


@pytest.mark.parametrize('layout', [0, 1, 2])
def test_unavailable_product_factor_is_never_zero_imputed(layout):
    def invalid(*args):
        response = query(*args)
        response.valid[layout, 0, 0] = False
        return response
    work = {}
    with pytest.raises(MissingSlopeSupport):
        FrozenHONFSlope(Record(read=invalid))(*sample(), work)
    assert len(work['missing']) == 1 and work['unique_reads'] == 3


def test_changed_reference_fails_before_query():
    parent, packet, table = sample()
    packet.motion_map.binding.reference[0, 1] += .25
    with pytest.raises(ValueError, match='parent'):
        FrozenHONFSlope(None)(parent, packet, table, {})
