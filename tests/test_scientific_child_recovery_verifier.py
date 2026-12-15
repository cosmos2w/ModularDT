"""Recovery checks retain literal identities beside numeric receiver arrays."""
import copy

import numpy as np
import pytest
import torch

from tools.verify_scientific_child_recovery import _assert_exact_observations


def observations():
    return {'scene_keys': (('layout-7', 'row-003'),),
        'coordinates': np.array([[1., np.nan], [2., 3.]], dtype=np.float64),
        'weights': torch.tensor([1., float('nan')]), 'present': True}


def test_exact_mixed_receiver_identity_accepts_same_ids_and_nan_values():
    first = observations()
    _assert_exact_observations(first, copy.deepcopy(first))


@pytest.mark.parametrize('change', ['id', 'number', 'dtype', 'sequence', 'keys'])
def test_exact_mixed_receiver_identity_rejects_changed_data(change):
    first, second = observations(), observations()
    if change == 'id':
        second['scene_keys'] = (('layout-8', 'row-003'),)
    elif change == 'number':
        second['coordinates'][0, 0] += 1e-12
    elif change == 'dtype':
        second['coordinates'] = second['coordinates'].astype(np.float32)
    elif change == 'sequence':
        second['scene_keys'] = list(second['scene_keys'])
    else:
        second.pop('present')
    with pytest.raises(AssertionError):
        _assert_exact_observations(first, second)
