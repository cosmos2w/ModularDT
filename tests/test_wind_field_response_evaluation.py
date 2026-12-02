"""Physical reporting preserves the admitted rows and common valid support."""
from types import SimpleNamespace

import numpy as np
import pytest

from tools.wind_field_response_evaluate import admitted_rows, pair_summary


def test_panel_guard_preserves_split_and_saved_admission():
    provider = SimpleNamespace(train_rows=np.arange(72), validation_rows=np.arange(100, 124))
    recipe = {'evaluation_train_rows': list(range(9)), 'evaluation_validation_rows': [100, 101, 102]}
    assert admitted_rows(provider, recipe, 'train') == tuple(range(9))
    assert admitted_rows(provider, recipe, 'validation') == (100, 101, 102)
    with pytest.raises(ValueError, match='10%'):
        admitted_rows(provider, recipe, 'train', list(range(10)))
    with pytest.raises(ValueError, match='saved profile'):
        admitted_rows(provider, recipe, 'validation', [103])
    with pytest.raises(ValueError, match='10%'):
        admitted_rows(provider, recipe, 'train', [100])


def test_zero_change_reference_uses_channelwise_physical_support():
    evidence = {'pair': ('3', '33'), 'positions': 2,
        'shared_valid': np.array([[True, True, False], [True, False, False]]),
        'normalized_mass': np.array([[.25, 1., 0.], [.75, 0., 0.]]),
        'references_mps': np.array([[[0., 1., np.nan], [0., np.nan, np.nan]],
                                     [[2., 4., np.nan], [4., np.nan, np.nan]]]),
        'state_rmse_mps': np.array([[1., 2., 0.], [2., 3., 0.]]),
        'change_rmse_mps': np.array([.5, .75, 0.]),
        'absolute_normalized': .12, 'difference_normalized': .08,
        'neural_queries': 7, 'interpolation_terms': 8,
        'frame': 'saved_wind_relative', 'physical_reference': 'fixture'}
    result = pair_summary(evidence)
    assert result['channels']['Ux']['zero_change_rmse_mps'] == pytest.approx(np.sqrt(13))
    assert result['channels']['Uy']['zero_change_rmse_mps'] == 3.
    assert not result['channels']['Uz']['available']
    assert 'change_rmse_mps' not in result['channels']['Uz']
    assert result['channels']['Ux']['change_rmse_mps'] == .5
