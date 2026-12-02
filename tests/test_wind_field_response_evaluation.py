"""Physical reporting preserves the admitted rows and common valid support."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools import wind_field_response_evaluate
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


def test_native_export_records_reference_finiteness_and_meaning(tmp_path, monkeypatch):
    reference = np.array([[[1., np.nan, 3.], [4., 5., np.inf]]], dtype=np.float32)
    scene = SimpleNamespace(module_ids=np.array([7]), module_centers_D=np.array([[0., 0., 1.]]))
    receivers = SimpleNamespace(coordinates_D=np.zeros((1, 2, 3), dtype=np.float32),
                                flat_indices=np.array([[5, 9]]))
    batch = SimpleNamespace(case_keys=(1,), scene_inputs=(scene,), receivers=receivers,
                            targets=SimpleNamespace(velocity_mps=reference))
    predictions = SimpleNamespace(main_mps=torch.zeros((1, 2, 3)), role_ids=torch.zeros((1, 2)))
    class Model(torch.nn.Module):
        architecture = 'relation_anchored'
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
    class Provider:
        train_rows = np.array([1])
        validation_rows = np.array([1])
        wind_field_response_objective = object()
        def native_evaluation_batches(self, *args, **kwargs):
            return [batch]
        def make_scene(self, scene_inputs):
            return scene_inputs
        def predict_native(self, *args, **kwargs):
            return predictions, {}
        def validation_metrics(self, *args):
            return {}
        def reduce_native_metrics(self, records, *, expected_rows):
            return {'roles': {'volume': {}}, 'rows': [{'roles': {'volume': {'vector_rmse_mps': 1.}}}]}
    monkeypatch.setattr(wind_field_response_evaluate, 'restore_model',
                        lambda *args, **kwargs: (Model(), Provider(), {'epoch': 12}, tmp_path / 'checkpoint.pt'))
    output = tmp_path / 'evaluation.json'
    result = wind_field_response_evaluate.evaluate(
        {'dataset': 'wind', 'evaluation_validation_rows': [1]}, tmp_path, 'latest',
        device='cpu', weights='raw', split='validation', output=output, export_row=1)
    with np.load(tmp_path / 'evaluation_row_1.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['finite_reference_mask'], np.isfinite(reference[0]))
        np.testing.assert_array_equal(saved['reference_mps'], reference[0])
    assert result['native_row_export_validity']['array'] == 'finite_reference_mask'
    assert 'not supplied' in result['native_row_export_validity']['separate_solid_fluid_mask'].lower()
