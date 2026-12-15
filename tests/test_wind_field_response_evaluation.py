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
    assert result['native_evaluated'] is True
    assert result['native_query_count'] == result['query_count_per_row'] == 4096
    assert result['evaluation_batch_size'] == 4


def test_response_only_skips_native_predictions_and_retains_pair_evidence(tmp_path, monkeypatch):
    pair_calls = []
    mask = np.ones((2, 3), dtype=bool)
    evidence = {'pair': ('3', '33'), 'positions': 2, 'shared_valid': mask,
        'normalized_mass': np.full((2, 3), .5), 'references_mps': np.stack([np.zeros((2, 3)), np.ones((2, 3))]),
        'state_rmse_mps': np.ones((2, 3)), 'change_rmse_mps': np.full(3, .2),
        'absolute_normalized': .12, 'difference_normalized': .08, 'neural_queries': 7,
        'interpolation_terms': 8, 'frame': 'saved_wind_relative', 'physical_reference': 'fixture',
        'coordinates_m': np.zeros((2, 3)), 'predictions_mps': np.zeros((2, 2, 3)),
        'source_valid': np.ones((2, 2, 3), dtype=bool)}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def make_scene(self, case):
            return SimpleNamespace(module_ids=torch.tensor([[case.layout_index]]))

    class Objective:
        def evaluate_pair(self, model, pair):
            pair_calls.append(pair)
            return evidence

    class Provider:
        train_rows = np.arange(20)
        validation_rows = np.asarray([3, 33, *range(100, 118)])
        wind_field_response_objective = Objective()
        def __init__(self):
            self.view = self
        def run(self, row):
            return SimpleNamespace(layout_index=row, wind_direction_deg=270.,
                module_present=np.ones(1), module_centers=np.zeros((1, 3)),
                module_features=np.zeros((1, 2)), global_context=np.zeros(1))
        def native_evaluation_batches(self, *args, **kwargs):
            raise AssertionError('Response-only must not request native batches.')
        def reduce_native_metrics(self, *args, **kwargs):
            raise AssertionError('Response-only must not reduce native predictions.')

    monkeypatch.setattr(wind_field_response_evaluate, 'restore_model',
        lambda *args, **kwargs: (Model(), Provider(), {'epoch': 2300}, tmp_path / 'checkpoint.pt'))
    kwargs = dict(recipe={'dataset': 'wind'}, run=tmp_path, checkpoint='latest', device='cpu',
                  weights='raw', split='validation', rows=[3, 33], pairs=[(3, 33)],
                  output=tmp_path / 'response.json', response_only=True)
    result = wind_field_response_evaluate.evaluate(**kwargs, export_pair=(3, 33))
    assert result['native'] is None
    assert result['native_evaluated'] is False
    assert result['native_query_count'] == result['query_count_per_row'] == 0
    assert result['evaluation_batch_size'] is None
    assert 'no native-role sampling' in result['sampling']
    assert 'finite shared valid positions' in result['sampling']
    assert result['natural_response'][0]['channels']['Ux']['zero_change_rmse_mps'] == 1.
    assert result['natural_response'][0]['neural_queries'] == 7
    assert result['elapsed_process_seconds'] >= 0
    assert [row['row'] for row in result['natural_response'][0]['prescribed_inputs']] == [3, 33]
    assert pair_calls == [(3, 33)]
    with np.load(tmp_path / 'response_pair_3_33.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['shared_valid'], mask)
    with pytest.raises(ValueError, match='cannot export a native row'):
        wind_field_response_evaluate.evaluate(**{**kwargs, 'output': tmp_path / 'invalid.json'}, export_row=3)
    with pytest.raises(ValueError, match='requires at least one'):
        wind_field_response_evaluate.evaluate(**{**kwargs, 'pairs': (), 'output': tmp_path / 'missing.json'})
    with pytest.raises(ValueError, match='admitted panel'):
        wind_field_response_evaluate.evaluate(**{**kwargs, 'pairs': [(3, 101)], 'output': tmp_path / 'outside.json'})


def test_response_only_cli_reports_missing_native_score(tmp_path, monkeypatch, capsys):
    recipe = tmp_path / 'recipe.json'
    recipe.write_text('{"dataset":"wind"}')
    calls = []
    def evaluate(*args, **kwargs):
        calls.append(kwargs)
        return {'epoch': 2300, 'native': None}
    monkeypatch.setattr(wind_field_response_evaluate, 'evaluate', evaluate)
    assert wind_field_response_evaluate.main(['--recipe', str(recipe), '--run', str(tmp_path),
        '--output', str(tmp_path / 'response.json'), '--response-only']) == 0
    assert calls[0]['response_only'] is True
    assert '"field_score": null' in capsys.readouterr().out


def test_isolated_test_geometry_reuses_full_evaluation_law_without_changing_fit_provider():
    from tools.wind_field_response_evaluate import bind_test_assessment

    original = np.arange(420, 510)
    test = np.arange(510, 600)
    cache = object()
    provider = SimpleNamespace(train_rows=np.arange(420), validation_rows=original,
        evaluation_validation_rows=tuple(original), _validation_row_set=set(original), catalogue_cache=object(),
        manifest={'test_row_indices': test.tolist()},
        view=SimpleNamespace(metadata={'layout_index': np.arange(600) // 3}))
    bound, rows = bind_test_assessment(provider, catalogue_cache=cache)
    assert rows == tuple(test) and bound._validation_row_set == set(test)
    assert bound.catalogue_cache is cache and provider.catalogue_cache is not cache
    np.testing.assert_array_equal(original, provider.validation_rows)
    assert provider._validation_row_set == set(original)
    provider.manifest['test_row_indices'][0] = int(original[0])
    with pytest.raises(ValueError, match='disjoint'):
        bind_test_assessment(provider, catalogue_cache=cache)
