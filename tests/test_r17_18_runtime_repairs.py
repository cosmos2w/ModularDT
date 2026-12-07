"""Regression tests for native retention, validation coverage, and recording."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import honf_forward_core.interaction_reused_member_routing.anchored as anchored
from honf_runtime.scalar_history import validation_scalar_rows
from honf_runtime.unified_training import SamplingKey
from tools.relation_anchored_train import configure_wind_field_native_retention
from tools.wind_field_response_evaluate import admitted_rows
from windfarm.training.relation_anchored_task import WindRelationAnchoredTask, _configure_evaluation_panels
from channelthermal.training.r13_6_member_routing_task import _response_validation_ids
from channelthermal.training.content_hypergraph_task import ThermalContentHypergraphTask


class RetentionProvider:
    def identity_payload(self):
        return {'dataset': 'WindFarm'}

    def predict_native(self):
        return anchored._decoder_execution.get()


def test_wind_retention_applies_to_fresh_and_marked_resume_but_not_legacy():
    recipe = {'execution_config': {'native_retention_fraction': .5}}
    fresh = RetentionProvider()
    configure_wind_field_native_retention(fresh, recipe, None)
    assert fresh.predict_native() == .5
    assert anchored._decoder_execution.get() == 'checkpoint'
    saved = {'experiment_identity': {'recipe': copy.deepcopy(recipe), 'provider_identity': fresh.identity_payload()}}
    resumed = RetentionProvider()
    configure_wind_field_native_retention(resumed, recipe, saved)
    assert resumed.predict_native() == .5 and resumed.identity_payload() == fresh.identity_payload()
    legacy = RetentionProvider()
    saved['experiment_identity']['provider_identity'] = {'dataset': 'WindFarm'}
    configure_wind_field_native_retention(legacy, recipe, saved)
    assert legacy.predict_native() == 'checkpoint'
    assert legacy.identity_payload() == {'dataset': 'WindFarm'}
    with pytest.raises(ValueError, match='cannot change'):
        configure_wind_field_native_retention(RetentionProvider(), {'execution_config': {'native_retention_fraction': .25}}, saved)
    default = RetentionProvider()
    configure_wind_field_native_retention(default, {}, None)
    assert default.predict_native() == 'checkpoint'
    assert default.identity_payload() == {'dataset': 'WindFarm'}


@pytest.mark.parametrize('count', [24, 90])
def test_wind_full_provider_streams_every_row_and_keeps_native_draws(count):
    task = object.__new__(WindRelationAnchoredTask)
    task.train_rows = np.arange(72)
    task.validation_rows = np.arange(100, 100 + count)
    task.validation_query_count, task.validation_microbatch_cases = 4096, 4
    task.validation_samples, task.training_samples = 0, 17
    task.seed, task.sampling_version, task.sampling_dataset_id = 42, SamplingKey.CASE_EPOCH_VERSION, 'train-membership'
    _configure_evaluation_panels(task, {'validation_membership': 'full', 'evaluation_train_rows': list(range(9))})
    draws = {}
    def make_batch(rows, key, **kwargs):
        assert kwargs['query_count'] == 4096 and kwargs['validation']
        draws.update({int(row): key.numpy_rng('role', int(row)).integers(0, 100000, 8).tolist() for row in rows})
        return SimpleNamespace(case_keys=tuple(rows))
    task._make_batch = make_batch
    batches = list(task.validation_batches())
    assert tuple(row for batch in batches for row in batch.case_keys) == tuple(task.validation_rows)
    assert task.validation_samples == count and task.training_samples == 17
    key = SamplingKey(42, 0, 99, 99, 'other', 'other',
                      sampling_version=SamplingKey.CASE_EPOCH_VERSION, dataset_id='train-membership')
    assert draws[100] == key.numpy_rng('role', 100).integers(0, 100000, 8).tolist()
    assert task.native_evaluation_rows('validation', [100, 101]) == (100, 101)
    assert task.wind_validation_csv_components is True


def test_wind_historical_panels_and_complete_inference_are_independent():
    provider = SimpleNamespace(train_rows=np.arange(72), validation_rows=np.arange(100, 124))
    narrow = {'evaluation_train_rows': list(range(9)), 'evaluation_validation_rows': [100, 101, 102]}
    _configure_evaluation_panels(provider, narrow)
    assert provider.evaluation_validation_rows == (100, 101, 102)
    assert not hasattr(provider, 'wind_validation_csv_components')
    assert admitted_rows(provider, narrow, 'validation') == (100, 101, 102)
    assert admitted_rows(provider, narrow, 'validation', all_validation=True) == tuple(range(100, 124))
    assert admitted_rows(provider, {}, 'validation') == (100, 101, 102)
    assert admitted_rows(provider, {}, 'validation', all_validation=True) == tuple(range(100, 124))
    assert admitted_rows(provider, {'validation_membership': 'full'}, 'validation') == tuple(range(100, 124))
    with pytest.raises(ValueError):
        _configure_evaluation_panels(provider, {**narrow, 'validation_membership': 'full'})


def test_thermal_validation_full_is_source_order_and_legacy_selection_unchanged():
    population = tuple(f'{i:04}' for i in range(89))
    assert _response_validation_ids({}, population) == population[:9]
    assert _response_validation_ids({'evaluation': {'validation_case_ids': ['0008', '0002']}}, population) == ('0008', '0002')
    full = {'evaluation': {'validation_coverage': 'full', 'sample_fraction': 1., 'sample_seed': 7}}
    assert _response_validation_ids(full, population) == population
    with pytest.raises(ValueError, match='Full validation'):
        _response_validation_ids({'evaluation': {**full['evaluation'], 'validation_case_ids': ['0008']}}, population)


def test_thermal_full_panel_counts_warm_validation_visits_like_fresh_cache():
    task = object.__new__(ThermalContentHypergraphTask)
    task.validation_cases = tuple(range(89))
    task._validation_batches_cache = (object(), object())
    task.validation_samples = 89
    task.validation_scope = "complete_declared_validation_membership"
    assert tuple(task.validation_batches()) == task._validation_batches_cache
    assert task.validation_samples == 178
    task.validation_scope = "explicit_input_selected_validation"
    assert tuple(task.validation_batches()) == task._validation_batches_cache
    assert task.validation_samples == 178


@pytest.mark.parametrize('panel', [('0002', '0008'), tuple(f'{i:04}' for i in range(89))])
@pytest.mark.parametrize('weights', ['raw', 'averaged'])
def test_thermal_inference_uses_requested_panel_without_mutating_saved_recipe(monkeypatch, panel, weights):
    from channelthermal.training import native_checkpoint as native
    import honf_runtime.parameter_averaging as averaging
    recipe = {'dataset': {'name': 'thermal'}, 'training_profile': 'field_response',
              'member_routing': {'arm': 'detail', 'model': {'schema': native.DETAIL_CORE_SCHEMA}},
              'evaluation': {'validation_coverage': 'full', 'sample_fraction': 1.}}
    saved = {'experiment_identity': {'recipe': recipe, 'provider_identity': {
        'adapter_state': {}, 'source_binding': {'normalization_source': 'TRAIN'}}}}
    before, calls = copy.deepcopy(saved), []
    class Model:
        def to(self, device):
            return self
        def eval(self):
            return self
    def build(actual, **kwargs):
        assert 'validation_coverage' not in actual['evaluation']
        assert actual['evaluation']['validation_case_ids'] == list(panel)
        return Model(), SimpleNamespace(validation_case_ids=panel, configure_native=lambda: None)
    monkeypatch.setattr(native, '_build_thermal_member_routing_task', build)
    monkeypatch.setattr(averaging, 'load_inference_weights', lambda model, state, *, weights: calls.append(weights))
    _, provider = native.build_native_checkpoint_inference(saved, validation_case_ids=panel, weights=weights)
    assert provider.validation_case_ids == panel and calls == [weights] and saved == before


def test_wind_validation_csv_preserves_identifiers_and_named_velocity_components():
    row = {'epoch': 100, 'validation': {'rows': [
        {'row_index': 3, 'roles': {'volume': {'component_rmse_mps': [1., 2., 3.]}}},
        {'row_index': 33, 'roles': {'volume': {'component_rmse_mps': [4., 5., 6.]}}}],
        'roles': {'volume': {'component_rmse_mps_mean': [2.5, 3.5, 4.5]}}}}
    old = validation_scalar_rows(row)
    assert all(not item['case_id'] for item in old)
    assert not any('component_rmse_mps.' in item['metric'] for item in old)
    new = validation_scalar_rows(row, wind_velocity_components=True)
    actual = {(item['case_id'], item['metric']): item['value'] for item in new}
    assert actual[('3', 'validation.rows.roles.volume.component_rmse_mps.Ux')] == 1.
    assert actual[('33', 'validation.rows.roles.volume.component_rmse_mps.Uz')] == 6.
    assert actual[('', 'validation.roles.volume.component_rmse_mps_mean.Uy')] == 3.5
