"""A new spatial basis keeps the literal common initialization and native draws."""
import copy

import pytest
import torch

from honf_runtime.coupled_initialization import (
    _same, apply_epoch_zero, prepare_epoch_zero, recalibrate_finite_epoch_zero,
)
from honf_runtime.observation_response_task import build_observation_response_task
from honf_runtime.unified_training import EngineConfig, SamplingKey, TrainingEngine, capture_rng_state


def recipe(basis='coordinate'):
    return {'dataset': 'analytic_fixture', 'seed': 7, 'architecture': 'relation_anchored',
            'total_epochs': 2, 'fixture': {'output_dim': 7, 'finite_only_binding': True,
                'native_sampling_law': 'weighted_with_replacement', 'native_draw_count': 8},
            'training': {'microbatch_cases': 2, 'effective_batch_size': 4},
            'finite_observations': {'native_sampling': 'native', 'variant': 'contrasts',
                'probe_count': 64, 'probe_seed': 130013, 'basis': basis,
                'metadata_cache_bytes': 1024 * 1024,
                'calibration_case_ids': [f'fixture_{i}' for i in range(6)]}}


def engine():
    return TrainingEngine(EngineConfig(seed=7, microbatch_cases=2, effective_cases=4,
        total_epochs=2, training_mode='joint', sampling_version=SamplingKey.CASE_EPOCH_VERSION), device='cpu')


@pytest.fixture(scope='module')
def source():
    model, provider = build_observation_response_task(recipe(), device='cpu')
    return prepare_epoch_zero(model, provider, engine())


def test_changed_basis_recalibrates_only_finite_record_at_literal_saved_zero(source):
    original = copy.deepcopy(source)
    model, provider = build_observation_response_task(recipe('tensor_hats'), device='cpu')
    with torch.no_grad():
        next(model.parameters()).add_(1.)
    torch.rand(5)
    result = recalibrate_finite_epoch_zero(model, provider, engine(), source, source_checkpoint='common_zero.pt')
    assert _same(source, original)
    for key in set(source) - {'finite_calibration'}:
        assert _same(result[key], source[key]), key
    assert _same(model.state_dict(), source['model_state_dict'])
    assert _same(provider.native_epoch_zero_state(), source['provider_training_state'])
    assert _same(capture_rng_state(), source['rng_state'])
    assert result['finite_calibration']['basis'] == 'tensor_hats'
    assert result['finite_calibration']['coefficients']['anchor'] == source['finite_calibration']['coefficients']['anchor']
    assert result['finite_calibration']['coefficients']['contrast'] != source['finite_calibration']['coefficients']['contrast']
    assert result['finite_recalibration']['source_checkpoint'] == 'common_zero.pt'
    assert result['finite_recalibration']['optimizer_updates'] == 0
    fresh_model, fresh_provider = build_observation_response_task(recipe('tensor_hats'), device='cpu')
    restored_optimizer = apply_epoch_zero(fresh_model, fresh_provider, engine(), result)
    assert _same(restored_optimizer, source['optimizer_state_by_name'])
    assert _same(fresh_model.state_dict(), source['model_state_dict'])
    assert _same(fresh_provider.training_state_dict()['finite_observations']['calibration'], result['finite_calibration'])


def test_recalibration_rejects_fitted_state_and_native_changes_before_loading(source):
    model, provider = build_observation_response_task(recipe('tensor_hats'), device='cpu')
    before = copy.deepcopy(model.state_dict())
    fitted = copy.deepcopy(source)
    fitted['epoch'] = 1
    with pytest.raises(ValueError, match='genuine zero-epoch'):
        recalibrate_finite_epoch_zero(model, provider, engine(), fitted, source_checkpoint='fitted.pt')
    assert _same(model.state_dict(), before)
    changed = recipe('tensor_hats')
    changed['fixture']['native_draw_count'] = 5
    model, provider = build_observation_response_task(changed, device='cpu')
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match='contract differs'):
        recalibrate_finite_epoch_zero(model, provider, engine(), source, source_checkpoint='common_zero.pt')
    assert _same(model.state_dict(), before)
