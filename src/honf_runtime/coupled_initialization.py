"""Save and apply one actual, shared zero-epoch state for coupled training."""
from __future__ import annotations

import copy
from collections.abc import Mapping

import numpy as np
import torch

from .unified_training import (_cpu_tree, _optimizer_spec_payload, capture_rng_state,
                               named_optimizer_state, restore_rng_state)


def _same(left, right):
    if torch.is_tensor(left):
        return torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right, equal_nan=True)
    if isinstance(left, Mapping):
        return isinstance(right, Mapping) and left.keys() == right.keys() and all(
            _same(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(map(lambda p: _same(*p), zip(left, right)))
    return left == right


def _initial_provider_identity(provider_identity):
    """Exclude native activation storage from the shared initial-state contract."""
    identity = copy.deepcopy(dict(provider_identity))
    identity.pop('native_retention_execution', None)
    identity.pop('finite_observations', None)
    observation = identity.get('observation_response')
    if isinstance(observation, dict):
        observation.pop('parameter_ownership', None)
    recipe = identity.get('recipe')
    if isinstance(recipe, dict):
        recipe.pop('finite_observations', None)
        execution = recipe.get('execution_config')
        if isinstance(execution, dict):
            execution.pop('native_retention_fraction', None)
            # An absent and an empty execution mapping both request defaults.
            if not execution:
                recipe.pop('execution_config')
    return identity


def common_contract(model, provider, engine):
    identity = _initial_provider_identity(provider.identity_payload())
    observation = identity.get('observation_response')
    finite = hasattr(provider, 'finite_observation_spec')
    if not finite and (not isinstance(observation, dict) or observation.get('mode') != 'coupled_native'):
        raise ValueError('A common epoch-zero state requires a coupled native or finite-observation profile.')
    if isinstance(observation, dict):
        observation.pop('variant', None)
        observation.pop('validation_objective_complete', None)
    # The multiplier changes the later objective, not the common initial state
    # or the measured, unscaled epoch-zero calibration shared by all arms.
    if isinstance(observation, dict):
        for key in ('response_weight', 'response_update_scope', 'response_gradient_composition'):
            observation.pop(key, None)
    # The provider embeds its source recipe for provenance. A descriptive run
    # name does not change the initialized model, native objective or samples.
    source_recipe = identity.get('recipe')
    if isinstance(source_recipe, dict):
        source_recipe.pop('name', None)
        source_observation = source_recipe.get('observation_response')
        if isinstance(source_observation, dict):
            for key in ('variant', 'response_weight', 'response_update_scope',
                        'response_gradient_composition'):
                source_observation.pop(key, None)
    config = engine.config
    return {'provider': identity,
            'optimizer_groups': [_optimizer_spec_payload(spec) for spec in
                                 provider.optimizer_groups(model, model.architecture, 'joint')],
            'sampling': {'seed': config.seed, 'version': config.sampling_version,
                         'microbatch_cases': config.microbatch_cases, 'effective_cases': config.effective_cases,
                         'deterministic_case_order': config.deterministic_case_order},
            'horizon': config.total_epochs}


def _require_native_only(provider):
    """Reject omitted calibration when an auxiliary objective consumes it."""
    observation = provider.identity_payload().get('observation_response', {})
    if (callable(getattr(provider, 'calibrate_coupled_native', None))
            and (observation.get('variant') != 'native_control'
                 or observation.get('response_update_scope', 'disabled') != 'disabled')):
        raise ValueError('Skipping auxiliary calibration requires a native-control objective.')
    finite = getattr(provider, 'finite_observation_spec', None)
    if finite is not None and finite.get('variant', 'contrasts') != 'disabled':
        raise ValueError('Skipping auxiliary calibration requires disabled finite observations.')


def prepare_epoch_zero(model, provider, engine, *, skip_unused_calibration=False):
    """Create a calibration and snapshot without an optimizer update or clock advance."""
    if skip_unused_calibration:
        _require_native_only(provider)
    contract = common_contract(model, provider, engine)
    core = getattr(model, 'core', model)
    clocks = {name: int(getattr(core, name, 0)) for name in ('_joint_epoch', '_joint_update_index')}
    if any(clocks.values()):
        raise ValueError(f'Fresh organization clocks must begin at zero: {clocks}')
    optimizer, _ = engine._make_optimizer(model, provider, model.architecture, 1, None)
    optimizer_state = named_optimizer_state(model, optimizer)
    model_before = copy.deepcopy(model.state_dict())
    provider_before = copy.deepcopy(provider.training_state_dict())
    rng_before = capture_rng_state()
    finite = callable(getattr(provider, 'calibrate_finite_observations', None))
    calibrate_native = getattr(provider, 'calibrate_coupled_native', None)
    calibration = calibrate_native(model) if callable(calibrate_native) and not skip_unused_calibration else None
    finite_calibration = provider.calibrate_finite_observations(model) if finite and not skip_unused_calibration else None
    if (not _same(model_before, model.state_dict()) or not _same(provider_before, provider.training_state_dict())
            or not _same(rng_before, capture_rng_state()) or not _same(optimizer_state, named_optimizer_state(model, optimizer))
            or any(int(getattr(core, name, 0)) != value for name, value in clocks.items())):
        raise RuntimeError('Epoch-zero calibration changed initialized model, optimizer, provider, RNG or clocks.')
    if calibration is not None:
        provider.set_coupled_calibration(calibration)
    if finite_calibration is not None:
        provider.set_finite_observation_calibration(finite_calibration)
    observation = contract['provider'].get('observation_response', {})
    result = {'schema': 'native_observation_epoch_zero_v2' if finite else 'coupled_native_epoch_zero_v1',
            'epoch': 0, 'contract': contract,
            'model_state_dict': _cpu_tree(model.state_dict()), 'optimizer_state_by_name': optimizer_state,
            'provider_training_state': provider.training_state_dict(), 'rng_state': rng_before,
            'sampler_state': {'completed_epoch': 0, 'next_epoch': 1, 'next_case_cursor': 0,
                              'query_seed': engine.config.seed,
                              'pair_seed': observation.get('pair_seed', 0),
                              'reader_seed': observation.get('reader_seed', 170011),
                              'stream_keying': 'independent named deterministic case/epoch streams'},
            'organization_clocks': clocks, 'scheduler_epoch': 0, 'selector_epoch': 0,
            'calibration': calibration,
            'metadata_cache_at_preparation': copy.deepcopy(getattr(provider, 'coupled_native_cache_usage', {}))}
    if finite:
        result['provider_training_state'] = provider.native_epoch_zero_state()
        result['finite_calibration'] = finite_calibration
    if skip_unused_calibration:
        result['unused_calibration_skipped'] = True
    return result


def _apply_epoch_zero(model, provider, engine, payload, *, restore_finite_calibration):
    if (not isinstance(payload, Mapping) or payload.get('schema') not in
            ('coupled_native_epoch_zero_v1', 'native_observation_epoch_zero_v2')
            or payload.get('epoch') != 0 or payload.get('scheduler_epoch') != 0
            or payload.get('selector_epoch') != 0 or payload.get('sampler_state', {}).get('next_epoch') != 1
            or any(payload.get('organization_clocks', {}).values())):
        raise ValueError('The coupled initialization is not a genuine zero-epoch state.')
    saved_contract = copy.deepcopy(payload.get('contract'))
    if isinstance(saved_contract, dict) and isinstance(saved_contract.get('provider'), Mapping):
        saved_contract['provider'] = _initial_provider_identity(saved_contract['provider'])
    if not _same(saved_contract, common_contract(model, provider, engine)):
        raise ValueError('Epoch-zero native cohort, model, objective, sampling or optimizer contract differs.')
    if payload.get('unused_calibration_skipped'):
        _require_native_only(provider)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    finite = callable(getattr(provider, 'set_finite_observation_calibration', None))
    if payload['schema'] == 'native_observation_epoch_zero_v2' and finite:
        provider.load_native_epoch_zero_state(payload['provider_training_state'])
        if restore_finite_calibration and payload['finite_calibration'] is not None:
            provider.set_finite_observation_calibration(payload['finite_calibration'])
    else:
        provider.load_training_state_dict(payload['provider_training_state'])
    if payload['calibration'] is not None:
        provider.set_coupled_calibration(payload['calibration'])
    core = getattr(model, 'core', model)
    for name, value in payload['organization_clocks'].items():
        setattr(core, name, int(value))
    restore_rng_state(payload['rng_state'])
    return copy.deepcopy(payload['optimizer_state_by_name'])


def apply_epoch_zero(model, provider, engine, payload):
    """Load the same saved tensors and recovery state into one fresh comparison."""
    return _apply_epoch_zero(model, provider, engine, payload, restore_finite_calibration=True)


def recalibrate_finite_epoch_zero(model, provider, engine, payload, *, source_checkpoint):
    """Recalibrate a changed finite objective at the literal saved native zero state.

    This creates another fresh comparison, not a continuation or a log migration.
    Model, optimizer, normalization, native provider, RNG and clocks are inherited
    unchanged; only the finite-observation calibration and its provenance differ.
    """
    if (not isinstance(payload, Mapping) or payload.get('schema') != 'native_observation_epoch_zero_v2'
            or not callable(getattr(provider, 'calibrate_finite_observations', None))):
        raise ValueError('Finite recalibration requires a saved finite-observation epoch-zero state.')
    _apply_epoch_zero(model, provider, engine, payload, restore_finite_calibration=False)
    core = getattr(model, 'core', model)
    model_before = copy.deepcopy(model.state_dict())
    provider_before = copy.deepcopy(provider.training_state_dict())
    rng_before = capture_rng_state()
    clocks = {name: int(getattr(core, name, 0)) for name in ('_joint_epoch', '_joint_update_index')}
    calibration = provider.calibrate_finite_observations(model)
    if (not _same(model_before, model.state_dict())
            or not _same(provider_before, provider.training_state_dict())
            or not _same(rng_before, capture_rng_state())
            or any(int(getattr(core, name, 0)) != value for name, value in clocks.items())):
        raise RuntimeError('Finite recalibration changed the restored native zero state.')
    provider.set_finite_observation_calibration(calibration)
    result = copy.deepcopy(dict(payload))
    result['finite_calibration'] = calibration
    original = payload['finite_calibration']
    result['finite_recalibration'] = {
        'source_checkpoint': str(source_checkpoint), 'source_epoch': 0,
        'source_basis': original.get('basis'), 'basis': calibration['basis'],
        'source_probe_count': original.get('probe_count'), 'probe_count': calibration['probe_count'],
        'source_probe_seed': original.get('probe_seed'), 'probe_seed': calibration['probe_seed'],
        'native_state': 'Literal source tensors, optimizer, normalization, provider, RNG and clocks retained.',
        'fitting_epochs': 0, 'optimizer_updates': 0,
    }
    return result
