"""Clean native construction and input-only factual discovery for Thermal."""
from types import SimpleNamespace

import pytest
import torch

from channelthermal.training import thermal_field_response as thermal
from channelthermal.training import r13_6_member_routing_task as native
from honf_runtime import supported_response_bindings as bindings


def _inputs(second_action):
    return {key: dict(id=key, native_key=key, source_partition='train', assembly_id='one_layout',
        compatibility='same_physics', group_id='one_family', action_value=action,
        records=[[0., 1., 2.]], numeric_controls=[action], action_kind='continuous',
        action_name='Reynolds_control', action_unit='1', changed_input_names=['Reynolds_control'],
        held_input_names=['original_members']) for key, action in (('0001', 10.), ('0002', second_action))}


@pytest.mark.parametrize('second_action,expected_pairs', [(20., 1), (10., 0)])
def test_factual_factory_keeps_native_views_and_canonical_validation_draws(monkeypatch, second_action, expected_pairs):
    seen = {}
    model = torch.nn.Linear(1, 1)
    model.field_std = torch.arange(1., 6.)
    model.internal_temperature_std = torch.tensor([6.])
    model.interface_target_std = torch.tensor([7., 8.])
    names = ('flow/u', 'flow/v', 'flow/p', 'flow/omega', 'temperature/fluid',
             'temperature/surface', 'temperature/material', 'q_proxy')
    provider = SimpleNamespace(model=model, native_weights={name: .1 for name in reversed(names)},
        case_split_by_id={'0001': 'train', '0002': 'train', '0273': 'test',
                          '0274': 'test', '0275': 'test', '0276': 'test'},
        training_case_ids=('0001', '0002'), validation_case_ids=('0274', '0276'), data_path='unused')
    provider.configure_native = lambda: seen.update(configured=True)
    provider.predict_native = lambda current, *args, **kwargs: (current.training, {})

    def construct(recipe, **kwargs):
        seen.update(recipe=recipe, **kwargs)
        return model, provider

    monkeypatch.setattr(native, '_build_thermal_member_routing_task', construct)
    monkeypatch.setattr(thermal, 'select_thermal_field_pairs', lambda *args, **kwargs: pytest.fail('Legacy pair graph used'))

    def read_inputs(path, case_ids):
        assert path == 'unused' and tuple(case_ids) == ('0001', '0002')
        return _inputs(second_action)

    monkeypatch.setattr(bindings, 'thermal_input_records', read_inputs)
    recipe = {'training_profile': 'field_response', 'factual_response': {},
        'member_routing': {}, 'evaluation': {'validation_population': 'canonical_VAL89',
            'validation_case_ids': ['0274', '0276']}}
    saved = {'experiment_identity': {'provider_identity': {'adapter_state': {'saved': True},
        'source_binding': {'normalization_source': 'saved TRAIN stats'}}}}
    actual_model, actual = thermal.build_thermal_factual_task(recipe, resume_payload=saved)
    assert actual_model is model and actual is provider and seen['configured']
    assert seen['recipe']['training_profile'] == 'state_response'
    assert seen['saved_adapter_state'] == {'saved': True}
    assert seen['saved_normalization_source'] == 'saved TRAIN stats'
    assert provider.recipe == recipe
    assert provider.validation_sampling_indices == {'0274': 0, '0275': 1, '0276': 2}
    from channelthermal.training.content_hypergraph_task import ThermalContentHypergraphTask
    provider.validation_samples = 2
    provider.validation_cases = provider.validation_case_ids
    provider._validation_batches_cache = (object(),)
    assert tuple(ThermalContentHypergraphTask.validation_batches(provider)) == provider._validation_batches_cache
    assert provider.validation_samples == 4  # Same as rebuilding both draws on resume.
    assert tuple(provider.native_weights) == names
    assert provider.training_history_columns() == (*(f'train_losses.{name}' for name in names),
        'train_losses.port/outside_temperature', 'work_counts.gradient_norm')
    assert not hasattr(provider, 'calibrate_common_prefix')
    assert not hasattr(provider, 'reorder_epoch_cases')
    assert not hasattr(provider, 'auxiliary_update_terms')
    model.eval()
    assert provider.validation_objective_predictions(model, SimpleNamespace(scene_inputs=None, receivers=None),
        arm='native', epoch=1)[0] is True
    assert not model.training
    binding = provider.factual_binding(sample_count=7, seed=22)
    assert isinstance(binding, bindings.ThermalSupportedResponseBinding)
    assert len(binding.factual) == expected_pairs
    assert binding.native_views == (0, 1)
    assert binding.identity_payload()['native_prediction_views'] == ['full', 'restricted']
    assert binding.sample_count == 7 and binding.seed == 22
    assert not binding.deck['estimated_examples']
    assert set(binding.inputs) == {'0001', '0002'}


@pytest.mark.parametrize('legacy', ['supported_response', 'thermal_field_response', 'wind_field_response'])
def test_factual_factory_rejects_legacy_response_settings(legacy):
    with pytest.raises(ValueError, match='historical response'):
        thermal.build_thermal_factual_task({'training_profile': 'field_response', 'factual_response': {}, legacy: {}})
