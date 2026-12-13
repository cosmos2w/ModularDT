"""New Wind factual bindings use the unchanged native volume objective."""
from types import SimpleNamespace

import numpy as np
import pytest

from windfarm.training import field_response as wind
from honf_runtime import supported_response_bindings as bindings


def _inputs(second_direction):
    return {key: dict(id=key, native_key=int(key), source_partition='train', assembly_id='one_layout',
        compatibility='same_physics', group_id='one_family', action_value=direction,
        records=[[0., 1., 2.]], numeric_controls=[8.], action_kind='categorical',
        action_name='saved_direction', action_unit='degree category', changed_input_names=['saved_direction'],
        held_input_names=['original_members']) for key, direction in (('0', 0.), ('1', second_direction))}


@pytest.mark.parametrize('second_direction,expected_pairs', [(30., 1), (0., 0)])
def test_factual_factory_uses_native_volume_scales_weights_and_full_view(monkeypatch, second_direction, expected_pairs):
    model = object()
    view = object()
    scales = np.array([2., 3., 5.])
    provider = SimpleNamespace(view=view, train_rows=(0, 1), evaluation_validation_rows=(3,),
        adapter=SimpleNamespace(normalizer=SimpleNamespace(safe_std=np.array([99., 98., 97.]), u_ref_mps=8.)),
        role_component_scales={'volume': scales})
    seen = {}

    def construct(recipe, device):
        seen.update(recipe=recipe, device=device)
        return model, provider

    def read_inputs(actual_view, rows):
        assert actual_view is view and tuple(rows) == (0, 1)
        return _inputs(second_direction)

    monkeypatch.setattr(wind, 'build_wind_relation_anchored_task', construct)
    monkeypatch.setattr(wind, 'WindFieldResponseObjective', lambda *args, **kwargs: pytest.fail('Legacy response objective used'))
    monkeypatch.setattr(bindings, 'wind_input_records', read_inputs)
    recipe = {'training_profile': 'field_response', 'factual_response': {}}
    actual_model, actual = wind.build_wind_factual_task(recipe)
    assert actual_model is model and actual is provider
    assert seen['recipe'] == recipe and seen['device'] == 'cpu'
    assert not hasattr(provider, 'calibrate_common_prefix')
    assert not hasattr(provider, 'auxiliary_update_terms')
    binding = provider.factual_binding(sample_count=7, seed=22)
    assert isinstance(binding, bindings.WindSupportedResponseBinding)
    assert len(binding.factual) == expected_pairs
    assert binding.native_views == (0,)
    assert binding.identity_payload()['native_prediction_views'] == ['full']
    np.testing.assert_array_equal([field['scale'] for field in binding.fields], scales)
    np.testing.assert_array_equal([field['weight'] for field in binding.fields], [.2 / 3] * 3)
    assert binding.sample_count == 7 and binding.seed == 22
    assert not binding.deck['estimated_examples']
    assert set(binding.inputs) == {'0', '1'}


@pytest.mark.parametrize('legacy', ['supported_response', 'thermal_field_response', 'wind_field_response'])
def test_factual_factory_rejects_legacy_response_settings(legacy):
    with pytest.raises(ValueError, match='historical response'):
        wind.build_wind_factual_task({'training_profile': 'field_response', 'factual_response': {}, legacy: {}})
