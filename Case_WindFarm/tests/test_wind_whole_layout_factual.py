"""Input-only whole-layout discovery and its native physical observation path."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_runtime.factual_response import signed_change
from honf_runtime.supported_response_bindings import (
    WindSupportedResponseBinding, build_train_deck, wind_input_records, wind_whole_layout_pairs,
)
from windfarm.training import field_response as wind


def _view(*, read_fields=False):
    runs = {}
    for row in range(6):
        layout = row // 3
        axes = (np.array([-2., 0., 2.]) + .25 * layout, np.array([-2., 0., 2.]), np.array([0., 1., 2.]))
        zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
        values = np.stack((xx + 2 * yy + 3 * zz + layout, 2 * xx - yy + layout,
                           zz - xx + 2 * layout), axis=-1).reshape(-1, 3).astype(np.float32)

        class Run:
            @property
            def U(self):
                if not read_fields:
                    raise AssertionError('Pair discovery opened a physical field.')
                return self.values

        runs[row] = Run()
        runs[row].x_m, runs[row].y_m, runs[row].z_m = axes
        runs[row].shape_nxyz, runs[row].values = (3, 3, 3), values
    xy = np.full((6, 3, 2), np.nan)
    for row in range(6):
        xy[row, :1 + row // 3] = [[float(index + row // 3), .5] for index in range(1 + row // 3)]
    return SimpleNamespace(diameter_m=2., hub_height_m=1., reference_speed_mps=9.,
        metadata=dict(n_turbines=np.array([1, 1, 1, 2, 2, 2]), turbine_xy_D=xy,
            layout_index=np.repeat([0, 1], 3), wd_deg=np.tile([270., 285., 300.], 2),
            case=np.array([f'original_{row}' for row in range(6)])),
        volume=SimpleNamespace(run=lambda row: runs[int(row)]))


def _provider(view):
    return SimpleNamespace(view=view, train_rows=tuple(range(6)), validation_rows=(9,),
        evaluation_validation_rows=(9,), adapter=SimpleNamespace(normalizer=SimpleNamespace(
            safe_std=np.array([2., 3., 5.]), u_ref_mps=9.)), role_component_scales={'volume': np.array([7., 8., 9.])})


def test_discovery_reads_only_inputs_and_preserves_direction_numeric_adjacency():
    inputs = wind_input_records(_view(), [5, 0, 4, 1, 3, 2], source_partition='train')
    pairs = wind_whole_layout_pairs(inputs)
    assert [(row['left'], row['right']) for row in pairs] == [('0', '3'), ('1', '4'), ('2', '5')]
    assert {row['action_family'] for row in pairs} == {'measured_whole_layout'}
    assert len({row['group_id'] for row in pairs}) == 3
    assert all(row['turbine_counts'] == [1, 2] and 'turbine count' in row['changed_inputs'] for row in pairs)
    assert all(len(row['endpoint_groups']) == 2 and row['source_kind'] == 'observed' for row in pairs)
    assert pairs[0]['common_centre_bounds_m'] == dict(lower=[-1.75, -2., 0.], upper=[2., 2., 2.])
    validation = wind_input_records(_view(), [0, 3], source_partition='validation')
    assert wind_whole_layout_pairs(validation, source_partition='validation')[0]['source_partition'] == 'validation'
    with pytest.raises(ValueError, match='partition'):
        wind_whole_layout_pairs(validation)


@pytest.mark.parametrize('change', ['same_layout', 'permuted_repeat', 'physics', 'frame', 'rotor', 'no_common_domain'])
def test_structural_pairs_require_changed_layout_and_compatible_common_physics(change):
    inputs = wind_input_records(_view(), [0, 3])
    left, right = inputs['0'], inputs['3']
    if change == 'same_layout':
        right['assembly_id'] = left['assembly_id']
    elif change == 'permuted_repeat':
        right['records'] = copy.deepcopy(left['records'][::-1])
    elif change == 'physics':
        right['numeric_controls'][0] += 1.
    elif change == 'frame':
        right['compatibility'] = 'another coordinate/component frame'
    elif change == 'rotor':
        right['records'][0][3] *= 2.
    elif change == 'no_common_domain':
        right['numeric_controls'][right['numeric_control_names'].index('support_lower_x_D')] = 4.
        right['numeric_controls'][right['numeric_control_names'].index('support_upper_x_D')] = 5.
    assert wind_whole_layout_pairs(inputs) == []


@pytest.mark.parametrize('support', [None, 'measured_whole_layout', 'auto'])
def test_public_factual_factory_keeps_operating_exposure_and_native_scales(monkeypatch, support):
    provider = _provider(_view())
    model = object()
    monkeypatch.setattr(wind, 'build_wind_relation_anchored_task', lambda recipe, device: (model, provider))
    recipe = dict(training_profile='field_response', factual_response={})
    if support is not None:
        recipe['factual_pair_support'] = support
    actual_model, actual_provider = wind.build_wind_factual_task(recipe)
    binding = actual_provider.factual_binding(sample_count=7, seed=22)
    assert actual_model is model and actual_provider is provider
    operating = [row for row in binding.factual.values() if row['action_family'] != 'measured_whole_layout']
    assert len(operating) == 6 and len(binding.factual) == (6 if support is None else 9)
    assert binding.native_views == (0,) and binding.native_view_names == ('full',)
    np.testing.assert_array_equal([field['scale'] for field in binding.fields], [7., 8., 9.])
    np.testing.assert_array_equal([field['weight'] for field in binding.fields], [.2 / 3] * 3)
    assert not binding.deck['estimated_examples']
    if support is None:
        assert 'factual_pair_support' not in binding.deck and not hasattr(binding, 'structural_families')
        default = build_train_deck(provider, sample_count=7, seed=22)
        assert binding.deck == default
    else:
        assert binding.structural_families == ('measured_whole_layout',)
        assert binding.deck['requested_factual_pair_support'] == support


def test_auto_keeps_operating_only_when_no_structural_alternative_exists():
    provider = _provider(_view())
    provider.train_rows = (0, 1, 2)
    deck = build_train_deck(provider, factual_pair_support='auto')
    assert len(deck['factual_examples']) == 3
    assert all(row['action_family'] != 'measured_whole_layout' for row in deck['factual_examples'])


def test_reference_positions_components_and_symmetric_mass_are_physical_and_reproducible():
    provider = _provider(_view(read_fields=True))
    deck = build_train_deck(provider, sample_count=128, seed=23, factual_pair_support='measured_whole_layout')
    deck['population_size'] = 8
    binding = WindSupportedResponseBinding(provider, deck)
    record = next(row for row in binding.factual.values() if row['action_family'] == 'measured_whole_layout')
    values = binding.reference_example(record, epoch=1)
    repeated = binding.reference_example(record, epoch=1)
    for name in values:
        np.testing.assert_array_equal(values[name], repeated[name])
    coordinates = values['coordinates']
    assert np.all(coordinates >= np.asarray(record['common_centre_bounds_m']['lower']))
    assert np.all(coordinates <= np.asarray(record['common_centre_bounds_m']['upper']))
    xx, yy, zz = coordinates.T
    for side, offset in enumerate((0., 1.)):
        expected = np.stack((xx + 2 * yy + 3 * zz + offset, 2 * xx - yy + offset,
                             zz - xx + 2 * offset), axis=-1)
        np.testing.assert_allclose(values['references'][side], expected, rtol=0, atol=1.e-14)
    assert values['references'].dtype == np.float64
    assert [field['name'] for field in binding.fields] == ['Ux', 'Uy', 'Uz']
    assert [field['unit'] for field in binding.fields] == ['m/s'] * 3
    np.testing.assert_allclose(values['masses'].sum(0), np.ones(3), rtol=0, atol=1.e-14)
    np.testing.assert_allclose(values['absolute_masses'].sum(1), np.ones((2, 3)), rtol=0, atol=1.e-14)
    assert values['common_mask'].all()
    previous = copy.deepcopy(deck)
    previous.pop('factual_pair_support')
    with pytest.raises(ValueError, match='opt-in'):
        WindSupportedResponseBinding(provider, previous).reference_example(record, epoch=1)


def test_real_native_structural_binding_executes_full_reader_and_differentiable_change():
    from test_relation_anchored_wind import _adapter
    from windfarm.data import WindFarmNativeView
    from windfarm.splits import make_group_split

    source = Path(__file__).resolve().parents[1] / 'Dataset/links/wind_farm'
    if not (source / 'family_volume/run_shape.npy').is_file():
        pytest.skip('The separately stored Wind source dataset is unavailable.')
    view = WindFarmNativeView(source)
    split = make_group_split(view.metadata['layout_index'], seed=42)
    model = _adapter((2, 2, 2)).float()
    provider = SimpleNamespace(view=view, train_rows=split.train, validation_rows=split.validation,
        seed=42, adapter=SimpleNamespace(normalizer=model.transforms.normalizer))
    deck = build_train_deck(provider, sample_count=2, seed=23, factual_pair_support='measured_whole_layout')
    deck['population_size'] = 3
    binding = WindSupportedResponseBinding(provider, deck)
    binding.native_views = (0,)
    record = next(row for row in binding.factual.values() if row['action_family'] == 'measured_whole_layout')
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        example = binding.example(model, record, epoch=1)
        objective, supported, _ = signed_change(example, binding.native_views)
        assert supported == 3 and torch.isfinite(objective)
        objective.backward()
        assert example['predictions'].shape == (1, 2, 4, 3)
        assert example['work_counts']['scene_preparations'] == 2
        assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   and parameter.grad.abs().sum() > 0 for parameter in model.parameters())
    finally:
        torch.set_num_threads(previous_threads)
