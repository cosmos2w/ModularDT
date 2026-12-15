"""A small synthetic sensor case independent of either production reader."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from honf_runtime.operating_component import fit_operating_component


def make_binding(*, unit=1., perturb=False, categorical=False):
    inputs, pairs = {}, []
    for group in range(6):
        ids = [f"item-{group}-{i}" for i in (0, 1)]
        for key, value in zip(ids, (group % 2, 2)):
            inputs[key] = dict(source_partition='train', group_id=group, assembly_id=group,
                               compatibility=0, action_kind='categorical' if categorical else 'continuous',
                               action_name='setting', action_value=value, action_unit='level',
                               numeric_control_names=['first', 'curved'],
                               numeric_control_units=['unit', 'unit squared'],
                               numeric_controls=[value, value**2], records=[[group]])
        pairs.append(dict(left=ids[0], right=ids[1], source_kind='observed', group_id=group))

    def snapshot(row, epoch):
        before = inputs[row['left']]['action_value']
        after = inputs[row['right']]['action_value']
        x = np.array([1., 2., 4., np.nan])
        delta = unit * (after**2 - before**2) * (10 + 2*x)
        if perturb and row['group_id'] == 5:
            delta += 1.
        values = np.column_stack((delta, np.zeros_like(delta)))
        valid = np.array([True, True, True, False])
        weights = np.array([.1, .4, .3, 0.])
        return dict(coordinates=x[:, None], references=np.stack([np.zeros_like(values), values]),
                    fields=[dict(name=name, unit='units', resolution_floor=unit * 1.e-8, scale=unit)
                            for name in ('tracer', 'constant')],
                    common_mask=np.column_stack((valid, valid)), masses=np.column_stack((weights, weights)),
                    member_observations=[dict(name='sensor', unit='volts', scale=1., resolution_floor=0.,
                                              coordinates=np.array([[0., 1.]]), common_mask=[True],
                                              references=np.ones((2, 1)), masses=[1.])])

    def identity():
        return dict(fields=[dict(name='tracer', scale=unit, unit='units')],
                    observation=dict(frame='sensor axis', measure='physical mass'),
                    native_view_indices=[0])

    return SimpleNamespace(inputs=inputs, seed=19, deck=dict(factual_examples=pairs), identity_payload=identity,
                           reference_snapshot=snapshot)


@pytest.mark.parametrize('unit', [1., 1000., .01])
def test_grouped_fit_native_units_ragged_support_and_observed_reference(unit):
    fit = fit_operating_component(make_binding(unit=unit), check_groups={5})
    assert fit['mode'] == 'affine_operating'
    assert fit['selected_basis'] == 'curved'
    assert fit['coefficients']['tracer'] == pytest.approx([10*unit, 2*unit])
    assert fit['coefficients']['sensor'] == fit['coefficients']['constant'] == [0.]
    assert fit['reference_controls'] in fit['observed_controls']
    assert fit['fitting_pairs'] == 5 and fit['check_pairs'] == 1
    assert fit['check']['tracer']['mean_mass'] == pytest.approx(.8)


def test_check_groups_cannot_change_control_selection_or_fitting_errors():
    clean = fit_operating_component(make_binding(), check_groups={5})
    mismatch = fit_operating_component(make_binding(perturb=True), check_groups={5})
    assert clean['candidates'] == mismatch['candidates']
    assert clean['selected_basis'] == mismatch['selected_basis']
    assert mismatch['mode'] == 'native' and 'resolution' in mismatch['reason']


def test_categorical_contrasts_preserve_reversal_without_numeric_distances():
    binding = make_binding(categorical=True)
    for i, row in enumerate(binding.deck['factual_examples']):
        if i % 3 == 0:
            row['left'], row['right'] = row['right'], row['left']
    fit = fit_operating_component(binding, check_groups={5})
    assert fit['selected_basis'] == 'category_contrasts'
    assert fit['check']['tracer']['rmse'] < 1.e-10
    assert fit['mode'] == 'native' and 'transformation' in fit['reason']


def test_unmeasured_and_held_targets_cannot_enter_calibration():
    binding = make_binding()
    binding.inputs['item-4-0']['source_partition'] = 'validation'
    with pytest.raises(ValueError, match='TRAIN'):
        fit_operating_component(binding, check_groups={5})
    del binding.inputs['item-4-0']['source_partition']
    with pytest.raises(ValueError, match='TRAIN'):
        fit_operating_component(binding, check_groups={5})
    binding.deck['source_partitions'] = ['train']
    assert fit_operating_component(binding, check_groups={5})['mode'] == 'affine_operating'
    binding.inputs['item-4-0']['source_partition'] = 'validation'
    with pytest.raises(ValueError, match='TRAIN'):
        fit_operating_component(binding, check_groups={5})
    binding = make_binding()
    binding.deck['factual_examples'][1]['source_kind'] = 'estimated'
    with pytest.raises(ValueError, match='factual'):
        fit_operating_component(binding, check_groups={5})


def test_missing_or_moving_record_support_does_not_claim_invariance():
    binding = make_binding()
    binding.inputs['item-0-1']['records'] = [[4]]
    result = fit_operating_component(binding, check_groups={5})
    assert result['mode'] == 'native' and not result['fixed_records']
    original = binding.reference_snapshot

    def missing(row, epoch):
        value = original(row, epoch)
        value['masses'][:, 0] = 0.
        return value

    binding.reference_snapshot = missing
    result = fit_operating_component(binding)
    assert result['mode'] == 'native' and 'support' in result['reason']



def test_common_prediction_interface_and_transport_at_unrelated_coordinates():
    import torch
    from honf_runtime.operating_component import (
        physical_increment, predict_with_component, reference_and_delta,
    )

    fit = fit_operating_component(make_binding(), check_groups={5})
    points = torch.tensor([[[2.], [3.]]])
    reference, delta = reference_and_delta(torch.tensor([[2., 4.]]), fit)
    change = physical_increment(points, delta, fit['coefficients']['tracer'])
    assert not physical_increment(points, delta, fit['coefficients']['constant']).any()
    torch.testing.assert_close(change, torch.tensor([[14., 16.]], dtype=torch.float64) * (4. - reference[1]))
    assert reference_and_delta(torch.tensor([[2., 3.]]), fit) == (None, None)
    with pytest.raises(ValueError, match='precision'):
        reference_and_delta(torch.tensor([[2., 4.]]), dict(fit, observed_controls=fit['observed_controls'] + [[2., 4.+1.e-12]]))
    provider = SimpleNamespace(factual_observations=make_binding(),
                               predict_native=lambda *args, **kwargs: 'native',
                               predict_operating_fields=lambda *args, **kwargs: kwargs['fit']['mode'])
    args = provider, SimpleNamespace(training=False), None, None, 'full', 'joint'
    assert predict_with_component(*args, epoch=50, fit=fit) == 'affine_operating'
    provider.recipe = {'name': 'different_run'}
    with pytest.raises(ValueError, match='prediction run'):
        predict_with_component(*args, epoch=50, fit=dict(fit, recipe='original_run'))
    assert predict_with_component(*args, epoch=50, fit={'mode': 'native'}) == 'native'


@pytest.mark.parametrize('change', ['unit', 'scale', 'frame', 'measure', 'view', 'missing'])
def test_same_recipe_rejects_mismatched_observations_before_any_prediction(change):
    from honf_runtime.operating_component import predict_with_component

    binding = make_binding()
    fit = dict(fit_operating_component(binding, check_groups={5}), recipe='shared_name')
    active = copy.deepcopy(fit['binding'])
    if change in ('unit', 'scale'):
        active['fields'][0][change] = 'milligrams' if change == 'unit' else 1000.
    elif change in ('frame', 'measure'):
        active['observation'][change] = 'different physical definition'
    elif change == 'view':
        active['native_view_indices'] = [1]
    else:
        fit.pop('binding')

    def unexpected(*args, **kwargs):
        pytest.fail('The reader was called before checking the binding.')

    provider = SimpleNamespace(recipe={'name': 'shared_name'}, predict_native=unexpected,
                               predict_operating_fields=unexpected,
                               factual_observations=SimpleNamespace(identity_payload=lambda: active))
    with pytest.raises(ValueError, match='observation binding'):
        predict_with_component(provider, SimpleNamespace(training=False), None, None,
                               'full', 'joint', epoch=1000, fit=fit)


def test_matching_physical_binding_is_reusable_across_checkpoint_ages():
    from honf_runtime.operating_component import predict_with_component

    fit = dict(fit_operating_component(make_binding(), check_groups={5}), recipe='same_run')
    fit = json.loads(json.dumps(fit, sort_keys=True))
    calls = []

    def factory(*, sample_count, seed):
        calls.append((sample_count, seed))
        return make_binding()

    provider = SimpleNamespace(recipe={'name': 'same_run', 'factual_response': {'sample_count': 12, 'seed': 19}},
                               factual_binding=factory,
                               predict_operating_fields=lambda *args, epoch, fit: epoch)
    for epoch in (500, 1000, 1500, 2000):
        assert predict_with_component(provider, SimpleNamespace(training=False), None, None, 'full',
                                      'joint', epoch=epoch, fit=fit) == epoch
    assert calls == [(12, 19)]
    provider.factual_observations = make_binding(unit=1000.)
    with pytest.raises(ValueError, match='fields'):
        predict_with_component(provider, SimpleNamespace(training=False), None, None, 'full',
                               'joint', epoch=2000, fit=fit)
    del provider.factual_observations, provider.factual_binding
    with pytest.raises(ValueError, match='active reader'):
        predict_with_component(provider, SimpleNamespace(training=False), None, None, 'full',
                               'joint', epoch=2000, fit=fit)
