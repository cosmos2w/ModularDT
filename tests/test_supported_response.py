"""Arbitrary-field arithmetic, physical support and auxiliary state recovery."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_runtime.supported_response_objective import supported_response_losses
from honf_runtime.supported_response_task import (SupportedResponseSampler, attach_supported_response,
                                                _json_record, semantic_json_digest)
from honf_runtime.unified_training import LossTerm


def field(name, values, *, scale=2., weight=1., prediction=None):
    reference = torch.as_tensor(values, dtype=torch.float64)
    prediction = reference[None].clone().requires_grad_() if prediction is None else prediction
    mass = torch.full_like(reference[0], 1 / reference.shape[-1])
    return {'name': name, 'unit': 'declared units', 'scale': scale, 'resolution_floor': 1.e-7,
            'weight': weight, 'predictions': prediction, 'references': reference,
            'absolute_masks': torch.ones_like(reference, dtype=torch.bool),
            'absolute_masses': torch.stack((mass, mass)),
            'common_mask': torch.ones_like(reference[0], dtype=torch.bool), 'masses': mass}


def test_exact_prediction_ragged_fields_and_renaming_have_zero_loss_and_gradient():
    fields = [field('unrelated_scalar', [[1.], [3.]]),
              field('unrelated_spatial', [[1., 2., 4.], [2., 5., 3.]])]
    result, work = supported_response_losses([{'group_id': 'assembly_one', 'observations': fields}])
    for value in result.values():
        assert abs(float(value)) < 1.e-14
    sum(result.values()).backward()
    for observation in fields:
        torch.testing.assert_close(observation['predictions'].grad, torch.zeros_like(observation['predictions']), atol=1.e-14, rtol=0)
    assert work['resolved_fields'] == 2
    renamed = [dict(row, name='renamed_' + str(index)) for index, row in enumerate(reversed(fields))]
    other, _ = supported_response_losses([{'group_id': 'assembly_one', 'observations': renamed}])
    assert all(torch.equal(other[key], result[key]) for key in result)


def test_shared_bias_preserves_change_but_retains_absolute_error_and_reversal():
    original = field('field', [[1., 2.], [3., 5.]])
    original['predictions'] = (original['references'][None] + 4.).requires_grad_()
    values, _ = supported_response_losses([{'observations': [original]}])
    assert values['absolute'] == 4.
    assert values['observed_difference'] == 0.
    reverse = copy.copy(original)
    reverse['predictions'] = original['predictions'].flip(1)
    reverse['references'] = original['references'].flip(0)
    for name in ('absolute_masks', 'absolute_masses'):
        reverse[name] = original[name].flip(0)
    reversed_values, _ = supported_response_losses([{'observations': [reverse]}])
    for name in values:
        torch.testing.assert_close(values[name], reversed_values[name], atol=1.e-14, rtol=0)


def test_near_zero_and_unsupported_values_do_not_create_angular_supervision():
    observation = field('field', [[1., 2., float('nan')], [1., 2., float('nan')]])
    observation['predictions'] = torch.tensor([[[1., 2., float('nan')], [2., 4., float('nan')]]],
                                               dtype=torch.float64, requires_grad=True)
    observation['common_mask'][-1] = False
    observation['absolute_masks'][:, -1] = False
    observation['masses'][-1] = 0.
    observation['absolute_masses'][:, -1] = 0.
    result, work = supported_response_losses([{'observations': [observation]}])
    assert result['direction'] == 0.
    assert result['magnitude'] > 0.
    assert work['near_zero_fields'] == 1
    assert float(result['observed_difference'].detach()) == pytest.approx(5 / 12)
    sum(result.values()).backward()
    assert torch.isfinite(observation['predictions'].grad).all()
    assert observation['predictions'].grad[..., -1].count_nonzero() == 0


def test_absolute_support_is_separate_and_no_pseudo_absolute_label_is_invented():
    observation = field('field', [[0., 0.], [float('nan'), float('nan')]])
    observation['predictions'] = torch.tensor([[[2., 4.], [8., 10.]]], dtype=torch.float64, requires_grad=True)
    observation['absolute_masks'][1] = False
    observation['absolute_masses'][1] = 0.
    observation['target_difference'] = torch.tensor([4., 4.])
    values, _ = supported_response_losses([{'source_kind': 'estimated', 'reliability': .5, 'observations': [observation]}])
    assert values['absolute'] == 2.5
    assert values['estimated_difference'] == .5
    assert values['observed_difference'] == 0.
    assert values['direction'] == 0.
    del observation['target_difference']
    with pytest.raises(ValueError, match='detached donor difference'):
        supported_response_losses([{'source_kind': 'estimated', 'observations': [observation]}])


def test_fields_are_weighted_then_correlated_examples_are_averaged_within_group():
    def episode(group, bias):
        row = field('field', [[0.], [1.]], scale=1.)
        row['predictions'] = (row['references'][None] + bias).requires_grad_()
        return {'group_id': group, 'observations': [row]}
    result, _ = supported_response_losses([episode('same_group', 1.), episode('same_group', 3.), episode('other_group', 2.)])
    assert result['absolute'] == 4.5
    with pytest.raises(ValueError, match='nonnegative'):
        invalid = episode('other', 1.)
        invalid['observations'][0]['masses'][0] = -1.
        supported_response_losses([invalid])


def test_private_group_sampler_restores_next_draws_without_consuming_global_rng():
    examples = [{'id': 'one', 'group_id': 'first'}, {'id': 'two', 'group_id': 'first'},
                {'id': 'three', 'group_id': 'second'}, {'id': 'four', 'group_id': 'third'}]
    np.random.seed(42)
    expected_global = np.random.random(4)
    np.random.seed(42)
    sampler = SupportedResponseSampler(examples, seed=91)
    sampler.draw(5)
    saved = json.loads(json.dumps(sampler.state_dict()))
    assert 'groups' not in saved and 'groups_digest' in saved
    assert all(example['id'] not in json.dumps(saved) for example in examples)
    restored = SupportedResponseSampler(list(reversed(examples)), seed=91, state=saved)
    assert sampler.draw(17) == restored.draw(17)
    np.testing.assert_array_equal(np.random.random(4), expected_global)
    with pytest.raises(ValueError, match='groups differ'):
        SupportedResponseSampler(examples[:-1], seed=91, state=saved)


class FixtureBinding:
    def identity_payload(self):
        return {'fixture': 'unrelated one-field system'}

    def work_count_names(self):
        return ('scene_preparations', 'neural_queries')

    def native_case_ids(self, records):
        return tuple(dict.fromkeys(key for record in records for key in (record['left'], record['right'])))

    def example(self, model, record, epoch):
        positions = torch.tensor([1., 2., 3.], dtype=torch.float64)
        sides = torch.tensor([float(record['left']) + 1., float(record['right']) + 1.], dtype=torch.float64)
        reference = sides[:, None] * positions[None]
        prediction = model.weight.reshape(1, 1, 1) * reference[None]
        observation = field('arbitrary_field', reference, prediction=prediction)
        return {'observations': [observation], 'work_counts': {'scene_preparations': 2, 'neural_queries': 6}}


def fixture_provider():
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    model.weight.data.fill_(.6)
    model.architecture = 'joint_fields'
    native_state = {'original_draw': 17, 'original_calibration': {'value': 3.}}

    def load(saved):
        native_state.clear()
        native_state.update(copy.deepcopy(saved))

    provider = SimpleNamespace(seed=4, device='cpu', sampling_version='case_epoch_v1', sampling_dataset_id='fixture',
        training_samples=0, identity_payload=lambda: {'original': True},
        training_state_dict=lambda: copy.deepcopy(native_state), load_training_state_dict=load,
        auxiliary_loss_names=('inherited/absolute',),
        training_history_columns=lambda: ('train_losses.native', 'train_losses.inherited/absolute'),
        training_column_definitions=lambda: {}, loss_metadata=lambda: {'native': {'unit': '1'}},
        make_batch=lambda case_ids, key: SimpleNamespace(scene_inputs=float(case_ids[0]) + 1., receivers=None, targets=1.),
        predict_native=lambda current, scene, receivers, arm, phase, epoch: (current.weight.sum() * scene, {}),
        loss_terms=lambda prediction, targets, phase, extra: {'native': LossTerm((prediction - targets) ** 2, 1., 1.)},
        loss_denominators=lambda batches, phase, arm: {'native': 1.})

    def inherited(current, **kwargs):
        yield {'inherited/absolute': LossTerm(current.weight.square().sum(), 1., .2)}, {'inherited_work': 2}

    provider.auxiliary_update_terms = inherited
    return model, provider


def test_attachment_calibration_and_child_state_preserve_native_semantics_and_order():
    examples = [{'id': 'first_contrast', 'left': 0, 'right': 1, 'group_id': 'first'},
                {'id': 'second_contrast', 'left': 1, 'right': 2, 'group_id': 'second'}]
    recipe = {'supported_response': {'method': 'Response_Direction_and_Magnitude',
        'deck': {'factual_examples': examples, 'calibration_example_ids': ['first_contrast', 'second_contrast']},
        'warm_start_epoch': 2000, 'draws_per_epoch': 2}}
    model, provider = fixture_provider()
    parent = copy.deepcopy(provider.training_state_dict())
    model, provider = attach_supported_response(model, provider, recipe, binding=FixtureBinding())
    provider.load_training_state_dict(parent)
    assert provider.training_state_dict()['native'] == parent
    before = model.weight.detach().clone()
    master = provider.calibrate_supported_response(model)
    assert provider.training_state_dict()['native'] == parent
    assert torch.equal(model.weight, before)
    ratios = master['composite_diagnostics']['Response_Direction_and_Magnitude']
    assert ratios['realized_response_to_native_gradient_ratio'] == pytest.approx(.1)
    provider.begin_training_epoch(model, 2001)
    chosen = provider.supported_response_draws(2001)
    pieces = list(provider.auxiliary_update_terms(model, epoch=2001, update_index=0, update_count=1))
    assert len(pieces) == 3 and tuple(pieces[0][0]) == ('inherited/absolute',)
    for terms, _ in pieces[1:]:
        sum(term.numerator * term.weight / term.denominator for term in terms.values()).backward()
    assert torch.isfinite(model.weight.grad).all() and model.weight.grad.abs().sum() > 0
    saved = copy.deepcopy(provider.training_state_dict())
    other_model, other_provider = fixture_provider()
    _, other_provider = attach_supported_response(other_model, other_provider, recipe, binding=FixtureBinding())
    other_provider.load_training_state_dict(saved)
    assert other_provider.supported_response_draws(2001) == chosen
    assert other_provider.supported_response_draws(2002) == provider.supported_response_draws(2002)
    assert provider.training_history_columns()[:2] == ('train_losses.native', 'train_losses.inherited/absolute')
    assert len(provider.training_history_columns()) == len(set(provider.training_history_columns()))


def test_homogeneous_reliability_attenuates_instead_of_recalibrating_away():
    class EstimatedBinding(FixtureBinding):
        def example(self, model, record, epoch):
            result = super().example(model, record, epoch)
            observation = result['observations'][0]
            observation['target_difference'] = observation['references'][1] - observation['references'][0]
            observation['absolute_masks'][1] = False
            observation['absolute_masses'][1] = 0.
            return result

    def calibration(reliability):
        rows = [{'id': 'first_estimate', 'left': 0, 'right': 1, 'group_id': 'first',
                 'source_kind': 'estimated', 'reliability': reliability},
                {'id': 'second_estimate', 'left': 1, 'right': 2, 'group_id': 'second',
                 'source_kind': 'estimated', 'reliability': reliability}]
        recipe = {'supported_response': {'method': 'Cross_Fitted_Action_Contrasts',
            'deck': {'estimated_examples': rows}, 'warm_start_epoch': 2000}}
        model, provider = fixture_provider()
        _, provider = attach_supported_response(model, provider, recipe, binding=EstimatedBinding())
        return provider.calibrate_supported_response(model)

    reliable, attenuated = calibration(1.), calibration(.2)
    method = 'Cross_Fitted_Action_Contrasts'
    coefficient = lambda record: record['coefficients_by_method'][method]['estimated_difference']
    assert coefficient(attenuated) == pytest.approx(coefficient(reliable))
    allocation = attenuated['composite_diagnostics'][method]
    assert allocation['allocated_response_gradient_ratio'] == pytest.approx(.02)
    assert allocation['unused_response_gradient_ratio'] == pytest.approx(.08)
    assert allocation['realized_response_to_native_gradient_ratio'] == pytest.approx(.02)
    absent = calibration(0.)
    assert coefficient(absent) == 0.
    assert absent['composite_diagnostics'][method]['unused_response_gradient_ratio'] == .1


def test_public_builder_attaches_after_unchanged_native_dispatch(monkeypatch):
    from honf_runtime import observation_response_task, supported_response_bindings
    from tests.test_relation_anchored_train_entry import cli

    rows = [{'id': 'first', 'left': 0, 'right': 1, 'group_id': 'first'}]
    recipe = {'dataset': 'unrelated_collaborator_case', 'seed': 4,
              'training_profile': 'observation_response',
              'supported_response': {'method': 'Observed_Action_Differences',
                                     'deck': {'factual_examples': rows}}}
    original = copy.deepcopy(recipe)
    resume = {'epoch': 2000}
    calls = []

    def native(actual, *, device, resume_payload):
        calls.append((actual, device, resume_payload))
        return fixture_provider()

    monkeypatch.setattr(observation_response_task, 'build_observation_response_task', native)
    monkeypatch.setattr(supported_response_bindings, 'build_supported_response_binding',
                        lambda provider, deck: FixtureBinding())
    _, provider = cli.build(recipe, device='cpu', resume_payload=resume)
    expected = copy.deepcopy(recipe)
    expected.pop('supported_response')
    assert calls == [(expected, 'cpu', resume)]
    assert recipe == original
    assert provider.identity_payload()['original'] is True


def test_fresh_prefix_calibration_and_ramp_are_applied_once_across_resume():
    rows = [{'id': 'first', 'left': 0, 'right': 1, 'group_id': 'first'}]
    recipe = {'supported_response': {'method': 'Observed_Action_Differences',
        'deck': {'factual_examples': rows}, 'warm_start_epoch': 0,
        'calibration_epoch': 10, 'recalibrate_inherited_at_prefix': True, 'draws_per_epoch': 1}}
    model, provider = fixture_provider()
    calls = []
    provider.calibrate_common_prefix = lambda current, epoch: calls.append(epoch)
    _, provider = attach_supported_response(model, provider, recipe, binding=FixtureBinding())
    provider.begin_training_epoch(model, 10)
    assert not calls and not provider.supported_response_draws(10)
    provider.begin_training_epoch(model, 11)
    provider.begin_training_epoch(model, 12)
    assert calls == [10]
    saved = provider.training_state_dict()
    other, restored = fixture_provider()
    restored.calibrate_common_prefix = lambda current, epoch: pytest.fail('Ordinary resume recalibrated the prefix')
    _, restored = attach_supported_response(other, restored, recipe, binding=FixtureBinding())
    restored.load_training_state_dict(saved)
    restored.begin_training_epoch(other, 13)
    terms, work = list(restored.auxiliary_update_terms(other, epoch=13, update_index=0, update_count=1))[-1]
    assert work['supported_response_ramp_sum'] == pytest.approx(3 / 40)


def test_semantic_json_digests_ignore_format_and_key_order_but_preserve_lists(tmp_path):
    from verify_coupled_native_recovery import _reverse_keys
    value = {'units': 'physical units', 'columns': [{'name': 'first', 'dtype': 'float'}, {'name': 'second'}]}
    path = tmp_path / 'scientific_deck.json'
    path.write_text(json.dumps(value))
    _, digest = _json_record(path)
    path.write_text(json.dumps(_reverse_keys(value), indent=4) + '\n')
    loaded, actual = _json_record(path, digest)
    assert digest == actual == semantic_json_digest(loaded)
    changed = copy.deepcopy(value)
    changed['columns'].reverse()
    assert semantic_json_digest(changed) != digest


def test_file_inline_and_reformatted_deck_and_calibration_restore_same_content(tmp_path):
    from verify_coupled_native_recovery import _reverse_keys
    rows = [{'id': 'observed_one', 'left': 0, 'right': 1, 'group_id': 'physical_group'}]
    deck = {'factual_examples': rows}
    spec = {'method': 'Observed_Action_Differences', 'deck': deck, 'warm_start_epoch': 2000, 'draws_per_epoch': 1}
    model, provider = fixture_provider()
    _, provider = attach_supported_response(model, provider, {'supported_response': spec}, binding=FixtureBinding())
    master = provider.calibrate_supported_response(model)
    provider.begin_training_epoch(model, 2001)
    list(provider.auxiliary_update_terms(model, epoch=2001, update_index=0, update_count=1))
    saved = provider.training_state_dict()
    deck_path, calibration_path = tmp_path / 'deck.json', tmp_path / 'calibration.json'
    deck_path.write_text(json.dumps(_reverse_keys(deck), indent=3))
    calibration_path.write_text(json.dumps(_reverse_keys(master), indent=3))
    file_spec = {key: value for key, value in spec.items() if key != 'deck'}
    file_spec.update(deck_path=str(deck_path), deck_sha256=semantic_json_digest(deck),
                     calibration_path=str(calibration_path), calibration_sha256=semantic_json_digest(master))
    other, restored = fixture_provider()
    _, restored = attach_supported_response(other, restored, {'supported_response': file_spec}, binding=FixtureBinding())
    restored.load_training_state_dict(saved)
    assert restored.training_state_dict() == saved
    assert restored.supported_response_draws(2002) == provider.supported_response_draws(2002)
