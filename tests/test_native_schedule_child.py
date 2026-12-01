"""Native-child selector, state and committed-prefix contracts."""
from __future__ import annotations

import copy
import csv
import json
import os
import random
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import numpy as np
import torch
from torch import nn

import honf_runtime.native_schedule_child as child
from honf_runtime.coupled_initialization import _same
from honf_runtime.run_layout import RunLayout
from honf_runtime.scalar_history import VALIDATION_COLUMNS, append_scalar_rows, training_recording_definitions
from honf_runtime.state_priority import recording_columns_and_definitions
from honf_runtime.unified_training import (SamplingKey, TrainingEngine, _engine_config_payload,
    _optimizer_spec_payload, _sampling_dataset_id)
from tests.csv_resume_handoff_worker import OrderedLossProvider
from tests.test_unified_training import _config


class NativeProvider(OrderedLossProvider):
    def __init__(self, recipe):
        super().__init__(recipe)
        self.recipe = recipe
        self.coupled_state = {'schema': 'coupled_native_training_state_v1', 'calibration': None,
                              'full_draws': 0, 'restricted_draws': 0, 'dual_draws': 0,
                              'pair_presentations': 0, 'last_epoch': 0, 'last_update': None,
                              'last_reader': None}

    def training_state_dict(self):
        return {'native': super().training_state_dict(), 'coupled_native': copy.deepcopy(self.coupled_state)}

    def load_training_state_dict(self, state):
        super().load_training_state_dict(state['native'])
        self.coupled_state = copy.deepcopy(state['coupled_native'])

    def identity_payload(self):
        return {'dataset': 'fixture', 'manifest': 'fixed-membership', 'recipe': copy.deepcopy(self.recipe),
                'adapter_state': {'normalizer': [1., 2.]},
                'observation_response': {'reader_policy': self.recipe['observation_response']['reader_policy']}}

    def loss_metadata(self):
        result = super().loss_metadata()
        suffix = (child._SAMPLED_DESCRIPTION if self.recipe['observation_response']['reader_policy']
                  == 'sampled_equal_probability' else child._DUAL_DESCRIPTION)
        for value in result.values():
            value['formula'] = 'Native field loss.' + suffix
        return result


def make_native_parent(tmp_path, *, epoch=1000, horizon=2000, reader_policy='sampled_equal_probability'):
    run = tmp_path / 'parent'
    layout = RunLayout(run)
    recipe = {'name': 'Native_Parent_Fixture', 'training_profile': 'observation_response',
        'training': {'membership': 'fixed25_train150_dev22'},
        'observation_response': {'mode': 'coupled_native', 'variant': 'native_control',
            'reader_policy': reader_policy, 'full_reader_probability': .5,
            'response_update_scope': 'disabled'},
        'storage': {'output_root': str(tmp_path), 'formal_forward_run_alias': False,
                    'max_output_bytes': 8 * 1024**3, 'max_peak_temporary_bytes': 2 * 1024**3},
        'terms': {'zeta': {'weight': 1., 'unit': 'scaled', 'meaning': 'zeta'},
                  'alpha': {'weight': .5, 'unit': 'scaled', 'meaning': 'alpha'}}}
    model, provider = nn.Linear(1, 1), NativeProvider(recipe)
    provider.completed = epoch
    provider.coupled_state.update(last_epoch=epoch, last_update=1,
        last_reader='dual' if reader_policy == 'dual' else 'full')
    config = replace(_config(), total_epochs=epoch, checkpoint_epochs=tuple(range(100, epoch + 1, 100)),
                     training_mode='joint', sampling_version=SamplingKey.CASE_EPOCH_VERSION)
    engine = TrainingEngine(config, device='cpu')
    specs = provider.optimizer_groups(model, 'adaptive_detail', 'joint')
    schedules = [_optimizer_spec_payload(spec) for spec in specs]
    provider_identity = provider.identity_payload()
    identity = {'workflow': 'relation_anchored_case_training_v1', 'recipe': recipe,
        'provider_identity': provider_identity, 'engine_config': _engine_config_payload(config),
        'selection_policy': asdict(engine.selection), 'optimizer_schedule_contract': schedules,
        'sampling_dataset_id': _sampling_dataset_id(provider_identity)}
    cols, overrides = recording_columns_and_definitions(provider)
    columns = (*child._BASE_COLUMNS, 'learning_rates.predictor', *cols)
    definitions = training_recording_definitions(columns, provider.loss_metadata(), overrides)
    defs_path = layout.write_path('metric_definitions.json', category='configs')
    defs_path.parent.mkdir(parents=True)
    defs_path.write_text(json.dumps(definitions))
    (run / 'artifact_layout.json').write_text(json.dumps({'artifact_layout_version': 1, 'training_output_policy': 'csv_v3'}))
    layout.write_path('resolved_config.json').write_text(json.dumps(recipe))
    layout.write_path('experiment_identity.json').write_text(json.dumps(identity))
    rows = [{'epoch': epoch, 'phase': 'joint', 'arm': 'adaptive_detail', 'temperature': 1.,
             'case_visits': 5, 'optimizer_updates': 2, 'microbatches': 3, 'partial_update_cases': 1,
             'train_seconds': .1, 'train_loss_total': 1.5, 'learning_rates.predictor': .01,
             'train_losses.zeta': 1., 'train_losses.alpha': .5, 'work_counts.query_rows': 5}
            for epoch in range(1, epoch + 1)]
    append_scalar_rows(layout.write_path('history.csv'), columns, rows)
    best_epoch = epoch - 100
    validation = [{'epoch': age, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': value}
                  for age, value in ((best_epoch, .1), (epoch, .3))]
    append_scalar_rows(layout.write_path('validation.csv'), VALIDATION_COLUMNS, validation)
    source = layout.write_path(f'epoch_{epoch:04d}_model.pt')
    source.parent.mkdir(parents=True)
    parameters = dict(model.named_parameters())
    optimizer = {'groups': [{'name': spec.name, 'parameter_names': list(spec.parameter_names)} for spec in specs],
                 'state_by_name': {name: {'step': torch.tensor(1.), 'exp_avg': torch.zeros_like(parameters[name]),
                                          'exp_avg_sq': torch.zeros_like(parameters[name])}
                                   for spec in specs for name in spec.parameter_names}}
    payload = {'checkpoint_schema_version': 2, 'workflow': identity['workflow'],
        'epoch': epoch, 'current_epoch': epoch, 'arm': 'adaptive_detail', 'experiment_identity': identity,
        'model_state_dict': model.state_dict(), 'optimizer_state_by_name': optimizer,
        'rng_state': {'python': random.getstate(), 'numpy': np.random.get_state(),
                      'torch_cpu': torch.get_rng_state()}, 'provider_training_state': provider.training_state_dict(),
        'sampler_state': {'completed_epoch': epoch, 'next_epoch': epoch + 1, 'next_case_cursor': 0,
                          'case_visits_this_epoch': 5, 'optimizer_updates_this_epoch': 2},
        'best_field_score': .1, 'best_response_guarded_score': float('inf'),
        'optimizer_group_names': ['predictor'], 'optimizer_schedule_contract': schedules,
        'committed_validation_rows': 2, 'history_path': 'metrics/history.csv'}
    torch.save(payload, source)
    torch.save({'epoch': best_epoch, 'best_field_score': .1, 'experiment_identity': identity,
                'model_state_dict': model.state_dict()},
               layout.write_path('best_by_field_mse_model.pt'))
    new_config = replace(config, total_epochs=horizon, checkpoint_epochs=tuple(range(100, horizon + 1, 100)))
    return run, source, payload, TrainingEngine(new_config, device='cpu')


@pytest.fixture
def parent(tmp_path):
    return make_native_parent(tmp_path)


@pytest.mark.parametrize('policy', ['sampled_equal_probability', 'dual'])
def test_child_copies_independent_prefix_restores_state_and_selects_boundary(parent, tmp_path, policy):
    run, source_path, source, engine = parent
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, policy, name='Native_Child_Fixture')
    receipt = child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                                      NativeProvider(recipe), engine, render_curves=False)
    for name in ('history.csv', 'validation.csv'):
        original, copied = run / 'metrics' / name, output / 'metrics' / name
        assert original.read_bytes() == copied.read_bytes()
        assert not os.path.samefile(original, copied)
    assert (run / 'configs/metric_definitions.json').read_bytes() == \
           (output / 'metrics/inherited_recording_definitions.json').read_bytes()
    assert receipt['selector']['boundary_score'] == .3
    assert receipt['selector']['historical_best_epoch'] == 900
    result = torch.load(output / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    best = torch.load(output / 'checkpoints/best_by_field_mse_model.pt', map_location='cpu', weights_only=False)
    assert (best['epoch'], best['best_field_score']) == (1000, .3)
    for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                'provider_training_state', 'optimizer_schedule_contract'):
        assert _same(result[key], source[key]), key
    assert result['experiment_identity']['provider_identity']['adapter_state'] == {'normalizer': [1., 2.]}
    saved_defs = json.loads((output / 'configs/metric_definitions.json').read_text())
    assert saved_defs['training_loss_order'] == ['zeta', 'alpha']
    assert saved_defs['training_columns'] == json.loads((run / 'configs/metric_definitions.json').read_text())['training_columns']


def test_child_rejects_scientific_recipe_or_prefix_changes(parent, tmp_path):
    run, source_path, source, engine = parent
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual', name='Native_Child_Fixture')
    changed = copy.deepcopy(recipe)
    changed['terms']['alpha']['weight'] = .7
    with pytest.raises(ValueError, match='cannot change data'):
        child.initialize_native_schedule_child(source_path, output, changed, nn.Linear(1, 1),
                                               NativeProvider(changed), engine, render_curves=False)
    validation = run / 'metrics/validation.csv'
    with validation.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows[-1]['epoch'] = '999'
    with validation.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=VALIDATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match='boundary and scoped best'):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    assert not output.exists()


def test_child_rejects_parent_inside_output_and_wrong_horizon(parent, tmp_path):
    run, source_path, source, engine = parent
    recipe = child.child_recipe(source, run, 'dual', name='Native_Child_Fixture')
    with pytest.raises(ValueError, match='distinct empty'):
        child.initialize_native_schedule_child(source_path, run, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    with pytest.raises(ValueError, match='horizon must advance'):
        child.validate_source(source_path, source, 1000)


@pytest.mark.parametrize('policy', ['sampled_equal_probability', 'dual'])
def test_relocated_nonnative_name_and_non1000_boundary_work_without_allowlists(tmp_path, policy):
    run, source_path, source, engine = make_native_parent(tmp_path / 'relocated_source', epoch=300, horizon=450)
    output = tmp_path / 'descriptive_child'
    recipe = child.child_recipe(source, output, policy)
    receipt = child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                                      NativeProvider(recipe), engine, render_curves=False)
    assert receipt['inherited_through_epoch'] == 300
    assert receipt['child_definitions_begin_epoch'] == 301
    assert receipt['selector']['boundary_score'] == .3
    assert receipt['recording_definition_intervals'] == [
        {'start_epoch': 1, 'end_epoch': 300, 'reader_policy': 'sampled_equal_probability',
         'recording_definitions': 'inherited_recording_definitions.json'},
        {'start_epoch': 301, 'end_epoch': None, 'reader_policy': policy,
         'recording_definitions': '../configs/metric_definitions.json'},
    ]
    assert (run / 'metrics/history.csv').read_bytes() == (output / 'metrics/history.csv').read_bytes()
    assert recipe['storage']['max_output_bytes'] == source['experiment_identity']['recipe']['storage']['max_output_bytes']


def test_second_generation_keeps_legacy_intervals_and_scoped_selector(tmp_path):
    run, source_path, source, engine = make_native_parent(tmp_path, epoch=300, horizon=450, reader_policy='dual')
    recipe = copy.deepcopy(source['experiment_identity']['recipe'])
    sampled_recipe = copy.deepcopy(recipe)
    sampled_recipe['observation_response']['reader_policy'] = 'sampled_equal_probability'
    provider = NativeProvider(sampled_recipe)
    declared, overrides = recording_columns_and_definitions(provider)
    columns = (*child._BASE_COLUMNS, 'learning_rates.predictor', *declared)
    inherited = training_recording_definitions(columns, provider.loss_metadata(), overrides)
    (run / 'metrics/inherited_recording_definitions.json').write_text(json.dumps(inherited))
    branch = {'kind': 'native_only_epoch_1000_reader_schedule_child', 'source_checkpoint': 'earlier-parent',
              'inherited_through_epoch': 200, 'inherited_reader_policy': 'sampled_equal_probability',
              'child_reader_policy': 'dual', 'child_definitions_begin_epoch': 201,
              'inherited_recording_definitions': 'inherited_recording_definitions.json',
              'child_recording_definitions': '../configs/metric_definitions.json',
              'selector': {'boundary_epoch': 200}}
    (run / 'metrics/native_reader_branch.json').write_text(json.dumps(branch))
    source['branch_parent'] = branch
    source['committed_validation_rows'] = 3
    torch.save(source, source_path)
    validation = run / 'metrics/validation.csv'
    validation.unlink()
    append_scalar_rows(validation, VALIDATION_COLUMNS, [
        {'epoch': 100, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': .01},
        {'epoch': 200, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': .1},
        {'epoch': 300, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': .3},
    ])
    output = tmp_path / 'second_generation'
    recipe = child.child_recipe(source, output, 'sampled_equal_probability')
    receipt = child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                                      NativeProvider(recipe), engine, render_curves=False)
    assert [(x['start_epoch'], x['end_epoch'], x['reader_policy']) for x in receipt['recording_definition_intervals']] == [
        (1, 200, 'sampled_equal_probability'), (201, 300, 'dual'), (301, None, 'sampled_equal_probability')]
    assert receipt['selector']['historical_scope_start_epoch'] == 200
    assert receipt['selector']['historical_best_score'] == .1
    assert receipt['selector']['boundary_score'] == .3
    assert (output / 'metrics/inherited_recording_definitions_001.json').read_bytes() == \
           (run / 'metrics/inherited_recording_definitions.json').read_bytes()
    assert (output / 'metrics/inherited_recording_definitions.json').read_bytes() == \
           (run / 'configs/metric_definitions.json').read_bytes()
    assert (output / 'metrics/history.csv').read_bytes() == (run / 'metrics/history.csv').read_bytes()
    assert not os.path.samefile(output / 'metrics/history.csv', run / 'metrics/history.csv')


@pytest.mark.parametrize('failure', ['active_objective', 'active_state_response', 'sampler_cursor',
                                      'missing_moments', 'missing_parameter_moments', 'invalid_rng',
                                      'missing_reader_counter'])
def test_incompatible_saved_recovery_state_is_rejected(parent, tmp_path, failure):
    _, source_path, source, engine = parent
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual')
    if failure == 'active_objective':
        source['experiment_identity']['recipe']['observation_response']['variant'] = 'anchors'
    elif failure == 'active_state_response':
        source['experiment_identity']['provider_identity']['state_response'] = {'enabled': True}
    elif failure == 'sampler_cursor':
        source['sampler_state']['next_case_cursor'] = 2
    elif failure == 'missing_moments':
        source['optimizer_state_by_name']['state_by_name'].clear()
    elif failure == 'missing_parameter_moments':
        source['optimizer_state_by_name']['state_by_name'].pop('bias')
    elif failure == 'invalid_rng':
        source['rng_state'] = {'python': 'not a valid RNG state'}
    else:
        del source['provider_training_state']['coupled_native']['full_draws']
    torch.save(source, source_path)
    with pytest.raises(ValueError, match={'active_objective':'native-only coupled',
                                          'active_state_response':'Active state-response attachments',
                                          'sampler_cursor':'completed-epoch sampler',
                                          'missing_moments':'optimizer groups or moments',
                                          'missing_parameter_moments':'moments do not cover',
                                          'invalid_rng':'RNG recovery state',
                                          'missing_reader_counter':'coupled-native provider state'}[failure]):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    assert not output.exists()


def test_saved_identity_accepts_only_a_valid_horizon_extension(parent):
    run, source_path, source, _ = parent
    sidecar = json.loads((run / 'configs/experiment_identity.json').read_text())
    sidecar['engine_config']['total_epochs'] = 500
    sidecar['engine_config']['checkpoint_epochs'] = list(range(100, 501, 100))
    (run / 'configs/experiment_identity.json').write_text(json.dumps(sidecar))
    assert child.validate_source(source_path, source, 2000) == source_path.resolve()
    sidecar['provider_identity']['adapter_state']['normalizer'] = [3., 4.]
    (run / 'configs/experiment_identity.json').write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match='saved source recipe or identity'):
        child.validate_source(source_path, source, 2000)


def test_missing_declared_input_resource_rejected_before_build(parent, tmp_path):
    run, source_path, source, _ = parent
    source['experiment_identity']['recipe']['dataset'] = {'data_path': str(tmp_path / 'missing_dataset.h5')}
    (run / 'configs/resolved_config.json').write_text(json.dumps(source['experiment_identity']['recipe']))
    (run / 'configs/experiment_identity.json').write_text(json.dumps(source['experiment_identity']))
    with pytest.raises(FileNotFoundError, match='dataset resource is unavailable'):
        child.validate_source(source_path, source, 2000)


def test_saved_best_checkpoint_must_agree_with_scoped_selector(parent, tmp_path):
    run, source_path, source, engine = parent
    torch.save({'epoch': 900, 'best_field_score': .2, 'experiment_identity': source['experiment_identity'],
                'model_state_dict': source['model_state_dict']},
               run / 'checkpoints/best_by_field_mse_model.pt')
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual')
    with pytest.raises(ValueError, match='scoped best selector'):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    assert not output.exists()


def test_saved_best_checkpoint_must_share_scientific_identity(parent, tmp_path):
    run, source_path, source, engine = parent
    identity = copy.deepcopy(source['experiment_identity'])
    identity['provider_identity']['adapter_state']['normalizer'] = [9., 9.]
    torch.save({'epoch': 900, 'best_field_score': .1, 'experiment_identity': identity,
                'model_state_dict': source['model_state_dict']},
               run / 'checkpoints/best_by_field_mse_model.pt')
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual')
    with pytest.raises(ValueError, match='scoped best selector'):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    assert not output.exists()


def test_saved_best_checkpoint_must_match_available_same_epoch_model(parent, tmp_path):
    run, source_path, source, engine = parent
    model = {k: v.clone() for k, v in source['model_state_dict'].items()}
    model['weight'].add_(1.)
    torch.save({'epoch': 900, 'best_field_score': .1, 'experiment_identity': source['experiment_identity'],
                'model_state_dict': model}, run / 'checkpoints/best_by_field_mse_model.pt')
    torch.save({'epoch': 900, 'model_state_dict': source['model_state_dict']},
               run / 'checkpoints/epoch_0900_model.pt')
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual')
    with pytest.raises(ValueError, match='differs from its same-epoch state'):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    assert not output.exists()


@pytest.mark.parametrize('checkpoints', [
    tuple(sorted((*range(100, 2001, 100), 1025))),
    tuple(epoch for epoch in range(100, 2001, 100) if epoch != 1500),
])
def test_child_rejects_checkpoint_cadence_changes(parent, tmp_path, checkpoints):
    _, source_path, source, engine = parent
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual', name='Native_Child_Fixture')
    changed_engine = TrainingEngine(replace(engine.config, checkpoint_epochs=checkpoints), device='cpu')
    with pytest.raises(ValueError, match='future 100-epoch milestones'):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), changed_engine, render_curves=False)


def test_disabled_finite_attachment_retains_sampled_state_and_records_dual_reader():
    from honf_runtime.observation_response_task import build_observation_response_task
    from tests.test_finite_observation_training import _recipe

    recipe = _recipe('disabled')
    recipe['fixture'] = {'output_dim': 7}
    recipe['finite_observations']['native_sampling'] = 'coupled_native'
    recipe['observation_response'] = {'mode': 'coupled_native', 'variant': 'native_control',
        'anchor_count': 4, 'pair_seed': 7, 'reader_seed': 9, 'reader_policy': 'sampled_equal_probability',
        'full_reader_probability': .5, 'response_update_scope': 'disabled'}
    _, sampled = build_observation_response_task(recipe, device='cpu')
    sampled.begin_native_update(epoch=1000, update_index=0, update_count=1)
    before = sampled.training_state_dict()
    paired_recipe = copy.deepcopy(recipe)
    paired_recipe['observation_response']['reader_policy'] = 'dual'
    _, paired = build_observation_response_task(paired_recipe, device='cpu')
    paired.load_training_state_dict(before)
    assert paired.training_state_dict() == before
    work = paired.begin_native_update(epoch=1001, update_index=0, update_count=1)
    after = paired.training_state_dict()
    assert work['finite_observations_reader_dual_batches'] == 1
    assert after['finite_observations']['dual_draws'] == 1
    assert after['finite_observations']['full_draws'] == before['finite_observations']['full_draws']
    assert after['finite_observations']['restricted_draws'] == before['finite_observations']['restricted_draws']
    assert paired.finite_observation_reader_mode is None
    assert paired.identity_payload()['finite_observations']['reader_policy'] == 'dual'
    assert not paired.native_reuse_loss_names
    paired_recipe['finite_observations']['variant'] = 'anchors'
    with pytest.raises(ValueError, match='disabled finite-observation attachment'):
        build_observation_response_task(paired_recipe, device='cpu')


def test_inactive_finite_pointer_reuses_source_and_rejects_changed_semantics(tmp_path):
    parent = tmp_path / 'parent'
    source = parent / 'checkpoints/epoch_1000_model.pt'
    source.parent.mkdir(parents=True)
    source.touch()
    shared = tmp_path / 'existing_observation_definitions.json'
    shared.write_text('{"existing": true}')
    calibration = {'coefficient': .25}
    sampled_objective = {'variant': 'disabled', 'reader_policy': 'sampled_equal_probability',
                         'probe_count': 64}
    pointer = {'schema': 'finite_observation_run_definition_v1', 'source_definitions': str(shared),
               'objective': sampled_objective, 'calibration': calibration, 'metadata_bytes': 42}
    pointer_path = parent / 'configs/finite_observation_objective.json'
    pointer_path.parent.mkdir(parents=True)
    pointer_path.write_text(json.dumps(pointer))
    child_objective = {**sampled_objective, 'reader_policy': 'dual'}
    identity = {'recipe': {'observation_response': {'reader_policy': 'dual'}},
                'provider_identity': {'finite_observations': child_objective}}
    receipt = {'kind': 'native_only_reader_schedule_child', 'source_checkpoint': str(source)}
    checkpoint = {'branch_parent': receipt, 'experiment_identity': identity,
                  'provider_training_state': {'finite_observations': {'calibration': calibration}}}
    output = tmp_path / 'child'
    (output / 'metrics').mkdir(parents=True)
    (output / 'metrics/native_reader_branch.json').write_text(json.dumps(receipt))
    target = output / 'configs/finite_observation_objective.json'
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({**pointer, 'objective': child_objective}))
    provider = SimpleNamespace(identity_payload=lambda: identity['provider_identity'])
    child.validate_inherited_finite_pointer(output, checkpoint, provider)
    assert shared.read_text() == '{"existing": true}'
    assert not (output / 'configs/finite_observations.json').exists()
    changed = json.loads(target.read_text())
    changed['objective']['probe_count'] = 32
    target.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='inactive finite attachment'):
        child.validate_inherited_finite_pointer(output, checkpoint, provider)


@pytest.mark.parametrize('kind', ['native_only_epoch_1000_reader_schedule_child', 'native_only_reader_schedule_child'])
def test_native_formal_resume_checks_pointer_without_writing_source_definitions(tmp_path, monkeypatch, kind):
    from tests.test_relation_anchored_train_entry import cli

    recipe = {'dataset': 'analytic_fixture', 'seed': 7, 'architecture': 'relation_anchored',
              'training_profile': 'observation_response', 'finite_observations': {'variant': 'disabled'}}
    recipe_path = tmp_path / 'recipe.json'
    recipe_path.write_text(json.dumps(recipe))
    state = {'finite_observations': {'calibration': {'coefficients': {'anchor': .2}}}}
    saved = {'epoch': 1000, 'provider_training_state': state,
             'branch_parent': {'kind': kind},
             'experiment_identity': {'recipe': recipe, 'engine_config': {'total_epochs': 1100}}}
    events = []
    provider = SimpleNamespace(load_training_state_dict=lambda actual: events.append(('restore', actual)),
        write_finite_observation_definitions=lambda output: pytest.fail('Must not rebuild the shared source definitions'))
    model = SimpleNamespace(architecture='relation_anchored')
    monkeypatch.setattr(cli, 'resolve_checkpoint', lambda *args: tmp_path / 'latest.pt')
    monkeypatch.setattr(cli, 'load_trusted_checkpoint', lambda *args, **kwargs: saved)
    monkeypatch.setattr(cli, 'build', lambda *args, **kwargs: (model, provider))
    monkeypatch.setattr(cli, 'engine_for', lambda *args, **kwargs: SimpleNamespace(
        config=SimpleNamespace(total_epochs=1100), fit=lambda *args, **kwargs: {'completed_epoch': 1001}))
    monkeypatch.setattr(cli, 'prepare_profile_fit', lambda *args, **kwargs: None)
    monkeypatch.setattr(child, 'validate_inherited_finite_pointer',
                        lambda output, checkpoint, actual: events.append(('validate', checkpoint, actual)))
    assert cli.main(['fit', '--recipe', str(recipe_path), '--output', str(tmp_path / 'run'),
                     '--resume', 'latest', '--stop-after', '1001']) == 0
    assert events == [('restore', state), ('validate', saved, provider)]
