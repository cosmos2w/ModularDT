"""Native-child selector, state and committed-prefix contracts."""
from __future__ import annotations

import copy
import csv
import json
import os
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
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


@pytest.fixture
def parent(tmp_path, monkeypatch):
    run = tmp_path / 'parent'
    layout = RunLayout(run)
    recipe = {'name': 'Native_Parent_Fixture', 'training_profile': 'observation_response',
        'training': {'membership': 'fixed25_train150_dev22'},
        'observation_response': {'mode': 'coupled_native', 'variant': 'native_control',
            'reader_policy': 'sampled_equal_probability', 'full_reader_probability': .5,
            'response_update_scope': 'disabled'},
        'storage': {'output_root': str(tmp_path), 'formal_forward_run_alias': False,
                    'max_output_bytes': 8 * 1024**3, 'max_peak_temporary_bytes': 2 * 1024**3},
        'terms': {'zeta': {'weight': 1., 'unit': 'scaled', 'meaning': 'zeta'},
                  'alpha': {'weight': .5, 'unit': 'scaled', 'meaning': 'alpha'}}}
    model, provider = nn.Linear(1, 1), NativeProvider(recipe)
    provider.completed = 1000
    config = replace(_config(), total_epochs=1000, checkpoint_epochs=tuple(range(100, 1001, 100)),
                     training_mode='joint', sampling_version=SamplingKey.CASE_EPOCH_VERSION)
    engine = TrainingEngine(config, device='cpu')
    schedules = [_optimizer_spec_payload(spec) for spec in provider.optimizer_groups(model, 'adaptive_detail', 'joint')]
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
    rows = [{'epoch': epoch, 'phase': 'joint', 'arm': 'adaptive_detail', 'temperature': 1.,
             'case_visits': 5, 'optimizer_updates': 2, 'microbatches': 3, 'partial_update_cases': 1,
             'train_seconds': .1, 'train_loss_total': 1.5, 'learning_rates.predictor': .01,
             'train_losses.zeta': 1., 'train_losses.alpha': .5, 'work_counts.query_rows': 5}
            for epoch in range(1, 1001)]
    append_scalar_rows(layout.write_path('history.csv'), columns, rows)
    validation = [{'epoch': epoch, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': value}
                  for epoch, value in ((600, .1), (1000, .3))]
    append_scalar_rows(layout.write_path('validation.csv'), VALIDATION_COLUMNS, validation)
    source = layout.write_path('epoch_1000_model.pt')
    source.parent.mkdir(parents=True)
    payload = {'checkpoint_schema_version': 2, 'workflow': identity['workflow'],
        'epoch': 1000, 'current_epoch': 1000, 'arm': 'adaptive_detail', 'experiment_identity': identity,
        'model_state_dict': model.state_dict(), 'optimizer_state_by_name': {'groups': [], 'state_by_name': {}},
        'rng_state': {'fixture': torch.tensor([1, 2])}, 'provider_training_state': provider.training_state_dict(),
        'sampler_state': {'completed_epoch': 1000, 'next_epoch': 1001, 'next_case_cursor': 0,
                          'case_visits_this_epoch': 5, 'optimizer_updates_this_epoch': 2},
        'best_field_score': .1, 'best_response_guarded_score': float('inf'),
        'optimizer_group_names': ['predictor'], 'optimizer_schedule_contract': schedules,
        'committed_validation_rows': 2, 'history_path': 'metrics/history.csv'}
    torch.save(payload, source)
    torch.save({'epoch': 600, 'best_field_score': .1}, layout.write_path('epoch_0600_model.pt'))
    monkeypatch.setattr(child, '_SOURCES', {'Native_Parent_Fixture': (source, 'fixed25_train150_dev22', 2000)})
    new_config = replace(config, total_epochs=2000, checkpoint_epochs=tuple(range(100, 2001, 100)))
    return run, source, payload, TrainingEngine(new_config, device='cpu')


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
    assert receipt['selector']['historical_best_epoch'] == 600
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
    with pytest.raises(ValueError, match='boundary and historical best'):
        child.initialize_native_schedule_child(source_path, output, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    assert not output.exists()


def test_child_rejects_parent_inside_output_and_wrong_horizon(parent, tmp_path):
    run, source_path, source, engine = parent
    recipe = child.child_recipe(source, run, 'dual', name='Native_Child_Fixture')
    with pytest.raises(ValueError, match='distinct empty'):
        child.initialize_native_schedule_child(source_path, run, recipe, nn.Linear(1, 1),
                                               NativeProvider(recipe), engine, render_curves=False)
    with pytest.raises(ValueError, match='supported child horizon'):
        child.validate_source(source_path, source, 1100)


@pytest.mark.parametrize('checkpoints', [
    tuple(sorted((*range(100, 2001, 100), 1025))),
    tuple(epoch for epoch in range(100, 2001, 100) if epoch != 1500),
])
def test_child_rejects_checkpoint_cadence_changes(parent, tmp_path, checkpoints):
    _, source_path, source, engine = parent
    output = tmp_path / 'child'
    recipe = child.child_recipe(source, output, 'dual', name='Native_Child_Fixture')
    changed_engine = TrainingEngine(replace(engine.config, checkpoint_epochs=checkpoints), device='cpu')
    with pytest.raises(ValueError, match='100-epoch checkpoint cadence'):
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


def test_inactive_finite_pointer_reuses_source_and_rejects_changed_semantics(tmp_path, monkeypatch):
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
    receipt = {'kind': 'native_only_epoch_1000_reader_schedule_child', 'source_checkpoint': str(source)}
    checkpoint = {'branch_parent': receipt, 'experiment_identity': identity,
                  'provider_training_state': {'finite_observations': {'calibration': calibration}}}
    output = tmp_path / 'child'
    (output / 'metrics').mkdir(parents=True)
    (output / 'metrics/native_reader_branch.json').write_text(json.dumps(receipt))
    target = output / 'configs/finite_observation_objective.json'
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({**pointer, 'objective': child_objective}))
    monkeypatch.setattr(child, '_SOURCES', {'Native_State_Reference_Train600_R17_13': (source, 'full_train600', 1100)})
    provider = SimpleNamespace(identity_payload=lambda: identity['provider_identity'])
    child.validate_inherited_finite_pointer(output, checkpoint, provider)
    assert shared.read_text() == '{"existing": true}'
    assert not (output / 'configs/finite_observations.json').exists()
    changed = json.loads(target.read_text())
    changed['objective']['probe_count'] = 32
    target.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='pointer differs'):
        child.validate_inherited_finite_pointer(output, checkpoint, provider)


def test_native_formal_resume_checks_pointer_without_writing_source_definitions(tmp_path, monkeypatch):
    from tests.test_relation_anchored_train_entry import cli

    recipe = {'dataset': 'analytic_fixture', 'seed': 7, 'architecture': 'relation_anchored',
              'training_profile': 'observation_response', 'finite_observations': {'variant': 'disabled'}}
    recipe_path = tmp_path / 'recipe.json'
    recipe_path.write_text(json.dumps(recipe))
    state = {'finite_observations': {'calibration': {'coefficients': {'anchor': .2}}}}
    saved = {'epoch': 1000, 'provider_training_state': state,
             'branch_parent': {'kind': 'native_only_epoch_1000_reader_schedule_child'},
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
