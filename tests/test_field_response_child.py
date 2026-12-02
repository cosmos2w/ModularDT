"""Independent response-child history, selector and inherited-state contracts."""
from __future__ import annotations

import copy
import csv
import json
import random
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from torch import nn

from honf_runtime import field_response_child as child
from honf_runtime.coupled_initialization import _same
from honf_runtime.run_layout import RunLayout
from honf_runtime.scalar_history import VALIDATION_COLUMNS, append_scalar_rows, training_recording_definitions
from honf_runtime.state_priority import recording_columns_and_definitions
from honf_runtime.training_output import _field_response_history_intervals
from honf_runtime.unified_training import SamplingKey, TrainingEngine, _engine_config_payload, _optimizer_spec_payload, _sampling_dataset_id
from tests.csv_resume_handoff_worker import OrderedLossProvider
from tests.test_unified_training import _config

_NAMES = [*(f'native/{index}' for index in range(9)), 'field_response/absolute', 'field_response/difference']


class FieldProvider(OrderedLossProvider):
    def __init__(self, recipe):
        super().__init__(recipe)
        self.recipe = recipe
        self.state = {'native': {'visits': 15}, 'field_response': {'calibration': {
            'coefficients': {'absolute': .8, 'difference': .4}, 'epoch': 1}}}

    def identity_payload(self):
        response = {'variant': 'field_response'}
        value = self.recipe['thermal_field_response'].get('difference_contribution_multiplier')
        if value is not None:
            response['difference_contribution_multiplier'] = value
        return {'dataset': 'fixture', 'manifest': 'fixed-membership', 'recipe': copy.deepcopy(self.recipe),
                'adapter_state': {'core': {'query_tile_size': self.recipe['member_routing']['model']['query_tile_size']}},
                'field_response': response}

    def training_state_dict(self):
        return copy.deepcopy(self.state)

    def load_training_state_dict(self, state):
        self.state = copy.deepcopy(state)

    def training_history_columns(self):
        columns = super().training_history_columns()
        if 'difference_contribution_multiplier' in self.recipe['thermal_field_response']:
            columns += ('work_counts.field_response_difference_raw',)
        return columns

    def training_column_definitions(self):
        result = super().training_column_definitions()
        if 'difference_contribution_multiplier' in self.recipe['thermal_field_response']:
            result['work_counts.field_response_difference_raw'] = {
                'dtype': 'float', 'unit': 'scaled squared error', 'meaning': 'Raw difference diagnostic'}
        return result

    def loss_metadata(self):
        result = super().loss_metadata()
        value = self.recipe['thermal_field_response'].get('difference_contribution_multiplier')
        if value is not None:
            result['field_response/difference']['weight'] = f'multiplier {value}'
        return result


def make_parent(tmp_path):
    run = tmp_path / 'descriptive_source'
    layout = RunLayout(run)
    recipe = {'name': 'Response_Parent_Fixture', 'dataset': {'name': 'thermal'},
        'training_profile': 'field_response', 'training': {'membership': 'full_train600', 'local_horizon': 1},
        'thermal_field_response': {'variant': 'field_response'},
        'member_routing': {'model': {'query_tile_size': 128}},
        'storage': {'output_root': str(tmp_path), 'formal_forward_run_alias': False,
                    'max_output_bytes': 4 * 1024**3, 'max_peak_temporary_bytes': 1024**3},
        'terms': {name: {'weight': 1., 'unit': 'scaled', 'meaning': f'weighted {name}'} for name in _NAMES}}
    model, provider = nn.Linear(1, 1), FieldProvider(recipe)
    config = replace(_config(), total_epochs=3, checkpoint_epochs=(1, 2, 3), training_mode='joint',
                     sampling_version=SamplingKey.CASE_EPOCH_VERSION)
    engine = TrainingEngine(config, device='cpu')
    specs = provider.optimizer_groups(model, 'adaptive_detail', 'joint')
    schedules = [_optimizer_spec_payload(spec) for spec in specs]
    provider_identity = provider.identity_payload()
    identity = {'workflow': 'relation_anchored_case_training_v1', 'recipe': recipe,
        'provider_identity': provider_identity, 'engine_config': _engine_config_payload(config),
        'selection_policy': asdict(engine.selection), 'optimizer_schedule_contract': schedules,
        'sampling_dataset_id': _sampling_dataset_id(provider_identity)}
    declared, overrides = recording_columns_and_definitions(provider)
    columns = (*child._BASE_COLUMNS, 'learning_rates.predictor', *declared)
    definitions = training_recording_definitions(columns, provider.loss_metadata(), overrides)
    definition_path = layout.write_path('metric_definitions.json', category='configs')
    definition_path.parent.mkdir(parents=True)
    definition_path.write_text(json.dumps(definitions))
    (run / 'artifact_layout.json').write_text(json.dumps({'artifact_layout_version': 1, 'training_output_policy': 'csv_v3'}))
    (run / '.training.lock').touch()
    layout.write_path('resolved_config.json').write_text(json.dumps(recipe))
    layout.write_path('experiment_identity.json').write_text(json.dumps(identity))
    rows = [{'epoch': epoch, 'phase': 'joint', 'arm': 'adaptive_detail', 'temperature': 1.,
             'case_visits': 5, 'optimizer_updates': 2, 'microbatches': 3, 'partial_update_cases': 1,
             'train_seconds': .1, 'train_loss_total': 11., 'learning_rates.predictor': .01,
             **{f'train_losses.{name}': 1. for name in _NAMES}, 'work_counts.query_rows': 5}
            for epoch in range(1, 4)]
    append_scalar_rows(layout.write_path('history.csv'), columns, rows)
    append_scalar_rows(layout.write_path('validation.csv'), VALIDATION_COLUMNS, [
        {'epoch': 2, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': .1},
        {'epoch': 3, 'partition': 'VALIDATION', 'metric': 'validation.field_score', 'value': .3}])
    layout.write_path('active_process.json').parent.mkdir(parents=True, exist_ok=True)
    layout.write_path('active_process.json').write_text(json.dumps({'status': 'completed', 'completed_epoch': 3}))
    layout.write_path('fit_summary.json').write_text(json.dumps({'completed_epoch': 3}))
    parameters = dict(model.named_parameters())
    optimizer = {'groups': [{'name': spec.name, 'parameter_names': list(spec.parameter_names)} for spec in specs],
                 'state_by_name': {name: {'step': torch.tensor(2.), 'exp_avg': torch.zeros_like(parameters[name]),
                                          'exp_avg_sq': torch.zeros_like(parameters[name])}
                                   for spec in specs for name in spec.parameter_names}}
    payload = {'checkpoint_schema_version': 2, 'workflow': identity['workflow'], 'epoch': 3,
        'current_epoch': 3, 'arm': 'adaptive_detail', 'experiment_identity': identity,
        'model_state_dict': model.state_dict(), 'optimizer_state_by_name': optimizer,
        'rng_state': {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch_cpu': torch.get_rng_state()},
        'provider_training_state': provider.training_state_dict(),
        'sampler_state': {'completed_epoch': 3, 'next_epoch': 4, 'next_case_cursor': 0,
                          'case_visits_this_epoch': 5, 'optimizer_updates_this_epoch': 2},
        'best_field_score': .1, 'optimizer_group_names': ['predictor'],
        'optimizer_schedule_contract': schedules, 'committed_validation_rows': 2, 'history_path': 'metrics/history.csv'}
    source = layout.write_path('arbitrarily_named_snapshot.pt')
    source.parent.mkdir(parents=True)
    torch.save(payload, source)
    torch.save(payload, layout.write_path('latest_model.pt'))
    torch.save({'epoch': 2, 'best_field_score': .1, 'experiment_identity': identity,
                'model_state_dict': model.state_dict()}, layout.write_path('best_by_field_mse_model.pt'))
    new_config = replace(config, total_epochs=5)
    return run, source, payload, TrainingEngine(new_config, device='cpu')


@pytest.mark.parametrize('multiplier', [0., 1.])
def test_child_preserves_state_values_and_selection_boundary(tmp_path, multiplier):
    run, source_path, source, engine = make_parent(tmp_path)
    output = tmp_path / 'Response_Child'
    recipe = child.child_recipe(source, output, multiplier, query_tile_size=512)
    receipt = child.initialize_field_response_child(source_path, output, recipe, nn.Linear(1, 1),
                                                     FieldProvider(recipe), engine, render_curves=False)
    original = list(csv.DictReader((run / 'metrics/history.csv').open()))
    inherited = list(csv.DictReader((output / 'metrics/history.csv').open()))
    assert all({key: row[key] for key in old} == old for row, old in zip(inherited, original))
    assert all(row['work_counts.field_response_difference_raw'] == '' for row in inherited)
    assert (run / 'metrics/history.csv').read_bytes() == (output / 'metrics/inherited_history_original.csv').read_bytes()
    assert (run / 'configs/metric_definitions.json').read_bytes() == (output / 'metrics/inherited_recording_definitions.json').read_bytes()
    assert receipt['selector']['boundary_score'] == .3
    assert receipt['selector']['historical_best_score'] == .1
    assert receipt['query_tile_size_before'] == 128 and receipt['query_tile_size'] == 512
    intervals = _field_response_history_intervals(receipt, output / 'metrics')
    assert [(item['start_epoch'], item['end_epoch']) for item in intervals] == [(1, 3), (4, None)]
    assert intervals[-1]['difference_contribution_multiplier'] == multiplier
    assert intervals[-1]['definitions']['training_loss_order'] == _NAMES
    result = torch.load(output / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    best = torch.load(output / 'checkpoints/best_by_field_mse_model.pt', map_location='cpu', weights_only=False)
    assert (best['epoch'], best['best_field_score']) == (3, .3)
    for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                'provider_training_state', 'optimizer_schedule_contract'):
        assert _same(result[key], source[key]), key
    assert not (output / 'checkpoints/epoch_0003_model.pt').exists()


@pytest.mark.parametrize('failure', ['active', 'cursor', 'calibration', 'missing_moment', 'changed_source_history'])
def test_reject_inconsistent_source_before_writing(tmp_path, failure):
    run, source_path, source, engine = make_parent(tmp_path)
    output = tmp_path / 'Response_Child'
    recipe = child.child_recipe(source, output, 0.)
    if failure == 'active':
        (run / 'logs/active_process.json').write_text(json.dumps({'status': 'running', 'completed_epoch': 3}))
    elif failure == 'cursor':
        source['sampler_state']['next_case_cursor'] = 1
    elif failure == 'calibration':
        source['provider_training_state']['field_response']['calibration'] = None
    elif failure == 'missing_moment':
        source['optimizer_state_by_name']['state_by_name'].pop('bias')
    else:
        with (run / 'metrics/history.csv').open('a') as stream:
            stream.write('extra,record\n')
    if failure in ('cursor', 'calibration', 'missing_moment'):
        torch.save(source, source_path)
        torch.save(source, run / 'checkpoints/latest_model.pt')
    with pytest.raises(ValueError):
        child.initialize_field_response_child(source_path, output, recipe, nn.Linear(1, 1),
                                               FieldProvider(recipe), engine, render_curves=False)
    assert not output.exists()


def test_reject_scientific_change_and_invalid_multipliers(tmp_path):
    _, path, source, engine = make_parent(tmp_path)
    output = tmp_path / 'Response_Child'
    for invalid in (-1., 0.5, True):
        with pytest.raises(ValueError, match='zero or one'):
            child.child_recipe(source, output, invalid)
    recipe = child.child_recipe(source, output, 1.)
    recipe['terms']['native/0']['weight'] = 9.
    with pytest.raises(ValueError, match='cannot change data'):
        child.initialize_field_response_child(path, output, recipe, nn.Linear(1, 1),
                                               FieldProvider(recipe), engine, render_curves=False)
    assert not output.exists()


@pytest.mark.parametrize('formal_alias', [True, None])
def test_formal_child_requires_output_directly_under_storage_root(tmp_path, formal_alias):
    _, _, source, _ = make_parent(tmp_path)
    source['experiment_identity']['recipe']['storage']['formal_forward_run_alias'] = True
    root = tmp_path / 'storage'
    nested = root / 'formal' / 'Response_Child'
    with pytest.raises(ValueError, match='direct child'):
        child.child_recipe(source, nested, 1., storage_root=root, formal_alias=formal_alias)
    assert not nested.exists()

    direct = root / 'Response_Child'
    recipe = child.child_recipe(source, direct, 1., storage_root=root, formal_alias=formal_alias)
    assert recipe['storage']['formal_forward_run_alias'] is True
    assert recipe['storage']['output_root'] == str(root.resolve())

    recipe = child.child_recipe(source, nested, 1., storage_root=root, formal_alias=False)
    assert recipe['storage']['formal_forward_run_alias'] is False


def test_child_curves_show_weighted_validation_total_and_native_prefix(tmp_path, monkeypatch):
    from honf_runtime.training_output import _curve_provider_identity, _render_loss_curves
    from tests.test_unified_loss_curves import _capture_figures

    metrics, configs, plots = tmp_path / 'metrics', tmp_path / 'configs', tmp_path / 'plots/training'
    metrics.mkdir()
    configs.mkdir()
    native = {'flow/u': {'panel': 'native_prediction', 'formula': 'native'}}
    response = {**native, 'field_response/absolute': {'panel': 'physics', 'formula': 'absolute'},
                'field_response/difference': {'panel': 'physics', 'formula': 'difference'}}
    for path, terms in ((metrics / 'native.json', native), (metrics / 'response.json', response),
                        (configs / 'metric_definitions.json', response)):
        path.write_text(json.dumps({'terms': terms, 'training_loss_order': list(terms),
                                    'training_total_order': list(terms)}))
    receipt = {'kind': 'field_response_child', 'inherited_through_epoch': 2, 'child_definitions_begin_epoch': 3,
        'recording_definition_intervals': [
            {'start_epoch': 1, 'end_epoch': 1, 'objective_stage': 'native_only',
             'difference_contribution_multiplier': None, 'recording_definitions': 'native.json'},
            {'start_epoch': 2, 'end_epoch': 2, 'objective_stage': 'field_response',
             'difference_contribution_multiplier': 1., 'recording_definitions': 'response.json'},
            {'start_epoch': 3, 'end_epoch': None, 'objective_stage': 'field_response',
             'difference_contribution_multiplier': 0., 'recording_definitions': '../configs/metric_definitions.json'}]}
    (metrics / 'field_response_branch.json').write_text(json.dumps(receipt))
    history = [
        {'epoch': 1, 'phase': 'joint', 'arm': 'R14-Detail-LocalECover', 'case_visits': 600,
         'train_losses': {'flow/u': .4}, 'train_loss_total': .4},
        {'epoch': 2, 'phase': 'joint', 'arm': 'R14-Detail-LocalECover', 'case_visits': 600,
         'train_losses': {'flow/u': .3, 'field_response/absolute': .2, 'field_response/difference': .1},
         'train_loss_total': .6, 'validation': {'field_score': .5},
         'validation_objective': {'terms': {'flow/u': .03, 'field_response/absolute': .02,
                                             'field_response/difference': .01},
                                  'term_weights': {'flow/u': .125, 'field_response/absolute': .8,
                                                   'field_response/difference': .4},
                                  'validation_matched_total': .06}},
        {'epoch': 3, 'phase': 'joint', 'arm': 'R14-Detail-LocalECover', 'case_visits': 600,
         'train_losses': {'flow/u': .2, 'field_response/absolute': .1, 'field_response/difference': 0.},
         'train_loss_total': .3}]
    captured = _capture_figures(monkeypatch, plots)
    identity = {'field_response': {'variant': 'field_response'}, 'validation_case_ids': [str(i) for i in range(9)]}
    assert _curve_provider_identity(identity) is identity
    _render_loss_curves(history, plots, 'field_score', response, _curve_provider_identity(identity), metadata_output=metrics,
                        separate_totals=True)
    figure = captured[0]
    total = figure['titles'].index('Total measurable validation loss')
    assert list(figure['lines'][total][0]) == pytest.approx([.06])
    assert 'native-only objective' in figure['title']
    assert 'difference contribution multiplier 0' in figure['title']
    assert any('Routine validation (9 cases)' in name for name in figure['titles'])
    metadata = json.loads((metrics / 'loss_curves_metadata.json').read_text())
    assert '9 cases' in metadata['validation_scope']
    assert 'already weighted' in metadata['recorded_value_convention']
    assert 'field_response/difference' in metadata['recording_definition_intervals'][1]['term_definitions']
    assert 'field_response/difference' not in metadata['recording_definition_intervals'][0]['term_definitions']


@pytest.mark.parametrize(('review_terminal', 'scheduled_terminal', 'expected_reviews'), [
    (True, False, [1, 2]), (False, False, [1]), (False, True, [1, 2])])
def test_terminal_review_option_preserves_scheduled_reviews(tmp_path, monkeypatch, review_terminal,
                                                             scheduled_terminal, expected_reviews):
    import honf_runtime.unified_training as runtime
    from tests.test_unified_training import _ToyProvider

    curve_calls = []
    original_renderer = runtime._render_loss_curves
    def render(history, *args, **kwargs):
        curve_calls.append(history[-1]['epoch'])
        return original_renderer(history, *args, **kwargs)
    monkeypatch.setattr(runtime, '_render_loss_curves', render)
    config = replace(_config(), monitor_every=10,
                     monitor_epochs=(1, 2) if scheduled_terminal else (1,))
    engine = TrainingEngine(config, device='cpu')
    original = engine._evaluate
    reviews = []
    def evaluate(model, provider, arm, phase, epoch):
        reviews.append(epoch)
        return original(model, provider, arm, phase, epoch)
    monkeypatch.setattr(engine, '_evaluate', evaluate)
    result = engine.fit(nn.Linear(1, 1), _ToyProvider(), tmp_path / 'run',
                        identity={'run': 'Terminal_Review_Fixture'}, arm='warmup', stop_after=2,
                        review_terminal_epoch=review_terminal)
    assert result['completed_epoch'] == 2
    assert reviews == expected_reviews
    assert 2 in curve_calls
    assert (tmp_path / 'run/checkpoints/latest_model.pt').is_file()
    assert (tmp_path / 'run/plots/training/loss_curves.pdf').is_file()
    assert (tmp_path / 'run/plots/training/loss_curves.png').is_file()


def test_skipped_terminal_review_does_not_skip_clean_stop_review(tmp_path, monkeypatch):
    from tests.test_unified_training import _ToyProvider

    config = replace(_config(), monitor_every=10, monitor_epochs=())
    engine = TrainingEngine(config, device='cpu')
    original = engine._evaluate
    reviews = []
    def evaluate(model, provider, arm, phase, epoch):
        reviews.append(epoch)
        return original(model, provider, arm, phase, epoch)
    monkeypatch.setattr(engine, '_evaluate', evaluate)
    output = tmp_path / 'Clean_Stop_Review'
    output.mkdir()
    (output / 'CLEAN_STOP_REQUEST.json').write_text(json.dumps(
        {'request_id': 'response-child-review', 'requested_unix': 1., 'requested_by': 'test'}))
    result = engine.fit(nn.Linear(1, 1), _ToyProvider(), output, identity={'run': 'Clean_Stop_Review'},
                        arm='warmup', stop_after=3, review_terminal_epoch=False)
    assert (result['status'], result['completed_epoch']) == ('clean_stopped', 1)
    assert reviews == [1]
    assert (output / 'checkpoints/latest_model.pt').is_file()
    assert (output / 'plots/training/loss_curves.pdf').is_file()


def test_interrupted_draw_snapshot_matches_its_checkpoint_reconstruction(tmp_path):
    from tools.verify_field_response_recovery import _check_interrupted_draws

    checkpoint = {'epoch': 3001, 'sampler_state': {'next_epoch': 3002}}
    restored = {'next_epoch': 3002, 'case_order': ('one', 'two'), 'dataset_id': 'fixed',
                'native_receivers': {'fluid_xy': torch.tensor([[1., 2.]])},
                'response_pairs': (('one', 'two'),),
                'response_observation': {'mask': torch.tensor([[True]]), 'masses': torch.tensor([[.5]])}}
    snapshot, reconstruction = tmp_path / 'restored.pt', tmp_path / 'reconstructed.pt'
    torch.save(restored, snapshot)
    torch.save(copy.deepcopy(restored), reconstruction)
    _check_interrupted_draws(snapshot, reconstruction, checkpoint)

    changed = copy.deepcopy(restored)
    changed['response_observation']['masses'][0, 0] = .75
    torch.save(changed, reconstruction)
    with pytest.raises(AssertionError, match='draws differ'):
        _check_interrupted_draws(snapshot, reconstruction, checkpoint)
    checkpoint['sampler_state']['next_epoch'] = 3003
    with pytest.raises(AssertionError, match='do not follow'):
        _check_interrupted_draws(snapshot, reconstruction, checkpoint)


def test_recovery_selector_reports_tolerance_miss_without_discarding_values():
    from tools.verify_field_response_recovery import _compare_selector

    matched = _compare_selector(.01, .01 + 1e-8)
    assert matched['within_tolerance']
    missed = _compare_selector(.01, .011)
    assert not missed['within_tolerance']
    assert missed['uninterrupted'] == .01 and missed['resumed'] == .011
    assert missed['absolute_difference'] == pytest.approx(.001)
    with pytest.raises(AssertionError, match='finite'):
        _compare_selector(float('nan'), .01)
