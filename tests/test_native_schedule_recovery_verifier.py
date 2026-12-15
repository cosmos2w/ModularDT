"""The boundary recovery comparison must reject missing or changed evidence."""
import copy
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import verify_native_schedule_recovery as verifier
import verify_coupled_native_recovery as coupled_verifier


def _rows(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path, monkeypatch):
    source_dir, whole, resumed = (tmp_path / name for name in ('source', 'whole', 'resumed'))
    columns = ['epoch', 'train_seconds', 'train_losses.native', 'work_counts.query_rows']
    definitions = {'training_columns': columns, 'training_loss_order': ['native'],
                   'training_total_order': ['native'], 'terms': {'native': {'formula': 'sampled'}}}
    history = [{'epoch': epoch, 'train_seconds': 1, 'train_losses.native': .1,
                'work_counts.query_rows': 10} for epoch in (1, 2)]
    vcols = ['epoch', 'partition', 'case_id', 'member_id', 'metric', 'value', 'count']
    validation = [{'epoch': 2, 'partition': 'VALIDATION', 'case_id': '', 'member_id': '',
                   'metric': 'validation.field_score', 'value': '.75', 'count': ''}]
    _rows(source_dir / 'metrics/history.csv', columns, history)
    _rows(source_dir / 'metrics/validation.csv', vcols, validation)
    (source_dir / 'configs').mkdir()
    (source_dir / 'configs/metric_definitions.json').write_text(json.dumps(definitions))
    prefix = {path: (source_dir / path).read_bytes()
              for path in ('metrics/history.csv', 'metrics/validation.csv')}
    source = {'epoch': 2, 'current_epoch': 2, 'model_state_dict': {'param': 1},
              'optimizer_state_by_name': {'state_by_name': {'param': 2}},
              'rng_state': {'seed': 3}, 'sampler_state': {'next_epoch': 3},
              'provider_training_state': {'counts': 4}, 'best_field_score': .5,
              'best_response_guarded_score': float('inf'), 'optimizer_group_names': ['joint'],
              'optimizer_schedule_contract': {'horizon': 4},
              'committed_validation_rows': 1, 'pending_publications': {},
              'experiment_identity': {'selection_policy': {'field_metric': 'field_score'},
                  'recipe': {'observation_response': {'reader_policy': 'sampled_equal_probability'},
                             'storage': {'formal_forward_run_alias': False}}},
              '_source_run': source_dir}
    boot = copy.deepcopy(source)
    boot['best_field_score'] = .75
    boot['experiment_identity']['recipe']['observation_response']['reader_policy'] = 'dual'
    del boot['_source_run']
    receipt = {'inherited_through_epoch': 2, 'inherited_reader_policy': 'sampled_equal_probability',
               'child_reader_policy': 'dual', 'child_definitions_begin_epoch': 3,
               'inherited_recording_definitions': 'inherited_recording_definitions.json',
               'child_recording_definitions': '../configs/metric_definitions.json',
               'recording_definition_intervals': [
                   {'start_epoch': 1, 'end_epoch': 2, 'reader_policy': 'sampled_equal_probability',
                    'recording_definitions': 'inherited_recording_definitions.json'},
                   {'start_epoch': 3, 'end_epoch': None, 'reader_policy': 'dual',
                    'recording_definitions': '../configs/metric_definitions.json'}]}
    boot['branch_parent'] = receipt
    payloads = {}
    for run in (whole, resumed):
        for relative, content in prefix.items():
            target = run / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (run / 'configs').mkdir()
        (run / 'configs/metric_definitions.json').write_text(json.dumps(definitions))
        (run / 'metrics/inherited_recording_definitions.json').write_text(json.dumps(definitions))
        (run / 'metrics/native_reader_branch.json').write_text(json.dumps(receipt))
        (run / 'checkpoints').mkdir()
        for name in ('latest_model.pt', 'best_by_field_mse_model.pt'):
            (run / 'checkpoints' / name).touch()
            payloads[run / 'checkpoints' / name] = copy.deepcopy(boot)
        (run / 'plots/training').mkdir(parents=True)
        for ext in ('png', 'pdf'):
            (run / 'plots/training' / f'loss_curves.{ext}').touch()
    first_path = tmp_path / 'first.pt'
    first_path.touch()
    first = copy.deepcopy(boot)
    first.update(epoch=3, current_epoch=3, sampler_state={'next_epoch': 4})
    payloads[first_path] = first
    monkeypatch.setattr(verifier, 'load_trusted_checkpoint', lambda path, **kwargs: payloads[Path(path)])
    return source, whole, resumed, prefix, history, definitions, payloads, first_path


def test_bootstrap_checks_copied_prefix_and_boundary_selector(tmp_path, monkeypatch):
    source, whole, resumed, prefix, _, _, payloads, _ = _fixture(tmp_path, monkeypatch)
    verifier._check_bootstrap(source, (whole, resumed), prefix)
    payloads[resumed / 'checkpoints/best_by_field_mse_model.pt']['best_field_score'] = .5
    with pytest.raises(AssertionError, match='boundary checkpoint'):
        verifier._check_bootstrap(source, (whole, resumed), prefix)
    payloads[resumed / 'checkpoints/best_by_field_mse_model.pt']['best_field_score'] = .75
    (resumed / 'metrics/history.csv').write_bytes(b'broken')
    with pytest.raises(AssertionError, match='verbatim'):
        verifier._check_bootstrap(source, (whole, resumed), prefix)


def test_second_generation_preserves_legacy_intervals_and_definitions(tmp_path, monkeypatch):
    source, whole, resumed, prefix, _, definitions, payloads, _ = _fixture(tmp_path, monkeypatch)
    parent = source['_source_run']
    paired = copy.deepcopy(definitions)
    paired['terms']['native']['formula'] = 'paired'
    (parent / 'configs/metric_definitions.json').write_text(json.dumps(paired))
    (parent / 'metrics/legacy_inherited.json').write_text(json.dumps(definitions))
    source['experiment_identity']['recipe']['observation_response']['reader_policy'] = 'dual'
    parent_branch = {'inherited_through_epoch': 1, 'inherited_reader_policy': 'sampled_equal_probability',
                     'child_reader_policy': 'dual', 'child_definitions_begin_epoch': 2,
                     'inherited_recording_definitions': 'legacy_inherited.json',
                     'child_recording_definitions': '../configs/metric_definitions.json'}
    (parent / 'metrics/native_reader_branch.json').write_text(json.dumps(parent_branch))
    receipt = {'inherited_through_epoch': 2, 'inherited_reader_policy': 'dual',
               'child_reader_policy': 'sampled_equal_probability', 'child_definitions_begin_epoch': 3,
               'inherited_recording_definitions': 'inherited_recording_definitions.json',
               'child_recording_definitions': '../configs/metric_definitions.json',
               'recording_definition_intervals': [
                   {'start_epoch': 1, 'end_epoch': 1, 'reader_policy': 'sampled_equal_probability',
                    'recording_definitions': 'first_inherited.json'},
                   {'start_epoch': 2, 'end_epoch': 2, 'reader_policy': 'dual',
                    'recording_definitions': 'inherited_recording_definitions.json'},
                   {'start_epoch': 3, 'end_epoch': None, 'reader_policy': 'sampled_equal_probability',
                    'recording_definitions': '../configs/metric_definitions.json'}]}
    for run in (whole, resumed):
        (run / 'metrics/first_inherited.json').write_text(json.dumps(definitions))
        (run / 'metrics/inherited_recording_definitions.json').write_text(json.dumps(paired))
        (run / 'metrics/native_reader_branch.json').write_text(json.dumps(receipt))
        for name in ('latest_model.pt', 'best_by_field_mse_model.pt'):
            payload = payloads[run / 'checkpoints' / name]
            payload['branch_parent'] = copy.deepcopy(receipt)
            payload['experiment_identity']['recipe']['observation_response']['reader_policy'] = 'sampled_equal_probability'
    verifier._check_bootstrap(source, (whole, resumed), prefix)
    changed = copy.deepcopy(definitions)
    changed['terms']['native']['formula'] = 'incorrectly relabeled'
    (resumed / 'metrics/first_inherited.json').write_text(json.dumps(changed))
    with pytest.raises(AssertionError, match='recording interval changed definitions'):
        verifier._check_bootstrap(source, (whole, resumed), prefix)


def test_bootstrap_rejects_hardlinked_inherited_definitions(tmp_path, monkeypatch):
    source, whole, resumed, prefix, _, _, _, _ = _fixture(tmp_path, monkeypatch)
    target = resumed / 'metrics/inherited_recording_definitions.json'
    target.unlink()
    target.hardlink_to(source['_source_run'] / 'configs/metric_definitions.json')
    with pytest.raises(AssertionError, match='independently copied'):
        verifier._check_bootstrap(source, (whole, resumed), prefix)


def test_disabled_pointer_reuses_shared_definitions_and_calibration(tmp_path):
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    (parent / 'configs').mkdir(parents=True)
    (child / 'configs').mkdir(parents=True)
    shared = tmp_path / 'shared_definitions.json'
    shared.write_text('{}')
    objective = {'variant': 'disabled', 'reader_policy': 'dual'}
    pointer = {'schema': 'finite_observation_run_definition_v1', 'source_definitions': str(shared),
               'objective': objective, 'calibration': {'coefficients': {'anchor': .1}}}
    (parent / 'configs/finite_observation_objective.json').write_text(json.dumps(pointer))
    child_pointer = copy.deepcopy(pointer)
    child_pointer['objective']['reader_policy'] = 'sampled_equal_probability'
    target = child / 'configs/finite_observation_objective.json'
    target.write_text(json.dumps(child_pointer))
    source = {'_source_run': parent, 'experiment_identity': {'recipe': {'finite_observations': {'variant': 'disabled'}}}}
    payload = {'experiment_identity': {'recipe': {'observation_response': {'reader_policy': 'sampled_equal_probability'}},
                                      'provider_identity': {'finite_observations': child_pointer['objective']}},
               'provider_training_state': {'finite_observations': {'calibration': child_pointer['calibration']}}}
    assert verifier._check_inherited_pointer(source, child, payload)
    different = tmp_path / 'different_definitions.json'
    different.write_text('{}')
    child_pointer['source_definitions'] = str(different)
    target.write_text(json.dumps(child_pointer))
    with pytest.raises(AssertionError, match='shared inactive observation definitions'):
        verifier._check_inherited_pointer(source, child, payload)
    child_pointer['source_definitions'] = str(shared)
    child_pointer['calibration']['coefficients']['anchor'] = .2
    target.write_text(json.dumps(child_pointer))
    with pytest.raises(AssertionError, match='pointer or calibration'):
        verifier._check_inherited_pointer(source, child, payload)


def test_disabled_next_draw_preserves_state_without_rebuilding_scenes(tmp_path, monkeypatch):
    fields = ('left_rows', 'right_rows', 'left_anchor_rows', 'right_anchor_rows',
              'left_anchor_positions', 'right_anchor_positions', 'common', 'common_row_probability')
    sample = SimpleNamespace(**{name: SimpleNamespace(tolist=lambda: [1]) for name in fields})

    class Provider:
        seed = 7
        sampling_dataset_id = 'fixture'
        coupled_native_pairs = [('scene_one', 'scene_two')]

        def load_training_state_dict(self, state):
            self.state = copy.deepcopy(state)

        def training_state_dict(self):
            return self.state

        def sample_coupled_native_rows(self, pair, key):
            return {pair[0]: [1], pair[1]: [1]}, [(pair, sample)]

        def begin_native_update(self, *, epoch, update_index, update_count):
            self.coupled_native_reader_mode = 'restricted'
            self.finite_observation_reader_mode = 'restricted'
            self.state['finite_observations']['last_update'] = update_index

    provider = Provider()
    state = {'finite_observations': {'calibration': {'coefficients': {'anchor': .1}}, 'last_update': None}}
    checkpoint = {'experiment_identity': {'recipe': {'finite_observations': {'variant': 'disabled'}}},
                  'sampler_state': {'next_epoch': 12}, 'provider_training_state': state}
    monkeypatch.setitem(sys.modules, 'relation_anchored_train',
                        SimpleNamespace(build=lambda *args, **kwargs: (object(), provider)))
    monkeypatch.setattr(coupled_verifier, 'load_trusted_checkpoint', lambda *args, **kwargs: checkpoint)
    monkeypatch.setattr(coupled_verifier, '_finite_definitions',
                        lambda run: ({'calibration': state['finite_observations']['calibration']}, {}))
    monkeypatch.setattr(coupled_verifier, '_check_rebuilt_finite_scenes',
                        lambda *args, **kwargs: pytest.fail('disabled scenes were rebuilt'))
    destination = tmp_path / 'draws.json'
    coupled_verifier._sample_worker(tmp_path, destination)
    draws = json.loads(destination.read_text())
    assert draws['native_sampling'] == 'coupled_native_rows'
    assert draws['reader_draws'] == ['restricted'] * 4
    assert draws['finite_state_after_draws']['last_update'] == 3
    assert draws['finite_definitions']['scene_reconstruction'] == 'not applicable'


@pytest.mark.parametrize('policy', ['sampled_equal_probability', 'dual'])
def test_public_recovery_initializer_disables_formal_alias(tmp_path, monkeypatch, policy):
    source, _, _, _, _, _, _, _ = _fixture(tmp_path, monkeypatch)
    checkpoint = source['_source_run'] / 'checkpoints/epoch_0002_model.pt'
    checkpoint.parent.mkdir()
    checkpoint.touch()
    original_load = verifier.load_trusted_checkpoint
    monkeypatch.setattr(verifier, 'load_trusted_checkpoint',
                        lambda path, **kw: copy.deepcopy(source) if Path(path) == checkpoint else original_load(path, **kw))
    commands = []
    def capture(command, *args, **kwargs):
        commands.append(command)
        raise RuntimeError('captured initializer')
    monkeypatch.setattr(verifier, '_run', capture)
    with pytest.raises(RuntimeError, match='captured initializer'):
        verifier.main(['--source', str(checkpoint), '--storage-root', str(tmp_path),
                       '--output-root', str(tmp_path / 'recovery'), '--reader-policy', policy,
                       '--total-epochs', '4'])
    assert '--no-formal-alias' in commands[0]
    assert commands[0][commands[0].index('--reader-policy') + 1] == policy


def test_final_comparison_checks_state_order_values_and_committed_prefix(tmp_path, monkeypatch):
    source, whole, resumed, prefix, history, definitions, payloads, first = _fixture(tmp_path, monkeypatch)
    for run in (whole, resumed):
        final = copy.deepcopy(payloads[run / 'checkpoints/latest_model.pt'])
        final.update(epoch=4, current_epoch=4, sampler_state={'next_epoch': 5})
        payloads[run / 'checkpoints/latest_model.pt'] = final
        extended = history + [dict(history[-1], epoch=epoch) for epoch in (3, 4)]
        _rows(run / 'metrics/history.csv', definitions['training_columns'], extended)
    result = verifier._check_runs(2, whole, resumed, first, prefix)
    assert result['charged_training_epochs'] == 4
    payloads[resumed / 'checkpoints/latest_model.pt']['optimizer_state_by_name']['state_by_name']['param'] = 9
    with pytest.raises(AssertionError, match='optimizer_state_by_name'):
        verifier._check_runs(2, whole, resumed, first, prefix)
    payloads[resumed / 'checkpoints/latest_model.pt']['optimizer_state_by_name']['state_by_name']['param'] = 2
    changed = dict(definitions, training_loss_order=['other'])
    (resumed / 'configs/metric_definitions.json').write_text(json.dumps(changed))
    with pytest.raises(AssertionError, match='accumulation'):
        verifier._check_runs(2, whole, resumed, first, prefix)


def test_schedule_receipt_checks_endpoint_rates_and_contract(tmp_path, monkeypatch):
    source, whole, resumed, _, history, _, payloads, _ = _fixture(tmp_path, monkeypatch)
    contract = [{'name': 'joint', 'schedule': {'peak_lr': .0003, 'warmup_start_lr': .0003,
                 'warmup_epochs': 0, 'hold_through_epoch': 1, 'total_epochs': 2, 'final_lr': .00003}}]
    source['optimizer_schedule_contract'] = contract
    for run in (whole, resumed):
        payloads[run / 'checkpoints/latest_model.pt']['optimizer_schedule_contract'] = copy.deepcopy(contract)
        rows = [dict(row, **{'learning_rates.joint': .00003}) for row in history]
        rows.extend(dict(rows[-1], epoch=epoch) for epoch in (3, 4))
        _rows(run / 'metrics/history.csv', list(rows[0]), rows)
    result = verifier._check_schedule(source, whole, resumed)
    assert result['optimizer_schedule_contract_unchanged']
    assert result['appended_learning_rates'][0]['saved_schedule_total_epochs'] == 2
    assert [row['resumed'] for row in result['appended_learning_rates'][0]['appended_epochs']] == [.00003] * 2
    path = resumed / 'metrics/history.csv'
    rows = verifier._read_rows(path)
    rows[-1]['learning_rates.joint'] = '.00004'
    _rows(path, list(rows[0]), rows)
    with pytest.raises(AssertionError, match='learning rate differs'):
        verifier._check_schedule(source, whole, resumed)


def test_interruption_occurs_after_checkpoint_without_changing_stop(monkeypatch, tmp_path):
    from honf_runtime import unified_training as runtime

    monkeypatch.setattr(sys, 'argv', sys.argv.copy())
    events = []
    monkeypatch.setattr(runtime, '_publish_csv_checkpoint', lambda layout, payload: events.append('published'))
    monkeypatch.setattr(runtime, 'read_training_history', lambda path: [{'epoch': 3}])
    monkeypatch.setattr(runtime, 'capture_rng_state', lambda: 'rng')
    monkeypatch.setattr(runtime, 'restore_rng_state', lambda rng: events.append(('rng', rng)))
    monkeypatch.setattr(runtime, '_render_loss_curves', lambda *args, **kwargs: events.append('curves'))
    monkeypatch.setattr(verifier.os, '_exit', lambda code: (_ for _ in ()).throw(SystemExit(code)))
    definitions = tmp_path / 'definitions.json'
    definitions.write_text(json.dumps({'terms': {'native': {}}}))
    layout = SimpleNamespace(
        read_path=lambda name: definitions if name.endswith('metric_definitions.json') else tmp_path / 'history.csv',
        write_path=lambda name: tmp_path / name)
    payload = {'epoch': 3, 'experiment_identity': {'selection_policy': {'field_metric': 'field_score'},
                                                  'provider_identity': {}}}
    def launch(*args, **kwargs):
        assert sys.argv[sys.argv.index('--stop-after') + 1] == '4'
        runtime._publish_csv_checkpoint(layout, payload)
    monkeypatch.setattr(verifier.runpy, 'run_path', launch)
    with pytest.raises(SystemExit) as exit_info:
        verifier._interrupt_worker(tmp_path, 3, 4, 'cpu')
    assert exit_info.value.code == 73
    assert events == ['published', 'curves', ('rng', 'rng')]
