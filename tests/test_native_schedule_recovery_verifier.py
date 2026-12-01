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
                   'training_total_order': ['native']}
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
    source = {'epoch': 2, 'model_state_dict': {'param': 1},
              'optimizer_state_by_name': {'state_by_name': {'param': 2}},
              'rng_state': {'seed': 3}, 'sampler_state': {'next_epoch': 3},
              'provider_training_state': {'counts': 4}, 'best_field_score': .5,
              'best_response_guarded_score': float('inf'), 'optimizer_group_names': ['joint'],
              'optimizer_schedule_contract': {'horizon': 4},
              'experiment_identity': {'selection_policy': {'field_metric': 'field_score'}},
              '_source_run': source_dir}
    boot = copy.deepcopy(source)
    boot['best_field_score'] = .75
    del boot['_source_run']
    payloads = {}
    for run in (whole, resumed):
        for relative, content in prefix.items():
            target = run / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (run / 'configs').mkdir()
        (run / 'configs/metric_definitions.json').write_text(json.dumps(definitions))
        (run / 'metrics/inherited_recording_definitions.json').write_text(json.dumps(definitions))
        (run / 'metrics/native_reader_branch.json').write_text('{}')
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
    first.update(epoch=3, sampler_state={'next_epoch': 4})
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


def test_final_comparison_checks_state_order_values_and_committed_prefix(tmp_path, monkeypatch):
    source, whole, resumed, prefix, history, definitions, payloads, first = _fixture(tmp_path, monkeypatch)
    for run in (whole, resumed):
        final = copy.deepcopy(payloads[run / 'checkpoints/latest_model.pt'])
        final.update(epoch=4, sampler_state={'next_epoch': 5})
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
