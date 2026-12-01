#!/usr/bin/env python3
"""Verify a public native-schedule child across a fresh-process resume.

Two independent children use the same literal parent and policy. One advances
by two epochs in one process; the other advances by one epoch in each of two
processes. This runs four training epochs and must be included in the user's
technical allocation. The scientific horizon and schedule are not shortened.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for directory in (PROJECT / 'src', PROJECT / 'Case_ThermalChannel/src', PROJECT / 'Case_WindFarm/src'):
    sys.path.insert(0, str(directory))

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.coupled_initialization import _same
from verify_coupled_native_recovery import _reverse_keys, _sample_worker


_STATE_KEYS = ('epoch', 'model_state_dict', 'optimizer_state_by_name', 'rng_state',
               'sampler_state', 'provider_training_state', 'best_field_score',
               'best_response_guarded_score', 'optimizer_group_names', 'optimizer_schedule_contract')
_BOOTSTRAP_KEYS = ('epoch', 'model_state_dict', 'optimizer_state_by_name', 'rng_state',
                   'sampler_state', 'provider_training_state', 'optimizer_group_names',
                   'optimizer_schedule_contract')
_VOLATILE_COLUMNS = {'train_seconds', 'work_counts.coupled_plan_build_seconds',
                     'work_counts.coupled_plan_builds'}


def _read_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _checkpoint(run):
    return load_trusted_checkpoint(run / 'checkpoints/latest_model.pt', map_location='cpu')


def _check_bootstrap(source, runs, parent_prefix):
    """Check inherited state and committed bytes before any child training."""
    selector = source['experiment_identity']['selection_policy']['field_metric']
    matches = [row for row in _read_rows(source['_source_run'] / 'metrics/validation.csv')
               if row['epoch'] == str(source['epoch']) and row['metric'] == f'validation.{selector}'
               and not row['case_id'] and not row['member_id']]
    if len(matches) != 1:
        raise AssertionError('Source must have exactly one aggregate boundary selector value.')
    boundary_score = float(matches[0]['value'])
    for run in runs:
        payload = _checkpoint(run)
        for key in _BOOTSTRAP_KEYS:
            if not _same(source[key], payload[key]):
                raise AssertionError(f'Bootstrap changed source {key}.')
        for relative, expected in parent_prefix.items():
            actual = run / relative
            if actual.read_bytes() != expected:
                raise AssertionError(f'Bootstrap did not copy {relative} verbatim.')
            if os.path.samefile(actual, source['_source_run'] / relative):
                raise AssertionError(f'Bootstrap hard-linked writable parent {relative}.')
        best = load_trusted_checkpoint(run / 'checkpoints/best_by_field_mse_model.pt', map_location='cpu')
        if (payload['best_field_score'] != boundary_score or best['best_field_score'] != boundary_score
                or best['epoch'] != source['epoch']
                or not _same(best['model_state_dict'], source['model_state_dict'])):
            raise AssertionError('The child best alias and selector must describe the boundary checkpoint.')
        historical = json.loads((run / 'metrics/inherited_recording_definitions.json').read_text())
        original = json.loads((source['_source_run'] / 'configs/metric_definitions.json').read_text())
        if historical != original:
            raise AssertionError('The inherited recording definitions differ from the source.')
        if not (run / 'metrics/native_reader_branch.json').is_file():
            raise AssertionError('The branch receipt is missing.')
    first, second = (_checkpoint(run) for run in runs)
    for key in (*_STATE_KEYS, 'experiment_identity'):
        if not _same(first[key], second[key]):
            raise AssertionError(f'The independently initialized children differ in {key}.')


def _check_runs(source_epoch, whole, resumed, first_checkpoint, parent_prefix):
    left, right = _checkpoint(whole), _checkpoint(resumed)
    first = load_trusted_checkpoint(first_checkpoint, map_location='cpu')
    if first['epoch'] != source_epoch + 1 or first['sampler_state']['next_epoch'] != source_epoch + 2:
        raise AssertionError('The interrupted process must save its first complete new epoch.')
    if not first['optimizer_state_by_name']['state_by_name']:
        raise AssertionError('The intermediate checkpoint has no optimizer moments.')
    for key in (*_STATE_KEYS, 'experiment_identity'):
        if not _same(left[key], right[key]):
            raise AssertionError(f'Fresh-process continuation changed {key}.')
    if left['epoch'] != source_epoch + 2 or left['sampler_state']['next_epoch'] != source_epoch + 3:
        raise AssertionError('The two children did not finish the intended two new epochs.')
    definitions = [json.loads((run / 'configs/metric_definitions.json').read_text())
                   for run in (whole, resumed)]
    if definitions[0] != definitions[1]:
        raise AssertionError('Saved recording definitions or loss accumulation orders differ.')
    definitions = definitions[0]
    if not definitions['training_loss_order'] or not definitions['training_total_order']:
        raise AssertionError('Missing explicit saved loss accumulation order.')
    histories = [_read_rows(run / 'metrics/history.csv') for run in (whole, resumed)]
    expected_epochs = [str(epoch) for epoch in range(1, source_epoch + 3)]
    for run, history in zip((whole, resumed), histories):
        if [row['epoch'] for row in history] != expected_epochs:
            raise AssertionError('History does not contain the complete committed prefix and two new epochs.')
        if any(list(row) != definitions['training_columns'] for row in history):
            raise AssertionError('CSV columns do not match the saved ordered definitions.')
        for relative, prefix in parent_prefix.items():
            if not (run / relative).read_bytes().startswith(prefix):
                raise AssertionError(f'Committed source prefix changed in {relative}.')
    for left_row, right_row in zip(*histories):
        for column in definitions['training_columns']:
            if column not in _VOLATILE_COLUMNS and left_row[column] != right_row[column]:
                raise AssertionError(f'Recorded {column} differs at epoch {left_row["epoch"]}.')
    if _read_rows(whole / 'metrics/validation.csv') != _read_rows(resumed / 'metrics/validation.csv'):
        raise AssertionError('Validation and selector rows differ after continuation.')
    for run in (whole, resumed):
        for extension in ('png', 'pdf'):
            if not list((run / 'plots/training').glob(f'loss_curves*.{extension}')):
                raise AssertionError(f'Missing {extension} training curves in {run}.')
    return {'source_epoch': source_epoch, 'completed_epoch': source_epoch + 2,
            'new_training_epochs_per_child': 2, 'charged_training_epochs': 4,
            'checkpoint_state_equal': list(_STATE_KEYS), 'identity_and_normalization_equal': True,
            'committed_source_prefix_unchanged': True, 'ordered_recording_and_losses_equal': True,
            'validation_and_selector_equal': True,
            'excluded_process_dependent_columns': sorted(_VOLATILE_COLUMNS)}


def _run(command, log, env, *, expected=0):
    with log.open('w', encoding='utf-8') as stream:
        result = subprocess.run(list(map(str, command)), cwd=PROJECT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode != expected:
        raise RuntimeError(f'Process exited {result.returncode}, expected {expected}; see {log}.')


def _interrupt_worker(run, epoch, stop, device):
    """Exit after a normal checkpoint, without forcing an extra validation."""
    import honf_runtime.unified_training as runtime

    publish = runtime._publish_csv_checkpoint

    def publish_and_interrupt(layout, payload):
        publish(layout, payload)
        if payload['epoch'] != epoch:
            return
        history_path = layout.read_path('history.csv')
        history = runtime.read_training_history(history_path)
        definitions = json.loads(layout.read_path('configs/metric_definitions.json').read_text())
        identity = payload['experiment_identity']
        rng = runtime.capture_rng_state()
        try:
            runtime._render_loss_curves(history, layout.write_path('loss_curves.png').parent,
                identity['selection_policy']['field_metric'], loss_metadata=definitions['terms'],
                provider_identity=identity['provider_identity'], metadata_output=history_path.parent,
                separate_totals=True)
        finally:
            runtime.restore_rng_state(rng)
        print(f'Intentional exit after normal epoch {epoch} checkpoint and pause curves.', flush=True)
        sys.stderr.flush()
        os._exit(73)

    runtime._publish_csv_checkpoint = publish_and_interrupt
    launcher = PROJECT / 'tools/relation_anchored_train.py'
    sys.argv = [str(launcher), 'fit', '--recipe', str(run / 'configs/resolved_config.json'),
                '--output', str(run), '--resume', 'latest', '--stop-after', str(stop), '--device', device]
    runpy.run_path(str(launcher), run_name='__main__')
    raise AssertionError('Expected checkpoint publication and intentional interruption did not occur.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path)
    parser.add_argument('--reader-policy', choices=('sampled_equal_probability', 'dual'))
    parser.add_argument('--total-epochs', type=int, default=2000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--sample-worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--inference-worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--interrupt-after-epoch', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--interrupt-target-epoch', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.sample_worker:
        _sample_worker(args.output_root, args.sample_worker)
        return 0
    if args.inference_worker:
        from thermal_state_response_evaluate import restore_model
        run = args.output_root.expanduser().resolve(strict=True)
        recipe = json.loads((run / 'configs/resolved_config.json').read_text())
        model, provider, payload, path = restore_model(recipe, run, 'latest', 'cpu')
        result = {'consumer': 'thermal_state_response_evaluate.restore_model',
                  'checkpoint': str(path), 'epoch': payload['epoch'],
                  'model_restored': model is not None, 'provider_restored': provider is not None}
        args.inference_worker.write_text(json.dumps(result, indent=2) + '\n')
        return 0
    if args.interrupt_after_epoch is not None:
        if args.interrupt_target_epoch is None or args.interrupt_after_epoch >= args.interrupt_target_epoch:
            parser.error('The interruption must precede its actual target epoch.')
        _interrupt_worker(args.output_root, args.interrupt_after_epoch, args.interrupt_target_epoch, args.device)
        return 0
    if args.source is None or args.reader_policy is None or args.storage_root is None:
        parser.error('--source, --storage-root and --reader-policy are required')
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    epoch = source['epoch']
    if not isinstance(epoch, int) or epoch < 1 or args.total_epochs < epoch + 2:
        raise ValueError('The source and scientific horizon must allow two subsequent epochs.')
    source['_source_run'] = source_path.parent.parent
    parent_paths = ('metrics/history.csv', 'metrics/validation.csv')
    parent_prefix = {relative: (source['_source_run'] / relative).read_bytes() for relative in parent_paths}
    root = args.output_root.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new empty recovery directory; existing evidence is protected.')
    root.mkdir(parents=True, exist_ok=True)
    storage_root = args.storage_root.expanduser().resolve(strict=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    whole, resumed = root / 'Uninterrupted_Native_Recovery', root / 'Resumed_Native_Recovery'
    name = ('Sampled' if args.reader_policy == 'sampled_equal_probability' else 'Paired') + '_Native_Recovery'
    initializer = PROJECT / 'tools/native_schedule_child.py'
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, initializer, '--source', source_path, '--output', run,
              '--name', name, '--storage-root', storage_root, '--reader-policy', args.reader_policy,
              '--total-epochs', args.total_epochs], root / f'{label}_initialize.log', env)
    _check_bootstrap(source, (whole, resumed), parent_prefix)
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, Path(__file__).resolve(), '--output-root', run, '--inference-worker',
              root / f'{label}_inference_restore.json'], root / f'{label}_inference_restore.log',
             dict(env, CUDA_VISIBLE_DEVICES=''))
    launcher = PROJECT / 'tools/relation_anchored_train.py'
    def fit(run, stop, recipe):
        return [sys.executable, launcher, 'fit', '--recipe', recipe, '--output', run,
                '--resume', 'latest', '--stop-after', str(stop), '--device', args.device]
    _run(fit(whole, epoch + 2, whole / 'configs/resolved_config.json'), root / 'uninterrupted.log', env)
    _run([sys.executable, Path(__file__).resolve(), '--output-root', resumed,
          '--interrupt-after-epoch', epoch + 1, '--interrupt-target-epoch', epoch + 2,
          '--device', args.device], root / 'first_epoch.log', env, expected=73)
    first = root / 'first_new_epoch_model.pt'
    shutil.copyfile(resumed / 'checkpoints/latest_model.pt', first)
    saved = json.loads((resumed / 'configs/resolved_config.json').read_text())
    reordered = root / 'reordered_saved_config.json'
    reordered.write_text(json.dumps(_reverse_keys(saved), indent=2) + '\n')
    _run(fit(resumed, epoch + 2, reordered), root / 'resumed.log', env)
    receipt = _check_runs(epoch, whole, resumed, first, parent_prefix)
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        destination = root / f'{label}_next_draws.json'
        _run([sys.executable, Path(__file__).resolve(), '--output-root', run,
              '--sample-worker', destination], root / f'{label}_next_draws.log',
             dict(env, CUDA_VISIBLE_DEVICES=''))
    draws = [json.loads((root / f'{label}_next_draws.json').read_text())
             for label in ('uninterrupted', 'resumed')]
    if draws[0] != draws[1]:
        raise AssertionError('The next native pair, rows or reader draws differ.')
    for relative, original in parent_prefix.items():
        if (source['_source_run'] / relative).read_bytes() != original:
            raise AssertionError(f'Source {relative} changed during verification.')
    current = load_trusted_checkpoint(source_path, map_location='cpu')
    source.pop('_source_run')
    if not _same(source, current):
        raise AssertionError('The source checkpoint changed during verification.')
    receipt.update(reader_policy=args.reader_policy, source=str(source_path),
                   inference_consumer_restored_both_children=True,
                   interruption='Normal checkpoint publication before an unscheduled validation',
                   reordered_saved_config_reloaded=True, next_native_and_reader_draws_equal=True,
                   next_draw_coverage='First eligible pair native and anchor rows, four reader draws',
                   source_checkpoint_and_recordings_unchanged=True)
    (root / 'recovery_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
