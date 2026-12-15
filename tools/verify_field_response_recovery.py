#!/usr/bin/env python3
"""Verify a field-response child across a real fresh-process restart.

Each invocation consumes four new epochs: two uninterrupted, and one followed
by one after a checkpoint and fresh-process reload. The saved schedule is not
changed. Numerical comparisons use the existing R17-4 decoder criteria; the
receipt reports actual discrepancies and does not claim bitwise CUDA replay.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import runpy
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
for directory in (PROJECT / 'src', PROJECT / 'Case_ThermalChannel/src', PROJECT / 'tools'):
    sys.path.insert(0, str(directory))

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.coupled_initialization import _same
from honf_runtime.training_output import _field_response_history_intervals
from verify_native_schedule_recovery import _check_schedule, _read_rows, _run
from verify_coupled_native_recovery import _reverse_keys

_ATOL, _RTOL = 1e-7, 1e-5
_EXACT = ('epoch', 'current_epoch', 'rng_state', 'sampler_state', 'provider_training_state',
          'optimizer_group_names', 'optimizer_schedule_contract', 'committed_validation_rows', 'branch_parent')
_BOOTSTRAP = ('epoch', 'model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
              'provider_training_state', 'optimizer_group_names', 'optimizer_schedule_contract')
_VOLATILE = {'train_seconds'}
_ROUTING_WORK_PARTS = ('query_unique_union_raw_score_pairs_', 'query_anchor_member_pairs_',
    'query_anchor_coalesced_value_pairs_', 'query_anchor_value_reduction_pairs_', 'query_relative_value_pairs_',
    'mediated_conditioned_positive_ME_edges', 'mediated_expanded_ME_edge_rows',
    'mediated_source_prefix_sort_entries', 'mediated_E_prefix_sort_entries')


def _checkpoint(run):
    return load_trusted_checkpoint(run / 'checkpoints/latest_model.pt', map_location='cpu')


def _pause_worker(run, epoch, target, device):
    """Return normally after a saved off-cadence epoch, without extra validation."""
    import honf_runtime.unified_training as runtime

    original = runtime.TrainingEngine.fit
    def fit_without_extra_review(self, *args, **kwargs):
        kwargs['review_terminal_epoch'] = False
        return original(self, *args, **kwargs)
    runtime.TrainingEngine.fit = fit_without_extra_review
    launcher = PROJECT / 'tools/relation_anchored_train.py'
    sys.argv = [str(launcher), 'fit', '--recipe', str(run / 'configs/resolved_config.json'),
                '--output', str(run), '--resume', 'latest', '--stop-after', str(epoch), '--device', device]
    try:
        runpy.run_path(str(launcher), run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
    payload = _checkpoint(run)
    if payload['epoch'] != epoch or payload['sampler_state']['next_epoch'] != epoch + 1:
        raise AssertionError('The normal pause did not publish the completed epoch state.')
    receipt = {'status': 'paused_after_normal_segment_exit', 'completed_epoch': epoch,
               'declared_recovery_target_epoch': target,
               'review': 'Scheduled reviews and clean stops remain enabled; off-cadence terminal review omitted.'}
    (run / 'logs/recovery_pause.json').write_text(json.dumps(receipt, indent=2) + '\n')


def _restore_worker(run, recipe_file, destination, device, *, checkpoint_path=None):
    """Rebuild named optimizer and next native/auxiliary observations in a fresh process."""
    from relation_anchored_train import build, engine_for
    from honf_runtime.state_response import scheduled_native_pairs
    from honf_runtime.unified_training import SamplingKey, _cpu_tree, capture_rng_state, named_optimizer_state, restore_rng_state
    from channelthermal.training.thermal_field_response import sample_thermal_field_observations

    checkpoint = (load_trusted_checkpoint(checkpoint_path, map_location='cpu')
                  if checkpoint_path is not None else _checkpoint(run))
    recipe = json.loads(recipe_file.read_text())
    if recipe != checkpoint['experiment_identity']['recipe']:
        raise AssertionError('Reloaded configuration changed scientific content.')
    recipe = checkpoint['experiment_identity']['recipe']
    model, provider = build(recipe, device=device, resume_payload=checkpoint)
    engine = engine_for(recipe, device=device, execution_horizon=checkpoint['experiment_identity']['engine_config']['total_epochs'])
    provider._round6_sampling_epoch_limit = engine.config.total_epochs
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    provider.load_training_state_dict(checkpoint['provider_training_state'])
    optimizer, _ = engine._make_optimizer(model, provider, checkpoint['arm'], checkpoint['epoch'] + 1,
                                           checkpoint['optimizer_state_by_name'])
    if not _same(_cpu_tree(model.state_dict()), checkpoint['model_state_dict']):
        raise AssertionError('The saved model did not restore exactly.')
    if not _same(named_optimizer_state(model, optimizer), checkpoint['optimizer_state_by_name']):
        raise AssertionError('The named optimizer moments or clocks did not restore exactly.')
    if not _same(provider.training_state_dict(), checkpoint['provider_training_state']):
        raise AssertionError('The saved provider and calibration state did not restore exactly.')
    restore_rng_state(checkpoint['rng_state'], device=device)
    selected_stream = 'torch_cuda_selected' in checkpoint['rng_state']
    restored_rng = capture_rng_state(device=device) if selected_stream else capture_rng_state()
    rng_keys = ('python', 'numpy', 'torch_cpu')
    if torch.device(device).type == 'cuda':
        rng_keys += ('torch_cuda_selected',) if selected_stream else ('torch_cuda',)
    for key in rng_keys:
        if not _same(restored_rng[key], checkpoint['rng_state'][key]):
            raise AssertionError(f'The saved {key} RNG did not restore exactly.')
    epoch = checkpoint['sampler_state']['next_epoch']
    cases, dataset_id = engine.epoch_case_order(provider, epoch)
    arm = recipe['training'].get('sampling_arm', checkpoint['arm'])
    key = SamplingKey(provider.seed, epoch, 0, 0, 'joint', arm,
                      sampling_version=SamplingKey.CASE_EPOCH_VERSION, dataset_id=dataset_id)
    batch = provider.make_batch(tuple(cases[:1]), key)
    native = dataclasses.asdict(batch.receivers)
    spec = recipe['thermal_field_response']
    count = {150: 3, 600: 12}[len(provider.training_case_ids)]
    pairs = scheduled_native_pairs(provider.field_response_pairs, epoch, count, int(spec.get('pair_seed', 0)))
    pair = pairs[0]
    digest = hashlib.blake2b(f"{int(spec.get('pair_seed', 0))}:{epoch}:{pair[0]}:{pair[1]}".encode(), digest_size=8).digest()
    with h5py.File(provider.data_path, 'r') as data:
        groups = [data['cases'][case] for case in pair]
        config = json.loads(groups[0]['case_config_json'][()])
        observation = sample_thermal_field_observations(groups,
            (config['domain']['lx'], config['domain']['ly']), seed=int.from_bytes(digest, 'little'))
    torch.save({'next_epoch': epoch, 'case_order': tuple(cases), 'dataset_id': dataset_id,
                'native_receivers': native, 'response_pairs': pairs,
                'response_observation': dataclasses.asdict(observation)}, destination)


def _check_interrupted_draws(snapshot_path, reconstruction_path, checkpoint):
    """Check the restored next draws against a fresh reconstruction of that checkpoint."""
    snapshots = [torch.load(path, map_location='cpu', weights_only=False)
                 for path in (snapshot_path, reconstruction_path)]
    epoch = checkpoint['epoch']
    if (checkpoint['sampler_state']['next_epoch'] != epoch + 1
            or any(item['next_epoch'] != epoch + 1 for item in snapshots)):
        raise AssertionError('The restored next draws do not follow the interrupted checkpoint.')
    if not _same(snapshots[0], snapshots[1]):
        raise AssertionError('Restored next native or response draws differ from the checkpoint reconstruction.')


def _compare_selector(first, second):
    first, second = float(first), float(second)
    if not math.isfinite(first) or not math.isfinite(second):
        raise AssertionError('Native validation selectors must be finite.')
    return {'uninterrupted': first, 'resumed': second, 'absolute_difference': abs(first - second),
            'within_tolerance': math.isclose(first, second, rel_tol=_RTOL, abs_tol=_ATOL)}


def _tensor_summary(left, right, name):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise AssertionError(f'Tensor shape or dtype changed for {name}.')
    if not left.is_floating_point():
        if not torch.equal(left, right):
            raise AssertionError(f'Discrete tensor differs for {name}.')
        return None
    if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
        raise AssertionError(f'Nonfinite tensor in {name}.')
    difference = (left.double() - right.double()).abs()
    if not difference.numel():
        return None
    failed = ~torch.isclose(left, right, atol=_ATOL, rtol=_RTOL)
    denominator = torch.linalg.vector_norm(left.double()).item()
    return {'name': name, 'max_absolute': float(difference.max()),
            'relative_l2': float(torch.linalg.vector_norm(difference)) / max(denominator, 1e-300),
            'failed_elements': int(failed.sum()), 'different_elements': int((difference != 0).sum())}


def _compare_floating_state(left, right):
    records = []
    for name in left['model_state_dict']:
        summary = _tensor_summary(left['model_state_dict'][name], right['model_state_dict'][name], 'model.' + name)
        if summary is not None:
            records.append(summary)
    left_optimizer, right_optimizer = left['optimizer_state_by_name'], right['optimizer_state_by_name']
    if left_optimizer['groups'] != right_optimizer['groups'] or left_optimizer['state_by_name'].keys() != right_optimizer['state_by_name'].keys():
        raise AssertionError('Named optimizer groups or state keys differ.')
    for name, left_state in left_optimizer['state_by_name'].items():
        right_state = right_optimizer['state_by_name'][name]
        if left_state.keys() != right_state.keys():
            raise AssertionError('Optimizer state fields differ.')
        for key, value in left_state.items():
            other = right_state[key]
            if key == 'step':
                if not _same(value, other):
                    raise AssertionError(f'Optimizer clock differs for {name}.')
            elif torch.is_tensor(value):
                summary = _tensor_summary(value, other, f'optimizer.{name}.{key}')
                if summary is not None:
                    records.append(summary)
            elif not _same(value, other):
                raise AssertionError(f'Optimizer state differs for {name}.{key}.')
    return records


def _compare_rows(first, second, *, source_epoch, exclude=()):
    if len(first) != len(second):
        raise AssertionError('Recorded row counts differ.')
    failures, work_differences = [], []
    for left, right in zip(first, second):
        if list(left) != list(right):
            raise AssertionError('Recorded column order differs.')
        epoch = int(left['epoch'])
        for column in left:
            if column in exclude:
                continue
            one, two = left[column], right[column]
            if one == two:
                continue
            if epoch <= source_epoch:
                raise AssertionError(f'Inherited {column} differs at epoch {epoch}.')
            try:
                first_value, second_value = float(one), float(two)
            except (ValueError, TypeError):
                raise AssertionError(f'Discrete record differs at epoch {epoch}: {column}') from None
            if not math.isfinite(first_value) or not math.isfinite(second_value):
                raise AssertionError(f'Nonfinite record at epoch {epoch}: {column}')
            if column.startswith('work_counts.') and any(part in column for part in _ROUTING_WORK_PARTS):
                work_differences.append({'epoch': epoch, 'column': column, 'uninterrupted': one, 'resumed': two})
            elif (column.startswith('work_counts.') and column not in
                  ('work_counts.field_response_difference_raw', 'work_counts.gradient_norm')):
                raise AssertionError(f'Structural work count differs at epoch {epoch}: {column}')
            elif not math.isclose(first_value, second_value, rel_tol=_RTOL, abs_tol=_ATOL):
                failures.append({'epoch': epoch, 'column': column, 'uninterrupted': one, 'resumed': two})
    return failures, work_differences


def _verify_bootstrap(source, source_run, runs):
    original_history = (source_run / 'metrics/history.csv').read_bytes()
    original_validation = (source_run / 'metrics/validation.csv').read_bytes()
    original_definitions = (source_run / 'configs/metric_definitions.json').read_bytes()
    source_rows = _read_rows(source_run / 'metrics/history.csv')
    for run in runs:
        child = _checkpoint(run)
        for key in _BOOTSTRAP:
            if not _same(source[key], child[key]):
                raise AssertionError(f'Bootstrap changed source {key}.')
        if ((run / 'metrics/inherited_history_original.csv').read_bytes() != original_history
                or (run / 'metrics/validation.csv').read_bytes() != original_validation
                or (run / 'metrics/inherited_recording_definitions.json').read_bytes() != original_definitions):
            raise AssertionError('Source history, validation or recording definitions were not copied exactly.')
        current_rows = _read_rows(run / 'metrics/history.csv')
        if len(current_rows) != len(source_rows):
            raise AssertionError('Inherited history row count differs.')
        for old, new in zip(source_rows, current_rows):
            if any(new.get(name) != value for name, value in old.items()):
                raise AssertionError('An inherited history cell changed.')
            if any(value for name, value in new.items() if name not in old):
                raise AssertionError('New diagnostic columns must be blank in inherited rows.')
        receipt = json.loads((run / 'metrics/field_response_branch.json').read_text())
        if receipt != child['branch_parent']:
            raise AssertionError('Child branch receipt differs from the checkpoint.')
        intervals = _field_response_history_intervals(receipt, run / 'metrics')
        if intervals[-1]['start_epoch'] != source['epoch'] + 1:
            raise AssertionError('The child objective interval starts at the wrong boundary.')
        best = load_trusted_checkpoint(run / 'checkpoints/best_by_field_mse_model.pt', map_location='cpu')
        if (best['epoch'] != source['epoch'] or best['best_field_score'] != receipt['selector']['boundary_score']
                or not _same(best['model_state_dict'], source['model_state_dict'])):
            raise AssertionError('The child selector was not initialized from the exact source boundary.')
    return original_history, original_validation, original_definitions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path)
    parser.add_argument('--difference-multiplier', type=float, choices=(0., 1.))
    parser.add_argument('--query-tile-size', type=int)
    parser.add_argument('--total-epochs', type=int)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--restore-worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--restore-checkpoint', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--saved-recipe', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--interrupt-after-epoch', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--interrupt-target-epoch', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.restore_worker:
        _restore_worker(args.output_root, args.saved_recipe, args.restore_worker, args.device,
                        checkpoint_path=args.restore_checkpoint)
        return 0
    if args.interrupt_after_epoch is not None:
        if args.interrupt_target_epoch is None or args.interrupt_after_epoch >= args.interrupt_target_epoch:
            parser.error('The pause must precede the intended target epoch.')
        _pause_worker(args.output_root, args.interrupt_after_epoch, args.interrupt_target_epoch, args.device)
        return 0
    if args.source is None or args.storage_root is None or args.difference_multiplier is None or args.total_epochs is None:
        parser.error('--source, --storage-root, --difference-multiplier and --total-epochs are required')
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    epoch = source['epoch']
    if type(epoch) is not int or args.total_epochs < epoch + 2:
        raise ValueError('The child horizon must allow two new epochs.')
    source_run = source_path.parent.parent
    root = args.output_root.expanduser().resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError('Use a new empty recovery directory; existing evidence is protected.')
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    whole, resumed = root / 'Uninterrupted_Field_Response_Recovery', root / 'Resumed_Field_Response_Recovery'
    name = 'Retained_Field_Response_Recovery' if args.difference_multiplier == 1 else 'State_Consolidation_Recovery'
    initializer = PROJECT / 'tools/field_response_child.py'
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        command = [sys.executable, initializer, '--source', source_path, '--output', run, '--name', name,
                   '--storage-root', args.storage_root, '--difference-multiplier', args.difference_multiplier,
                   '--total-epochs', args.total_epochs, '--no-formal-alias']
        if args.query_tile_size is not None:
            command.extend(('--query-tile-size', args.query_tile_size))
        _run(command, root / f'{label}_initialize.log', env)
    originals = _verify_bootstrap(source, source_run, (whole, resumed))
    launcher = PROJECT / 'tools/relation_anchored_train.py'
    def fit(run, recipe):
        return [sys.executable, launcher, 'fit', '--recipe', recipe, '--output', run,
                '--resume', 'latest', '--stop-after', epoch + 2, '--device', args.device]
    _run(fit(whole, whole / 'configs/resolved_config.json'), root / 'uninterrupted.log', env)
    _run([sys.executable, Path(__file__).resolve(), '--output-root', resumed,
          '--interrupt-after-epoch', epoch + 1, '--interrupt-target-epoch', epoch + 2, '--device', args.device],
         root / 'first_epoch.log', env)
    first = root / 'first_new_epoch_model.pt'
    shutil.copyfile(resumed / 'checkpoints/latest_model.pt', first)
    saved = json.loads((resumed / 'configs/resolved_config.json').read_text())
    reordered = root / 'reordered_saved_config.json'
    reordered.write_text(json.dumps(_reverse_keys(saved), indent=2) + '\n')
    _run([sys.executable, Path(__file__).resolve(), '--output-root', resumed, '--saved-recipe', reordered,
          '--restore-worker', root / 'interrupted_restoration.pt', '--device', args.device],
         root / 'interrupted_restore.log', env)
    _run([sys.executable, Path(__file__).resolve(), '--output-root', resumed, '--saved-recipe', reordered,
          '--restore-worker', root / 'interrupted_reconstructed_draws.pt', '--restore-checkpoint', first,
          '--device', args.device], root / 'interrupted_reconstruction.log', env)
    interrupted = load_trusted_checkpoint(first, map_location='cpu')
    _check_interrupted_draws(root / 'interrupted_restoration.pt', root / 'interrupted_reconstructed_draws.pt',
                             interrupted)
    _run(fit(resumed, reordered), root / 'resumed.log', env)
    left, right = _checkpoint(whole), _checkpoint(resumed)
    for key in _EXACT:
        if not _same(left.get(key), right.get(key)):
            raise AssertionError(f'Fresh-process continuation changed discrete recovery state: {key}.')
    if not _same(left['experiment_identity'], right['experiment_identity']):
        raise AssertionError('The resumed scientific identity changed.')
    if left['epoch'] != epoch + 2 or left['sampler_state']['next_epoch'] != epoch + 3:
        raise AssertionError('Both children must complete exactly two new epochs.')
    selector = _compare_selector(left['best_field_score'], right['best_field_score'])
    definitions = [json.loads((run / 'configs/metric_definitions.json').read_text()) for run in (whole, resumed)]
    if definitions[0] != definitions[1] or len(definitions[0]['training_loss_order']) != 11:
        raise AssertionError('Ordered eleven-component recording definitions differ.')
    for run in (whole, resumed):
        for suffix in ('png', 'pdf'):
            if not (run / f'plots/training/loss_curves.{suffix}').is_file():
                raise AssertionError('The run is missing its training curves.')
    records = _compare_floating_state(left, right)
    history_failures, work_differences = _compare_rows(_read_rows(whole / 'metrics/history.csv'),
        _read_rows(resumed / 'metrics/history.csv'), source_epoch=epoch, exclude=_VOLATILE)
    validation_failures, _ = _compare_rows(_read_rows(whole / 'metrics/validation.csv'),
        _read_rows(resumed / 'metrics/validation.csv'), source_epoch=epoch)
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, Path(__file__).resolve(), '--output-root', run,
              '--saved-recipe', run / 'configs/resolved_config.json', '--restore-worker', root / f'{label}_next_draws.pt',
              '--device', args.device], root / f'{label}_next_draws.log', env)
    draws = [torch.load(root / f'{label}_next_draws.pt', map_location='cpu', weights_only=False)
             for label in ('uninterrupted', 'resumed')]
    if not _same(draws[0], draws[1]):
        raise AssertionError('Next native case order, receiver observations, response pairs or physical measures differ.')
    for path, original in zip((source_run / 'metrics/history.csv', source_run / 'metrics/validation.csv',
                                source_run / 'configs/metric_definitions.json'), originals):
        if path.read_bytes() != original:
            raise AssertionError('A source history or definition changed during verification.')
    if not _same(source, load_trusted_checkpoint(source_path, map_location='cpu')):
        raise AssertionError('The source checkpoint changed during verification.')
    bad_tensors = [item for item in records if item['failed_elements']]
    model_numerator = sum(float((left['model_state_dict'][name].double() - value.double()).square().sum())
                          for name, value in right['model_state_dict'].items() if value.is_floating_point())
    model_denominator = sum(float(value.double().square().sum())
                            for value in left['model_state_dict'].values() if value.is_floating_point())
    model_relative_l2 = math.sqrt(model_numerator / max(model_denominator, 1e-300))
    receipt = {'source': str(source_path), 'source_epoch': epoch, 'completed_epoch': epoch + 2,
        'difference_contribution_multiplier': args.difference_multiplier, 'query_tile_size': args.query_tile_size,
        'charged_training_epochs': 4, 'bootstrap_and_fresh_process_restoration_exact': True,
        'source_checkpoint_and_original_recordings_unchanged': True,
        'restored_next_draws_match_interrupted_checkpoint_reconstruction': True,
        'post_completion_next_draws_match_between_trajectories': True,
        'draw_comparison_scope': ('The restored next draws were reconstructed from the interrupted checkpoint. '
            'The uninterrupted state at that boundary was not retained; the two trajectories were compared '
            'for their next draws after both completed.'),
        'ordered_loss_and_column_definitions_equal': True, 'reordered_saved_configuration_reloaded': True,
        'pause': 'Normal process exit after a committed epoch; the off-cadence terminal review was omitted while scheduled reviews remained enabled.',

        'numerical_criteria': {'rtol': _RTOL, 'atol': _ATOL, 'basis': 'R17-4 predeclared decoder parameter and moment criteria'},
        'model_global_relative_l2': model_relative_l2,
        'native_validation_selector': selector,
        'tensor_discrepancies': records, 'failed_tensor_count': len(bad_tensors),
        'history_tolerance_failures': history_failures, 'validation_tolerance_failures': validation_failures,
        'work_count_differences': work_differences, 'excluded_process_dependent_columns': sorted(_VOLATILE),
        'status': ('passed' if not (bad_tensors or history_failures or validation_failures
                                    or not selector['within_tolerance']) else 'numerical tolerance miss')}
    receipt.update(_check_schedule(source, whole, resumed))
    receipt_path = root / 'recovery_receipt.json'
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'receipt': str(receipt_path), 'status': receipt['status'],
        'charged_training_epochs': 4, 'bootstrap_and_fresh_process_restoration_exact': True,
        'restored_next_draws_match_interrupted_checkpoint_reconstruction': True,
        'post_completion_next_draws_match_between_trajectories': True,
        'model_global_relative_l2': model_relative_l2, 'failed_tensor_count': len(bad_tensors),
        'native_validation_selector_within_tolerance': selector['within_tolerance'],
        'history_tolerance_failure_count': len(history_failures),
        'validation_tolerance_failure_count': len(validation_failures),
        'work_count_difference_count': len(work_differences)}, indent=2))
    if receipt['status'] != 'passed':
        raise AssertionError('A numerical criterion missed; see the complete recovery receipt.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
