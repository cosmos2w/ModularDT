#!/usr/bin/env python3
"""Qualify raw scientific children with four fitted epochs and real restarts.

Two epochs run uninterrupted; the matched lineage exits after its first new
epoch, reloads saved JSON in a fresh process, restores, and appends one epoch.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import runpy
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for directory in ('src', 'tools', 'Case_ThermalChannel/src', 'Case_WindFarm/src'):
    sys.path.insert(0, str(PROJECT / directory))

import torch
import numpy as np

# This applies only to disposable qualification workers. Formal fits continue
# through the ordinary public launcher with their original backend settings.
if os.environ.get('HONF_QUALIFICATION_DETERMINISTIC') == '1':
    torch.use_deterministic_algorithms(True)

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.coupled_initialization import _same
from honf_runtime.parameter_averaging import ParameterAveraging
from honf_runtime.state_response import scheduled_native_pairs
from honf_runtime.unified_training import _cpu_tree, capture_rng_state, named_optimizer_state, restore_rng_state, SamplingKey
from verify_coupled_native_recovery import _reverse_keys
from verify_field_response_recovery import (_ATOL, _RTOL, _checkpoint, _compare_floating_state,
    _compare_rows, _compare_selector, _pause_worker, _restore_worker as _thermal_restore_worker, _tensor_summary)
from verify_native_schedule_recovery import _check_schedule, _read_rows, _run


def _assert_exact_observations(left, right):
    """Compare numeric observations and literal IDs without changing types."""
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0, equal_nan=True)
    elif isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or left.dtype != right.dtype:
            raise AssertionError('Observation array type or dtype changed.')
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, Mapping):
        if not isinstance(right, Mapping) or left.keys() != right.keys():
            raise AssertionError('Observation metadata keys changed.')
        for name in left:
            _assert_exact_observations(left[name], right[name])
    elif isinstance(left, (tuple, list)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError('Observation metadata sequence changed.')
        for first, second in zip(left, right):
            _assert_exact_observations(first, second)
    elif type(left) is not type(right) or left != right:
        raise AssertionError('Observation identity or scalar value changed.')


def _fit_worker(run, recipe, stop, device):
    """Exercise the public CLI and retain its first committed recovery state."""
    import honf_runtime.unified_training as runtime

    first_epoch = _checkpoint(run)['epoch'] + 1
    original = runtime._atomic_torch_save
    def retain_first_state(path, payload):
        original(path, payload)
        if Path(path) == run / 'checkpoints/latest_model.pt' and payload.get('epoch') == first_epoch:
            original(run.parent / f'{run.name}_first_new_epoch_model.pt', payload)
    runtime._atomic_torch_save = retain_first_state
    launcher = PROJECT / 'tools/relation_anchored_train.py'
    sys.argv = [str(launcher), 'fit', '--recipe', str(recipe), '--output', str(run),
        '--resume', 'latest', '--stop-after', str(stop), '--device', device]
    runpy.run_path(str(launcher), run_name='__main__')


def _first_native_calculation(source_path, run, device, horizon):
    """Compare the next native loss calculation before either child can step."""
    from relation_anchored_train import build, engine_for
    results = []
    for checkpoint in (load_trusted_checkpoint(source_path, map_location='cpu'), _checkpoint(run)):
        recipe = checkpoint['experiment_identity']['recipe']
        model, provider = build(recipe, device=device, resume_payload=checkpoint)
        engine = engine_for(recipe, device=device, execution_horizon=horizon)
        provider._round6_sampling_epoch_limit = horizon
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        provider.load_training_state_dict(checkpoint['provider_training_state'])
        restore_rng_state(checkpoint['rng_state'], device=device)
        epoch = checkpoint['epoch'] + 1
        cases, dataset_id = engine.epoch_case_order(provider, epoch)
        arm = recipe.get('training', {}).get('sampling_arm', checkpoint['arm'])
        key = SamplingKey(provider.seed, epoch, 0, 0, 'joint', arm,
            sampling_version=SamplingKey.CASE_EPOCH_VERSION, dataset_id=dataset_id)
        batch = provider.make_batch(tuple(cases[:1]), key)
        model.train()
        with torch.no_grad():
            prediction, extra = provider.predict_native(model, batch.scene_inputs, batch.receivers,
                checkpoint['arm'], 'joint', epoch=epoch, temperature=None)
            terms = provider.loss_terms(prediction, batch.targets, 'joint', extra)
        results.append({'case': str(cases[0]), 'receivers': _cpu_tree(dataclasses.asdict(batch.receivers)),
            'ordered_native_terms': [(name, float(term.numerator), float(term.denominator), float(term.weight))
                                     for name, term in terms.items()]})
        del model, provider
    _assert_exact_observations(results[0]['receivers'], results[1]['receivers'])
    if results[0]['case'] != results[1]['case']:
        raise AssertionError('The fork changed the first native case.')
    differences = []
    for original, child in zip(results[0]['ordered_native_terms'], results[1]['ordered_native_terms'], strict=True):
        if original[0] != child[0] or original[2:] != child[2:]:
            raise AssertionError('The first native loss identities, denominators or weights changed.')
        differences.append({'term': original[0], 'parent_numerator': original[1],
            'child_numerator': child[1], 'absolute_difference': abs(original[1] - child[1]),
            'within_tolerance': math.isclose(original[1], child[1], rel_tol=_RTOL, abs_tol=_ATOL)})
    (run.parent / 'first_native_calculation.json').write_text(json.dumps({
        'equivalent': all(item['within_tolerance'] for item in differences), 'next_epoch': _checkpoint(run)['epoch'] + 1,
        'case': results[0]['case'], 'receiver_draws_exact': True, 'native_terms': differences,
        'numerical_criteria': {'rtol': _RTOL, 'atol': _ATOL}}, indent=2) + '\n')
    if not all(item['within_tolerance'] for item in differences):
        raise AssertionError('The first native-only calculation missed the existing numerical tolerance.')


def _restore_worker(run, recipe_file, destination, device, checkpoint_path=None):
    """Verify model, named optimizer, EMA, provider and native/auxiliary draws."""
    from relation_anchored_train import build, engine_for
    checkpoint = load_trusted_checkpoint(checkpoint_path, map_location='cpu') if checkpoint_path else _checkpoint(run)
    recipe = json.loads(recipe_file.read_text())
    if recipe != checkpoint['experiment_identity']['recipe']:
        raise AssertionError('Reloaded saved configuration changed scientific content.')
    if recipe.get('dataset') != 'wind':
        _thermal_restore_worker(run, recipe_file, destination, device, checkpoint_path=checkpoint_path)
        model, _ = build(checkpoint['experiment_identity']['recipe'], device=device, resume_payload=checkpoint)
    else:
        model, provider = build(checkpoint['experiment_identity']['recipe'], device=device, resume_payload=checkpoint)
        engine = engine_for(recipe, device=device, execution_horizon=checkpoint['experiment_identity']['engine_config']['total_epochs'])
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        provider.load_training_state_dict(checkpoint['provider_training_state'])
        optimizer, _ = engine._make_optimizer(model, provider, checkpoint['arm'], checkpoint['epoch'] + 1,
                                               checkpoint['optimizer_state_by_name'])
        if (not _same(_cpu_tree(model.state_dict()), checkpoint['model_state_dict'])
                or not _same(named_optimizer_state(model, optimizer), checkpoint['optimizer_state_by_name'])
                or not _same(provider.training_state_dict(), checkpoint['provider_training_state'])):
            raise AssertionError('Raw model, named optimizer or provider state did not restore exactly.')
        restore_rng_state(checkpoint['rng_state'], device=device)
        rng = capture_rng_state(device=device)
        for key in ('python', 'numpy', 'torch_cpu', *(['torch_cuda_selected'] if torch.device(device).type == 'cuda' else [])):
            if not _same(rng[key], checkpoint['rng_state'][key]):
                raise AssertionError(f'Saved {key} RNG did not restore exactly.')
        epoch = checkpoint['sampler_state']['next_epoch']
        cases, dataset_id = engine.epoch_case_order(provider, epoch)
        key = SamplingKey(provider.seed, epoch, 0, 0, 'joint', checkpoint['arm'],
            sampling_version=SamplingKey.CASE_EPOCH_VERSION, dataset_id=dataset_id)
        batch = provider.make_batch(tuple(cases[:1]), key)
        response = provider.identity_payload()['field_response']
        pairs = scheduled_native_pairs(provider.field_response_pairs, epoch, response['pairs_per_epoch'], response['pair_seed'])
        objective = provider.wind_field_response_objective
        population = objective.population(pairs[0])
        selected = objective.selected_indices(pairs[0], epoch, population)
        torch.save({'next_epoch': epoch, 'case_order': tuple(cases), 'dataset_id': dataset_id,
            'native_receivers': dataclasses.asdict(batch.receivers), 'response_pairs': pairs,
            'response_observation': {'indices': selected, 'coordinates_m': population.coordinates_m[selected],
                'mass': population.mass[selected], 'references': population.references[:, selected]}}, destination)
    averaging = checkpoint['experiment_identity']['engine_config'].get('parameter_averaging')
    if averaging is not None:
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        average = ParameterAveraging(averaging)
        average.load_state_dict(checkpoint['parameter_averaging_state'], model, checkpoint_epoch=checkpoint['epoch'])
        if not _same(_cpu_tree(average.state_dict()), checkpoint['parameter_averaging_state']):
            raise AssertionError('The inherited parameter average did not restore exactly.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path)
    parser.add_argument('--total-epochs', type=int, default=3000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--deterministic-backend', action='store_true',
                        help='Use deterministic CUDA algorithms only in these disposable qualification workers')
    parser.add_argument('--fit-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--fit-stop', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--restore-worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--restore-checkpoint', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--saved-recipe', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--fork-native-source', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--interrupt-after-epoch', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--interrupt-target-epoch', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.fit_worker or args.fork_native_source or args.restore_worker or args.interrupt_after_epoch is not None:
        print(json.dumps({'event': 'qualification_worker_backend',
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'device': args.device}), flush=True)
    if args.fit_worker:
        _fit_worker(args.output_root, args.saved_recipe, args.fit_stop, args.device)
        return 0
    if args.fork_native_source:
        _first_native_calculation(args.fork_native_source, args.output_root, args.device, args.total_epochs)
        return 0
    if args.restore_worker:
        _restore_worker(args.output_root, args.saved_recipe, args.restore_worker, args.device, args.restore_checkpoint)
        return 0
    if args.interrupt_after_epoch is not None:
        _pause_worker(args.output_root, args.interrupt_after_epoch, args.interrupt_target_epoch, args.device)
        return 0
    if args.source is None or args.storage_root is None:
        parser.error('--source and --storage-root are required')
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    source_run, epoch = source_path.parent.parent, source['epoch']
    root = args.output_root.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new empty qualification directory.')
    root.mkdir(parents=True, exist_ok=True)
    originals = {name: (source_run / name).read_bytes() for name in
        ('metrics/history.csv', 'metrics/validation.csv', 'configs/metric_definitions.json')}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    if args.deterministic_backend:
        env.update(HONF_QUALIFICATION_DETERMINISTIC='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    whole, resumed = root / 'Uninterrupted_Baseline_Recovery', root / 'Resumed_Baseline_Recovery'
    initializer = PROJECT / 'tools/scientific_child.py'
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, initializer, '--source', source_path, '--output', run,
            '--name', 'Faithful_Baseline_Recovery', '--storage-root', args.storage_root,
            '--total-epochs', args.total_epochs], root / f'{label}_initialize.log', env)
        initial = _checkpoint(run)
        for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                    'provider_training_state', 'optimizer_schedule_contract', 'parameter_averaging_state', 'best_field_score'):
            if not _same(initial.get(key), source.get(key)):
                raise AssertionError(f'The initial raw child changed {key}.')
        for name, data in originals.items():
            if (run / name).read_bytes() != data:
                # JSON whitespace and key order are not scientific content.
                if not name.endswith('.json') or json.loads((run / name).read_text()) != json.loads(data):
                    raise AssertionError(f'The initial child changed the original recording {name}.')
    _run([sys.executable, Path(__file__).resolve(), '--output-root', whole, '--fork-native-source', source_path,
        '--total-epochs', args.total_epochs, '--device', args.device], root / 'first_native_calculation.log', env)
    def fit(run, recipe):
        return [sys.executable, Path(__file__).resolve(), '--fit-worker', '--saved-recipe', recipe,
            '--output-root', run, '--fit-stop', epoch + 2, '--device', args.device]
    _run(fit(whole, whole / 'configs/resolved_config.json'), root / 'uninterrupted.log', env)
    _run([sys.executable, Path(__file__).resolve(), '--output-root', resumed,
        '--interrupt-after-epoch', epoch + 1, '--interrupt-target-epoch', epoch + 2, '--device', args.device],
        root / 'first_epoch.log', env)
    interrupted = root / 'first_new_epoch_model.pt'
    shutil.copyfile(resumed / 'checkpoints/latest_model.pt', interrupted)
    reordered = root / 'reordered_saved_config.json'
    reordered.write_text(json.dumps(_reverse_keys(json.loads((resumed / 'configs/resolved_config.json').read_text())), indent=2) + '\n')
    for suffix, extra in (('restored', []), ('reconstructed', ['--restore-checkpoint', interrupted])):
        _run([sys.executable, Path(__file__).resolve(), '--output-root', resumed, '--saved-recipe', reordered,
            '--restore-worker', root / f'interrupted_{suffix}_draws.pt', '--device', args.device, *extra],
            root / f'interrupted_{suffix}.log', env)
    draws = [torch.load(root / f'interrupted_{suffix}_draws.pt', weights_only=False) for suffix in ('restored', 'reconstructed')]
    if not _same(*draws):
        raise AssertionError('Restored next draws differ from the interrupted checkpoint reconstruction.')
    _run(fit(resumed, reordered), root / 'resumed.log', env)
    left, right = _checkpoint(whole), _checkpoint(resumed)
    first_whole = load_trusted_checkpoint(root / f'{whole.name}_first_new_epoch_model.pt', map_location='cpu')
    first_resumed = load_trusted_checkpoint(interrupted, map_location='cpu')
    first_records = _compare_floating_state(first_whole, first_resumed)
    for name, value in first_whole.get('parameter_averaging_state', {}).get('parameters', {}).items():
        first_records.append(_tensor_summary(value, first_resumed['parameter_averaging_state']['parameters'][name], 'parameter_average.' + name))
    for key in ('epoch', 'current_epoch', 'rng_state', 'sampler_state', 'provider_training_state',
                'optimizer_group_names', 'optimizer_schedule_contract', 'committed_validation_rows', 'branch_parent', 'experiment_identity'):
        if not _same(left.get(key), right.get(key)):
            raise AssertionError(f'Fresh-process continuation changed discrete state: {key}.')
    records = _compare_floating_state(left, right)
    for name, value in left.get('parameter_averaging_state', {}).get('parameters', {}).items():
        records.append(_tensor_summary(value, right['parameter_averaging_state']['parameters'][name], 'parameter_average.' + name))
    history_failures, work_differences = _compare_rows(_read_rows(whole / 'metrics/history.csv'),
        _read_rows(resumed / 'metrics/history.csv'), source_epoch=epoch,
        exclude={'train_seconds', 'parameter_averaging_seconds'})
    validation_failures, _ = _compare_rows(_read_rows(whole / 'metrics/validation.csv'),
        _read_rows(resumed / 'metrics/validation.csv'), source_epoch=epoch)
    selector = _compare_selector(left['best_field_score'], right['best_field_score'])
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, Path(__file__).resolve(), '--output-root', run,
            '--saved-recipe', run / 'configs/resolved_config.json', '--restore-worker', root / f'{label}_next_draws.pt',
            '--device', args.device], root / f'{label}_next_draws.log', env)
        for suffix in ('png', 'pdf'):
            if not (run / f'plots/training/loss_curves.{suffix}').is_file():
                raise AssertionError('The qualification run must retain actual loss curves.')
    if not _same(*[torch.load(root / f'{label}_next_draws.pt', weights_only=False) for label in ('uninterrupted', 'resumed')]):
        raise AssertionError('Post-completion native or auxiliary draws differ.')
    if any((source_run / name).read_bytes() != data for name, data in originals.items()) or not _same(
            source, load_trusted_checkpoint(source_path, map_location='cpu')):
        raise AssertionError('The protected source changed during qualification.')
    bad = [item for item in records if item and item['failed_elements']]
    first_bad = [item for item in first_records if item and item['failed_elements']]
    receipt = {'source': str(source_path), 'source_epoch': epoch, 'completed_epoch': epoch + 2,
        'backend': ('deterministic qualification only; formal kernels unchanged' if args.deterministic_backend else 'ordinary native backend'),
        'charged_training_epochs': 4, 'bootstrap_raw_optimizer_provider_rng_average_exact': True,
        'first_native_only_calculation_matches_raw_parent': True,
        'protected_parent_and_records_unchanged': True, 'saved_json_reordered_and_reloaded': True,
        'restored_next_native_and_auxiliary_draws_match': True,
        'post_completion_next_native_and_auxiliary_draws_match': True,
        'recorded_loss_order_and_columns_match': True,
        'numerical_criteria': {'rtol': _RTOL, 'atol': _ATOL, 'basis': 'Existing R17-4 decoder and named-moment tolerances'},
        'failed_tensor_count': len(bad), 'tensor_discrepancies': records,
        'first_new_epoch_failed_tensor_count': len(first_bad),
        'first_new_epoch_different_tensor_count': sum(bool(item and item['different_elements']) for item in first_records),
        'final_different_tensor_count': sum(bool(item and item['different_elements']) for item in records),
        'first_new_epoch_tensor_discrepancies': first_records,
        'history_tolerance_failures': history_failures, 'validation_tolerance_failures': validation_failures,
        'work_count_differences': work_differences, 'native_validation_selector': selector,
        'status': 'passed' if not (bad or first_bad or history_failures or validation_failures or not selector['within_tolerance']) else 'numerical tolerance miss'}
    receipt.update(_check_schedule(source, whole, resumed))
    (root / 'recovery_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: value for key, value in receipt.items() if key not in
        ('tensor_discrepancies', 'first_new_epoch_tensor_discrepancies', 'history_tolerance_failures', 'validation_tolerance_failures', 'appended_learning_rates')}, indent=2))
    if receipt['status'] != 'passed':
        raise AssertionError('A numerical criterion missed; see recovery_receipt.json.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
