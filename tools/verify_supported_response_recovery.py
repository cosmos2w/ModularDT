#!/usr/bin/env python3
"""Qualify a real supported scientific child with four public-fit epochs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
for directory in ('src', 'tools', 'Case_ThermalChannel/src', 'Case_WindFarm/src'):
    sys.path.insert(0, str(PROJECT / directory))

import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.coupled_initialization import _same
from honf_runtime.supported_response_task import _json_record, semantic_json_digest
from honf_runtime.unified_training import _cpu_tree
from verify_coupled_native_recovery import _reverse_keys
from verify_field_response_recovery import (_ATOL, _RTOL, _checkpoint, _compare_floating_state,
    _compare_rows, _compare_selector, _tensor_summary)
from verify_native_schedule_recovery import _check_schedule, _read_rows, _run
from verify_scientific_child_recovery import (_first_native_calculation,
    _fit_worker as _public_fit_worker, _restore_worker as _native_restore_worker)


def _fit_worker(run, recipe, stop, device):
    """Use the public launcher without an extra technical terminal evaluation."""
    from honf_runtime.unified_training import TrainingEngine
    original = TrainingEngine.fit
    def fit_without_extra_terminal_review(self, *args, **kwargs):
        kwargs['review_terminal_epoch'] = False
        return original(self, *args, **kwargs)
    TrainingEngine.fit = fit_without_extra_terminal_review
    return _public_fit_worker(run, recipe, stop, device)


def _restore_worker(run, recipe_file, destination, device, checkpoint_path=None):
    """Reconstruct both native and new observation draws in a fresh process."""
    from relation_anchored_train import build
    _native_restore_worker(run, recipe_file, destination, device, checkpoint_path)
    saved = load_trusted_checkpoint(checkpoint_path, map_location='cpu') if checkpoint_path else _checkpoint(run)
    recipe = json.loads(recipe_file.read_text())
    model, provider = build(recipe, device=device, resume_payload=saved)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    provider.load_training_state_dict(saved['provider_training_state'])
    if not _same(provider.training_state_dict(), saved['provider_training_state']):
        raise AssertionError('Supported calibration, clocks or compact sampler state did not restore exactly.')
    epoch = saved['sampler_state']['next_epoch']
    selected = provider.supported_response_draws(epoch)
    deck = provider.supported_response_deck
    records = deck.get('exposure_examples', deck.get('examples', ())) or (
        *deck.get('factual_examples', ()), *deck.get('estimated_examples', ()))
    by_id = {str(row['id']): row for row in records}
    observations = [provider.supported_response_binding.reference_snapshot(by_id[key], epoch=epoch)
                    for key in selected]
    draws = torch.load(destination, map_location='cpu', weights_only=False)
    draws['supported_response'] = {
        'selected_example_ids': selected, 'observations': _cpu_tree(observations),
        'sampler_state': copy.deepcopy(saved['provider_training_state']['supported_response']['sampler']),
        'deck_sha256': saved['provider_training_state']['supported_response']['deck_sha256']}
    if 'groups' in draws['supported_response']['sampler_state']:
        raise AssertionError('The sampler checkpoint duplicated fixed deck memberships.')
    torch.save(draws, destination)


def _reformat_json_artifact(path):
    """Change only representation and verify its content identity is stable."""
    raw = path.read_bytes()
    value, before = _json_record(path)
    path.write_text(json.dumps(_reverse_keys(value), indent=3, ensure_ascii=False) + '\n')
    _, after = _json_record(path, before)
    return {'path': str(path), 'bytes_changed': raw != path.read_bytes(),
            'scientific_content_sha256': after, 'scientific_content_unchanged': before == after}


def _compare_supported_rows(first, second, *, source_epoch):
    floating = tuple(key for key in first[0] if key.startswith('work_counts.supported_response_raw_'))
    volatile = {key for key in first[0] if key.endswith('_seconds')}
    trimmed = lambda rows: [{key: value for key, value in row.items() if key not in floating} for row in rows]
    failures, work = _compare_rows(trimmed(first), trimmed(second), source_epoch=source_epoch, exclude=volatile)
    import math
    for left, right in zip(first, second, strict=True):
        for key in floating:
            if left[key] == right[key]:
                continue
            if int(left['epoch']) <= source_epoch:
                raise AssertionError('Inherited raw auxiliary history changed.')
            if not math.isclose(float(left[key]), float(right[key]), rel_tol=_RTOL, abs_tol=_ATOL):
                failures.append({'epoch': left['epoch'], 'column': key,
                                 'uninterrupted': left[key], 'resumed': right[key]})
    return failures, work, sorted(volatile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--supported-response', type=Path)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path)
    parser.add_argument('--total-epochs', type=int, default=3000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--deterministic-backend', action='store_true')
    parser.add_argument('--fit-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--fit-stop', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--saved-recipe', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--restore-worker', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--restore-checkpoint', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--fork-native-source', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.fit_worker:
        _fit_worker(args.output_root, args.saved_recipe, args.fit_stop, args.device)
        return 0
    if args.restore_worker:
        _restore_worker(args.output_root, args.saved_recipe, args.restore_worker, args.device, args.restore_checkpoint)
        return 0
    if args.fork_native_source:
        _first_native_calculation(args.fork_native_source, args.output_root, args.device, args.total_epochs)
        return 0
    if args.source is None or args.supported_response is None or args.storage_root is None:
        parser.error('--source, --supported-response and --storage-root are required')
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    epoch = int(source['epoch'])
    source_run = source_path.parent.parent
    root = args.output_root.expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new empty supported-response qualification directory.')
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < 100 * 1024 ** 3 + 1024 ** 3:
        raise OSError('Recovery qualification requires its one-GiB budget and DATA2 headroom.')
    protected = {name: (source_run / name).read_bytes() for name in
                 ('metrics/history.csv', 'metrics/validation.csv', 'configs/metric_definitions.json')}
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    attachment = json.loads(args.supported_response.read_text())
    if not attachment.get('calibration_path') and attachment.get('calibration') is None:
        raise ValueError('Qualify with a single completed shared TRAIN calibration, not independent recalibration.')
    artifacts = []
    for stem in ('deck', 'calibration'):
        if stem in attachment:
            value = attachment.pop(stem)
        else:
            value, _ = _json_record(attachment[stem + '_path'], attachment.get(stem + '_sha256'))
        path = root / f'qualified_{stem}.json'
        path.write_text(json.dumps(value, indent=2) + '\n')
        attachment[stem + '_path'] = str(path)
        attachment[stem + '_sha256'] = semantic_json_digest(value)
        artifacts.append(path)
    attachment_file = root / 'supported_response.json'
    attachment_file.write_text(json.dumps(attachment, indent=2) + '\n')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    if args.deterministic_backend:
        env.update(HONF_QUALIFICATION_DETERMINISTIC='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    whole, resumed = root / 'Uninterrupted_Supported_Response_Recovery', root / 'Resumed_Supported_Response_Recovery'
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, PROJECT / 'tools/scientific_child.py', '--source', source_path,
            '--output', run, '--storage-root', args.storage_root, '--total-epochs', args.total_epochs,
            '--name', 'Supported_Response_Public_Recovery', '--supported-response', attachment_file],
            root / f'{label}_initialize.log', env)
        initial = _checkpoint(run)
        for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                    'optimizer_schedule_contract', 'parameter_averaging_state', 'best_field_score'):
            if not _same(initial.get(key), source.get(key)):
                raise AssertionError(f'The scientific fork changed inherited {key}.')
        if not _same(initial['provider_training_state']['native'], source['provider_training_state']):
            raise AssertionError('The scientific fork changed inherited native/auxiliary provider state.')
    worker = Path(__file__).resolve()
    _run([sys.executable, worker, '--output-root', whole, '--fork-native-source', source_path,
          '--total-epochs', args.total_epochs, '--device', args.device], root / 'first_native.log', env)
    def fit(run, recipe, stop):
        return [sys.executable, worker, '--fit-worker', '--output-root', run,
                '--saved-recipe', recipe, '--fit-stop', stop, '--device', args.device]
    _run(fit(whole, whole / 'configs/resolved_config.json', epoch + 2), root / 'uninterrupted.log', env)
    _run(fit(resumed, resumed / 'configs/resolved_config.json', epoch + 1), root / 'first_epoch.log', env)
    interrupted = root / 'first_new_epoch_model.pt'
    shutil.copyfile(resumed / 'checkpoints/latest_model.pt', interrupted)
    reformats = [_reformat_json_artifact(path) for path in artifacts]
    reordered = root / 'reordered_saved_config.json'
    reordered.write_text(json.dumps(_reverse_keys(json.loads((resumed / 'configs/resolved_config.json').read_text())), indent=3) + '\n')
    for suffix, extra in (('restored', []), ('reconstructed', ['--restore-checkpoint', interrupted])):
        _run([sys.executable, worker, '--output-root', resumed, '--saved-recipe', reordered,
            '--restore-worker', root / f'interrupted_{suffix}_draws.pt', '--device', args.device, *extra],
            root / f'interrupted_{suffix}.log', env)
    if not _same(*[torch.load(root / f'interrupted_{suffix}_draws.pt', weights_only=False)
                   for suffix in ('restored', 'reconstructed')]):
        raise AssertionError('Freshly restored native or supported observation draws differ.')
    _run(fit(resumed, reordered, epoch + 2), root / 'resumed.log', env)
    left, right = _checkpoint(whole), _checkpoint(resumed)
    for key in ('epoch', 'current_epoch', 'rng_state', 'sampler_state', 'provider_training_state',
                'optimizer_group_names', 'optimizer_schedule_contract', 'branch_parent', 'experiment_identity'):
        if not _same(left.get(key), right.get(key)):
            raise AssertionError(f'Public recovery changed discrete state: {key}.')
    records = _compare_floating_state(left, right)
    for name, value in left.get('parameter_averaging_state', {}).get('parameters', {}).items():
        records.append(_tensor_summary(value, right['parameter_averaging_state']['parameters'][name], 'parameter_average.' + name))
    failures, work, volatile = _compare_supported_rows(_read_rows(whole / 'metrics/history.csv'),
        _read_rows(resumed / 'metrics/history.csv'), source_epoch=epoch)
    for label, run in (('uninterrupted', whole), ('resumed', resumed)):
        _run([sys.executable, worker, '--output-root', run, '--saved-recipe', run / 'configs/resolved_config.json',
              '--restore-worker', root / f'{label}_next_draws.pt', '--device', args.device], root / f'{label}_next_draws.log', env)
        for extension in ('png', 'pdf'):
            if not (run / f'plots/training/loss_curves.{extension}').is_file():
                raise AssertionError('The real public fit did not preserve its loss curves.')
    if not _same(*[torch.load(root / f'{label}_next_draws.pt', weights_only=False) for label in ('uninterrupted', 'resumed')]):
        raise AssertionError('Post-completion native or supported observation draws differ.')
    if (any((source_run / name).read_bytes() != value for name, value in protected.items())
            or hashlib.sha256(source_path.read_bytes()).hexdigest() != source_hash):
        raise AssertionError('The protected parent checkpoint or recording changed.')
    bad = [record for record in records if record and record['failed_elements']]
    selector = _compare_selector(left['best_field_score'], right['best_field_score'])
    receipt = {'status': 'passed' if not (bad or failures or not selector['within_tolerance']) else 'numerical tolerance miss',
        'source': str(source_path), 'source_epoch': epoch, 'completed_epoch': epoch + 2,
        'charged_training_epochs': 4, 'extra_terminal_validation': False,
        'backend': 'deterministic qualification only' if args.deterministic_backend else 'ordinary native backend',
        'inherited_state_exact': True, 'fresh_saved_configuration_reload': True,
        'restored_native_and_supported_draws_exact': True, 'post_completion_draws_exact': True,
        'compact_sampler_without_immutable_membership_copy': True,
        'reformatted_json_artifacts': reformats, 'protected_parent_unchanged': True,
        'recorded_loss_order_and_column_order_match': True, 'excluded_timing_columns': volatile,
        'numerical_criteria': {'rtol': _RTOL, 'atol': _ATOL}, 'failed_tensor_count': len(bad),
        'tensor_discrepancies': records, 'history_tolerance_failures': failures,
        'work_count_differences': work, 'native_selector': selector}
    receipt.update(_check_schedule(source, whole, resumed))
    (root / 'recovery_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: value for key, value in receipt.items() if key not in
        ('tensor_discrepancies', 'history_tolerance_failures', 'appended_learning_rates')}, indent=2))
    if receipt['status'] != 'passed':
        raise AssertionError('Existing numerical tolerances missed; see recovery_receipt.json without widening them.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
