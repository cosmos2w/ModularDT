"""Initialize a supported mature active field-response run as an independent child.

This operation retains the source optimizer, sampler, calibration, and schedule;
only the separate field-difference contribution and an optional query tile may
change. It is intentionally separate from the native-only reader operation.
"""
from __future__ import annotations

import copy
import csv
import fcntl
import io
import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import torch

from .compat import load_trusted_checkpoint
from .coupled_initialization import _same
from .native_schedule_child import _BASE_COLUMNS, _check_selected_model, _read_prefix, _validate_rng_state
from .run_layout import RunLayout
from .scalar_history import VALIDATION_COLUMNS, append_scalar_rows, training_recording_definitions
from .state_priority import recording_columns_and_definitions
from .unified_training import (SamplingKey, _atomic_json, _atomic_torch_save, _engine_config_payload,
    _extend_observation_checkpoints, _optimizer_spec_payload, _publish_csv_checkpoint,
    _render_loss_curves, _resume_identity_amendment, _sampling_dataset_id, read_training_history)

_PROJECT = Path(__file__).resolve().parents[2]
_RAW = 'work_counts.field_response_difference_raw'


def _json_equal(left, right):
    return json.loads(json.dumps(left)) == json.loads(json.dumps(right))


def _saved_identity_matches(saved, checkpoint):
    if _json_equal(saved, checkpoint):
        return True
    try:
        amendment = _resume_identity_amendment(saved, checkpoint, allow_horizon_extension=True)
    except (TypeError, ValueError):
        return False
    return amendment is not None and amendment.get('kind') == 'explicit_field_response_formal_horizon_extension'


def validate_source(source_checkpoint, source, total_epochs):
    """Validate the saved active Thermal response profile and completed boundary."""
    path = Path(source_checkpoint).expanduser().resolve(strict=True)
    epoch = source.get('epoch')
    identity = source.get('experiment_identity', {})
    recipe = identity.get('recipe', {})
    response = recipe.get('thermal_field_response', {})
    provider_identity = identity.get('provider_identity', {})
    if (type(epoch) is not int or epoch < 1 or type(total_epochs) is not int
            or total_epochs <= epoch or path.parent.name != 'checkpoints'):
        raise ValueError('The child horizon must advance a checkpoint in a saved run.')
    if (source.get('checkpoint_schema_version') != 2 or source.get('current_epoch') != epoch
            or source.get('workflow') != identity.get('workflow')
            or recipe.get('training_profile') != 'field_response'
            or not isinstance(recipe.get('dataset'), Mapping) or recipe['dataset'].get('name') != 'thermal'
            or response.get('variant') != 'field_response'
            or provider_identity.get('field_response', {}).get('variant') != 'field_response'):
        raise ValueError('The source must be a supported active Thermal field-response checkpoint.')
    if response.get('difference_contribution_multiplier', 1.) not in (0., 1.):
        raise ValueError('The supported parent must use a zero or one difference contribution multiplier.')
    sampler = source.get('sampler_state', {})
    if (sampler.get('completed_epoch') != epoch or sampler.get('next_epoch') != epoch + 1
            or sampler.get('next_case_cursor') != 0
            or identity.get('engine_config', {}).get('sampling_version') != SamplingKey.CASE_EPOCH_VERSION):
        raise ValueError('The source sampler does not describe a completed epoch.')
    for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'provider_training_state',
                'optimizer_group_names', 'optimizer_schedule_contract'):
        if not source.get(key):
            raise ValueError(f'The source is missing recovery state: {key}.')
    _validate_rng_state(source['rng_state'])
    state = source['provider_training_state']
    calibration = state.get('field_response', {}).get('calibration')
    coefficients = calibration.get('coefficients') if isinstance(calibration, Mapping) else None
    if (not isinstance(state.get('native'), Mapping) or not isinstance(coefficients, Mapping)
            or set(coefficients) != {'absolute', 'difference'}
            or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                   for value in coefficients.values())):
        raise ValueError('The active response calibration or native provider state is incomplete.')
    branch = source.get('branch_parent') or {}
    if branch.get('kind') == 'native_only_epoch_ten_common_prefix' and not _same(branch.get('calibration'), calibration):
        raise ValueError('Saved response calibration disagrees with its original branch definition.')
    if source.get('history_path') != 'metrics/history.csv':
        raise ValueError('The source checkpoint must reference its committed CSV history.')
    run = path.parent.parent
    layout = RunLayout(run)
    marker = json.loads((run / 'artifact_layout.json').read_text())
    if marker.get('training_output_policy') != 'csv_v3':
        raise ValueError('The source must use the csv_v3 recording contract.')
    saved_recipe = json.loads(layout.read_path('resolved_config.json').read_text())
    saved_identity = json.loads(layout.read_path('experiment_identity.json').read_text())
    if saved_recipe != recipe or not _saved_identity_matches(saved_identity, identity):
        raise ValueError('The saved source recipe or authorized horizon records disagree with the checkpoint.')
    for key in ('data_path', 'manifest_path', 'base_recipe_path'):
        value = recipe['dataset'].get(key)
        if value:
            resource = (_PROJECT / value.removeprefix('project://') if value.startswith('project://')
                        else Path(value).expanduser())
            if not resource.is_file():
                raise FileNotFoundError(f'The declared dataset resource is unavailable: {resource}')
    status_path = layout.read_path('active_process.json')
    summary_path = layout.read_path('fit_summary.json')
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    if (status.get('status') not in ('completed', 'clean_stopped', 'stopped')
            or status.get('completed_epoch') != epoch or summary.get('completed_epoch') != epoch):
        raise ValueError('The source must have a stopped run record at the checkpoint epoch.')
    latest = load_trusted_checkpoint(layout.read_path('latest_model.pt'), map_location='cpu')
    keys = ('epoch', 'model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
            'provider_training_state', 'optimizer_schedule_contract', 'committed_validation_rows')
    if any(not _same(source.get(key), latest.get(key)) for key in keys):
        raise ValueError('The source checkpoint differs from the stopped run latest state.')
    return path


def child_recipe(source, output, multiplier, *, storage_root=None, name=None, formal_alias=None, query_tile_size=None):
    if type(multiplier) not in (int, float) or multiplier not in (0, 1):
        raise ValueError('The difference contribution multiplier must be zero or one.')
    output = Path(output).expanduser().resolve()
    name = output.name if name is None else name
    if not isinstance(name, str) or len(name) < 2 or Path(name).name != name or not any(c.isalpha() for c in name):
        raise ValueError('The child needs a descriptive run name.')
    if formal_alias is not None and type(formal_alias) is not bool:
        raise ValueError('formal_alias must be boolean when specified.')
    if query_tile_size is not None and (type(query_tile_size) is not int or query_tile_size < 1):
        raise ValueError('The query tile size must be a positive integer.')
    recipe = copy.deepcopy(source['experiment_identity']['recipe'])
    recipe['name'] = name
    recipe['thermal_field_response']['difference_contribution_multiplier'] = float(multiplier)
    if query_tile_size is not None:
        recipe['member_routing']['model']['query_tile_size'] = query_tile_size
    storage = recipe['storage']
    storage['output_root'] = str(Path(storage_root or output.parent).expanduser().resolve())
    if formal_alias is not None:
        storage['formal_forward_run_alias'] = formal_alias
    if storage.get('formal_forward_run_alias', False):
        if recipe['training']['membership'] != 'full_train600':
            raise ValueError('Only a TRAIN600 child can have a formal forward-run alias.')
        if output.parent != Path(storage['output_root']):
            raise ValueError('Formal forward output must be a direct child of its configured output root.')
    return recipe


def _replace_child_values_with_parent(child, parent, paths):
    for path in paths:
        old, new = parent, child
        for part in path[:-1]:
            if not isinstance(old, dict) or not isinstance(new, dict) or part not in old or part not in new:
                break
            old, new = old[part], new[part]
        else:
            if isinstance(old, dict) and isinstance(new, dict):
                key = path[-1]
                if key in old:
                    new[key] = copy.deepcopy(old[key])
                else:
                    new.pop(key, None)


def _child_identity(source, recipe, model, provider, engine):
    parent = source['experiment_identity']
    old_recipe = parent['recipe']
    epoch = source['epoch']
    expected_recipe = copy.deepcopy(recipe)
    recipe_paths = [('name',), ('thermal_field_response', 'difference_contribution_multiplier'),
                    ('member_routing', 'model', 'query_tile_size')]
    recipe_paths += [('storage', key) for key in ('output_root', 'max_output_bytes',
                                                   'max_peak_temporary_bytes', 'formal_forward_run_alias')]
    _replace_child_values_with_parent(expected_recipe, old_recipe, recipe_paths)
    if expected_recipe != old_recipe:
        raise ValueError('A response child cannot change data, architecture, observations, objectives or schedule.')
    checkpoints = _extend_observation_checkpoints(parent['engine_config']['checkpoint_epochs'], epoch, engine.config.total_epochs)
    if list(engine.config.checkpoint_epochs) != checkpoints:
        raise ValueError('The child must retain declared and future 100-epoch milestones.')
    provider.load_training_state_dict(copy.deepcopy(source['provider_training_state']))
    model.load_state_dict(source['model_state_dict'], strict=True)
    specs = tuple(provider.optimizer_groups(model, source['arm'], engine.config.stage_for_epoch(epoch + 1)))
    schedule = [_optimizer_spec_payload(spec) for spec in specs]
    if not _same(schedule, source['optimizer_schedule_contract']) or not _same(schedule, parent['optimizer_schedule_contract']):
        raise ValueError('The child must preserve its exact named optimizer and schedule.')
    optimizer = source['optimizer_state_by_name']
    groups = [{'name': spec.name, 'parameter_names': list(spec.parameter_names)} for spec in specs]
    if (not isinstance(optimizer, Mapping) or optimizer.get('groups') != groups
            or source['optimizer_group_names'] != [spec.name for spec in specs]
            or not isinstance(optimizer.get('state_by_name'), Mapping)):
        raise ValueError('The source optimizer groups or moments are incomplete.')
    parameters = dict(model.named_parameters())
    active = {name for group in groups for name in group['parameter_names']}
    if set(optimizer['state_by_name']) != active:
        raise ValueError('The source optimizer moments do not cover every named parameter.')
    for name, state in optimizer['state_by_name'].items():
        if (name not in parameters or not isinstance(state, Mapping) or not {'step', 'exp_avg', 'exp_avg_sq'} <= state.keys()
                or any(not torch.is_tensor(state[key]) or state[key].shape != parameters[name].shape
                       for key in ('exp_avg', 'exp_avg_sq'))):
            raise ValueError(f'The source optimizer moments are incompatible for {name!r}.')
        step = state['step'].item() if torch.is_tensor(state['step']) and state['step'].numel() == 1 else state['step']
        if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step < 1 or int(step) != step:
            raise ValueError(f'The source optimizer step is invalid for {name!r}.')
    provider_identity = dict(provider.identity_payload())
    identity = {'workflow': parent['workflow'], 'recipe': copy.deepcopy(recipe),
                'provider_identity': provider_identity, 'engine_config': _engine_config_payload(engine.config),
                'selection_policy': asdict(engine.selection), 'optimizer_schedule_contract': schedule}
    epoch_mapping = engine.sampler_epoch_contract()
    if epoch_mapping is not None:
        identity['sampler_epoch_mapping'] = dict(epoch_mapping)
    identity['sampling_dataset_id'] = _sampling_dataset_id(provider_identity)
    expected = copy.deepcopy(identity)
    expected['engine_config']['total_epochs'] = parent['engine_config']['total_epochs']
    expected['engine_config']['checkpoint_epochs'] = parent['engine_config']['checkpoint_epochs']
    _replace_child_values_with_parent(expected['recipe'], old_recipe, recipe_paths)
    provider_paths = [('recipe', *path) for path in recipe_paths] + [
        ('field_response', 'difference_contribution_multiplier'),
        ('adapter_state', 'core', 'query_tile_size')]
    _replace_child_values_with_parent(expected['provider_identity'], parent['provider_identity'], provider_paths)
    if not _same(expected, parent):
        raise ValueError('The response child changed provider, normalization, membership, sampler, selection or engine settings.')
    return identity



def _inherited_intervals(source, source_run, current_bytes):
    """Preserve the native-only prefix and any earlier response-child boundaries."""
    epoch = source['epoch']
    branch = source.get('branch_parent') or {}
    metrics = source_run / 'metrics'
    if branch.get('kind') == 'field_response_child':
        from .training_output import _field_response_history_intervals
        receipt_path = metrics / 'field_response_branch.json'
        if not _json_equal(json.loads(receipt_path.read_text()), branch):
            raise ValueError('The source response-child receipt disagrees with its checkpoint.')
        intervals = _field_response_history_intervals(branch, metrics)
        parts = []
        for interval in intervals:
            start = interval['start_epoch']
            end = min(epoch, interval['end_epoch'] or epoch)
            if start <= end:
                parts.append((start, end, interval['objective_stage'],
                              interval.get('difference_contribution_multiplier'),
                              (metrics / interval['recording_definitions']).read_bytes()))
        if not parts or parts[-1][1] != epoch:
            raise ValueError('The source definition intervals do not reach its checkpoint.')
    elif branch.get('kind') == 'native_only_epoch_ten_common_prefix':
        sidecar = RunLayout(source_run).read_path('native_prefix_branch.json', category='configs')
        if not sidecar.is_file() or not _json_equal(json.loads(sidecar.read_text()), branch):
            raise ValueError('The source native-prefix receipt disagrees with its checkpoint.')
        first_end = branch.get('inherited_epochs')
        prefix_checkpoint = Path(branch.get('path', '')).expanduser()
        if type(first_end) is not int or not 0 < first_end < epoch or not prefix_checkpoint.is_file():
            raise ValueError('The original native-only prefix and its recording definitions are required.')
        prefix_definitions = RunLayout(prefix_checkpoint.parent.parent).read_path('metric_definitions.json', category='configs')
        prefix_bytes = prefix_definitions.read_bytes()
        first = json.loads(prefix_bytes)
        current = json.loads(current_bytes)
        if (not first.get('training_loss_order') or
                first['training_loss_order'] != current['training_loss_order'][:len(first['training_loss_order'])]):
            raise ValueError('The original native-only objective order disagrees with the saved response run.')
        parts = [(1, first_end, 'native_only', None, prefix_bytes),
                 (first_end + 1, epoch, 'field_response',
                  source['experiment_identity']['recipe']['thermal_field_response'].get('difference_contribution_multiplier', 1.),
                  current_bytes)]
    elif not branch:
        parts = [(1, epoch, 'field_response',
                  source['experiment_identity']['recipe']['thermal_field_response'].get('difference_contribution_multiplier', 1.),
                  current_bytes)]
    else:
        raise ValueError('The source has an unsupported inherited objective history.')
    records, files = [], []
    for index, (start, end, stage, multiplier, raw) in enumerate(parts):
        name = ('inherited_recording_definitions.json' if index == len(parts) - 1 else
                f'inherited_recording_definitions_{index + 1:03d}.json')
        records.append({'start_epoch': start, 'end_epoch': end, 'objective_stage': stage,
                        'difference_contribution_multiplier': multiplier, 'recording_definitions': name})
        files.append((name, raw))
    return records, files

def initialize_field_response_child(source_checkpoint, output, recipe, model, provider, engine, *, render_curves=True):
    """Copy recorded values and create an independent ordinary-resume checkpoint."""
    path = Path(source_checkpoint).expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(path, map_location='cpu')
    source_run = path.parent.parent
    output = Path(output).expanduser().resolve()
    if (output == source_run or output.is_relative_to(source_run) or source_run.is_relative_to(output)
            or (output.exists() and (not output.is_dir() or any(output.iterdir())))):
        raise ValueError('A response child requires a distinct empty output directory.')
    lock = source_run / '.training.lock'
    if not lock.is_file():
        raise ValueError('The saved source run lacks its training lock.')
    with lock.open('rb') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('The source run has an active writer.') from exc
        try:
            validate_source(path, source, engine.config.total_epochs)
            identity = _child_identity(source, recipe, model, provider, engine)
            parent_layout = RunLayout(source_run)
            inherited_bytes = parent_layout.read_path('metric_definitions.json', category='configs').read_bytes()
            inherited = json.loads(inherited_bytes)
            inherited_intervals, inherited_files = _inherited_intervals(source, source_run, inherited_bytes)
            declared, column_definitions = recording_columns_and_definitions(provider)
            generated_columns = (*_BASE_COLUMNS, *(f'learning_rates.{name}' for name in source['optimizer_group_names']), *declared)
            if _RAW not in generated_columns:
                raise ValueError('The child must record its raw difference diagnostic.')
            inherited_columns = tuple(inherited['training_columns'])
            added_columns = tuple(name for name in generated_columns if name not in inherited_columns)
            columns = inherited_columns + added_columns
            if (len(columns) != len(set(columns)) or set(columns) != set(generated_columns)
                    or any(not name.startswith('work_counts.') for name in added_columns)):
                raise ValueError('The child must retain all existing columns and may add only current work diagnostics.')
            definitions = training_recording_definitions(columns, dict(provider.loss_metadata()), column_definitions)
            for key in ('training_loss_order', 'training_total_order'):
                if set(definitions[key]) != set(inherited[key]) or len(definitions[key]) != len(inherited[key]):
                    raise ValueError('The child cannot change objective component identities.')
                definitions[key] = copy.deepcopy(inherited[key])
            if len(definitions['training_loss_order']) != 11:
                raise ValueError('The supported response source must record its eleven objective components.')
            for name, old in inherited['training_column_definitions'].items():
                if name != 'train_losses.field_response/difference' and definitions['training_column_definitions'].get(name) != old:
                    raise ValueError(f'The child changed the inherited scalar definition {name!r}.')
            for name, old in inherited['terms'].items():
                if name != 'field_response/difference' and definitions['terms'].get(name) != old:
                    raise ValueError(f'The child changed inherited objective {name!r}.')
            epoch = source['epoch']
            committed = source.get('committed_validation_rows')
            if type(committed) is not int or committed <= 0:
                raise ValueError('The source must record its committed validation row count.')
            history_bytes, history = _read_prefix(parent_layout.read_path('history.csv'), epoch,
                                                   expected_columns=inherited['training_columns'])
            validation_bytes, validation = _read_prefix(parent_layout.read_path('validation.csv'), committed,
                                                         expected_columns=VALIDATION_COLUMNS)
            if (history_bytes != parent_layout.read_path('history.csv').read_bytes()
                    or validation_bytes != parent_layout.read_path('validation.csv').read_bytes()
                    or [int(row['epoch']) for row in history] != list(range(1, epoch + 1))
                    or any(int(row['epoch']) > epoch for row in validation)):
                raise ValueError('The source committed records do not end at its stopped checkpoint.')
            sampler = source['sampler_state']
            if any(int(row['case_visits']) != sampler['case_visits_this_epoch']
                   or int(row['optimizer_updates']) != sampler['optimizer_updates_this_epoch'] for row in history):
                raise ValueError('The source history visit/update counts disagree with its sampler.')
            selector = 'validation.' + identity['selection_policy']['field_metric']
            scores = [(int(row['epoch']), float(row['value'])) for row in validation
                      if row['partition'] == 'VALIDATION' and not row['case_id'] and not row['member_id']
                      and row['metric'] == selector]
            boundary = [score for age, score in scores if age == epoch]
            historical_score = float(source['best_field_score'])
            selected_path = parent_layout.read_path('best_by_field_mse_model.pt')
            selected = load_trusted_checkpoint(selected_path, map_location='cpu')
            if (len(boundary) != 1 or not math.isfinite(boundary[0]) or not math.isfinite(historical_score)
                    or not scores or historical_score != min(score for _, score in scores)
                    or (selected.get('epoch'), historical_score) not in scores
                    or selected.get('best_field_score') != historical_score
                    or not _saved_identity_matches(selected.get('experiment_identity'), source['experiment_identity'])):
                raise ValueError('The exact boundary and historical selector must agree with committed validation and selection.')
            _check_selected_model(selected, source, parent_layout)
            multiplier = recipe['thermal_field_response']['difference_contribution_multiplier']
            tile_before = source['experiment_identity']['recipe']['member_routing']['model']['query_tile_size']
            tile_after = recipe['member_routing']['model']['query_tile_size']
            receipt = {'kind': 'field_response_child', 'source_checkpoint': str(path), 'inherited_through_epoch': epoch,
                'inherited_branch_parent': copy.deepcopy(source.get('branch_parent')),
                'child_definitions_begin_epoch': epoch + 1,
                'history_copy': 'All inherited cell values and column order retained; newly available work diagnostics are blank. Exact original history retained separately.',
                'added_work_diagnostic_columns': list(added_columns),
                'original_history': 'inherited_history_original.csv',
                'recording_definition_intervals': [*inherited_intervals,
                    {'start_epoch': epoch + 1, 'end_epoch': None, 'objective_stage': 'field_response',
                     'difference_contribution_multiplier': multiplier,
                     'recording_definitions': '../configs/metric_definitions.json'}],
                'selector': {'metric': selector, 'scope': f'boundary epoch {epoch} and subsequent child epochs',
                    'boundary_epoch': epoch, 'boundary_score': boundary[0], 'historical_best_epoch': selected['epoch'],
                    'historical_best_score': historical_score, 'historical_best_checkpoint': str(selected_path.resolve())},
                'query_tile_size_before': tile_before, 'query_tile_size': tile_after,
                'execution_note': 'A changed query tile is a separately qualified execution change; floating-point order may differ.',
                'calibration': copy.deepcopy(source['provider_training_state']['field_response']['calibration'])}
            payload = copy.deepcopy(source)
            payload.update(experiment_identity=identity, best_field_score=boundary[0], branch_parent=receipt,
                           pending_publications={'best_field': True, 'milestone': False})
            payload.pop('history', None)
            payload.pop('best_response_guarded_selection', None)
            layout = RunLayout(output)
            _atomic_json(output / 'artifact_layout.json', {'artifact_layout_version': 1,
                'run_dir': str(output), 'training_output_policy': 'csv_v3'})
            _atomic_json(layout.write_path('resolved_config.json'), recipe)
            _atomic_json(layout.write_path('experiment_identity.json'), identity)
            _atomic_json(layout.write_path('metric_definitions.json', category='configs'), definitions)
            append_scalar_rows(layout.write_path('history.csv'), columns, [{**row, **{name: '' for name in added_columns}} for row in history])
            for name, data in [('validation.csv', validation_bytes), ('inherited_history_original.csv', history_bytes),
                               *inherited_files]:
                destination = output / 'metrics' / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
            _atomic_json(output / 'metrics/field_response_branch.json', receipt)
            _atomic_torch_save(layout.write_path('latest_model.pt'), payload)
            _publish_csv_checkpoint(layout, payload)
            if render_curves:
                _render_loss_curves(read_training_history(layout.write_path('history.csv')),
                    layout.write_path('loss_curves.png').parent, engine.selection.field_metric,
                    loss_metadata=dict(provider.loss_metadata()), provider_identity=identity['provider_identity'],
                    metadata_output=output / 'metrics', history_branch=receipt, separate_totals=True)
            return receipt
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
