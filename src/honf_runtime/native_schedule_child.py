"""Bootstrap a completed, coupled-native CSV run as a reader-policy child.

The result is a new CSV run and is resumed through the ordinary trainer.  This
does not add a generic CSV branch or alter the historical epoch-ten bootstrap.
"""
from __future__ import annotations

import copy
import csv
import io
import json
import math
import os
import random
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .compat import load_trusted_checkpoint
from .coupled_initialization import _same
from .run_layout import RunLayout
from .scalar_history import VALIDATION_COLUMNS, training_recording_definitions
from .state_priority import recording_columns_and_definitions
from .training_output import _native_reader_history_intervals
from .unified_training import (
    SamplingKey, _atomic_json, _atomic_torch_save, _engine_config_payload,
    _extend_observation_checkpoints, _optimizer_spec_payload, _publish_csv_checkpoint, _render_loss_curves,
    _resume_identity_amendment, _sampling_dataset_id, read_training_history,
)

_PROJECT = Path(__file__).resolve().parents[2]
_BRANCH_KINDS = ('native_only_epoch_1000_reader_schedule_child', 'native_only_reader_schedule_child')
_BASE_COLUMNS = ('epoch', 'phase', 'arm', 'temperature', 'case_visits', 'optimizer_updates',
                 'microbatches', 'partial_update_cases', 'train_seconds', 'train_loss_total')
_SAMPLED_DESCRIPTION = (' TRAIN executes one probability-weighted sampled reader per effective batch; '
                        'validation executes and averages both readers.')
_DUAL_DESCRIPTION = ' TRAIN and validation average full and restricted readers.'


def _validate_rng_state(state):
    """Check saved CPU RNGs without changing process state or selecting a GPU."""
    try:
        if not isinstance(state, Mapping):
            raise TypeError('RNG state must be a mapping')
        random.Random().setstate(state['python'])
        np.random.RandomState().set_state(state['numpy'])
        torch.Generator(device='cpu').set_state(state['torch_cpu'].cpu())
        if 'torch_cuda' in state and (not isinstance(state['torch_cuda'], (tuple, list))
                or not state['torch_cuda'] or any(not torch.is_tensor(item) or item.dtype != torch.uint8
                or item.ndim != 1 or item.numel() == 0 for item in state['torch_cuda'])):
            raise ValueError('Invalid saved CUDA RNG states')
    except (KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
        raise ValueError('The source RNG recovery state is incomplete or malformed.') from exc


def _validate_provider_state(source, finite):
    """Check the counters and clocks consumed by the native reader on resume."""
    state = source['provider_training_state']
    nested = state.get('native') if finite is not None and isinstance(state, Mapping) else state
    coupled = nested.get('coupled_native') if isinstance(nested, Mapping) else None
    counters = ('full_draws', 'restricted_draws', 'dual_draws', 'pair_presentations')
    sampler = source['sampler_state']
    if (not isinstance(coupled, Mapping) or coupled.get('schema') != 'coupled_native_training_state_v1'
            or 'calibration' not in coupled
            or any(type(coupled.get(key)) is not int or coupled[key] < 0 for key in counters)
            or coupled.get('last_epoch') != source['epoch']
            or type(sampler.get('optimizer_updates_this_epoch')) is not int
            or coupled.get('last_update') != sampler['optimizer_updates_this_epoch'] - 1
            or coupled.get('last_reader') not in ('full', 'restricted', 'dual')):
        raise ValueError('The source coupled-native provider state or its clocks are incomplete.')
    if finite is not None:
        attachment = state.get('finite_observations')
        counters = ('case_presentations', 'pair_presentations', 'full_draws', 'restricted_draws')
        if (not isinstance(attachment, Mapping) or attachment.get('schema') != 'finite_observation_training_state_v1'
                or 'calibration' not in attachment
                or any(type(attachment.get(key)) is not int or attachment[key] < 0 for key in counters)
                or attachment.get('last_epoch') != source['epoch']
                or attachment.get('last_update') != sampler['optimizer_updates_this_epoch'] - 1
                or attachment.get('last_reader') not in ('full', 'restricted', 'dual')):
            raise ValueError('The disabled finite-observation provider state or its clocks are incomplete.')


def validate_source(source_checkpoint, source, total_epochs):
    """Validate the completed saved native profile and required run resources."""
    path = Path(source_checkpoint).expanduser().resolve(strict=True)
    identity = source.get('experiment_identity', {})
    recipe = identity.get('recipe', {})
    epoch = source.get('epoch')
    if (type(epoch) is not int or epoch < 1 or type(total_epochs) is not int or total_epochs <= epoch
            or path.parent.name != 'checkpoints'):
        raise ValueError('The child horizon must advance a completed checkpoint in a saved run.')
    observation = recipe.get('observation_response', {})
    finite = recipe.get('finite_observations')
    attachments = (recipe, identity.get('provider_identity', {}))
    if any(isinstance(owner.get(name), Mapping) and owner[name].get('enabled', False) is not False
           for owner in attachments for name in ('state_response', 'thermal_state_response')):
        raise ValueError('Active state-response attachments are unsupported in native-only children.')
    if (source.get('current_epoch') != epoch or source.get('workflow') != identity.get('workflow')
            or source.get('checkpoint_schema_version') != 2
            or recipe.get('training_profile') != 'observation_response'
            or observation.get('mode') != 'coupled_native'
            or observation.get('variant') != 'native_control'
            or observation.get('enabled', True) is not True
            or observation.get('reader_policy') not in ('sampled_equal_probability', 'dual')
            or observation.get('full_reader_probability') != .5
            or observation.get('response_update_scope') != 'disabled'
            or (finite is not None and (not isinstance(finite, dict)
                or finite.get('variant') != 'disabled' or finite.get('native_sampling') != 'coupled_native'))):
        raise ValueError('The source must be a supported native-only coupled reader checkpoint.')
    sampler = source.get('sampler_state', {})
    if (sampler.get('completed_epoch') != epoch or sampler.get('next_epoch') != epoch + 1
            or sampler.get('next_case_cursor') != 0
            or identity.get('engine_config', {}).get('sampling_version') != SamplingKey.CASE_EPOCH_VERSION
            or identity.get('engine_config', {}).get('total_epochs') != epoch):
        raise ValueError('The source must have a consistent completed-epoch sampler and terminal horizon.')
    for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'provider_training_state',
                'optimizer_group_names', 'optimizer_schedule_contract'):
        if key not in source or not source[key]:
            raise ValueError(f'The source is missing recovery state: {key}.')
    _validate_rng_state(source['rng_state'])
    _validate_provider_state(source, finite)
    if source.get('history_path') != 'metrics/history.csv':
        raise ValueError('The source checkpoint must reference its committed CSV history.')
    run = path.parent.parent
    marker = run / 'artifact_layout.json'
    if not marker.is_file() or json.loads(marker.read_text()).get('training_output_policy') != 'csv_v3':
        raise ValueError('The source run must use the saved csv_v3 output contract.')
    layout = RunLayout(run)
    saved_recipe = json.loads(layout.read_path('resolved_config.json').read_text())
    saved_identity = json.loads(layout.read_path('experiment_identity.json').read_text())
    if (saved_recipe != recipe
            or not _same_selector_identity(saved_identity, json.loads(json.dumps(identity)))):
        raise ValueError('The saved source recipe or identity disagrees with its checkpoint.')
    dataset = recipe.get('dataset')
    if isinstance(dataset, Mapping):
        for key in ('data_path', 'manifest_path', 'base_recipe_path'):
            value = dataset.get(key)
            if value:
                resource = (_PROJECT / value.removeprefix('project://') if value.startswith('project://')
                            else Path(value).expanduser())
                if not resource.is_file():
                    raise FileNotFoundError(f'The declared dataset resource is unavailable: {resource}')
    if finite is not None:
        pointer_path = layout.read_path('finite_observation_objective.json', category='configs')
        _validate_finite_pointer(json.loads(pointer_path.read_text()), pointer_path.parent, identity,
                                 source['provider_training_state'])
    return path


def child_recipe(source, output, reader_policy, *, storage_root=None, name=None, formal_alias=None):
    """Derive the child configuration; native scientific settings stay intact."""
    if reader_policy not in ('sampled_equal_probability', 'dual'):
        raise ValueError('Choose sampled_equal_probability or dual native reading.')
    output = Path(output).expanduser().resolve()
    name = output.name if name is None else name
    if (not isinstance(name, str) or len(name) < 2 or Path(name).name != name
            or not any(character.isalpha() for character in name)):
        raise ValueError('The child needs a descriptive run name.')
    if formal_alias is not None and type(formal_alias) is not bool:
        raise ValueError('formal_alias must be boolean when specified.')
    recipe = copy.deepcopy(source['experiment_identity']['recipe'])
    recipe['name'] = name
    recipe['observation_response']['reader_policy'] = reader_policy
    storage = recipe['storage']
    storage['output_root'] = str(Path(storage_root or output.parent).expanduser().resolve())
    if formal_alias is not None:
        if formal_alias and recipe['training']['membership'] != 'full_train600':
            raise ValueError('Only the formal TRAIN600 child can have a formal forward-run alias.')
        storage['formal_forward_run_alias'] = formal_alias
    return recipe


def _read_prefix(path, rows, *, expected_columns=None):
    """Read exact complete CSV bytes through a checkpoint without rewriting them."""
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    if len(lines) < rows + 1 or any(not line.endswith(b'\n') for line in lines[:rows + 1]):
        raise ValueError(f'{path} is missing committed complete CSV records.')
    prefix = b''.join(lines[:rows + 1])
    records = list(csv.reader(io.StringIO(prefix.decode('utf-8'), newline='')))
    header, body = records[0], records[1:]
    if (not header or header[0] != 'epoch' or len(header) != len(set(header))
            or any(len(row) != len(header) for row in body)
            or (expected_columns is not None and header != list(expected_columns))):
        raise ValueError(f'{path} has an incompatible or malformed committed header/row.')
    return prefix, [dict(zip(header, row)) for row in body]


def _normalized_definitions(definitions):
    """Normalize only the known description of the changed reader operation."""
    result = copy.deepcopy(definitions)
    for term in result.get('terms', {}).values():
        if isinstance(term, dict) and isinstance(term.get('formula'), str):
            term['formula'] = term['formula'].replace(_SAMPLED_DESCRIPTION, _DUAL_DESCRIPTION)
    for definition in result.get('training_column_definitions', {}).values():
        if isinstance(definition, dict) and isinstance(definition.get('meaning'), str):
            definition['meaning'] = definition['meaning'].replace(_SAMPLED_DESCRIPTION, _DUAL_DESCRIPTION)
    return result


def _validate_finite_pointer(pointer, directory, identity, provider_state):
    """Check the disabled objective, retained calibration and shared definition."""
    from .finite_observation_task import _json_value

    if pointer.get('schema') != 'finite_observation_run_definition_v1':
        raise ValueError('The inherited finite-observation definition is malformed.')
    source_definitions = Path(pointer['source_definitions']).expanduser()
    if not source_definitions.is_absolute():
        source_definitions = directory / source_definitions
    if not source_definitions.is_file():
        raise ValueError('The existing shared finite-observation definitions are unavailable.')
    objective = _json_value(identity['provider_identity']['finite_observations'])
    calibration = provider_state['finite_observations']['calibration']
    if (pointer.get('objective') != objective or pointer.get('calibration') != _json_value(calibration)
            or objective.get('variant') != 'disabled'):
        raise ValueError('The inactive finite attachment or its retained calibration changed.')
    return source_definitions.resolve()


def _inherited_finite_pointer(source_run, source, identity):
    """Reuse the inactive parent's physical observation definitions by reference."""
    path = RunLayout(source_run).read_path('finite_observation_objective.json', category='configs')
    pointer = json.loads(path.read_text())
    shared = _validate_finite_pointer(pointer, path.parent, source['experiment_identity'],
                                      source['provider_training_state'])
    current_objective = identity['provider_identity']['finite_observations']
    expected = copy.deepcopy(pointer['objective'])
    expected['reader_policy'] = identity['recipe']['observation_response']['reader_policy']
    if expected != current_objective:
        raise ValueError('The inactive finite attachment changed beyond its reader policy.')
    pointer['source_definitions'] = str(shared)
    pointer['objective'] = current_objective
    return pointer


def validate_inherited_finite_pointer(output, checkpoint, provider):
    """Validate the one supported inactive attachment without rebuilding its source file."""
    output = Path(output).resolve()
    branch = checkpoint.get('branch_parent', {})
    receipt = json.loads((output / 'metrics/native_reader_branch.json').read_text())
    if branch != receipt or branch.get('kind') not in _BRANCH_KINDS:
        raise ValueError('The inactive finite attachment requires its saved native-child receipt.')
    identity = checkpoint['experiment_identity']
    if not _same(identity['provider_identity'], dict(provider.identity_payload())):
        raise ValueError('The child provider differs from its saved identity.')
    path = RunLayout(output).read_path('finite_observation_objective.json', category='configs')
    _validate_finite_pointer(json.loads(path.read_text()), path.parent, identity,
                             checkpoint['provider_training_state'])


def _child_identity(source, recipe, model, provider, engine):
    parent = source['experiment_identity']
    old_recipe = parent['recipe']
    source_epoch = source['epoch']
    checkpoints = _extend_observation_checkpoints(parent['engine_config']['checkpoint_epochs'],
                                                   source_epoch, engine.config.total_epochs)
    if list(engine.config.checkpoint_epochs) != checkpoints:
        raise ValueError('The native child must retain declared checkpoints and future 100-epoch milestones.')
    expected_recipe = copy.deepcopy(old_recipe)
    expected_recipe['name'] = recipe['name']
    expected_recipe['observation_response']['reader_policy'] = recipe['observation_response']['reader_policy']
    for key in ('output_root', 'max_output_bytes', 'max_peak_temporary_bytes', 'formal_forward_run_alias'):
        expected_recipe['storage'][key] = recipe['storage'][key]
    if expected_recipe != recipe:
        raise ValueError('A native child cannot change data, model, objective, sampling or optimizer recipe.')
    provider.load_training_state_dict(copy.deepcopy(source['provider_training_state']))
    model.load_state_dict(source['model_state_dict'], strict=True)
    specs = tuple(provider.optimizer_groups(model, source['arm'], engine.config.stage_for_epoch(source_epoch + 1)))
    schedule = [_optimizer_spec_payload(spec) for spec in specs]
    if schedule != source['optimizer_schedule_contract'] or schedule != parent['optimizer_schedule_contract']:
        raise ValueError('The native child must retain the exact named optimizer schedule.')
    optimizer = source['optimizer_state_by_name']
    groups = [{'name': spec.name, 'parameter_names': list(spec.parameter_names)} for spec in specs]
    if (not isinstance(optimizer, Mapping) or optimizer.get('groups') != groups
            or source['optimizer_group_names'] != [spec.name for spec in specs]
            or not isinstance(optimizer.get('state_by_name'), Mapping) or not optimizer['state_by_name']):
        raise ValueError('The source optimizer groups or moments are incomplete.')
    parameters = dict(model.named_parameters())
    active = {name for group in groups for name in group['parameter_names']}
    if set(optimizer['state_by_name']) != active:
        raise ValueError('The source optimizer moments do not cover every named parameter.')
    for name, state in optimizer['state_by_name'].items():
        if (name not in active or name not in parameters or not isinstance(state, Mapping)
                or not {'step', 'exp_avg', 'exp_avg_sq'} <= state.keys()
                or any(not torch.is_tensor(state[key]) or state[key].shape != parameters[name].shape
                       for key in ('exp_avg', 'exp_avg_sq'))):
            raise ValueError(f'The source optimizer moments are incompatible for {name!r}.')
        step = state['step']
        if torch.is_tensor(step):
            if step.numel() != 1:
                raise ValueError(f'The source optimizer step is invalid for {name!r}.')
            step = step.item()
        if (isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step)
                or step < 1 or int(step) != step):
            raise ValueError(f'The source optimizer step is invalid for {name!r}.')
    provider_identity = dict(provider.identity_payload())
    identity = {'workflow': parent['workflow'], 'recipe': copy.deepcopy(recipe),
                'provider_identity': provider_identity, 'engine_config': _engine_config_payload(engine.config),
                'selection_policy': asdict(engine.selection), 'optimizer_schedule_contract': schedule}
    epoch_mapping = engine.sampler_epoch_contract()
    if epoch_mapping is not None:
        identity['sampler_epoch_mapping'] = dict(epoch_mapping)
    identity['sampling_dataset_id'] = _sampling_dataset_id(provider_identity)
    expected = copy.deepcopy(parent)
    expected['recipe'] = copy.deepcopy(recipe)
    expected['engine_config']['total_epochs'] = engine.config.total_epochs
    expected['engine_config']['checkpoint_epochs'] = engine.config.checkpoint_epochs
    # A provider may retain the base recipe used by its adapter. Preserve all
    # of that base recipe except these explicitly scoped identity settings.
    parent_provider = expected['provider_identity']
    child_provider = provider_identity
    for key in ('name',):
        if key in parent_provider.get('recipe', {}):
            parent_provider['recipe'][key] = child_provider['recipe'][key]
    for key in ('output_root', 'max_output_bytes', 'max_peak_temporary_bytes', 'formal_forward_run_alias'):
        if key in parent_provider.get('recipe', {}).get('storage', {}):
            parent_provider['recipe']['storage'][key] = child_provider['recipe']['storage'][key]
    if 'reader_policy' in parent_provider.get('recipe', {}).get('observation_response', {}):
        parent_provider['recipe']['observation_response']['reader_policy'] = recipe['observation_response']['reader_policy']
    parent_provider['observation_response']['reader_policy'] = recipe['observation_response']['reader_policy']
    if 'finite_observations' in parent_provider:
        parent_provider['finite_observations']['reader_policy'] = recipe['observation_response']['reader_policy']
    if not _same(expected, identity):
        raise ValueError('The native child changed provider, normalization, case order, sampler, selection or engine settings.')
    return identity


def _inherited_intervals(source_run, source, expected_definitions):
    """Copy every source-owned definition interval into the new child's metrics."""
    metrics = source_run / 'metrics'
    source_epoch = source['epoch']
    current = RunLayout(source_run).read_path('metric_definitions.json', category='configs')
    current_bytes = current.read_bytes()
    current_definitions = json.loads(current_bytes)
    if _normalized_definitions(current_definitions) != _normalized_definitions(expected_definitions):
        raise ValueError('The native child changed ordered columns, loss order or semantics beyond the reader boundary.')
    branch = source.get('branch_parent')
    if branch is None:
        intervals = [{'start_epoch': 1, 'end_epoch': source_epoch,
                      'reader_policy': source['experiment_identity']['recipe']['observation_response']['reader_policy'],
                      'recording_definitions': '../configs/metric_definitions.json',
                      'definitions': current_definitions}]
    elif isinstance(branch, Mapping) and branch.get('kind') in _BRANCH_KINDS:
        receipt_path = metrics / 'native_reader_branch.json'
        if json.loads(receipt_path.read_text()) != branch:
            raise ValueError('The source checkpoint and native-reader receipt disagree.')
        intervals = _native_reader_history_intervals(branch, metrics)
        if intervals[-1]['reader_policy'] != source['experiment_identity']['recipe']['observation_response']['reader_policy']:
            raise ValueError('The source reader policy disagrees with its saved history intervals.')
    else:
        raise ValueError('The source has an unsupported inherited branch history.')
    copied = []
    for interval in intervals:
        start = interval['start_epoch']
        end = min(source_epoch, interval['end_epoch'] or source_epoch)
        if start > end:
            continue
        if _normalized_definitions(interval['definitions']) != _normalized_definitions(expected_definitions):
            raise ValueError('An inherited recording interval has incompatible native definitions.')
        raw = (metrics / interval['recording_definitions']).read_bytes()
        copied.append((start, end, interval['reader_policy'], raw))
    if not copied or copied[-1][1] != source_epoch:
        raise ValueError('Inherited recording intervals do not reach the source checkpoint.')
    records, files = [], []
    for index, (start, end, policy, raw) in enumerate(copied):
        name = ('inherited_recording_definitions.json' if index == len(copied) - 1
                else f'inherited_recording_definitions_{index + 1:03d}.json')
        records.append({'start_epoch': start, 'end_epoch': end, 'reader_policy': policy,
                        'recording_definitions': name})
        files.append((name, raw))
    return records, files


def _same_selector_identity(selected, current):
    """Allow only a saved same-lineage execution-horizon extension."""
    if not isinstance(selected, Mapping):
        return False
    old, new = (json.loads(json.dumps(value)) for value in (selected, current))
    if old == new:
        return True
    try:
        amendment = _resume_identity_amendment(old, new, allow_horizon_extension=True)
    except ValueError:
        return False
    return amendment is not None and amendment.get('kind') == 'explicit_observation_response_horizon_extension'


def _check_selected_model(selected, source, parent_layout):
    """Bind the selected score to a usable model and any saved same-epoch state."""
    model = selected.get('model_state_dict')
    source_model = source['model_state_dict']
    if not isinstance(model, Mapping) or model.keys() != source_model.keys():
        raise ValueError('The source best checkpoint is missing its compatible model state.')
    for name, value in model.items():
        reference = source_model[name]
        if (torch.is_tensor(reference) != torch.is_tensor(value)
                or (torch.is_tensor(reference) and (value.shape != reference.shape or value.dtype != reference.dtype))):
            raise ValueError(f'The source best checkpoint has incompatible model state for {name!r}.')
    epoch = selected['epoch']
    if epoch == source['epoch']:
        checkpoint = source
    else:
        milestone = parent_layout.read_path(f'epoch_{epoch:04d}_model.pt')
        checkpoint = load_trusted_checkpoint(milestone, map_location='cpu') if milestone.is_file() else None
    if checkpoint is not None and (checkpoint.get('epoch') != epoch
            or not _same(model, checkpoint.get('model_state_dict'))):
        raise ValueError('The source best checkpoint model differs from its same-epoch state.')


def initialize_native_schedule_child(source_checkpoint, output, recipe, model, provider, engine, *,
                                     render_curves=True):
    """Write independent committed CSV prefixes and a resumable child state."""
    source_path = Path(source_checkpoint).expanduser().resolve(strict=True)
    source_stat = source_path.stat()
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    validate_source(source_path, source, engine.config.total_epochs)
    source_run = source_path.parent.parent
    output = Path(output).expanduser().resolve()
    if (output == source_run or output.is_relative_to(source_run) or source_run.is_relative_to(output)
            or (output.exists() and (not output.is_dir() or any(output.iterdir())))):
        raise ValueError('A native child requires a distinct empty output directory.')
    identity = _child_identity(source, recipe, model, provider, engine)
    parent_layout = RunLayout(source_run)
    finite_pointer = (_inherited_finite_pointer(source_run, source, identity)
                      if 'finite_observations' in recipe else None)
    declared, column_definitions = recording_columns_and_definitions(provider)
    columns = (*_BASE_COLUMNS, *(f'learning_rates.{name}' for name in source['optimizer_group_names']), *declared)
    definitions = training_recording_definitions(columns, dict(provider.loss_metadata()), column_definitions)
    intervals, inherited_files = _inherited_intervals(source_run, source, definitions)
    source_epoch = source['epoch']
    committed = source.get('committed_validation_rows')
    if type(committed) is not int or committed <= 0:
        raise ValueError('The source must record its committed validation row count.')
    history_bytes, history = _read_prefix(parent_layout.read_path('history.csv'), source_epoch, expected_columns=columns)
    validation_bytes, validation = _read_prefix(parent_layout.read_path('validation.csv'), committed,
                                                expected_columns=VALIDATION_COLUMNS)
    if [int(row['epoch']) for row in history] != list(range(1, source_epoch + 1)):
        raise ValueError('The inherited history must contain every committed epoch through the source checkpoint.')
    if any(int(row['epoch']) > source_epoch for row in validation):
        raise ValueError('The committed validation prefix extends beyond the source checkpoint.')
    sampler = source['sampler_state']
    if any(int(row['case_visits']) != sampler['case_visits_this_epoch']
           or int(row['optimizer_updates']) != sampler['optimizer_updates_this_epoch'] for row in history):
        raise ValueError('The committed visit/update counts do not match the source sampler.')
    selector = 'validation.' + identity['selection_policy']['field_metric']
    scores = [(int(row['epoch']), float(row['value'])) for row in validation
              if row['partition'] == 'VALIDATION' and not row['case_id'] and not row['member_id']
              and row['metric'] == selector]
    boundary_scores = [score for epoch, score in scores if epoch == source_epoch]
    historical_score = float(source['best_field_score'])
    branch = source.get('branch_parent') or {}
    scope_start = branch.get('selector', {}).get('boundary_epoch', 1)
    if type(scope_start) is not int or not 1 <= scope_start <= source_epoch:
        raise ValueError('The source selector scope is invalid.')
    scoped = [(epoch, score) for epoch, score in scores if scope_start <= epoch <= source_epoch]
    historical_checkpoint = parent_layout.read_path('best_by_field_mse_model.pt')
    historical_state = load_trusted_checkpoint(historical_checkpoint, map_location='cpu')
    historical_epoch = historical_state.get('epoch')
    if (len(boundary_scores) != 1 or not math.isfinite(boundary_scores[0])
            or not scoped or any(not math.isfinite(score) for _, score in scoped)
            or not math.isfinite(historical_score) or historical_score != min(score for _, score in scoped)
            or (historical_epoch, historical_score) not in scoped
            or historical_state.get('best_field_score') != historical_score
            or not _same_selector_identity(historical_state.get('experiment_identity'), source['experiment_identity'])):
        raise ValueError('The exact boundary and scoped best selector rows must agree with the source best checkpoint.')
    _check_selected_model(historical_state, source, parent_layout)
    receipt = {'kind': 'native_only_reader_schedule_child',
               'source_checkpoint': str(source_path), 'inherited_through_epoch': source_epoch,
               'inherited_reader_policy': source['experiment_identity']['recipe']['observation_response']['reader_policy'],
               'child_reader_policy': recipe['observation_response']['reader_policy'],
               'inherited_recording_definitions': 'inherited_recording_definitions.json',
               'child_recording_definitions': '../configs/metric_definitions.json',
               'child_definitions_begin_epoch': source_epoch + 1,
               'recording_definition_intervals': [*intervals,
                   {'start_epoch': source_epoch + 1, 'end_epoch': None,
                    'reader_policy': recipe['observation_response']['reader_policy'],
                    'recording_definitions': '../configs/metric_definitions.json'}],
               'selector': {'metric': selector, 'scope': f'boundary epoch {source_epoch} and subsequent child epochs',
                            'boundary_epoch': source_epoch, 'boundary_score': boundary_scores[0],
                            'historical_scope_start_epoch': scope_start,
                            'historical_best_epoch': historical_epoch, 'historical_best_score': historical_score,
                            'historical_best_checkpoint': str(historical_checkpoint.resolve())},
               'changed_operation': 'Native reader policy and declared execution horizon; original native objective and optimizer schedule retained.',
               'finite_observation_attachment': 'retained disabled state' if 'finite_observations' in recipe else 'absent'}
    after = source_path.stat()
    if (source_stat.st_ino, source_stat.st_size, source_stat.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('The source checkpoint changed while preparing its child.')
    payload = copy.deepcopy(source)
    payload.update(experiment_identity=identity, best_field_score=boundary_scores[0], branch_parent=receipt,
                   pending_publications={'best_field': True, 'milestone': True})
    payload.pop('history', None)
    payload.pop('best_response_guarded_selection', None)
    layout = RunLayout(output)
    _atomic_json(output / 'artifact_layout.json', {'artifact_layout_version': 1,
        'run_dir': str(output), 'training_output_policy': 'csv_v3'})
    _atomic_json(layout.write_path('resolved_config.json'), recipe)
    _atomic_json(layout.write_path('experiment_identity.json'), identity)
    _atomic_json(layout.write_path('metric_definitions.json', category='configs'), definitions)
    if finite_pointer is not None:
        _atomic_json(layout.write_path('finite_observation_objective.json', category='configs'), finite_pointer)
    for name, data in [('history.csv', history_bytes), ('validation.csv', validation_bytes), *inherited_files]:
        path = output / 'metrics' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    _atomic_json(output / 'metrics/native_reader_branch.json', receipt)
    _atomic_torch_save(layout.write_path('latest_model.pt'), payload)
    _publish_csv_checkpoint(layout, payload)
    if render_curves:
        _render_loss_curves(read_training_history(layout.write_path('history.csv')),
            layout.write_path('loss_curves.png').parent, engine.selection.field_metric,
            loss_metadata=dict(provider.loss_metadata()), provider_identity=identity['provider_identity'],
            metadata_output=output / 'metrics', history_branch=receipt, separate_totals=True)
    return receipt
