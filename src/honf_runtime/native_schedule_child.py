"""Bootstrap the two supported native-only epoch-1000 continuations.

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
from dataclasses import asdict
from pathlib import Path

from .compat import load_trusted_checkpoint
from .coupled_initialization import _same
from .run_layout import RunLayout
from .scalar_history import VALIDATION_COLUMNS, training_recording_definitions
from .state_priority import recording_columns_and_definitions
from .unified_training import (
    SamplingKey, _atomic_json, _atomic_torch_save, _engine_config_payload,
    _optimizer_spec_payload, _publish_csv_checkpoint, _render_loss_curves,
    _sampling_dataset_id, read_training_history,
)

_PROJECT = Path(__file__).resolve().parents[2]
_SOURCES = {
    'Count_Normalized_Environment_Read_Train150_R17_14': (
        _PROJECT / 'diagnostics/generated/r17_14_field_first_organization/runs/'
        'Count_Normalized_Environment_Read_Train150_R17_14/checkpoints/epoch_1000_model.pt',
        'fixed25_train150_dev22', 2000),
    'Native_State_Reference_Train600_R17_13': (
        _PROJECT / 'Trained_Results/ThermalChannel/HONF_Forward_Runs/'
        'Native_State_Reference_Train600_R17_13/checkpoints/epoch_1000_model.pt',
        'full_train600', 1100),
}
_BASE_COLUMNS = ('epoch', 'phase', 'arm', 'temperature', 'case_visits', 'optimizer_updates',
                 'microbatches', 'partial_update_cases', 'train_seconds', 'train_loss_total')
_SAMPLED_DESCRIPTION = (' TRAIN executes one probability-weighted sampled reader per effective batch; '
                        'validation executes and averages both readers.')
_DUAL_DESCRIPTION = ' TRAIN and validation average full and restricted readers.'


def validate_source(source_checkpoint, source, total_epochs):
    """Require the declared literal parent and a completed native-only state."""
    path = Path(source_checkpoint).expanduser().resolve(strict=True)
    identity = source.get('experiment_identity', {})
    recipe = identity.get('recipe', {})
    name = recipe.get('name')
    supported = _SOURCES.get(name)
    if (supported is None or path != supported[0].resolve(strict=True)
            or type(total_epochs) is not int or total_epochs != supported[2]):
        raise ValueError('Use the declared literal native epoch-1000 parent and its supported child horizon.')
    observation = recipe.get('observation_response', {})
    finite = recipe.get('finite_observations')
    if (source.get('epoch') != 1000 or source.get('current_epoch') != 1000
            or source.get('checkpoint_schema_version') != 2
            or recipe.get('training_profile') != 'observation_response'
            or recipe.get('training', {}).get('membership') != supported[1]
            or observation.get('mode') != 'coupled_native'
            or observation.get('variant') != 'native_control'
            or observation.get('reader_policy') != 'sampled_equal_probability'
            or observation.get('full_reader_probability') != .5
            or observation.get('response_update_scope') != 'disabled'
            or (finite is not None and (not isinstance(finite, dict)
                or finite.get('variant') != 'disabled' or finite.get('native_sampling') != 'coupled_native'))
            or (supported[1] == 'full_train600') != (finite is not None)):
        raise ValueError('The source must be the supported native-only sampled-reader checkpoint.')
    sampler = source.get('sampler_state', {})
    if (sampler.get('completed_epoch') != 1000 or sampler.get('next_epoch') != 1001
            or sampler.get('next_case_cursor') != 0
            or identity.get('engine_config', {}).get('sampling_version') != SamplingKey.CASE_EPOCH_VERSION
            or identity.get('engine_config', {}).get('total_epochs') != 1000):
        raise ValueError('The source sampler and absolute clocks must end at epoch 1000.')
    for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'provider_training_state',
                'optimizer_group_names', 'optimizer_schedule_contract'):
        if key not in source:
            raise ValueError(f'The source is missing recovery state: {key}.')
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
    # Round-owned budgets are at most 8 GiB retained and 2 GiB temporary.
    storage['max_output_bytes'] = min(storage['max_output_bytes'], 8 * 1024**3)
    storage['max_peak_temporary_bytes'] = min(storage['max_peak_temporary_bytes'], 2 * 1024**3)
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


def _inherited_finite_pointer(source_run, source, identity):
    """Reuse the inactive parent's physical observation definitions by reference."""
    from .finite_observation_task import _json_value

    path = RunLayout(source_run).read_path('finite_observation_objective.json', category='configs')
    pointer = json.loads(path.read_text())
    if pointer.get('schema') != 'finite_observation_run_definition_v1':
        raise ValueError('The inherited finite-observation definition is malformed.')
    source_definitions = Path(pointer['source_definitions']).expanduser()
    if not source_definitions.is_absolute():
        source_definitions = path.parent / source_definitions
    if not source_definitions.is_file():
        raise ValueError('The existing shared finite-observation definitions are unavailable.')
    current_objective = _json_value(identity['provider_identity']['finite_observations'])
    expected_objective = copy.deepcopy(pointer['objective'])
    expected_objective['reader_policy'] = identity['recipe']['observation_response']['reader_policy']
    calibration = source['provider_training_state']['finite_observations']['calibration']
    if (expected_objective != current_objective or pointer.get('calibration') != _json_value(calibration)
            or current_objective.get('variant') != 'disabled'):
        raise ValueError('The inactive finite attachment or its retained calibration changed.')
    pointer['objective'] = current_objective
    return pointer


def validate_inherited_finite_pointer(output, checkpoint, provider):
    """Validate the one supported inactive attachment without rebuilding its source file."""
    output = Path(output).resolve()
    branch = checkpoint.get('branch_parent', {})
    receipt = json.loads((output / 'metrics/native_reader_branch.json').read_text())
    if branch != receipt or branch.get('kind') != 'native_only_epoch_1000_reader_schedule_child':
        raise ValueError('The inactive finite attachment requires its saved native-child receipt.')
    source_path = Path(branch['source_checkpoint']).resolve(strict=True)
    formal_source = _SOURCES['Native_State_Reference_Train600_R17_13'][0].resolve(strict=True)
    if source_path != formal_source:
        raise ValueError('The inactive finite attachment does not reference the supported formal parent.')
    identity = checkpoint['experiment_identity']
    if not _same(identity['provider_identity'], dict(provider.identity_payload())):
        raise ValueError('The child provider differs from its saved identity.')
    expected = _inherited_finite_pointer(source_path.parent.parent, checkpoint, identity)
    path = RunLayout(output).read_path('finite_observation_objective.json', category='configs')
    if json.loads(path.read_text()) != expected:
        raise ValueError('The child finite-observation pointer differs from its retained source.')


def _child_identity(source, recipe, model, provider, engine):
    parent = source['experiment_identity']
    old_recipe = parent['recipe']
    if (tuple(parent['engine_config']['checkpoint_epochs']) != tuple(range(100, 1001, 100))
            or tuple(engine.config.checkpoint_epochs) != tuple(range(100, engine.config.total_epochs + 1, 100))):
        raise ValueError('The native child must retain the declared 100-epoch checkpoint cadence.')
    expected_recipe = copy.deepcopy(old_recipe)
    expected_recipe['name'] = recipe['name']
    expected_recipe['observation_response']['reader_policy'] = recipe['observation_response']['reader_policy']
    for key in ('output_root', 'max_output_bytes', 'max_peak_temporary_bytes', 'formal_forward_run_alias'):
        expected_recipe['storage'][key] = recipe['storage'][key]
    if expected_recipe != recipe:
        raise ValueError('A native child cannot change data, model, objective, sampling or optimizer recipe.')
    provider.load_training_state_dict(copy.deepcopy(source['provider_training_state']))
    model.load_state_dict(source['model_state_dict'], strict=True)
    specs = tuple(provider.optimizer_groups(model, source['arm'], engine.config.stage_for_epoch(1001)))
    schedule = [_optimizer_spec_payload(spec) for spec in specs]
    if schedule != source['optimizer_schedule_contract']:
        raise ValueError('The native child must retain the exact named optimizer schedule.')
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
    definitions_path = parent_layout.read_path('metric_definitions.json', category='configs')
    inherited_definitions_bytes = definitions_path.read_bytes()
    inherited = json.loads(inherited_definitions_bytes)
    declared, column_definitions = recording_columns_and_definitions(provider)
    columns = (*_BASE_COLUMNS, *(f'learning_rates.{name}' for name in source['optimizer_group_names']), *declared)
    definitions = training_recording_definitions(columns, dict(provider.loss_metadata()), column_definitions)
    if _normalized_definitions(inherited) != _normalized_definitions(definitions):
        raise ValueError('The native child changed ordered columns, loss order or semantics beyond the reader boundary.')
    committed = source.get('committed_validation_rows')
    if type(committed) is not int or committed <= 0:
        raise ValueError('The source must record its committed validation row count.')
    history_bytes, history = _read_prefix(parent_layout.read_path('history.csv'), 1000, expected_columns=columns)
    validation_bytes, validation = _read_prefix(parent_layout.read_path('validation.csv'), committed,
                                                expected_columns=VALIDATION_COLUMNS)
    if [int(row['epoch']) for row in history] != list(range(1, 1001)):
        raise ValueError('The inherited history must contain exactly the committed epochs 1 through 1000.')
    if any(int(row['epoch']) > 1000 for row in validation):
        raise ValueError('The committed validation prefix extends beyond the source checkpoint.')
    sampler = source['sampler_state']
    if any(int(row['case_visits']) != sampler['case_visits_this_epoch']
           or int(row['optimizer_updates']) != sampler['optimizer_updates_this_epoch'] for row in history):
        raise ValueError('The committed visit/update counts do not match the source sampler.')
    selector = 'validation.' + identity['selection_policy']['field_metric']
    scores = [(int(row['epoch']), float(row['value'])) for row in validation
              if row['partition'] == 'VALIDATION' and not row['case_id'] and not row['member_id']
              and row['metric'] == selector]
    boundary_scores = [score for epoch, score in scores if epoch == 1000]
    historical_score = float(source['best_field_score'])
    historical_epochs = [epoch for epoch, score in scores if score == historical_score]
    if (len(boundary_scores) != 1 or not math.isfinite(boundary_scores[0])
            or not historical_epochs or not math.isfinite(historical_score)):
        raise ValueError('The exact boundary and historical best selector rows are required.')
    historical_epoch = historical_epochs[0]
    historical_checkpoint = parent_layout.read_path(f'epoch_{historical_epoch:04d}_model.pt')
    if not historical_checkpoint.is_file():
        raise ValueError('The historical selector checkpoint is required as provenance.')
    receipt = {'kind': 'native_only_epoch_1000_reader_schedule_child',
               'source_checkpoint': str(source_path), 'inherited_through_epoch': 1000,
               'inherited_reader_policy': 'sampled_equal_probability',
               'child_reader_policy': recipe['observation_response']['reader_policy'],
               'inherited_recording_definitions': 'inherited_recording_definitions.json',
               'child_recording_definitions': '../configs/metric_definitions.json',
               'child_definitions_begin_epoch': 1001,
               'selector': {'metric': selector, 'scope': 'boundary epoch 1000 and subsequent child epochs',
                            'boundary_epoch': 1000, 'boundary_score': boundary_scores[0],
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
    for name, data in (('history.csv', history_bytes), ('validation.csv', validation_bytes),
                       ('inherited_recording_definitions.json', inherited_definitions_bytes)):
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
