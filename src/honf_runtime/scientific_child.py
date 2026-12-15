"""Independent raw-state children of the shared field-response training path.

The original case recipe and optimizer schedule stay intact. Only a descriptive
run identity, output location, execution horizon and an explicitly declared
supported-response attachment may change at this boundary.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from .compat import load_trusted_checkpoint
from .coupled_initialization import _same
from .field_response_child import _replace_child_values_with_parent
from .native_schedule_child import _BASE_COLUMNS, _check_selected_model, _read_prefix, _validate_rng_state
from .parameter_averaging import ParameterAveraging, parameter_averaging_recording_columns
from .run_layout import RunLayout
from .scalar_history import VALIDATION_COLUMNS, append_scalar_rows, training_recording_definitions
from .state_priority import recording_columns_and_definitions
from .unified_training import (SamplingKey, _atomic_json, _atomic_torch_save,
    _engine_config_payload, _extend_observation_checkpoints, _optimizer_spec_payload,
    _render_loss_curves, _sampling_dataset_id, read_training_history)


def _json_equal(left, right):
    return json.loads(json.dumps(left)) == json.loads(json.dumps(right))


def scientific_child_recipe(source, output, *, storage_root=None, supported_response=None, name=None):
    """Retain the complete native recipe and name the new writable lineage."""
    output = Path(output).expanduser().resolve()
    name = output.name if name is None else name
    if not isinstance(name, str) or len(name) < 2 or Path(name).name != name or not any(character.isalpha() for character in name):
        raise ValueError('A scientific child needs a descriptive run name.')
    recipe = copy.deepcopy(source['experiment_identity']['recipe'])
    recipe['name'] = name
    recipe['storage']['output_root'] = str(Path(storage_root or output.parent).expanduser().resolve())
    recipe['storage']['formal_forward_run_alias'] = False
    if supported_response is not None:
        if not isinstance(supported_response, Mapping) or not supported_response:
            raise ValueError('The supported-response attachment must be a nonempty mapping.')
        recipe['supported_response'] = copy.deepcopy(dict(supported_response))
    return recipe


def validate_scientific_child_source(source_path, source, total_epochs):
    """Require a stopped raw field-response run with complete recovery state."""
    path = Path(source_path).expanduser().resolve(strict=True)
    epoch = source.get('epoch')
    identity = source.get('experiment_identity', {})
    recipe = identity.get('recipe', {})
    if (type(epoch) is not int or epoch < 1 or type(total_epochs) is not int
            or total_epochs <= epoch or path.parent.name != 'checkpoints'
            or source.get('checkpoint_schema_version') != 2 or source.get('current_epoch') != epoch
            or source.get('workflow') != identity.get('workflow')
            or recipe.get('training_profile') != 'field_response'):
        raise ValueError('A scientific child must advance a completed raw field-response checkpoint.')
    sampler = source.get('sampler_state', {})
    if (sampler.get('completed_epoch') != epoch or sampler.get('next_epoch') != epoch + 1
            or sampler.get('next_case_cursor') != 0
            or identity.get('engine_config', {}).get('sampling_version') != SamplingKey.CASE_EPOCH_VERSION):
        raise ValueError('The source sampler must end at a completed epoch.')
    for name in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'provider_training_state',
                 'optimizer_group_names', 'optimizer_schedule_contract'):
        if not source.get(name):
            raise ValueError(f'The source is missing recovery state: {name}.')
    _validate_rng_state(source['rng_state'])
    if source.get('history_path') != 'metrics/history.csv':
        raise ValueError('The scientific child requires the saved CSV history contract.')
    layout = RunLayout(path.parent.parent)
    if json.loads((path.parent.parent / 'artifact_layout.json').read_text()).get('training_output_policy') != 'csv_v3':
        raise ValueError('The source must use its saved csv_v3 recording contract.')
    if (json.loads(layout.read_path('resolved_config.json').read_text()) != recipe
            or not _json_equal(json.loads(layout.read_path('experiment_identity.json').read_text()), identity)):
        raise ValueError('The source configuration and identity must match its checkpoint.')
    status = json.loads(layout.read_path('active_process.json').read_text())
    summary = json.loads(layout.read_path('fit_summary.json').read_text())
    if (status.get('status') not in ('completed', 'clean_stopped', 'stopped')
            or status.get('completed_epoch') != epoch or summary.get('completed_epoch') != epoch):
        raise ValueError('The source must be a stopped run at the selected raw checkpoint.')
    latest = load_trusted_checkpoint(layout.read_path('latest_model.pt'), map_location='cpu')
    keys = ('epoch', 'model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
            'provider_training_state', 'optimizer_schedule_contract', 'parameter_averaging_state',
            'committed_validation_rows')
    if any(not _same(source.get(key), latest.get(key)) for key in keys):
        raise ValueError('The source must match the stopped run latest raw state.')
    return path


def _identity_and_state(source, recipe, model, provider, engine):
    parent = source['experiment_identity']
    epoch = source['epoch']
    recipe_paths = [('name',), ('supported_response',)] + [
        ('storage', name) for name in ('output_root', 'formal_forward_run_alias')]
    expected_recipe = copy.deepcopy(recipe)
    _replace_child_values_with_parent(expected_recipe, parent['recipe'], recipe_paths)
    if expected_recipe != parent['recipe']:
        raise ValueError('The child may change only its name, storage and declared supported-response attachment.')
    expected_checkpoints = _extend_observation_checkpoints(
        parent['engine_config']['checkpoint_epochs'], epoch, engine.config.total_epochs)
    if list(engine.config.checkpoint_epochs) != expected_checkpoints:
        raise ValueError('The child must retain all original and future 100-epoch checkpoints.')
    model.load_state_dict(source['model_state_dict'], strict=True)
    provider.load_training_state_dict(copy.deepcopy(source['provider_training_state']))
    state = copy.deepcopy(provider.training_state_dict())
    native_state = state.get('native') if 'supported_response' in recipe else state
    if not _same(native_state, source['provider_training_state']):
        raise ValueError('The child must preserve every native and inherited auxiliary provider value.')
    specs = tuple(provider.optimizer_groups(model, source['arm'], engine.config.stage_for_epoch(epoch + 1)))
    schedules = [_optimizer_spec_payload(spec) for spec in specs]
    if not _same(schedules, source['optimizer_schedule_contract']):
        raise ValueError('The child must preserve named optimizer groups and their original schedules.')
    # Reconstructing the optimizer validates names, moments, shapes and clocks.
    engine._make_optimizer(model, provider, source['arm'], epoch + 1, source['optimizer_state_by_name'])
    if engine.config.parameter_averaging is not None:
        average = ParameterAveraging(engine.config.parameter_averaging)
        average.load_state_dict(source.get('parameter_averaging_state'), model, checkpoint_epoch=epoch)
    provider_identity = dict(provider.identity_payload())
    identity = {'workflow': parent['workflow'], 'recipe': copy.deepcopy(recipe),
        'provider_identity': provider_identity, 'engine_config': _engine_config_payload(engine.config),
        'selection_policy': asdict(engine.selection), 'optimizer_schedule_contract': schedules}
    mapping = engine.sampler_epoch_contract()
    if mapping is not None:
        identity['sampler_epoch_mapping'] = dict(mapping)
    identity['sampling_dataset_id'] = _sampling_dataset_id(provider_identity)
    expected = copy.deepcopy(identity)
    expected['engine_config']['total_epochs'] = parent['engine_config']['total_epochs']
    expected['engine_config']['checkpoint_epochs'] = parent['engine_config']['checkpoint_epochs']
    _replace_child_values_with_parent(expected['recipe'], parent['recipe'], recipe_paths)
    _replace_child_values_with_parent(expected['provider_identity'], parent['provider_identity'],
        [('recipe', *path) for path in recipe_paths] + [('supported_response',)])
    if not _same(expected, parent):
        raise ValueError('The child changed native identity, normalization, membership, sampling or engine settings.')
    return identity, state


def initialize_scientific_child(source_path, output, recipe, model, provider, engine, *, render_curves=True):
    """Copy the protected history and publish a normal same-run resume state."""
    source_path = Path(source_path).expanduser().resolve(strict=True)
    source_run = source_path.parent.parent
    output = Path(output).expanduser().resolve()
    if (output == source_run or output.is_relative_to(source_run) or source_run.is_relative_to(output)
            or (output.exists() and (not output.is_dir() or any(output.iterdir())))):
        raise ValueError('A scientific child requires a distinct empty output directory.')
    with (source_run / '.training.lock').open('rb') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('The protected source has an active writer.') from exc
        source = load_trusted_checkpoint(source_path, map_location='cpu')
        validate_scientific_child_source(source_path, source, engine.config.total_epochs)
        identity, provider_state = _identity_and_state(source, recipe, model, provider, engine)
        parent = RunLayout(source_run)
        inherited_bytes = parent.read_path('metric_definitions.json', category='configs').read_bytes()
        inherited = json.loads(inherited_bytes)
        declared, column_definitions = recording_columns_and_definitions(provider)
        base = _BASE_COLUMNS
        if engine.config.parameter_averaging is not None:
            averaging_columns, averaging_definitions = parameter_averaging_recording_columns()
            base = (*base[:-1], *averaging_columns, base[-1])
            column_definitions = {**column_definitions, **averaging_definitions}
        generated = (*base, *(f'learning_rates.{name}' for name in source['optimizer_group_names']), *declared)
        previous_columns = tuple(inherited['training_columns'])
        added = tuple(name for name in generated if name not in previous_columns)
        columns = previous_columns + added
        if len(set(columns)) != len(columns) or set(columns) != set(generated):
            raise ValueError('A scientific child must preserve every original recorded column.')
        definitions = training_recording_definitions(columns, dict(provider.loss_metadata()), column_definitions)
        for group in ('terms', 'training_column_definitions'):
            for name, value in inherited[group].items():
                if definitions[group].get(name) != value:
                    raise ValueError(f'The child changed original recording semantics: {group}.{name}.')
        for name in ('training_loss_order', 'training_total_order'):
            old = inherited[name]
            if definitions[name][:len(old)] != old:
                raise ValueError(f'The child changed original loss accumulation order: {name}.')
        if 'supported_response' not in recipe and definitions != inherited:
            raise ValueError('A faithful baseline continuation must retain its exact recording definitions.')
        epoch = source['epoch']
        history_bytes, history = _read_prefix(parent.read_path('history.csv'), epoch, expected_columns=previous_columns)
        validation_bytes, validation = _read_prefix(parent.read_path('validation.csv'), source['committed_validation_rows'],
                                                     expected_columns=VALIDATION_COLUMNS)
        if (history_bytes != parent.read_path('history.csv').read_bytes()
                or validation_bytes != parent.read_path('validation.csv').read_bytes()
                or [int(row['epoch']) for row in history] != list(range(1, epoch + 1))):
            raise ValueError('The source histories must end at its committed raw boundary.')
        selected = load_trusted_checkpoint(parent.read_path('best_by_field_mse_model.pt'), map_location='cpu')
        _check_selected_model(selected, source, parent)
        if selected.get('best_field_score') != source['best_field_score']:
            raise ValueError('The parent selector score and selected checkpoint disagree.')
        multiplier_key = 'wind_field_response' if recipe.get('dataset') == 'wind' else 'thermal_field_response'
        multiplier = recipe[multiplier_key].get('difference_contribution_multiplier', 1.)
        receipt = {'kind': 'scientific_child', 'source_checkpoint': str(source_path),
            'inherited_through_epoch': epoch, 'child_definitions_begin_epoch': epoch + 1,
            'inherited_branch_parent': copy.deepcopy(source.get('branch_parent')),
            'method': recipe.get('supported_response', {}).get('method', 'Baseline_Continuation'),
            'added_recording_columns': list(added),
            'history_copy': 'Original cells and column order retained; new columns are blank before the child interval.',
            'selector': {'historical_best_epoch': selected['epoch'], 'historical_best_score': source['best_field_score'],
                'historical_best_checkpoint': str(parent.read_path('best_by_field_mse_model.pt').resolve()),
                'policy': 'Retain the original selector and its selected raw checkpoint.'},
            'recording_definition_intervals': [
                {'start_epoch': 1, 'end_epoch': epoch, 'objective_stage': 'field_response',
                    'difference_contribution_multiplier': multiplier,
                    'recording_definitions': 'inherited_recording_definitions.json'},
                {'start_epoch': epoch + 1, 'end_epoch': None, 'objective_stage': 'field_response',
                    'difference_contribution_multiplier': multiplier,
                    'recording_definitions': '../configs/metric_definitions.json'}]}
        payload = copy.deepcopy(source)
        payload.update(experiment_identity=identity, provider_training_state=provider_state, branch_parent=receipt,
                       pending_publications={'best_field': False, 'milestone': False})
        payload.pop('history', None)
        layout = RunLayout(output)
        _atomic_json(output / 'artifact_layout.json', {'artifact_layout_version': 1,
            'run_dir': str(output), 'training_output_policy': 'csv_v3'})
        _atomic_json(layout.write_path('resolved_config.json'), recipe)
        _atomic_json(layout.write_path('experiment_identity.json'), identity)
        _atomic_json(layout.write_path('metric_definitions.json', category='configs'), definitions)
        append_scalar_rows(layout.write_path('history.csv'), columns,
                           [{**row, **{name: '' for name in added}} for row in history])
        for name, data in (('validation.csv', validation_bytes), ('inherited_history_original.csv', history_bytes),
                           ('inherited_recording_definitions.json', inherited_bytes)):
            destination = output / 'metrics' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        _atomic_json(output / 'metrics/field_response_branch.json', receipt)
        _atomic_torch_save(layout.write_path('latest_model.pt'), payload)
        # Keep the selected weights, optimizer/average state and score, while
        # binding this child's inference alias to its saved recipe. The receipt
        # retains the literal historical checkpoint and original selection age.
        inherited_selected = copy.deepcopy(selected)
        inherited_selected.update(experiment_identity=identity, branch_parent=receipt)
        _atomic_torch_save(layout.write_path('best_by_field_mse_model.pt'), inherited_selected)
        if render_curves:
            _render_loss_curves(read_training_history(layout.read_path('history.csv')),
                layout.write_path('loss_curves.png').parent, engine.selection.field_metric,
                loss_metadata=dict(provider.loss_metadata()), provider_identity=identity['provider_identity'],
                metadata_output=output / 'metrics', history_branch=receipt, separate_totals=True)
        return receipt
