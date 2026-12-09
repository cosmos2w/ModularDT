"""Raw scientific forks preserve complete native state and ordered recordings."""
import json
from dataclasses import replace

import pytest
import torch
from torch import nn

from honf_runtime.coupled_initialization import _same
from honf_runtime.scientific_child import initialize_scientific_child, scientific_child_recipe
from tests.test_field_response_child import FieldProvider, make_parent


def test_faithful_child_preserves_raw_state_history_and_historical_selector(tmp_path):
    run, source_path, source, engine = make_parent(tmp_path)
    output = tmp_path / 'Faithful_Baseline_Continuation'
    recipe = scientific_child_recipe(source, output)
    receipt = initialize_scientific_child(source_path, output, recipe, nn.Linear(1, 1),
                                         FieldProvider(recipe), engine, render_curves=False)
    child = torch.load(output / 'checkpoints/latest_model.pt', weights_only=False)
    for name in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                 'provider_training_state', 'optimizer_schedule_contract', 'best_field_score'):
        assert _same(child[name], source[name]), name
    for name in ('history.csv', 'validation.csv'):
        assert (output / 'metrics' / name).read_bytes() == (run / 'metrics' / name).read_bytes()
    assert (output / 'configs/metric_definitions.json').read_text() == json.dumps(
        json.loads((run / 'configs/metric_definitions.json').read_text()), indent=2, sort_keys=True) + '\n'
    selected = torch.load(output / 'checkpoints/best_by_field_mse_model.pt', weights_only=False)
    assert selected['epoch'] == 2 and selected['best_field_score'] == .1
    assert selected['experiment_identity'] == child['experiment_identity']
    parent_selected = torch.load(run / 'checkpoints/best_by_field_mse_model.pt', weights_only=False)
    assert parent_selected['experiment_identity'] == source['experiment_identity']
    assert receipt['kind'] == 'scientific_child' and receipt['child_definitions_begin_epoch'] == 4


def test_faithful_child_preserves_averaging_column_and_shadow(tmp_path):
    from honf_runtime.parameter_averaging import ParameterAveraging, parameter_averaging_recording_columns
    from honf_runtime.scalar_history import training_recording_definitions
    run, source_path, source, engine = make_parent(tmp_path)
    config = {'start_epoch': 2, 'half_life_epochs': 50}
    source['experiment_identity']['recipe']['training']['parameter_averaging'] = config
    source['experiment_identity']['provider_identity']['recipe']['training']['parameter_averaging'] = config
    source['experiment_identity']['engine_config']['parameter_averaging'] = config
    model = nn.Linear(1, 1)
    model.load_state_dict(source['model_state_dict'])
    average = ParameterAveraging(config)
    average.completed_epoch(model, 2)
    average.completed_epoch(model, 3)
    source['parameter_averaging_state'] = average.state_dict()
    for name in ('arbitrarily_named_snapshot.pt', 'latest_model.pt'):
        torch.save(source, run / 'checkpoints' / name)
    (run / 'configs/resolved_config.json').write_text(json.dumps(source['experiment_identity']['recipe']))
    (run / 'configs/experiment_identity.json').write_text(json.dumps(source['experiment_identity']))
    path = run / 'configs/metric_definitions.json'
    definitions = json.loads(path.read_text())
    columns, overrides = parameter_averaging_recording_columns()
    previous = definitions['training_columns']
    columns = previous[:9] + list(columns) + previous[9:]
    definitions = training_recording_definitions(columns, FieldProvider(source['experiment_identity']['recipe']).loss_metadata(),
        {**definitions['training_column_definitions'], **overrides})
    path.write_text(json.dumps(definitions))
    history = (run / 'metrics/history.csv').read_text().splitlines()
    header = history[0].split(','); header.insert(9, 'parameter_averaging_seconds')
    rows = [','.join(header)]
    for row in history[1:]:
        values = row.split(','); values.insert(9, '0.1'); rows.append(','.join(values))
    (run / 'metrics/history.csv').write_text('\n'.join(rows) + '\n')
    engine = type(engine)(replace(engine.config, parameter_averaging=config), device='cpu')
    output = tmp_path / 'Averaged_Baseline_Continuation'
    recipe = scientific_child_recipe(source, output)
    initialize_scientific_child(source_path, output, recipe, nn.Linear(1, 1), FieldProvider(recipe), engine, render_curves=False)
    child = torch.load(output / 'checkpoints/latest_model.pt', weights_only=False)
    assert _same(child['parameter_averaging_state'], source['parameter_averaging_state'])


@pytest.mark.parametrize('change', ['schedule', 'native_loss', 'active_source'])
def test_scientific_child_rejects_hidden_changes(tmp_path, change):
    run, source_path, source, engine = make_parent(tmp_path)
    output = tmp_path / 'Protected_Baseline_Continuation'
    recipe = scientific_child_recipe(source, output)
    if change == 'schedule':
        recipe['training']['local_horizon'] = 9
    elif change == 'native_loss':
        recipe['terms']['native/0']['weight'] = 2.
    else:
        (run / 'logs/active_process.json').write_text(json.dumps({'status': 'running', 'completed_epoch': 3}))
    with pytest.raises(ValueError):
        initialize_scientific_child(source_path, output, recipe, nn.Linear(1, 1), FieldProvider(recipe), engine, render_curves=False)
    assert not output.exists()
