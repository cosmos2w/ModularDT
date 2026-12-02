"""The optional shadow follows completed epochs and does not alter raw training."""
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from honf_runtime.parameter_averaging import ParameterAveraging, load_inference_weights
from honf_runtime.unified_training import EngineConfig, capture_rng_state, restore_rng_state
from tests.test_csv_resume_handoff import ROOT, WORKER, assert_tree_equal


class TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(1, 1, bias=False)
        self.right = nn.Linear(1, 1, bias=False)
        self.right.weight = self.left.weight
        self.register_buffer('scale', torch.tensor(3.0))
        self.register_buffer('clock', torch.tensor(8, dtype=torch.int64))


def test_average_boundary_parameters_buffers_and_inference():
    model = TiedModel()
    average = ParameterAveraging({'start_epoch': 2, 'half_life_epochs': 1})
    with torch.no_grad():
        model.left.weight.fill_(1)
    average.completed_epoch(model, 1)
    assert average.count == 0
    average.completed_epoch(model, 2)
    with torch.no_grad():
        model.left.weight.fill_(5)
        model.clock.fill_(11)
    average.completed_epoch(model, 3)
    assert average.count == 2 and average.initialization_epoch == 2 and average.last_completed_epoch == 3
    assert all(t.dtype == torch.float32 and torch.equal(t, torch.tensor([[3.0]]))
               for t in average.shadow.values())
    checkpoint = {'epoch': 3, 'model_state_dict': copy.deepcopy(model.state_dict()),
                  'parameter_averaging_state': copy.deepcopy(average.state_dict())}
    raw, averaged = TiedModel(), TiedModel()
    load_inference_weights(raw, checkpoint)
    load_inference_weights(averaged, checkpoint, weights='averaged')
    assert raw.left.weight.item() == 5 and averaged.left.weight.item() == 3
    assert averaged.right.weight.item() == 3
    assert averaged.scale.item() == 3 and averaged.clock.item() == 11
    assert model.left.weight.item() == 5 and checkpoint['model_state_dict']['left.weight'].item() == 5
    with pytest.raises(ValueError, match='epoch or model parameter layout'):
        average.completed_epoch(model, 3)
    with pytest.raises(ValueError, match='unavailable'):
        load_inference_weights(TiedModel(), {'model_state_dict': model.state_dict()}, weights='averaged')


@pytest.mark.parametrize('bad', [{}, {'start_epoch': 0, 'half_life_epochs': 50},
                                  {'start_epoch': 1, 'half_life_epochs': 0},
                                  {'start_epoch': 1, 'half_life_epochs': float('nan')}])
def test_invalid_average_configuration(bad):
    with pytest.raises(ValueError):
        EngineConfig(seed=0, microbatch_cases=1, effective_cases=1, training_mode='joint',
                     parameter_averaging=bad)


def test_restore_rejects_wrong_clock_and_corrupted_parameter():
    model = TiedModel()
    average = ParameterAveraging({'start_epoch': 2, 'half_life_epochs': 50})
    average.completed_epoch(model, 2)
    state = copy.deepcopy(average.state_dict())
    with pytest.raises(ValueError, match='clock'):
        ParameterAveraging({'start_epoch': 2, 'half_life_epochs': 50}).load_state_dict(
            state, model, checkpoint_epoch=3)
    state['parameters']['left.weight'] = state['parameters']['left.weight'].double()
    with pytest.raises(ValueError, match='dtype'):
        ParameterAveraging({'start_epoch': 2, 'half_life_epochs': 50}).load_state_dict(
            state, model, checkpoint_epoch=2)


def test_selected_cuda_stream_is_remapped_without_reading_other_devices(monkeypatch):
    selected = torch.tensor([1, 2, 3], dtype=torch.uint8)
    calls = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda device: calls.append(('get', device)) or selected.clone())
    monkeypatch.setattr(torch.cuda, 'get_rng_state_all', lambda: pytest.fail('accessed other devices'))
    monkeypatch.setattr(torch.cuda, 'set_rng_state_all', lambda states: pytest.fail('restored other devices'))
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda value, device: calls.append(('set', device, value.clone())))
    state = capture_rng_state('cuda:2')
    assert set(state) == {'python', 'numpy', 'torch_cpu', 'torch_cuda_selected', 'torch_cuda_selected_source_index'}
    restore_rng_state(state, device='cuda:0')
    assert calls[0] == ('get', 2)
    assert calls[1][0:2] == ('set', torch.device('cuda:0')) and torch.equal(calls[1][2], selected)
    calls.clear()
    restore_rng_state(state, device='cpu')
    assert calls == []
    # A historical one-visible-device checkpoint can also map its sole stream.
    legacy = {key: value for key, value in state.items() if not key.startswith('torch_cuda_selected')}
    legacy['torch_cuda'] = [selected]
    restore_rng_state(legacy, device='cuda:2')
    assert calls[0][0:2] == ('set', torch.device('cuda:2'))
    from honf_runtime.joint_member_routing_child import restore_joint_member_routing_transfer_rng_state
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 3)
    calls.clear()
    receipt = restore_joint_member_routing_transfer_rng_state(state, source_device='cuda:2', target_device='cuda:0')
    assert calls[0][0:2] == ('set', torch.device('cuda:0'))
    assert receipt['cuda_rng_mapping'] == [{'source_logical_device': 2, 'target_logical_device': 0}]
    from honf_runtime.gradient_diagnostics import gradient_diagnostics, preserved_state
    calls.clear()
    model = nn.Linear(1, 1)
    with preserved_state(model, device='cuda:2'):
        result = gradient_diagnostics(model, {'native': lambda: model(torch.ones(1, 1)).square().sum()},
                                      require_nonzero=True, rng_device='cuda:2')
    assert result['groups']['global']['norms']['native'] > 0
    assert [call[0] for call in calls] == ['get', 'get', 'set', 'set']
    assert all(call[1] == (2 if call[0] == 'get' else torch.device('cuda:2')) for call in calls)


@pytest.mark.parametrize('split_epoch', [1, 2, 3])
def test_fresh_process_resume_preserves_average_and_saved_recording(tmp_path, split_epoch):
    config = {'terms': {
        'zeta': {'weight': .7, 'unit': 'scaled squared error', 'meaning': 'Original residual'},
        'middle': {'weight': .2, 'unit': 'scaled squared error', 'meaning': 'Offset residual'},
        'alpha': {'weight': .1, 'unit': 'scaled squared error', 'meaning': 'Shifted residual'}},
        'parameter_averaging': {'start_epoch': 2, 'half_life_epochs': 50}}
    config_path = tmp_path / 'recipe.json'
    config_path.write_text(json.dumps(config))
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join((str(ROOT), str(ROOT / 'src'), str(ROOT / 'Case_ThermalChannel/src'),
                                         env.get('PYTHONPATH', '')))
    env['CUDA_VISIBLE_DEVICES'] = ''

    def run(output, stop, resume='-', recipe=config_path):
        subprocess.run([sys.executable, str(WORKER), str(recipe), str(output), str(stop), str(resume)],
                       cwd=ROOT, env=env, check=True, capture_output=True, text=True)

    uninterrupted, resumed = tmp_path / 'uninterrupted', tmp_path / 'resumed'
    run(uninterrupted, 4)
    run(resumed, split_epoch)
    history_path = resumed / 'metrics/history.csv'
    definitions_path = resumed / 'configs/metric_definitions.json'
    prefix, definitions = history_path.read_bytes(), definitions_path.read_bytes()
    saved_recipe = resumed / 'configs/resolved_config.json'
    saved_recipe.write_text(json.dumps(json.loads(saved_recipe.read_text()), sort_keys=True, indent=2))
    run(resumed, 4, resumed / 'checkpoints/latest_model.pt', saved_recipe)
    assert history_path.read_bytes().startswith(prefix) and definitions_path.read_bytes() == definitions
    with history_path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    definition = json.loads(definitions)
    assert definition['training_loss_order'] == ['zeta', 'middle', 'alpha']
    assert 'parameter_averaging_seconds' in definition['training_columns']
    assert all(float(row['parameter_averaging_seconds']) >= 0 for row in rows)
    left = torch.load(uninterrupted / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    right = torch.load(resumed / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
    for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                'provider_training_state', 'parameter_averaging_state'):
        assert_tree_equal(left[key], right[key])
    assert right['parameter_averaging_state']['count'] == 3
    assert right['parameter_averaging_state']['last_completed_epoch'] == 4
    with (uninterrupted / 'metrics/history.csv').open(newline='') as stream:
        expected = list(csv.DictReader(stream))
    fields = ['train_loss_total'] + ['train_losses.' + name for name in config['terms']]
    assert [[row[name] for name in fields] for row in rows] == [[row[name] for name in fields] for row in expected]
    if split_epoch == 2:
        # The shadow update does not enter the raw optimizer trajectory.
        raw_config = dict(config)
        raw_config.pop('parameter_averaging')
        raw_recipe = tmp_path / 'raw.json'
        raw_recipe.write_text(json.dumps(raw_config))
        raw_run = tmp_path / 'raw'
        run(raw_run, 4, recipe=raw_recipe)
        raw = torch.load(raw_run / 'checkpoints/latest_model.pt', map_location='cpu', weights_only=False)
        for key in ('model_state_dict', 'optimizer_state_by_name', 'rng_state', 'sampler_state',
                    'provider_training_state'):
            assert_tree_equal(left[key], raw[key])
