"""The public calibration command reconstructs the literal prefix state."""
import json

import pytest
import torch

from tools import calibrate_field_response as command


def test_calibration_uses_prefix_state_once_and_records_its_source(tmp_path, monkeypatch):
    parent = {'dataset': 'wind', 'training_profile': 'field_response', 'query_tile_size': 1024,
              'wind_field_response': {'variant': 'field_only', 'pair_seed': 0}}
    child = {**parent, 'wind_field_response': {'variant': 'field_response', 'pair_seed': 0,
                                               'difference_contribution_multiplier': 0.}}
    original = torch.nn.Linear(1, 1)
    with torch.no_grad():
        original.weight.fill_(3.)
        original.bias.fill_(4.)
    source = tmp_path / 'epoch_0010_model.pt'
    torch.save({'epoch': 10, 'experiment_identity': {'recipe': parent},
                'model_state_dict': original.state_dict(), 'rng_state': {'recorded': True},
                'provider_training_state': {'native': {'saved': 12},
                                            'field_response': {'calibration': None}}}, source)

    class Provider:
        state = None

        def load_training_state_dict(self, state):
            self.state = state

        def calibrate_common_prefix(self, model, *, epoch):
            assert epoch == 10 and self.state['native'] == {'saved': 12}
            torch.testing.assert_close(model.weight, original.weight)
            torch.testing.assert_close(model.bias, original.bias)
            return {'epoch': 10, 'coefficients': {'absolute': .5, 'difference': .25}}

    monkeypatch.setattr(command, 'build', lambda recipe, **kwargs: (torch.nn.Linear(1, 1), Provider()))
    calls = []
    monkeypatch.setattr(command, 'restore_rng_state', lambda state, *, device: calls.append((state, device)))
    target = tmp_path / 'shared_calibration.json'
    result = command.calibrate(child, source, target, device='cpu')
    assert result == json.loads(target.read_text())
    assert result['source_checkpoint'] == str(source.resolve())
    assert calls == [({'recorded': True}, 'cpu')]
    with pytest.raises(FileExistsError):
        command.calibrate(child, source, target, device='cpu')
