"""Both public case recipe shapes reach the shared branch initializer."""
import json
from types import SimpleNamespace

import pytest

from tools import field_response_branch as entry
from honf_runtime import state_response_storage


@pytest.mark.parametrize('dataset,training', [
    ('wind', {'parameter_averaging': {'start_epoch': 1000, 'half_life_epochs': 50}}),
    ({'name': 'thermal'}, {'local_horizon': 2000}),
])
def test_branch_cli_uses_the_case_neutral_engine_horizon(tmp_path, monkeypatch, dataset, training):
    recipe = {'dataset': dataset, 'training': training, 'total_epochs': 2000}
    recipe_path, calibration = tmp_path/'recipe.json', tmp_path/'calibration.json'
    recipe_path.write_text(json.dumps(recipe))
    calibration.write_text(json.dumps({'epoch': 10}))
    source = {'epoch': 10}
    model, provider = object(), object()
    engine = SimpleNamespace(config=SimpleNamespace(total_epochs=2000, checkpoint_epochs=(10, 100, 2000)))
    captured = []
    monkeypatch.setattr(entry, 'load_trusted_checkpoint', lambda *_, **__: source)
    monkeypatch.setattr(entry, 'build', lambda *_, **__: (model, provider))
    monkeypatch.setattr(entry, 'engine_for', lambda *_, **__: engine)
    monkeypatch.setattr(state_response_storage, 'prepare_state_response_storage',
                        lambda *args, **kwargs: captured.append(kwargs))
    monkeypatch.setattr(entry, 'initialize_native_prefix_child', lambda *_, **__: {'epoch': 10})
    assert entry.main(['--recipe', str(recipe_path), '--source', str(tmp_path/'epoch_0010_model.pt'),
                       '--calibration', str(calibration), '--output', str(tmp_path/'child')]) == 0
    assert captured == [{'completed_epoch': 0, 'stop_after': 2000, 'checkpoint_epochs': (10, 100, 2000)}]
