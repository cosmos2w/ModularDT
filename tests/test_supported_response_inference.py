"""New prescribed inputs use checkpoint transforms without training assets."""
import copy
from types import SimpleNamespace

import numpy as np
import torch

from honf_forward_core.content_hypergraph import ContentHypergraphCoreV2
from honf_runtime.relation_anchored_inference import restore_relation_anchored_predictor
from windfarm.normalization import VelocityNormalizer, VerticalProfileBaseline
from windfarm.relation_anchored import WindRelationAnchoredAdapter


def _saved_wind():
    normalizer = VelocityNormalizer(mean=np.zeros(3), std=np.ones(3), safe_std=np.ones(3))
    background = VerticalProfileBaseline(bin_centers_D=np.array([0., 2.]),
        values_mps=np.array([[5., 0., 0.], [7., 0., 0.]]), counts=np.array([2, 2]))
    config = ContentHypergraphCoreV2(module_input_dim=2, environment_input_dim=7, coordinate_dim=3,
        query_input_dim=7, operating_input_dim=11, output_dim=3, architecture='A2-D', context_dim=8,
        num_heads=2, context_depth=2, local_hidden_dim=8, dropout=0., init_seed=17).get_config()
    model = WindRelationAnchoredAdapter(normalizer, background, base_model_config=config, environment_shape=(2, 2, 2))
    recipe = {'dataset': 'wind', 'supported_response': {'deck_path': '/unavailable/training_deck.json'}}
    saved = {'experiment_identity': {'recipe': recipe, 'provider_identity': {
        'adapter_state': model.state_payload(), 'model_config': model.core.get_config()}},
        'model_state_dict': copy.deepcopy(model.state_dict())}
    return saved


def test_original_wind_prediction_only_restore_does_not_build_training_provider(monkeypatch, tmp_path):
    import thermal_state_response_evaluate as evaluator
    from windfarm.training import relation_anchored_task

    saved = _saved_wind()
    monkeypatch.setattr(evaluator, 'resolve_checkpoint', lambda *args: tmp_path / 'checkpoint.pt')
    monkeypatch.setattr(evaluator, 'load_trusted_checkpoint', lambda *args, **kwargs: saved)
    def forbidden(*args, **kwargs):
        raise AssertionError('Prediction-only restoration attempted a training provider or dataset read')
    monkeypatch.setattr(evaluator, 'build', forbidden)
    monkeypatch.setattr(relation_anchored_task, '_build_wind_content_task', forbidden)
    model, provider, _, _ = evaluator.restore_model(saved['experiment_identity']['recipe'], tmp_path, 'latest',
                                                   'cpu', prediction_only=True)
    assert provider is None and not model.training
    case = SimpleNamespace(index=-1, case='new_prescribed_input', layout_index=-1, wind_direction_deg=270.,
        module_centers=np.array([[.4, .6, .8], [1.3, 1.1, .8]]),
        module_features=np.array([[.5, .8], [.5, .8]]), module_present=np.ones(2), global_context=np.zeros(11),
        support=SimpleNamespace(lower_D=np.zeros(3), extent_D=np.array([2., 2., 2.])))
    coordinates = torch.tensor([[[.7, .8, .9], [1.4, 1.2, 1.1]]])
    centers = torch.tensor(case.module_centers, dtype=torch.float32, requires_grad=True)
    prediction, _ = model(case, coordinates, centers)
    gradient = torch.autograd.grad(prediction.sum(), centers)[0]
    assert torch.isfinite(prediction).all() and torch.isfinite(gradient).all()
    assert gradient.abs().sum() > 0


def test_normal_evaluator_drops_only_training_attachment_and_restores_native_state(monkeypatch, tmp_path):
    import thermal_state_response_evaluate as evaluator
    saved = _saved_wind()
    saved['experiment_identity']['provider_identity']['supported_response'] = {'scientific': 'unchanged'}
    saved['provider_training_state'] = {'native': {'native_draw': 17}, 'supported_response': {'new_draw': 4}}
    recipe = saved['experiment_identity']['recipe']
    restored = []
    expected_identity = {key: value for key, value in saved['experiment_identity']['provider_identity'].items()
                         if key != 'supported_response'}
    provider = SimpleNamespace(identity_payload=lambda: expected_identity,
                               load_training_state_dict=lambda state: restored.append(state))
    def build(native, **kwargs):
        assert 'supported_response' not in native
        return restore_relation_anchored_predictor(saved), provider
    monkeypatch.setattr(evaluator, 'resolve_checkpoint', lambda *args: tmp_path / 'checkpoint.pt')
    monkeypatch.setattr(evaluator, 'load_trusted_checkpoint', lambda *args, **kwargs: saved)
    monkeypatch.setattr(evaluator, 'build', build)
    _, actual, _, _ = evaluator.restore_model(recipe, tmp_path, 'latest', 'cpu')
    assert actual is provider and restored == [{'native_draw': 17}]
