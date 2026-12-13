"""The full-view factual reader preserves the original paired computation."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_forward_core.interaction_reused_member_routing.anchored import anchored_decoder_execution
from honf_forward_core.models import relation_anchored_config
from honf_runtime.factual_response import signed_change
from honf_runtime.supported_response_bindings import WindSupportedResponseBinding
from windfarm.relation_anchored import WindRelationAnchoredAdapter
from test_relation_anchored_wind import _adapter, _case


def _fixture():
    template = _adapter((2, 2, 2))
    core = relation_anchored_config('relation_anchored', template.core.get_config()['base_model_config'],
        input_dataset='wind', query_tile_size=32, message_reuse='receiver_specific')
    model = WindRelationAnchoredAdapter(template.transforms.normalizer, template.transforms.background_profile,
        core_config=core, environment_shape=(2, 2, 2))
    cases, volumes = [], []
    for side in (0, 1):
        scene = _case()
        scene.index = side
        scene.case = str(side)
        scene.module_centers[0, 0] += .25 * side
        scene.wind_direction_deg += 30. * side
        cases.append(scene)
        axis = np.linspace(.15, 1.8, 5) + .08 * side
        volumes.append(SimpleNamespace(x_m=axis, y_m=axis, z_m=axis, shape_nxyz=(5, 5, 5),
                                       U=np.arange(125 * 3, dtype=np.float32).reshape(-1, 3) / 100 + side))
    view = SimpleNamespace(diameter_m=1., volume=SimpleNamespace(run=volumes.__getitem__), run=cases.__getitem__)
    provider = SimpleNamespace(adapter=SimpleNamespace(normalizer=model.transforms.normalizer),
                               train_rows=(0, 1), validation_rows=(2,), view=view)
    record = dict(id='different_settings', left='0', right='1')
    inputs = {str(i): dict(assembly_id='layout', action_value=c.wind_direction_deg) for i, c in enumerate(cases)}
    deck = dict(inputs=inputs, factual_examples=[record], population_size=50, sample_count=13)
    return model, WindSupportedResponseBinding(provider, deck), record, volumes


@pytest.mark.parametrize('retention', [0., .5])
def test_factual_full_only_matches_paired_view_loss_and_gradients(monkeypatch, retention):
    model, binding, record, volumes = _fixture()
    model.train()
    observation = binding.reference_example(record, epoch=177)
    params = tuple(model.parameters())

    def execute(**kwargs):
        with anchored_decoder_execution(retention):
            prediction, work = binding.predict(model, record, observation, **kwargs)
            loss, supported, _ = signed_change(dict(observation, predictions=prediction, fields=binding.fields), (0,))
            gradients = torch.autograd.grad(loss, params, allow_unused=True)
        assert supported == 3
        return prediction.detach(), work, loss.detach(), gradients

    # Historical bindings omit native_views and retain the original two views.
    old, work, loss, gradients = execute()
    assert old.shape == (2, 2, 26, 3)
    binding.native_views = (0,)
    paired, *_ = execute(paired=True)
    torch.testing.assert_close(paired, old, rtol=0, atol=0)
    # No repeated target reads or restricted head calls are needed after sampling.
    for volume in volumes:
        del volume.U
    monkeypatch.setattr(model.core, 'decode_paired', lambda *args: pytest.fail('Unused restricted view'))
    with model.core.read_execution('restricted'):
        full, actual_work, actual_loss, actual_gradients = execute()
    assert actual_work == work and actual_work['scene_preparations'] == 2
    torch.testing.assert_close(full, old[:1], rtol=0, atol=0)
    torch.testing.assert_close(actual_loss, loss, rtol=0, atol=0)
    assert any(g is not None and torch.count_nonzero(g) for g in gradients)
    torch.testing.assert_close(actual_gradients, gradients, rtol=0, atol=0)
