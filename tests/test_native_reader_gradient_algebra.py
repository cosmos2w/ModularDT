"""Reader objective and complete-batch update on the actual HONF execution path."""
from unittest.mock import patch

import numpy as np
import torch

from honf_runtime.observation_response_task import build_observation_response_task
from tests.test_coupled_native_integration import key, recipe
from tools import relation_anchored_train as cli


def test_equal_sampled_and_paired_policies_keep_the_same_native_query_draws():
    config = recipe('native_control')
    config['observation_response'].update(reader_policy='dual', full_reader_probability=.5,
                                           response_update_scope='disabled')
    _, paired = build_observation_response_task(config, device='cpu')
    config['observation_response']['reader_policy'] = 'sampled_equal_probability'
    _, sampled = build_observation_response_task(config, device='cpu')
    for index in range(4):
        paired.begin_native_update(epoch=1, update_index=index, update_count=4)
        sampled.begin_native_update(epoch=1, update_index=index, update_count=4)
        assert paired.coupled_native_reader_mode is None
        assert sampled.coupled_native_reader_mode in ('full', 'restricted')
        pair = ('fixture_0', 'fixture_1')
        left, left_carriers = paired.sample_coupled_native_rows(pair, key(paired))
        right, right_carriers = sampled.sample_coupled_native_rows(pair, key(sampled))
        for case in pair:
            np.testing.assert_array_equal(left[case], right[case])
        for attribute in ('left_anchor_positions', 'right_anchor_positions', 'common'):
            np.testing.assert_array_equal(getattr(left_carriers[0][1], attribute),
                                          getattr(right_carriers[0][1], attribute))


def _objective_and_gradient(model, provider, batches, mode):
    provider.coupled_native_reader_mode = mode
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    denominator = provider.loss_denominators(batches, 'joint', model.architecture)['native']
    accum = [torch.zeros_like(p) for p in parameters]
    total = 0.
    for batch in batches:
        prediction, auxiliary = provider.predict_native(model, provider.make_scene(batch.scene_inputs),
            batch.receivers, model.architecture, 'joint', epoch=1, temperature=1.)
        term = provider.loss_terms(prediction, batch.targets, 'joint', auxiliary)['native']
        objective = term.numerator * (term.weight / denominator)
        total += float(objective.detach())
        gradients = torch.autograd.grad(objective, parameters, allow_unused=True)
        for destination, gradient in zip(accum, gradients):
            if gradient is not None:
                destination.add_(gradient.detach())
    return total, accum


def test_equal_probability_readers_match_paired_raw_loss_and_gradients_before_one_clip_and_step():
    torch.set_num_threads(1)
    config = recipe('native_control')
    config['observation_response'].update(reader_policy='dual', full_reader_probability=.5,
                                           response_update_scope='disabled')
    model, provider = build_observation_response_task(config, device='cpu')
    model.train()
    batches = tuple(provider.make_batch(pair, key(provider)) for pair in
                    (('fixture_0', 'fixture_1'), ('fixture_2', 'fixture_3')))
    results = {mode: _objective_and_gradient(model, provider, batches, mode)
               for mode in ('full', 'restricted', None)}
    paired, full, restricted = results[None], results['full'], results['restricted']
    torch.testing.assert_close(torch.tensor(paired[0]), torch.tensor(.5 * (full[0] + restricted[0])),
                               rtol=2e-5, atol=2e-7)
    for actual, left, right in zip(paired[1], full[1], restricted[1]):
        torch.testing.assert_close(actual, (left + right) * .5, rtol=3e-5, atol=4e-7)
    assert any(torch.count_nonzero(gradient) for gradient in paired[1])
    engine = cli.engine_for(config, device='cpu')
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=.001, weight_decay=.01)
    actual = {}
    original_clip = torch.nn.utils.clip_grad_norm_
    def capture_clip(params, *args, **kwargs):
        params = tuple(params)
        actual.update({id(p): p.grad.detach().clone() for p in params})
        return original_clip(params, *args, **kwargs)
    with patch('torch.nn.utils.clip_grad_norm_', side_effect=capture_clip) as clip, \
            patch.object(optimizer, 'step', wraps=optimizer.step) as step:
        engine._run_update(model, provider, optimizer, batches, phase='joint', arm=model.architecture,
                           epoch=1, update_index=0, epoch_update_count=2)
    assert clip.call_count == step.call_count == 1
    for parameter, expected in zip(parameters, paired[1]):
        if id(parameter) in actual:
            torch.testing.assert_close(actual[id(parameter)], expected, rtol=3e-5, atol=4e-7)
        else:
            assert torch.count_nonzero(expected) == 0
