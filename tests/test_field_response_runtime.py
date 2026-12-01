import numpy as np
import pytest
import torch

from honf_runtime.state_response import (FieldResponsePair, NativePairScene, attach_field_response,
                                         field_response_losses, select_degree_two_native_pairs)


def _ragged_field_pairs(channel_multiplier=1.):
    """Distinct receiver-list lengths and masks represent observations from 3-D fields."""
    first = torch.tensor([[[[1., 2.], [3., 4.], [5., 6.]],
                           [[2., 4.], [4., 6.], [6., 8.]]]], requires_grad=True)
    second = torch.tensor([[[[1., 2.]], [[3., 4.]]]], requires_grad=True)
    refs = torch.zeros((2, 3, 2))
    refs[:, 2, 1] = float('nan')
    pairs = [FieldResponsePair(first * channel_multiplier, refs, [[1, 1], [1, 1], [1, 0]],
                               [[.2, .25], [.3, .75], [.5, 0.]]),
             FieldResponsePair(second * channel_multiplier, torch.zeros((2, 1, 2)), [[1, 0]], [[1., 0.]])]
    return first, second, pairs


def test_ragged_three_dimensional_fields_weighted_and_differentiable():
    first, second, pairs = _ragged_field_pairs()
    result = field_response_losses(pairs, [1., 2.], [2., 3.])
    expected_first_abs = 2 * (.2*2.5 + .3*12.5 + .5*30.5) + 3 * (.25*2.5 + .75*6.5)
    expected_first_diff = 2 * 1 + 3 * 1
    assert result['absolute'].item() == pytest.approx((expected_first_abs + 10.) / 2)
    assert result['difference'].item() == pytest.approx((expected_first_diff + 8.) / 2)
    assert result['eligible_pair_counts'].tolist() == [2, 1]
    assert result['effective_channel_weights'].tolist() == [2., 1.5]
    (result['absolute'] + result['difference']).backward()
    assert torch.isfinite(first.grad).all() and torch.isfinite(second.grad).all()


def test_fixed_mass_not_renormalized_and_nonfinite_valid_prediction_fails():
    pred = torch.ones((1, 2, 1, 1), requires_grad=True)
    pair = FieldResponsePair(pred, np.zeros((2, 1, 1)), [[True]], [[2.]])
    result = field_response_losses([pair], [1.], [1.])
    assert result['absolute'].item() == 2.
    assert result['difference'].item() == 0.
    with pytest.raises(ValueError, match='finite'):
        field_response_losses([FieldResponsePair(pred * float('nan'), np.zeros((2, 1, 1)), [[True]], [[1.]])], [1.], [1.])


def test_degree_two_extension_respects_group_distance_range_and_split():
    scenes = [NativePairScene(str(x), 'train', 'group', x) for x in [0, 1, 2, 3, 5, 7]]
    scenes += [NativePairScene('other', 'validation', 'group', 1.5)]
    match, extended, edges = select_degree_two_native_pairs(scenes, lambda x, y: abs(x-y), lambda x, y: True)
    assert match == (('0', '1'), ('2', '3'), ('5', '7'))
    assert ('1', '2') in extended
    assert all('other' not in edge for edge in extended)
    degrees = {scene.case_id: sum(scene.case_id in edge for edge in extended) for scene in scenes}
    assert max(degrees.values()) <= 2
    lengths = {(left, right): distance for left, right, distance in edges}
    assert all(1 <= lengths[edge] <= 2 for edge in extended)
    assert select_degree_two_native_pairs(reversed(scenes), lambda x, y: abs(x-y), lambda x, y: True) == (match, extended, edges)


def test_wind_ragged_3d_linear_reference_extraction():
    from types import SimpleNamespace
    from windfarm.field_response import saved_velocity_pair
    from windfarm.splits import make_group_split

    groups = np.repeat(np.arange(5), 2)
    train = make_group_split(groups, seed=42).train
    first = int(train[0])
    second = first + 1 if first % 2 == 0 else first - 1

    class Dataset:
        _arrays = {'layout_index': groups}

        def run(self, index):
            x = np.array([0., 1., 2., 3.]) if index % 2 else np.array([0., 1.5, 3.])
            y = np.array([0., 2., 4.])
            z = np.array([0., 1., 2.])
            zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
            velocity = np.stack((xx + 2*yy + zz + index, 2*xx - zz, yy + 3*zz), axis=-1)
            return SimpleNamespace(x_m=x, y_m=y, z_m=z, U_structured=velocity,
                                   layout_index=int(groups[index]), wind_direction_deg=float(index % 2), case=str(index))

    positions = np.array([[.5, 1., .5], [2., 3., 1.5], [4., 1., 1.]])
    out = saved_velocity_pair(Dataset(), first, second, positions)
    assert out['mask'].tolist() == [[True]*3, [True]*3, [False]*3]
    assert out['masses'][:, 0].tolist() == [.5, .5, 0.]
    for row, index in enumerate((first, second)):
        expected = np.column_stack((positions[:2, 0] + 2*positions[:2, 1] + positions[:2, 2] + index,
                                    2*positions[:2, 0] - positions[:2, 2],
                                    positions[:2, 1] + 3*positions[:2, 2]))
        np.testing.assert_allclose(out['references'][row, :2], expected)
    with pytest.raises(ValueError, match='TRAIN'):
        saved_velocity_pair(Dataset(), first, int(make_group_split(groups, seed=42).test[0]), positions)


def test_generic_attachment_uses_existing_hook_and_pair_weights():
    from types import SimpleNamespace
    provider = SimpleNamespace()
    attach_field_response(provider, pairs=[('scene_one', 'scene_two'), ('scene_three', 'scene_four')],
                          count=2, seed=12, component_names=['absolute', 'difference'],
                          components=lambda model, pair, epoch: ({'absolute': model, 'difference': model * 2}, {'pair': pair}),
                          calibration=lambda: {'absolute': .25, 'difference': .1}, ramp=lambda epoch: .5)
    emitted = [entry for index in range(4) for entry in
               provider.auxiliary_update_terms(torch.tensor(3.), epoch=1, update_index=index, update_count=4)]
    assert len(emitted) == 2
    assert provider.auxiliary_loss_names == ('field_response/absolute', 'field_response/difference')
    assert emitted[0][0]['field_response/absolute'].weight == .25
    assert emitted[0][0]['field_response/difference'].weight == .1


def test_difference_multiplier_preserves_exposure_and_one_clipped_adamw_update():
    from types import SimpleNamespace
    from honf_runtime.state_response import scheduled_native_pairs

    pairs = [('scene_one', 'scene_two'), ('scene_three', 'scene_four')]
    calibration = {'absolute': .25, 'difference': .1}
    chosen = scheduled_native_pairs(pairs, 4, 2, 12)

    def execute(multiplier, *, historical=False, explicit=True):
        parameter = torch.nn.Parameter(torch.tensor([.8, 1.2]))
        optimizer = torch.optim.AdamW([parameter], lr=.01, weight_decay=.02)
        optimizer.zero_grad()
        ((parameter - torch.tensor([.2, .3])) ** 2).sum().backward()
        seen, raw, weights = [], [], []

        def components(model, pair, *, epoch):
            _, _, observations = _ragged_field_pairs(model)
            seen.append((pair, epoch, [(row.mask, row.masses) for row in observations]))
            result = field_response_losses(observations, [1., 2.], [2., 3.])
            return {'absolute': result['absolute'], 'difference': result['difference']}, {'pairs': 1}

        if historical:
            for pair in chosen:
                values, _ = components(parameter, pair, epoch=4)
                # The old attachment computed these factors in this order.
                absolute_weight = .5 * calibration['absolute'] * 1 / len(chosen)
                difference_weight = .5 * calibration['difference'] * 1 / len(chosen)
                (values['absolute'] * absolute_weight + values['difference'] * difference_weight).backward()
        else:
            provider = SimpleNamespace()
            settings = ({'difference_contribution_multiplier': multiplier,
                         'difference_diagnostic_name': 'difference_raw'} if explicit else {})
            attach_field_response(provider, pairs=pairs, count=2, seed=12,
                                  component_names=['absolute', 'difference'], components=components,
                                  calibration=lambda: calibration, ramp=lambda epoch: .5, **settings)
            for terms, work in provider.auxiliary_update_terms(parameter, epoch=4, update_index=0, update_count=1):
                absolute = terms['field_response/absolute']
                difference = terms['field_response/difference']
                weights.append((absolute.weight, difference.weight))
                if explicit:
                    raw.append(work['difference_raw'])
                    assert work['difference_raw'] == float(difference.numerator.detach())
                (absolute.numerator * absolute.weight + difference.numerator * difference.weight).backward()
        gradient = parameter.grad.detach().clone()
        clip_norm = torch.nn.utils.clip_grad_norm_([parameter], .3)
        clipped = parameter.grad.detach().clone()
        optimizer.step()
        return parameter.detach().clone(), gradient, clipped, clip_norm, seen, raw, weights

    historical = execute(1., historical=True)
    implicit = execute(1., explicit=False)
    retained = execute(1.)
    withdrawn = execute(0.)
    for current in (implicit, retained):
        for actual, expected in zip(current[:4], historical[:4]):
            assert torch.equal(actual, expected)
    assert historical[4] == implicit[4] == retained[4] == withdrawn[4]
    assert retained[5] == withdrawn[5] and all(value > 0 for value in withdrawn[5])
    assert [value[0] for value in retained[6]] == [value[0] for value in withdrawn[6]]
    assert all(value[1] == 0. for value in withdrawn[6])

    parameter = torch.nn.Parameter(torch.tensor([.8, 1.2]))
    expected = ((parameter - torch.tensor([.2, .3])) ** 2).sum()
    for _ in chosen:
        _, _, observations = _ragged_field_pairs(parameter)
        values = field_response_losses(observations, [1., 2.], [2., 3.])
        expected = expected + values['absolute'] * (.5 * calibration['absolute'] / len(chosen))
    expected.backward()
    torch.testing.assert_close(withdrawn[1], parameter.grad, rtol=1e-6, atol=1e-6)
    assert not torch.equal(withdrawn[1], retained[1])


@pytest.mark.parametrize('multiplier', [1., 0.])
def test_training_engine_combines_native_and_ragged_response_once_before_adamw(multiplier, monkeypatch):
    import copy
    from honf_runtime.state_response import scheduled_native_pairs
    from honf_runtime.unified_training import EngineConfig, SamplingKey, TrainingEngine
    from tests.test_unified_training import _ToyProvider

    pairs = [('scene_one', 'scene_two'), ('scene_three', 'scene_four')]
    coefficients = {'absolute': .25, 'difference': .1}
    observed = []

    def components(model, pair, *, epoch):
        _, _, observations = _ragged_field_pairs(model(torch.ones(1, 1)))
        observed.append((pair, epoch, [(row.mask, row.masses) for row in observations]))
        values = field_response_losses(observations, [1., 2.], [2., 3.])
        return {name: values[name] for name in ('absolute', 'difference')}, {'pairs': 1}

    provider = _ToyProvider()
    attach_field_response(provider, pairs=pairs, count=2, seed=12, component_names=['absolute', 'difference'],
                          components=components, calibration=lambda: coefficients, ramp=lambda epoch: .5,
                          difference_contribution_multiplier=multiplier, difference_diagnostic_name='raw')
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(.8)
        model.bias.fill_(.2)
    reference = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.02)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.01, weight_decay=.02)
    key = SamplingKey(0, 4, 0, 0, 'joint', 'joint')
    microbatches = [provider.make_batch(cases, key) for cases in ((0, 1), (2, 3))]
    engine = TrainingEngine(EngineConfig(seed=0, microbatch_cases=2, effective_cases=4, total_epochs=4,
                                         training_mode='joint', gradient_clip=.3), device='cpu')

    reference_optimizer.zero_grad(set_to_none=True)
    for batch in microbatches:
        ((reference(batch.scene_inputs) - batch.targets).square().sum() / 4).backward()
    chosen = scheduled_native_pairs(pairs, 4, 2, 12)
    reference_raw = []
    for pair in chosen:
        values, _ = components(reference, pair, epoch=4)
        reference_raw.append(float(values['difference'].detach()))
        objective = values['absolute'] * (.5 * coefficients['absolute'] / len(chosen))
        objective = objective + values['difference'] * (.5 * coefficients['difference'] / len(chosen) * multiplier)
        objective.backward()
    expected_exposure = list(observed)
    observed.clear()
    expected_norm = torch.nn.utils.clip_grad_norm_(list(reference.parameters()), .3)
    reference_optimizer.step()

    calls = {'clip': 0, 'step': 0}
    original_clip, original_step = torch.nn.utils.clip_grad_norm_, optimizer.step
    def clip_once(*args, **kwargs):
        calls['clip'] += 1
        return original_clip(*args, **kwargs)
    def step_once(*args, **kwargs):
        calls['step'] += 1
        return original_step(*args, **kwargs)
    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', clip_once)
    monkeypatch.setattr(optimizer, 'step', step_once)
    losses, work, denominators, _ = engine._run_update(
        model, provider, optimizer, microbatches, phase='joint', arm='joint', epoch=4, update_index=0,
        epoch_update_count=1)
    assert calls == {'clip': 1, 'step': 1}
    assert observed == expected_exposure
    assert denominators == {'native': 4.}
    assert work['pairs'] == 2 and work['raw'] == pytest.approx(sum(reference_raw))
    assert work['gradient_norm'] == pytest.approx(float(expected_norm))
    assert losses['field_response/absolute'] > 0.
    assert (losses['field_response/difference'] > 0.) == bool(multiplier)
    for actual, expected in zip(model.parameters(), reference.parameters()):
        assert torch.equal(actual, expected)
        for name in ('step', 'exp_avg', 'exp_avg_sq'):
            assert torch.equal(optimizer.state[actual][name], reference_optimizer.state[expected][name])


@pytest.mark.parametrize('value', [-1., float('inf'), float('nan'), True, '0'])
def test_difference_multiplier_rejects_invalid_values(value):
    from types import SimpleNamespace
    with pytest.raises(ValueError, match='finite and nonnegative'):
        attach_field_response(SimpleNamespace(), pairs=[('one', 'two')], count=1, seed=0,
                              component_names=['absolute', 'difference'], components=lambda *args, **kwargs: None,
                              calibration=lambda: None, ramp=lambda epoch: 1.,
                              difference_contribution_multiplier=value)


def test_train_rank_map_ties_and_difference_only_ragged_weights():
    from honf_runtime.state_response import InputPairDescription, fit_input_pair_weights, input_pair_weight
    rows = [InputPairDescription((f'left{i}', f'right{i}'), 2, .2, control)
            for i, control in enumerate([.1, .1, .3, .4])]
    fitted = fit_input_pair_weights(rows, .5)
    values = [input_pair_weight(row, fitted) for row in rows]
    assert values == pytest.approx([4/3, 4/3, 5/6, .5])
    assert sum(values) == pytest.approx(4.)
    assert input_pair_weight(InputPairDescription(('a', 'b'), 2, .2, .2), fitted) == pytest.approx(13/12)
    assert input_pair_weight(InputPairDescription(('a', 'b'), 8, .2, .2), fitted) == 1.
    one = fit_input_pair_weights(rows[:1], .7)
    assert input_pair_weight(rows[0], one) == 1.
    pred = torch.tensor([[[[0.]], [[2.]]]])
    pair = FieldResponsePair(pred, np.zeros((2, 1, 1)), [[True]], [[2.]], .5)
    result = field_response_losses([pair], [1.], [1.])
    assert result['absolute'].item() == 4.
    assert result['difference'].item() == 4.
