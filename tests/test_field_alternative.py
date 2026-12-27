"""Checks for public-only class targets, shared physical identities and execution."""


import numpy as np
import torch

from channelthermal.inverse.field_alternative_data import EditorReplay, TrainingQuestion, quotas
from honf_inverse_core.assembly.field_alternative import (
    ConditionalAlternativeFlow, paired_losses, protected_pair_reward, utility_distribution,
)
from honf_inverse_core.assembly.field_flow import field_model_dimensions, stack_field_conditions
from test_physical_field_flow import physical_scene, request


def test_public_hold_retention_free_and_live_velocity(physical_scene):
    packet = physical_scene.pack(request())
    batch = stack_field_conditions([packet])
    actions = torch.tensor([[[[0., 0.], [0., 0.]],
                             [[.2, 0.], [-.2, .3]],
                             [[.1, 0.], [-.1, .6]],
                             [[0., 0.], [0., -.2]]]])
    batch.update(solutions=torch.randn(1, 2, 2, 2),
                 response_rows=torch.randn(1, 2, 2, 2, 6), public_actions=actions,
                 public_effects=torch.randn(1, 2, 4, 11), public_valid=torch.tensor([[True, True, False, True]]))
    model = ConditionalAlternativeFlow(**field_model_dimensions(batch, width=16))
    context = model.encode(batch)
    context = context._replace(probe_logits=context.probe_logits * 0.)
    uniforms = torch.tensor([[[.01, .25], [.50, .99], [.95, .30], [.95, .24]]])
    proposals, index = model.generate(context, torch.tensor([1]), torch.randn(1, 4, 2, 2), uniforms)
    assert index.tolist() == [[0, 1, 3, -1]]
    torch.testing.assert_close(proposals[0, :2], actions[0, :2])
    assert not proposals[..., 0, 1].any()
    assert not model.distribution(context)[0, 2]
    proposals.square().sum().backward()
    assert model.probe_contribution.weight.grad.abs().sum() > 0
    assert model.velocity_head[-1].weight.grad.abs().sum() > 0


def test_exact_probe_contrast_and_factual_correction_only():
    # The third action has physical data but no public probe identity.
    values = torch.tensor([[[0., .30, .8], [0., .05, .9]]])
    width = torch.tensor([[[0., .08, .01], [0., .08, .01]]])
    present = torch.tensor([[[True, True, False], [True, True, False]]])
    logits = torch.zeros_like(values, requires_grad=True)
    corrected = torch.zeros_like(values, requires_grad=True)
    known = torch.tensor([[[False, True, True], [False, False, True]]])
    loss = paired_losses(logits, values, width, present, corrected, values, known)
    torch.testing.assert_close(utility_distribution(values, width, present)[0, 1], torch.tensor([.5, .5, 0.]))
    torch.testing.assert_close(loss['change_in_odds'][0], torch.tensor([2.5]))
    gradients = torch.autograd.grad(loss['change_in_odds'][0].sum(), logits, retain_graph=True)[0]
    torch.testing.assert_close(gradients, torch.tensor([[[1., -1., 0.], [-1., 1., 0.]]]))
    sum(value.sum() for value, _ in loss.values()).backward()
    assert not logits.grad[..., 2].any() and not corrected.grad[:, 1].any()
    assert corrected.grad[0, 0, 1] > 0 > corrected.grad[0, 0, 2]


def test_all_masked_is_zero_including_gradients():
    values = torch.zeros(1, 2, 3)
    missing = torch.zeros_like(values, dtype=torch.bool)
    logits = torch.randn_like(values, requires_grad=True)
    corrected = torch.randn_like(values, requires_grad=True)
    loss = paired_losses(logits, values, values, missing, corrected, values, missing)
    assert all(not live.any() and not value.any() for value, live in loss.values())
    sum(value.sum() for value, _ in loss.values()).backward()
    assert not logits.grad.any() and not corrected.grad.any()


def test_guard_invalid_and_distance_saturation():
    rows = torch.zeros(2, 2, 19)
    rows[:, 0, [0, 2, 6, 11]] = 1.
    rows[:, 1, 0] = -.2
    rows[:, 1, 1] = .2
    rows[:, 1, [6, 7, 12]] = 1.
    change = torch.tensor([[[1., .1], [.5, -.1]], [[1., .21], [.5, -.1]]])
    reward, quality, diversity = protected_pair_reward(change, rows, torch.tensor([[True, True], [True, False]]),
                                                         torch.tensor([.1, .1]).square())
    torch.testing.assert_close(quality, torch.tensor([[1., .5], [0., 0.]]))
    torch.testing.assert_close(diversity, torch.tensor([.5, 0.]))
    torch.testing.assert_close(reward, torch.tensor([1.05, 0.]))


def test_rotation_resume_exclusion_and_quota():
    assert sum(quotas(1).values()) == sum(quotas(2).values()) == 1930
    assert [quotas(k)['correction'] for k in (1, 2)] == [482, 483]
    records = dict(available=np.ones((2, 12), bool), safe=np.ones((2, 12), bool),
                   quality=np.ones((2, 12)), allowance=np.zeros((2, 12)),
                   weak=np.arange(12) > 6, corrected_mask=np.zeros((2, 12), bool))
    records['corrected_mask'][0, 1:5] = True
    groups = [TrainingQuestion(i, i // 2, 'ordinary', None, (), records, list(range(12)), []) for i in range(12)]
    replay = EditorReplay(groups, technical=True)
    for kind, i, j in groups[0].pairs():
        assert (kind == 'weak') == (j > 6)
        assert i != j
    assignments, counts = replay.schedule(1)
    assert counts['correction'] == counts['co_valid'] == 16
    assert counts['max_owner'] <= 16
    for choices in assignments.values():
        assert len(set(c[:3] for c in choices)) == len(choices)
    resumed = EditorReplay(groups, technical=True)
    resumed.load_state_dict(replay.state_dict())
    assert replay.schedule(2) == resumed.schedule(2)


def test_incomplete_monitor_has_ordered_total_and_blank_missing_components(tmp_path):
    from channelthermal.inverse.field_alternative_fit import editor_recording, editor_total
    from honf_runtime.scalar_history import append_scalar_rows, read_scalar_rows

    definitions = editor_recording()
    for split in ('training', 'validation'):
        row = dict(epoch=1, flow=1., choice=None, change_in_odds=None, corrected_gain=None,
                   guard=.25, useful_pair=None, guard_eligible=3, corrected_gain_eligible=0)
        row['total'] = editor_total(row, definitions)
        assert row['total'] == 1. + .1 * .25
        columns = tuple(v['name'] for v in definitions[f'{split}_columns'])
        path = tmp_path / f'{split}.csv'
        append_scalar_rows(path, columns, [row])
        append_scalar_rows(path, columns, [dict(row, epoch=2)])
        records = read_scalar_rows(path)
        assert len(records) == 2
        assert records[1]['corrected_gain'] == '' and records[1]['corrected_gain_eligible'] == '0'
        assert float(records[1]['total']) == row['total']
