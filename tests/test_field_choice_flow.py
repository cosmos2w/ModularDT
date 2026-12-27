"""Motion supervision and sampling are invariant to action and row presentation."""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import torch

from honf_inverse_core.assembly.field_choice_flow import FieldChoiceFlow, MotionScore
from honf_inverse_core.assembly.field_choice_replay import category, regression_losses, schedule
from honf_inverse_core.assembly.field_choice_targets import measured_quality, target_law
from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites
from honf_inverse_core.assembly.field_flow import field_model_dimensions, integrate_field_flow, stack_field_conditions
from honf_inverse_core.assembly.field_flow_batch import PHYSICAL_RESPONSE
from test_physical_field_flow import FixtureMotion, physical_scene, request


def test_masked_sampling_and_joint_motion(physical_scene):
    source = physical_scene
    packet = replace(source.pack(request()), motion_map=FixtureMotion(source))
    batch = stack_field_conditions([packet], response=PHYSICAL_RESPONSE)
    dims = field_model_dimensions(batch, width=16, response_width=8)
    sites = stack_effect_sites([source], [np.arange(3)], physical=True)
    response = dict(member_dim=sites.members.shape[-1], context_dim=sites.context.shape[-1],
                    query_dim=sites.position.shape[-1], axes=2, fields=2, contrast_dim=1,
                    receiver_value_dim=0, width=8)
    model = FieldChoiceFlow(**dims, finite_compatibility=True, finite_response=dict(dimensions=response))
    context = model.encode(batch)
    uniforms = torch.tensor([[[.4, .9], [.4, .1]]])
    slots = model.select(context, uniforms)
    assert slots[0, 0] >= 0 and slots[0, 1] == -1
    masked = context._replace(probe_valid=torch.zeros_like(context.probe_valid))
    assert (model.select(masked, uniforms) == -1).all()
    assert model.distribution(masked).sum() == 0.
    noise = torch.ones(1, 2, 2, 2)
    result = integrate_field_flow(model, context._replace(choice_uniforms=uniforms), noise)
    assert (result[0, 0] - result[0, 1]).abs().max() > 0
    assert not result[0, :, 0, 1].any()
    result.square().sum().backward()
    assert model.probe_contribution.weight.grad.abs().sum() > 0


def test_utility_uses_measured_target_and_validity(physical_scene):
    packet = physical_scene.pack(request())
    change = torch.tensor([[[.5, .5], [0., .25], [0., -.5]], [[0., 0.], [0., 0.], [0., 0.]]])
    support = np.ones((2, 3), bool)
    support[1, 0] = False
    value, live = measured_quality(packet, np.arange(3), change, support)
    assert live.tolist() == [True, False]
    np.testing.assert_allclose(value[0], 1.)


def test_shared_alternative_and_missing_guard_are_distinct():
    values = np.array([[.7, .2, .69], [.2, .5, .21]])
    live = np.ones_like(values, bool)
    widths = np.full_like(values, .02)
    assert category(values, widths, live, False) == 'resolved'
    live[:, 1] = False
    assert category(values, widths, live, False) == 'shared'
    p = target_law(values[0], live[0], widths[0], ['first', 'second', 'third'])
    np.testing.assert_allclose(p, [.5, 0., .5])
    assert not target_law(values[0], ~np.ones(3, bool), widths[0], [1, 2, 3]).any()


def test_conflict_and_correction_require_both_observations():
    logits = torch.zeros(2, 2, 3, requires_grad=True)
    gain = torch.zeros_like(logits, requires_grad=True)
    values = torch.tensor([[[.7, .2, 0.], [.1, .6, 0.]]]).repeat(2, 1, 1)
    observed = torch.full_like(values, torch.nan)
    observed[0, 0, :2] = torch.tensor([.1, .9])
    observed[0, 1, 0] = 1.
    live = torch.zeros_like(values, dtype=torch.bool)
    live[0, :, :2] = True
    raw, correction, ranked, paired = regression_losses(
        logits, gain, values, torch.zeros_like(values), live, observed, torch.tensor([False, True]))
    assert ranked.tolist() == paired.tolist() == [True, False]
    (raw + correction).sum().backward()
    torch.testing.assert_close(logits.grad[0], torch.tensor([[-1., 1., 0.], [1., -1., 0.]]))
    assert not logits.grad[1].any() and not gain.grad[0, 1].any()
    assert gain.grad[0, 0, 0] > 0 and gain.grad[0, 0, 1] < 0


def test_motion_order_and_mask():
    score = MotionScore(19, 8, 2)
    rows = torch.randn(2, 4, 19)
    members = torch.randn(2, 3, 8)
    effects = torch.randn(2, 4, 5, 11)
    actions = torch.randn(2, 5, 3, 2)
    valid = torch.tensor([[True, True, True, False]] * 2)
    present = torch.tensor([[True, True, False]] * 2)
    original = score(rows, valid, members, present, effects, actions)
    effects[:, -1] += 500
    actions[:, :, -1] += 500
    permuted = score(rows.flip(1), valid.flip(1), members.flip(1), present.flip(1),
                     effects.flip((1, 2)), actions.flip((1, 2)))
    for first, second in zip(original, permuted, strict=True):
        torch.testing.assert_close(first, second.flip(1))


def test_owner_limit_and_unfilled_comparisons():
    pools = defaultdict(dict)
    pools[False, 'resolved'] = {0: ['measured']}
    pools[True, 'resolved'] = {0: ['weak'], 1: ['weak']}
    roster = schedule(pools, 1930, 0)
    assert len(roster) == 1930 and roster.count(None) == 1898
    assert max(Counter(item[-1] for item in roster if item is not None).values()) == 16


def test_rotating_views_preserve_owner_slot_and_recovery_counts():
    from honf_inverse_core.assembly.field_choice_replay import ChoiceReplay

    def example(source):
        return dict(source=source, requests=[{}, {}], law='fixed', weak=False,
                    answer_ids=['hold', 'move'], actions=[[[0.]], [[1.]]],
                    quality=[[0., .8], [0., -.5]], eligible=[[True, True]] * 2,
                    allowance=[[0., 0.]] * 2, closeness=[[1., .2], [1., 1.5]])

    replay = ChoiceReplay.training([example(i) for i in range(4)], owner=lambda i: 0, pack=None, count=16,
                                   threshold=False, medians={'fixed': .1}, progress_weight=.05,
                                   seed=0, batches=1, device='cpu')
    originals = [q for q in replay.strata[0] if q is not None]
    assert len({replay.resolve(q).source for q in originals}) > 1
    for item in originals:
        assert replay.resolve(item).slot_key == item.slot_key


def test_soft_shape_changes_sign_at_fixed_support(physical_scene):
    from honf_inverse_core.assembly.field_encoding import FieldRequest
    from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows

    pref = request().preferences[0]
    changes = torch.tensor([[[0., .25], [0., -.5]], [[0., -.25], [0., .5]]])
    support = np.ones((2, 2), bool)
    for sign in [1., -1.]:
        pattern = replace(pref, desired=sign * pref.desired, mandatory=True)
        guard = SpatialRow((SpatialTerm(1, (0,), 1.),), "factor", 1., -1., 1., role="guard")
        packet = physical_scene.pack(FieldRequest(compile_rows([guard]), (pattern,)))
        quality, live = measured_quality(packet, np.array([1, 2]), changes, support)
        np.testing.assert_allclose(quality, [sign, -sign])
        assert live.all()
        partial = support.copy()
        partial[1, 1] = False
        assert measured_quality(packet, np.array([1, 2]), changes, partial)[1].tolist() == [True, False]


def test_weak_allowance_cancels_unresolved_motion_gradient():
    logits = torch.randn(1, 2, 2, requires_grad=True)
    quality = torch.tensor([[[.7, .2], [.1, .6]]])
    value, gain, _, _ = regression_losses(
        logits, logits, quality, torch.full_like(quality, .3), torch.ones_like(logits, dtype=torch.bool),
        quality, torch.tensor([True]))
    (value + gain).sum().backward()
    assert value.item() == 0 and gain.item() == 0
    assert not logits.grad.any()


def test_measured_priority_removes_reverse_weak_alias_from_all_columns():
    from honf_inverse_core.assembly.field_choice_targets import without_measured_transitions

    row = dict(answer_ids=['right', 'left', 'third'], weak=True, actions=[[[0.]], [[.1]], [[.2]]],
               quality=[[0., .4, .9]], pairs=[dict(probabilities=[[.1, .3, .6]])])
    protected = {('left', 'right')}
    filtered = without_measured_transitions(row, protected)
    assert filtered['answer_ids'] == ['right', 'third']
    assert filtered['quality'] == [[0., .9]]
    assert filtered['pairs'][0]['probabilities'] == [[.1, .6]]
    assert without_measured_transitions(row, protected | {('right', 'third')}) is None
    assert without_measured_transitions(dict(row, weak=False), protected)['quality'] == row['quality']


def test_hard_satisfaction_does_not_reward_excess(physical_scene):
    from honf_inverse_core.assembly.field_encoding import FieldRequest
    from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows

    demand = SpatialRow((SpatialTerm(1, (0,), 1.),), 'factor', 2., 2., None)
    packet = physical_scene.pack(FieldRequest(compile_rows([demand])))
    changes = torch.tensor([[[-1., 0.]], [[.5, 0.]], [[1., 0.]], [[2., 0.]]])
    value, live = measured_quality(packet, np.array([1]), changes, np.ones((4, 1), bool))
    np.testing.assert_allclose(value, [0., .5, 1., 1.])
    assert live.all()
