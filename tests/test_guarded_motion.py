"""Direct joint movement from signed requests and receiver-resolved weights."""

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.guarded_motion import (
    GuardedMotion,
    paired_preferences,
    protection_pairs,
    routing_features,
)
from honf_inverse_core.assembly.path_moments import independent_paths


def test_receivers_distinguish_identical_marginals_and_ignore_missing_donor():
    weights = np.array([[[.4, .1, 0.], [.1, .4, 0.]]])
    receivers = np.array([[0., 1.], [0., -1.]])
    readings = np.zeros((1, 2))
    joint, affinity = routing_features(weights, receivers, readings)
    independent, common = routing_features(independent_paths(weights), receivers, readings)
    np.testing.assert_allclose(joint[..., 0], independent[..., 0])
    np.testing.assert_allclose(affinity[0], [[1., .8, 0.], [.8, 1., 0.], [0., 0., 0.]])
    np.testing.assert_allclose(common[0, :2, :2], 1.)
    np.testing.assert_allclose(independent[:, :, 1:6], 0., atol=1.e-12)
    assert joint[0, 0, 2] > 0 > joint[1, 0, 2]
    swapped, overlap = routing_features(weights[:, ::-1], receivers[::-1], readings)
    np.testing.assert_allclose(swapped, joint)
    np.testing.assert_allclose(overlap, affinity)


def test_trade_off_requires_two_similar_gains_and_opposite_effects():
    rows = [[.16, .05], [.2, -.1], [.12, .05], [-.12, -.2], [.18, 0]]
    np.testing.assert_array_equal(protection_pairs(rows), [[0, 1, 0, 1]])
    assert protection_pairs(rows[:1]).shape == (0, 4)
    with pytest.raises(ValueError):
        protection_pairs([[.2, np.nan]])


def test_one_preference_cannot_cancel_the_others_gradient():
    logits = torch.tensor([[[30., 0.], [1., 0.]]], requires_grad=True)
    groups = torch.tensor([[0, 1]])
    moves = torch.ones(1, 2, 2, 2, 2)
    loss, signed = paired_preferences(logits, moves, groups, moves[:, 0])
    torch.testing.assert_close(signed, torch.tensor([[30., -1.]]))
    assert loss[0, 1] > 1.
    loss.mean().backward()
    assert logits.grad[0, 1, 0] > .3


def test_same_movers_only_supervise_motion():
    logits = torch.randn(1, 2, 1, requires_grad=True)
    moves = torch.ones(1, 2, 1, 2, 2, requires_grad=True)
    targets = torch.tensor([[[[1., 0.], [0., 0.]], [[0., 1.], [0., 0.]]]])
    loss, _ = paired_preferences(logits, moves, torch.zeros(1, 2, dtype=torch.long), targets)
    loss.mean().backward()
    assert logits.grad.count_nonzero() == 0
    assert moves.grad[0, 0, 0, 0, 0] < 0 < moves.grad[0, 1, 0, 0, 0]
    assert moves.grad[..., 1, :].count_nonzero() == 0


@pytest.mark.parametrize("members,readings,rows", [(3, 5, 2), (7, 11, 4)])
def test_headroom_and_routing_act_before_selection(members, readings, rows):
    torch.manual_seed(43)
    model = GuardedMotion(6, width=12)
    groups = torch.triu_indices(members, members).T
    allowed = torch.ones(1, members, dtype=torch.bool)
    allowed[:, -1] = False
    edges = torch.randn(1, members, readings, 6, requires_grad=True)
    tangent = torch.randn(1, members, readings, 2)
    affinity = torch.ones(1, readings, members, members, requires_grad=True)
    benefit = torch.randn(rows, readings)
    z = -torch.ones(1, 2, rows)
    z[:, :, 0] = .75
    z[:, 0, 1] = -.01
    guard = torch.zeros_like(z)
    guard[:, :, 1] = 1.
    xy = torch.randn(1, members, 2)

    def evaluate(ids, deficit):
        return model(edges, tangent, affinity, benefit, deficit, guard, xy, ids, allowed)[:2]

    scores, moves = evaluate(groups, z)
    live = (groups != members - 1).all(1)
    joint = groups[:, 0] != groups[:, 1]
    assert (scores.softmax(-1)[:, :, ~live] == 0).all()
    assert moves[:, :, ~joint, 1].count_nonzero() == 0
    assert moves.norm(dim=-1).max() <= 1.
    assert not torch.allclose(scores[:, 0], scores[:, 1])
    assert not torch.allclose(moves[:, 0], moves[:, 1])
    flipped, vectors = evaluate(groups.flip(1), z)
    torch.testing.assert_close(flipped, scores)
    torch.testing.assert_close(vectors[:, :, joint].flip(3), moves[:, :, joint])
    blind, blind_moves = evaluate(groups, z.relu())
    torch.testing.assert_close(blind[:, 0], blind[:, 1])
    torch.testing.assert_close(blind_moves[:, 0], blind_moves[:, 1])
    scores[:, :, live & joint].sum().backward()
    assert affinity.grad.abs().sum() > 0 and edges.grad.abs().sum() > 0
