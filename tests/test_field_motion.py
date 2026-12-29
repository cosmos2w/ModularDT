"""Direct field-conditioned motion, independent of rollout and rating code."""

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_control import FieldLimits
from honf_inverse_core.assembly.field_motion import FieldMotion, motion_losses


def test_residuals_and_protections_update_from_the_actual_field():
    limits = FieldLimits([[.5, .5, 0], [0, 0, -1]], [3, -4], [2, .5], [False, True])
    readings = [[6, 4, 3], [2, 3, 4], [2, 3, 3]]
    weights = limits.request(readings, [2, 2, 1])
    np.testing.assert_allclose(weights, [[-.1, -.1, .8], [0, 0, 0], [0, 0, 1]])
    status = limits.measure(readings)
    np.testing.assert_allclose(status['physical'], [[2, 1], [0, 0], [0, 1]])
    np.testing.assert_allclose(status['distance'], [np.sqrt(5), 0, 2])
    np.testing.assert_allclose(status['protection'], [2, 0, 2])
    with pytest.raises(ValueError):
        limits.request(readings, [2, 0, 1])
    with pytest.raises(ValueError):
        limits.measure([1, 2, np.nan])


def example():
    torch.manual_seed(91)
    model = FieldMotion(7, width=12)
    edges = torch.randn(1, 4, 5, 7)
    q = torch.tensor([[[1., 0, 0, -1, 0], [0., 0, 1, 0, -1]]])
    xy = torch.randn(1, 4, 2)
    groups = torch.triu_indices(4, 4).T
    allowed = torch.tensor([[True, False, True, True]])
    return model, edges, q, xy, groups, allowed


def test_request_changes_raw_vectors_and_disallows_locked_components():
    model, edges, q, xy, groups, allowed = example()
    logits, moves, _ = model(edges, q, xy, groups, allowed)
    ids, vectors = model.select(logits, moves, groups, 6)
    assert not (ids == 1).any()
    assert torch.all(vectors.norm(dim=-1) <= .96)
    assert not vectors[..., 1, :][ids[..., 0] == ids[..., 1]].any()
    assert not torch.allclose(moves[:, 0], moves[:, 1])
    assert not torch.allclose(logits[:, 0], logits[:, 1])
    scaled = model(edges, q * 3, xy, groups, allowed)
    torch.testing.assert_close(moves, scaled[1])


def test_relabel_members_and_reverse_their_pair_order():
    model, edges, q, xy, groups, allowed = example()
    first = model(edges, q, xy, groups, allowed)
    permutation = torch.tensor([2, 3, 1, 0])
    swapped = model(edges[:, permutation], q, xy[:, permutation], groups, allowed[:, permutation])
    for i, pair in enumerate(permutation[groups]):
        target = (groups == pair.sort().values).all(1).nonzero().item()
        torch.testing.assert_close(swapped[0][:, :, i], first[0][:, :, target])
        motion = first[1][:, :, target]
        if pair[0] > pair[1]:
            motion = motion.flip(-2)
        torch.testing.assert_close(swapped[1][:, :, i], motion)


def test_only_observed_demonstrations_contribute_signed_gradients():
    model, edges, q, xy, groups, allowed = example()
    logits, moves, slope = model(edges, q, xy, groups, allowed)
    design = torch.zeros(1, 3, 4, 2)
    design[0, :2, 0, 0] = torch.tensor([.5, -.5])
    selected = design[:, :, :2]
    actual = torch.einsum('banc,bnfc->baf', design, slope.detach())
    valid = torch.tensor([[True, True, False]])
    ids = torch.tensor([[0, 0, 2]])
    actual[:, 2] = 999.
    losses = motion_losses(logits, moves, slope, q, design, selected, actual, valid, ids)
    assert losses['group'].item() == pytest.approx(0)
    assert losses['response'].item() == pytest.approx(0, abs=1.e-8)
    losses = motion_losses(logits, moves, slope, q, design, selected, -actual, valid, ids)
    assert losses['response'].item() > 0
    sum(losses.values()).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
