import torch

from honf_inverse_core.assembly.competitive_motion import (
    CompetitiveMotion, competitive_imitation, competitive_targets, field_gain, projected_gain,
)


def test_protection_and_coordinated_changes_before_clipping():
    deficit = torch.tensor([[[1., -.1], [1., -.9]]])
    guard = torch.tensor([[[0., 1.], [0., 1.]]])
    changes = torch.tensor([[[[1., -.8], [.7, .1], [0., 0.]]]])
    gain = field_gain(deficit, guard, changes)
    torch.testing.assert_close(gain, torch.tensor([[[-.05, .7, 0.], [1., .7, 0.]]]))
    response = torch.tensor([[[[1., 0.], [-.8, 0.]], [[0., 0.], [0., .8]]]])
    groups = torch.tensor([[0, 0], [0, 1]])
    moves = torch.tensor([[[[[1., 0.], [0., 0.]], [[1., 0.], [0., 1.]]]]]).expand(1, 2, 2, 2, 2)
    value = projected_gain(response, moves, groups, torch.eye(2), deficit, guard)
    torch.testing.assert_close(value, torch.tensor([[[-.05, 1.], [1., 1.]]]))


def test_shared_optima_duplicate_correction_and_abstention():
    value = torch.tensor([[[.7, .7, .3, 2.], [.8, .8, .2, 2.], [-1., -1., 0., 2.]]])
    valid = torch.tensor([[True, True, True, False]])
    ids = torch.tensor([[0, 0, 1, 2]])
    mass, supported, teach = competitive_targets(value, valid, ids, 3)
    target, _, _ = competitive_targets(value[:, :, 1:], valid[:, 1:], ids[:, 1:], 3)
    torch.testing.assert_close(mass[:, :, :2].sum(-1), target[:, :, 0])
    assert supported.tolist() == [[True, True, False]]
    assert teach.tolist() == [[True, True, False]]
    assert mass[0, :2, :2].sum(-1).min() > .8 and mass[0, 2].sum() == 0
    logits = torch.zeros(1, 3, 3, requires_grad=True)
    moves = torch.randn(1, 3, 3, 2, 2, requires_grad=True)
    group, motion, _ = competitive_imitation(logits, moves, value, valid, ids, torch.ones(1, 4, 2, 2))
    (group + motion).sum().backward()
    assert (logits.grad[0, :2, 0] < 0).all()
    assert torch.count_nonzero(logits.grad[:, :, 2]) == torch.count_nonzero(moves.grad[:, 2]) == 0


def test_assessment_precedes_selection_without_motion_gradient():
    torch.manual_seed(9)
    net = CompetitiveMotion(5, 12)
    args = (torch.randn(1, 3, 4, 5), torch.randn(1, 3, 4, 2), torch.rand(1, 4, 3, 3),
            torch.randn(2, 4), torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.rand(1, 3, 2),
            torch.triu_indices(3, 3).T, torch.tensor([[True, True, False]]))
    logits, motion, response = net(*args)
    baseline = super(CompetitiveMotion, net).forward(*args)[0]
    assert not torch.equal(logits, baseline)
    assert logits[0, 0, -1] < -1.e5
    logits.sum().backward()
    assert net.score.weight.grad.norm() > 0
    assert all(p.grad is None for p in net.motion.parameters())


def test_joint_step_respects_slack_and_flat_minima():
    import numpy as np
    from honf_inverse_core.assembly.competitive_motion import protected_step

    # (1-t)^2 + 4 (t-.5)_+^2 reaches its minimum at .6.
    result = protected_step([1., -.5], [False, True], [[1., -1.], [1., -.2], [0., 0.], [-1., 0.]])
    np.testing.assert_allclose(result, [.6, 1., 1., .45], atol=1.e-5)
