"""Request exchange across physical measurements and permitted joint movements."""
import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.relocation_context import physical_context
from honf_inverse_core.assembly.response_editor import (
    ResponseEditor,
    directional_loss,
    movement_features,
    opposed_contrast,
    preference_loss,
)


def scene():
    xy = np.array([[2., 1.], [0., 1.], [1., 3.]])
    root = dict(
        measurement_xy=np.tile([4., 1.], (3, 1)), values=np.zeros(3),
        receiver_mass=np.ones((3, 1, 3)), receiver_distance=np.ones((3, 1, 3)),
        receiver_xy=np.ones((3, 1, 2)), receiver_role=[1],
    )
    delta = np.zeros((4, 3, 2))
    delta[1, 0, 0] = .5
    delta[2, 1, 1] = -.25
    delta[3] = delta[1] + delta[2]
    probes = [dict(source="common", status="illegal", layout=delta[1])] * 7
    probes.append(dict(source="common", status="observed", layout=delta[1],
                       observation=dict(values=np.array([1., 0., -1.]))))
    context = physical_context(
        [dict(observation=root), *probes], xy=xy, available=[0, 1], receivers=[2],
        normalization=dict(center=[0.], scale=[1.], response=[1.]), quantities=[0]*3,
        flow=0., angles=np.deg2rad([0, 15, 30]), strips=np.zeros(3), measures=np.ones(3),
        bounds=np.ones((3, 4)), route="organized", ordinal=0, members=6, fields=4,
    )
    return context, delta


def test_public_probe_and_wind_offsets_share_one_site():
    context, delta = scene()
    features, linear = movement_features(context, delta, np.ones(3))
    # A positive streamwise offset in the installation frame has positive
    # lateral projection at 285 and 300 degrees.
    angle = np.deg2rad([0., 15., 30.])
    axes = np.stack([np.cos(angle), np.sin(angle)], -1)
    np.testing.assert_allclose(features[1, :, 0, 0, :2] * 10, 2 * axes, atol=3.e-7)
    np.testing.assert_allclose(features[1, :, 0, 1, :2] * 10, 1.5 * axes, atol=3.e-7)
    np.testing.assert_array_equal(linear[[0, 2]], np.zeros((2, 3)))
    np.testing.assert_allclose(linear[3], np.array([1., 0., -1.]) * .25 / .26)
    context["valid"].fill(False)
    _, empty = movement_features(context, delta, np.ones(3))
    assert not empty.any()


def test_mover_identity_and_constraints():
    context, delta = scene()
    for bad in (np.nan, 1.01):
        move = delta.copy()
        move[1, 0, 0] = bad
        with pytest.raises(ValueError):
            movement_features(context, move, np.ones(3))
    delta[3, 2, 0] = .4
    with pytest.raises(ValueError):
        movement_features(context, delta, np.ones(3))
    context["allowed"][2] = True
    with pytest.raises(ValueError):
        movement_features(context, delta, np.ones(3))
    with pytest.raises(ValueError):
        movement_features(context, delta[:2], [0., 1., 1.])


def test_zero_and_additive_response_with_nonlinear_guards():
    context, delta = scene()
    features, linear = [torch.tensor(v)[None] for v in movement_features(context, delta, np.ones(3))]
    model = ResponseEditor(features.size(-1))
    valid = torch.tensor([[True, True, False, True]])
    operator = torch.tensor([[[[1., 0., 0.], [0., 0., -20.]], [[-1., 0., 0.], [0., 0., -20.]]]])
    two_sided = torch.tensor([[[False, False], [False, True]]])
    logits, response, gains = model(features, linear, torch.ones(1, 3), operator, two_sided, valid)
    torch.testing.assert_close(response[0, 0], torch.zeros(3))
    torch.testing.assert_close(response[0, 3], response[0, 1] + response[0, 2])
    torch.testing.assert_close(gains[:, 0], -gains[:, 1])
    assert not logits.softmax(-1)[:, :, 2].any()
    q = -20 * response[:, :, 2]
    guard = torch.stack([-q, q.abs()], 1)
    expected = (3 * gains.tanh() - torch.nn.functional.softplus(3 * (guard - 1)))
    torch.testing.assert_close(logits[:, :, valid[0]], expected[:, :, valid[0]])


def test_relative_response_and_missing_opposites():
    gain = torch.tensor([[[4., -2., .7, -1.], [2., 0., .9, -.9]]])
    opposite = torch.tensor([[1, 0, 3, 2]])
    diff = opposed_contrast(gain, opposite)
    torch.testing.assert_close(diff, torch.tensor([[2., -2., -.05, .05]]))
    torch.testing.assert_close(diff, opposed_contrast(gain + 9., opposite))
    torch.testing.assert_close(-diff, opposed_contrast(gain.flip(1), opposite))
    valid = torch.ones_like(opposite, dtype=torch.bool)
    fit = torch.zeros_like(gain, requires_grad=True)
    loss = directional_loss(fit, gain, opposite, valid)
    loss.sum().backward()
    assert fit.grad[0, 0, 0] < 0 < fit.grad[0, 0, 1]
    assert torch.equal(fit.grad[:, 0], -fit.grad[:, 1])
    assert not fit.grad[:, :, 2:].any()
    valid[0, 1] = False
    assert directional_loss(fit, gain, opposite, valid).item() == 0


def test_protected_choice_must_improve_each_request():
    valid = torch.tensor([[True, True, False]])
    utility = torch.tensor([[[1., 0., 0.], [0., 1., 0.]]])
    logits = (4 * utility).masked_fill(~valid[:, None], -1.e4)
    assert preference_loss(logits, utility, valid).abs().max() < 1.e-6
    swapped = logits.flip(1)
    mismatch = torch.stack([logits[:, 0], swapped[:, 1]], 1).requires_grad_()
    assert preference_loss(mismatch, utility, valid).item() > 1
    preference_loss(mismatch, utility, valid).sum().backward()
    assert mismatch.grad[0, 1, 1] < 0 < mismatch.grad[0, 1, 0]
    assert not mismatch.grad[:, :, 2].any()


def test_regression_separates_quantities_and_sums_installations():
    from honf_inverse_core.assembly.response_editor import ResponseRegression

    context, delta = scene()
    features = torch.tensor(movement_features(context, delta, np.ones(3))[0])
    change = torch.tensor([[0., 0., 0.], [.7, -.4, .3], [-.5, .1, -.2], [.2, -.3, .1]])
    reg = ResponseRegression(3, device="cpu")
    reg.observe(features[:2], change[:2], [0, 1, 0])
    reg.observe(features[2:], change[2:], [0, 1, 0])
    solution = reg.solve()
    assert not solution[2].any()
    rows = reg.basis(features)
    # Independent dual solve using only the few observed responses.
    for key, positions in enumerate([[0, 2], [1]]):
        x = rows[:, positions].reshape(-1, rows.size(-1)).double()
        y = change[:, positions].flatten().double()
        dual = x.T @ torch.linalg.solve(x @ x.T + .1 * torch.eye(len(x)), y)
        torch.testing.assert_close(solution[key], dual.float())
    with pytest.raises(ValueError):
        reg.observe(features, change, [-1, 0, 1])
    with pytest.raises(ValueError):
        reg.observe(features, change * float("nan"), [0, 0, 0])
