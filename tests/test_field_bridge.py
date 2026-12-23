import numpy as np
import torch

from honf_inverse_core.assembly.field_bridge import PairedBridgeDraws, bridge_targets
from honf_inverse_core.assembly.field_flow import FieldFlowContext
from honf_inverse_core.assembly.field_scale import posterior_velocity
from honf_inverse_core.assembly.joint_coordinates import tangent
from honf_inverse_core.assembly.field_visits import visit_noise


def _one_coordinate(actions, probabilities, noise, times, uniforms):
    dtype = torch.float64
    times = torch.as_tensor(times, dtype=dtype)
    count = len(times)
    return bridge_targets(
        torch.ones(count, 1, 1, dtype=dtype), torch.ones(count, dtype=torch.int64),
        torch.as_tensor(actions, dtype=dtype)[None, :, None, None].expand(count, -1, -1, -1),
        torch.as_tensor(probabilities, dtype=dtype)[None].expand(count, -1, -1),
        torch.as_tensor(noise, dtype=dtype).reshape(count, 2, 1, 1),
        PairedBridgeDraws(times, torch.as_tensor(uniforms, dtype=dtype).reshape(count, 2)),
    )


def test_bridge_matches_two_answer_likelihoods_and_label_exchange():
    actions = np.array([-1.25, .65, 999.])
    law = np.array([[.75, .25, 0.], [.2, .8, 0.]])
    noise = np.array([.7, -.4])
    time = .25
    uniforms = [.37, .86]
    result = _one_coordinate(actions, law, noise, [time], uniforms)
    state = ((1 - time) * noise + time * actions[:2])[:, None]
    gaussian = np.exp(-.5 * ((state - time * actions) / (1. - time)) ** 2)
    joint = gaussian[:, None, :] * law[None]
    density = joint.sum(-1)
    conditional_velocity = (joint * ((actions - state) / (1. - time))[:, None]).sum(-1) / density
    difference = conditional_velocity[:, 0] - conditional_velocity[:, 1]
    overlap = 2 * np.min(density, axis=1) / density.sum(-1)
    np.testing.assert_allclose(result.state.ravel(), state.ravel(), atol=1e-15)
    np.testing.assert_allclose(result.difference.ravel(), difference, atol=1e-15)
    np.testing.assert_allclose(result.overlap.ravel(), overlap, atol=1e-15)
    np.testing.assert_allclose(result.oriented_energy.ravel(), difference ** 2, atol=1e-15)

    reversed_labels = _one_coordinate(actions, law[::-1].copy(), noise, [time], uniforms)
    for name in ("state", "overlap", "oriented_energy"):
        torch.testing.assert_close(getattr(result, name), getattr(reversed_labels, name), rtol=0, atol=0)
    torch.testing.assert_close(result.difference, -reversed_labels.difference, rtol=0, atol=0)

    identical = _one_coordinate(actions, np.repeat(law[:1], 2, 0), noise, [time], uniforms)
    assert not identical.difference.any()
    assert not identical.oriented_energy.any()
    assert (identical.overlap == 1.).all()


def test_bridge_quadrature_resolves_equal_means_with_different_modes():
    actions = np.array([-2., 0., 2.])
    law = np.array([[.4, .2, .4], [.1, .8, .1]])
    times = np.array([0., .125, .25])
    # The mixture draw selects the centered answer, giving the same state at every time.
    noise = np.repeat((1. / (1. - times))[:, None], 2, 1)
    result = _one_coordinate(actions, law, noise, times, np.full((3, 2), .5))
    torch.testing.assert_close(result.state, torch.ones_like(result.state))
    np.testing.assert_allclose(result.difference[:, 0, 0, 0], [0., .43254, 1.13429], atol=5e-6, rtol=0)
    assert (result.overlap[0] == 1).all()

    # Integrate the original Gaussian/action joint law independently of the
    # conditional formula, using a narrow probe around the fixed state.
    node = np.linspace(-10., 10., 65_537)
    gaussian = np.exp(-.5 * node ** 2)
    for i, time in enumerate(times):
        trajectory = (1. - time) * node + time * actions[:, None]
        weighted = gaussian * np.exp(-.5 * ((trajectory - 1.) / .002) ** 2)
        density = law @ np.trapezoid(weighted, node, axis=-1)
        moment = law @ np.trapezoid(weighted * (actions[:, None] - node), node, axis=-1)
        velocity = moment / density
        overlap = 2 * density.min() / density.sum()
        np.testing.assert_allclose(result.difference[i, 0, 0, 0], velocity[0] - velocity[1], atol=2e-5, rtol=0)
        np.testing.assert_allclose(result.overlap[i, 0], overlap, atol=2e-5, rtol=0)


def test_bridge_orthogonal_chart_covariance_mixed_ranks_and_empty_support():
    active = np.ones((2, 1), dtype=bool)
    conserving = tangent(active, np.ones((2, 1)), [np.ones((2, 1))])
    np.testing.assert_allclose(conserving, conserving.T)
    np.testing.assert_allclose(conserving @ conserving, conserving)
    noise, _ = visit_noise(11, 13, 4096, 2, 1)
    draws = noise.reshape(-1, 2).astype(float)
    np.testing.assert_allclose(np.cov(draws @ conserving.T, rowvar=False), conserving, atol=.012)

    projectors = torch.as_tensor(np.stack([conserving, np.eye(2), np.zeros((2, 2)), np.eye(2)]))
    ranks = torch.tensor([1, 2, 0, 2])
    actions = torch.tensor([[[[1.], [.25]], [[-2.], [1.]]]], dtype=torch.float64).repeat(4, 1, 1, 1)
    probabilities = torch.tensor([[[1., 0.], [0., 1.]]], dtype=torch.float64).repeat(4, 1, 1)
    probabilities[-1, 1] = 0.
    noise = torch.as_tensor(noise[:4, :2], dtype=torch.float64)
    result = bridge_targets(projectors, ranks, actions, probabilities, noise,
                            PairedBridgeDraws(noise.new_full((4,), .25), noise.new_full((4, 2), .25)))
    for value in result:
        assert torch.isfinite(value).all()
    torch.testing.assert_close(result.state[0].sum(-2), torch.zeros_like(result.state[0, :, 0]), atol=1e-15, rtol=0)
    torch.testing.assert_close(result.difference[0].sum(-2), torch.zeros_like(result.difference[0, :, 0]), atol=1e-15, rtol=0)
    assert not result.state[2].any()
    assert not result.difference[2:].any()
    assert not result.overlap[2:].any()
    assert not result.oriented_energy[2:].any()
    expected = result.difference.square().sum((-1, -2)) / ranks.clamp_min(1)[:, None]
    torch.testing.assert_close(result.oriented_energy, expected)

    empty = bridge_targets(projectors, ranks, actions[:, :0], probabilities[:, :, :0], noise,
                           PairedBridgeDraws(noise.new_zeros(4), noise.new_zeros(4, 2)))
    assert not empty.difference.any() and not empty.overlap.any() and not empty.oriented_energy.any()


def test_scale_posterior_and_mixture_recover_the_unconditional_bridge_velocity():
    actions = torch.tensor([-2., 0., 1., 2.], dtype=torch.float64)
    labels = torch.tensor([[1, 0, 2, 2]]).repeat(3, 1)
    law = torch.tensor([[[.6, .1, .2, .1], [0., .4, .1, .5]]], dtype=torch.float64).repeat(3, 1, 1)
    law[2, 0] = 0.
    noise = torch.tensor([[[[.7]], [[-.4]]]], dtype=torch.float64).repeat(3, 1, 1, 1)
    projector = noise.new_ones((3, 1, 1))
    projector[1] = 0
    times = noise.new_full((3,), .25)
    draws = PairedBridgeDraws(times, noise.new_tensor([[.2, .91]]).repeat(3, 1))
    goals, posterior = bridge_targets(projector, torch.tensor([1, 0, 1]),
                                      actions.reshape(1, 4, 1, 1).expand(3, -1, -1, -1),
                                      law, noise, draws, action_scale=labels, scale_count=3)
    state = goals.state[0, :, 0, 0].numpy()
    points = actions.numpy()
    likelihood = np.exp(-.5 * ((state[:, None] - .25 * points) / .75)**2)
    weighted = likelihood[:, None] * law[0].numpy()
    expected = np.stack([weighted[..., labels[0].numpy() == scale].sum(-1) for scale in range(3)], axis=-1)
    expected /= weighted.sum(-1, keepdims=True)
    np.testing.assert_allclose(posterior[0].numpy(), expected, atol=1e-15, rtol=0)
    assert not posterior[0, :, 1, 1].any()
    assert not posterior[1:].any()

    class _ExactWithinScale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rate = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))

        def condition_rollout_scale(self, context, classes):
            return context._replace(scale_features=classes)

        def velocity(self, context, state, time):
            side = context.members % 2
            allowed = (labels[0, None] == context.scale_features[:, None])
            target = law[0, side] * allowed
            assert (target.sum(-1) > 0).all()
            measure = (state - time[:, None, None, None] * actions) / (1 - time[:, None, None, None])
            joint = (-.5 * measure.square().sum(-2)).exp() * target[:, None]
            mean = joint @ actions / joint.sum(-1)
            return self.rate * ((mean - state[..., 0, 0]) / (1 - time[:, None]))[..., None, None]

    model = _ExactWithinScale()
    fields = dict(members=torch.arange(6))
    context = FieldFlowContext._make(fields.get(name) for name in FieldFlowContext._fields)
    velocity, work = posterior_velocity(model, context, goals.state.repeat_interleave(2, dim=0),
                                       times.repeat_interleave(2), posterior.transpose(1, 2).flatten(0, 1))
    assert work == 10
    torch.testing.assert_close(velocity[::2] - velocity[1::2], goals.difference.detach(), atol=1e-15, rtol=0)
    assert torch.autograd.grad(velocity[0].square().sum(), model.rate)[0] > 0
    empty = bridge_targets(projector, torch.tensor([1, 0, 1]), actions.new_zeros((3, 0, 1, 1)),
                           law[:, :, :0], noise, draws, action_scale=labels[:, :0], scale_count=3)
    assert empty[1].shape == (3, 2, 2, 3) and not empty[1].any()
