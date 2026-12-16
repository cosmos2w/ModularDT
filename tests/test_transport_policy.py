"""Checks on signed lift, actual log-density credit and physical record permutations."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.transport_network import MemberTransport, ObservationBatch, TransportSpec
from honf_inverse_core.assembly.transport_objective import (
    Reference,
    gaussian_log_density,
    group_credit,
    kernel_distance2,
    linear_lift,
    realized_cost,
)


def test_lift_active_sides():
    y = np.array([4.0, 5.0])
    np.testing.assert_allclose(y + linear_lift(y, [[1, -1]], [0.5], [np.inf], [1, 1]), [4.75, 4.25])
    actual = linear_lift(y, [[1, -1], [0, 1]], [0.5, 4.9], [np.inf] * 2, [1, 1])
    np.testing.assert_allclose(y + actual, [5.4, 4.9])
    with pytest.raises(ValueError):
        linear_lift(y, [[1, -1], [1, -1]], [0.5, -1.0], [1, -0.5], [1, 1])
    assert realized_cost(False, None) == 4
    assert realized_cost(False, 0.0) == 0.25
    assert realized_cost(True, 0.0) == 0


def test_detached_gaussian_credit():
    nodes, weights = np.polynomial.hermite.hermgauss(16)
    mu = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    target = -0.2
    sample = (mu + torch.from_numpy(nodes) * np.sqrt(2) * 0.1).reshape(-1, 1, 1)
    density = gaussian_log_density(mu, sample, 0.1, torch.ones_like(sample, dtype=torch.bool))
    cost = (sample.detach().flatten() - target).square()
    loss = (cost * density * torch.from_numpy(weights) / np.sqrt(np.pi)).sum()
    assert torch.autograd.grad(loss, mu)[0].item() == pytest.approx(2 * (mu.item() - target), abs=1e-12)


def test_band_penalty_and_population_credit():
    reference = Reference((np.array([[0.0]]), np.array([[1.0]])), np.array([0.3, 0.7]), 2, 0.4, 0.7)
    assert reference.kernel(None, None) == 1 and reference.kernel(None, reference.records[1]) == 0
    assert replace(reference, groups=1).score(None, None)[0] == 0

    def expectation(logits):
        probability = 1 / (1 + np.exp(-logits))
        expected = 0.0
        gradient = np.zeros((2, 2))
        for outcomes in itertools.product((0, 1), repeat=4):
            values = np.array(outcomes).reshape(2, 2)
            weight = np.prod(np.where(values, probability, 1 - probability))
            costs = np.stack((values[0], 1 - values[1]))
            scores, coeff = zip(*(reference.score(*(reference.records[i] for i in row)) for row in values))
            terms, credit = group_credit(costs, costs == 0, [(0, 1)], np.array(coeff), scores)
            expected += weight * (terms["task"] + 0.2 * terms["kernel"] + terms["pair"])
            gradient += weight * credit * (values - probability) / 2
        return expected, gradient

    logits = np.array([[-0.4, 0.2], [0.6, -0.3]])
    delta = 1e-5 * np.eye(4).reshape(4, 2, 2)
    differences = [(expectation(logits + d)[0] - expectation(logits - d)[0]) / 2e-5 for d in delta]
    np.testing.assert_allclose(expectation(logits)[1].ravel(), differences, atol=1e-10)


def test_physical_permutation_and_read_masking():
    torch.manual_seed(9)
    spec = TransportSpec(9, 12, 10, 3, 2, width=32)
    model = MemberTransport(spec)
    active = torch.tensor([[True, True, False], [True, True, True]])
    free = active[..., None].expand(-1, -1, 3).clone()
    free[:, 1, 1] = False
    shares = torch.randn(2, 4, 3).masked_fill(~active[:, None], -torch.inf).softmax(-1)
    masses = torch.ones(2, 4, 3)
    masses[:, 0] = 0.0
    batch = ObservationBatch(
        torch.randn(2, 3, 9),
        active,
        free,
        torch.randn(2, 4, 12),
        torch.full((2, 4), 0.25),
        torch.randn(2, 4, 3, 2),
        torch.randn(2, 5, 10),
        shares,
        masses,
        torch.randn(2, 4),
    )
    mode = torch.randn(2, spec.mode_dim)
    perm = [2, 0, 1]
    other = replace(
        batch,
        members=batch.members[:, perm],
        active=active[:, perm],
        free=free[:, perm],
        relative=batch.relative[:, :, perm],
        shares=shares[:, :, perm],
    )
    predicted, trace = model(batch, mode, 0, expose_reads=True, trace=True)
    assert torch.all(trace[-1]["gate"][:, 0] == 0)
    assert torch.all(predicted[~free] == 0)
    torch.testing.assert_close(predicted[:, perm], model(other, mode, 0, expose_reads=True)[0])
    masked = replace(batch, shares=shares * 0, masses=masses * 0)
    torch.testing.assert_close(model(batch, mode, 0)[0], model(masked, mode, 0)[0], atol=0.0, rtol=0.0)
    predicted.square().sum().backward()
    for head in (
        model.action[-1],
        model.exchanges[0].gate,
        model.exchanges[0].route,
        model.exchanges[0].back[0],
        model.exchanges[-1].back[0],
    ):
        assert 0 < head.weight.grad.norm() < float("inf")
    records = batch.members[1].numpy()
    assert kernel_distance2(records, records[perm], 0.5) == pytest.approx(0.0, abs=1e-14)


def test_negative_reflection_lifts_only_missing_side():
    from types import SimpleNamespace

    from channelthermal.inverse.constrained_requests import contrast_request
    from channelthermal.inverse.local_assembly import QUERY_IDS, ThermalLocalCompiler, ThermalLocalScales
    from channelthermal.inverse.transport_observations import ThermalObservations

    compiler = object.__new__(ThermalLocalCompiler)
    compiler.scales = ThermalLocalScales((0.0,) * 5, (1.0,) * 5)
    compiler.query_ids = QUERY_IDS
    compiler.positions = np.zeros((32, 2))
    encoder = ThermalObservations(compiler, {"demand": {"difference_iqr": np.full((32, 32, 5), 2.0)}})
    near = contrast_request(4, 90, 0, -1, threshold=0.5, edges=(2.0, 3.0))
    far = contrast_request(4, 90, 0, -2, threshold=0.5, edges=(2.0, 3.0))
    observation = SimpleNamespace(fields=np.zeros((32, 5)), valid=np.ones((32, 5), bool))
    observation.fields[21, -1] = 2.0
    missed = encoder.measure(near, observation)
    assert not missed.success and missed.cost == 0.25 and missed.terms[0]["open_boundary_failure"]
    assert encoder.measure(far, observation).success
    delta = encoder.increments(near, observation, missed)
    assert delta[13, 4] == pytest.approx(0.0001)
    assert delta[21, 4] == pytest.approx(-0.0001)
    observation.valid[13, 4] = False
    assert encoder.measure(far, observation).cost == 4.0


def test_initial_visibility_and_no_refill():
    from types import SimpleNamespace

    from honf_inverse_core.assembly.transport_network import INITIAL, REFRESHED
    from honf_inverse_core.assembly.transport_sampling import Attempt, rollout

    spec = TransportSpec(9, 12, 10, 3, 2, width=16)
    torch.manual_seed(17)
    model = MemberTransport(spec)

    class Fixture:
        free = np.ones((2, 3), dtype=bool)

        def measure(self, request, observation):
            return SimpleNamespace(measurable=np.isfinite(observation), success=True)

        def batch(self, views, device, **kwargs):
            visible, age = views[0][2], views[0][-1]
            self.seen.append((visible, age))
            return ObservationBatch(
                torch.zeros(1, 2, 9),
                torch.ones(1, 2, dtype=torch.bool),
                torch.ones(1, 2, 3, dtype=torch.bool),
                torch.ones(1, 1, 12) * visible,
                torch.ones(1, 1),
                torch.zeros(1, 1, 2, 2),
                torch.zeros(1, 1, 10),
                torch.ones(1, 1, 2) / 2,
                torch.ones(1, 1, 3),
                torch.ones(1, 1),
            )

        def move(self, current, proposed, **kwargs):
            return SimpleNamespace(members=proposed, seconds=0.0)

    def run(configuration, reads, *, cheap=False):
        fixture = Fixture()
        fixture.seen = []
        path = Attempt(
            None, fixture, SimpleNamespace(members=np.zeros((2, 3)), failure=None), np.zeros(16), np.ones((4, 2, 3))
        )
        sequence = iter(reads)
        rollout(
            model,
            fixture,
            [path],
            configuration,
            lambda _: [next(sequence)],
            lambda *args: args,
            np.ones(3),
            operational=cheap,
        )
        return path, fixture.seen

    path, seen = run(INITIAL, range(5))
    assert seen == [(0, age) for age in range(4)]
    cheap, _ = run(INITIAL, [0, 4], cheap=True)
    np.testing.assert_array_equal(path.members, cheap.members)
    assert len(cheap.states) == 2
    path, seen = run(REFRESHED, [0, 1, float("nan")])
    assert seen == [(0, 0), (1, 0)] and path.failure and len(path.states) == 3
    assert not path.passed and path.task == 4.0
