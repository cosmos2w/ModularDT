"""Numerical checks for the mixed discrete/continuous generator."""

from itertools import product

import numpy as np
import pytest
import torch

from channelthermal.inverse.inventory_encoding import CAPACITY, SLOTS, free_coordinates, source_arrays
from channelthermal.inverse.inventory_geometry import separation
from honf_inverse_core.assembly.inventory_decisions import _motion, decisions
from honf_inverse_core.assembly.inventory_network import InventoryFlow
from honf_inverse_core.assembly.inventory_objective import objective
from honf_inverse_core.assembly.inventory_paths import (
    ETA, apply_blocks, bridge, centered_gram, conjugate, integrate, projectors, regularize,
)


def example_source():
    x = np.column_stack(([2., 4., 6., 8., 10., 3.], [2., 3., 4., 2., 3., 4.], [1.2] * 6))
    return dict(members=x.tolist(), member_ids=list(map(str, range(6))), locked_axes=np.zeros_like(x, bool).tolist(),
                locked_survival=[True] + [False] * 5, allowed_counts=[5, 6, 7], power_mode="fixed",
                power_bounds=[7.2, 7.2], reynolds=90.)


def fixture(batch=8):
    src = example_source()
    source = {key: torch.as_tensor(np.stack([value] * batch)) for key, value in source_arrays(src).items()}
    source["routes"] = torch.rand(batch, 2, 2, 16, SLOTS) * source["present"][:, None, None, None]
    source["environment"] = torch.rand(batch, 2, 2, 16, 11)
    source["group_valid"] = torch.ones(batch, 2, dtype=torch.bool)
    source["groups"] = torch.randn(batch, 2, 8)
    model = InventoryFlow(source["members"].shape[-1], source["context"].shape[-1], 8, 11)
    uniform = {name: torch.rand(batch) for name in ("hold", "inventory", "survivors", "occupancy", "power_activity")}
    uniform["position_activity"] = torch.rand(batch, SLOTS + 1)
    return src, source, model, uniform


def test_count_distance():
    x = np.array(example_source()["members"])
    y = np.vstack([x, [9., 4., 1.]])
    assert separation(x, y)["distance"] == pytest.approx(.25 / np.sqrt(14))
    assert separation(x, x[::-1])["duplicate"]


def test_projected_bridge_and_spectrum():
    rng = np.random.default_rng(87)
    n = 9
    active = rng.random((5, n, 3)) > .1
    survive = np.ones((5, n), bool)
    survive[:, -1] = False
    scale = rng.uniform(.3, 1.3, active.shape)
    fixed = [True, False, True, False, True]
    p, q = projectors(active, survive, fixed, scale)
    np.testing.assert_allclose(p @ q, q, atol=2e-14)
    np.testing.assert_allclose(q @ p, q, atol=2e-14)
    gram = centered_gram(rng.normal(size=(5, n, 8)), q, .01)
    s = regularize(gram, .001)
    assert np.max(abs(np.linalg.eigvalsh(s))) < 1
    wrong = conjugate(s, q, rng.normal(size=s.shape))
    assert np.linalg.norm(wrong - s) > .1
    np.testing.assert_allclose(np.linalg.eigvalsh(s), np.linalg.eigvalsh(wrong), atol=1e-13)
    np.testing.assert_allclose(q @ wrong, wrong, atol=1e-13)
    noise, goal = torch.randn(2, 5, n, 3, dtype=torch.float64)
    for dtype, tol, step in [(torch.float64, 1e-9, 1e-5), (torch.float32, 5e-4, .001)]:
        operator, schedule = torch.tensor(p, dtype=dtype), torch.tensor(s, dtype=dtype)
        def evaluate(time):
            return bridge(noise.to(dtype), goal.to(dtype), torch.full((5,), time, dtype=dtype), operator, schedule)
        for t, target in [(0., noise), (1., goal)]:
            torch.testing.assert_close(evaluate(t)[0], apply_blocks(operator, target.to(dtype)), atol=tol, rtol=tol)
        central = (evaluate(.4 + step)[0] - evaluate(.4 - step)[0]) / (2 * step)
        torch.testing.assert_close(central, evaluate(.4)[1], atol=tol, rtol=tol)
        _, _, d, sd = evaluate(.4)
        energy = sum(weight * evaluate(t)[1].square().sum() for t, weight in [(0, 1), (.5, 4), (1, 1)]) / 6
        torch.testing.assert_close(energy, d.square().sum() + (ETA**2 / 3) * sd.square().sum(), atol=tol, rtol=tol)


def test_zero_schedule_and_attenuation():
    n = 3
    _, q = projectors(np.ones((1, n, 3), bool), np.ones((1, n), bool), [True], np.ones(3))
    np.testing.assert_allclose(centered_gram(np.eye(n)[None], q, .1), 0., atol=1e-15)
    norms = []
    for eps in [1e-2, 1e-4, 1e-6]:
        profile = np.array([[[1, 0], [1, eps], [1, 0]]])
        norms.append(np.linalg.norm(regularize(centered_gram(profile, q, .01), .001)[:, -1]))
    assert norms[0] > norms[1] > norms[2] and norms[2] < 1e-8
    assert not centered_gram(profile, q * 0, .01).any()


def test_nonempty_motion_normalization():
    logits = torch.randn(1, 2, 4, dtype=torch.double)
    allowed = torch.tensor([[[True, False], [True, True]]])
    total = 0.
    for record in product([False, True], repeat=3):
        target = torch.tensor([[[record[0], False], [record[1], record[2]]]])
        _, nll, _ = _motion(logits, allowed, torch.tensor([True]), target, None)
        total += torch.exp(-nll).item()
    assert total == pytest.approx(1.)


def test_sample_score_and_differentiate():
    torch.manual_seed(123)
    sample, source, model, uniforms = fixture(32)
    ctx = model.encode(source)
    event, terms, probabilities = decisions(model, ctx, source, uniforms=uniforms)
    assert event["final"][:, 0].all()
    assert (event["active"] & ~event["final"][..., None]).sum() == 0
    assert set(event["inventory"].tolist()) == set(range(4))
    for probs in probabilities.values():
        torch.testing.assert_close(probs.sum(1), torch.ones(len(probs)))
    _, replay, _ = decisions(model, ctx, source, given=event)
    for name in terms:
        torch.testing.assert_close(replay[name][0], terms[name][0])
        assert torch.isfinite(terms[name][0]).all()
    refs, projectors_, _ = zip(*(free_coordinates(sample, f.numpy(), a.numpy(), np.ones(3))
                                  for f, a in zip(event["final"], event["active"], strict=True)), strict=True)
    for reference, final in zip(refs, event["final"], strict=True):
        assert reference[final.numpy(), -1].sum() == pytest.approx(7.2)
    batch = dict(source=source, event=event, projector=torch.tensor(np.stack(projectors_)).float(),
                 reference=torch.tensor(np.stack(refs)).float(), target=torch.randn(32, SLOTS, 3),
                 noise=torch.randn(32, SLOTS, 3), time=torch.rand(32))
    values, eligible, _ = objective(model, batch)
    assert (values[~eligible] == 0).all()
    assert torch.isfinite(values).all()
    values.sum().backward()
    for layer in (model.velocity_head, model.position, model.resources, model.route):
        assert sum(p.grad.square().sum() for p in layer.parameters()) > 0


def test_permutation_and_fixed_inventory():
    torch.manual_seed(44)
    _, source, model, uniforms = fixture()
    context = model.encode(source)
    permutation = torch.cat([torch.randperm(CAPACITY), torch.tensor([CAPACITY])])
    changed = dict(source, routes=source["routes"][..., permutation], valid=source["valid"][:, permutation],
                   members=source["members"][:, permutation])
    reindexed = model.encode(changed)
    torch.testing.assert_close(context.tokens[:, permutation], reindexed.tokens, atol=2e-6, rtol=2e-5)
    order = torch.tensor([1, 0])
    reordered = {k: v[:, order] if k in ("groups", "routes", "environment", "group_valid") else v
                 for k, v in source.items()}
    torch.testing.assert_close(context.tokens, model.encode(reordered).tokens)
    edit, _, _ = decisions(model, context, source, uniforms=uniforms, keep_inventory=True)
    assert torch.equal(edit["final"], source["present"])


def test_no_evaluator_in_integrator():
    p = torch.eye(3).repeat(1, 3, 1, 1)
    calls = []
    def velocity(state, t):
        calls.append(t.item())
        return torch.ones_like(state)
    for method in ("euler", "midpoint"):
        calls.clear()
        state, saved = integrate(velocity, torch.zeros(1, 3, 3), p, method=method, trace=True)
        assert len(calls) == 8 and len(saved) == 1 + (8 if method == "euler" else 4)
        torch.testing.assert_close(state, torch.ones_like(state))
