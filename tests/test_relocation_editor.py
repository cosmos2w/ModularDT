"""Numerical and information-boundary checks for pooled physical proposals."""

import numpy as np
import pytest
import torch
from torch.distributions import Normal

from honf_inverse_core.assembly.relocation import RelocationRequest, search_relocations
from honf_inverse_core.assembly.relocation_context import public_context, receiver_features, request_rows
from honf_inverse_core.assembly.relocation_editor import (
    RelocationEditor,
    bounded_motion,
    log_motion,
    preference_shift,
)
from honf_inverse_core.assembly.relocation_fit import balanced_order
from honf_inverse_core.assembly.relocation_menu import intervention_menu
from honf_inverse_core.assembly.relocation_objective import editor_losses
from honf_inverse_core.assembly.relocation_targets import observed_menu, preference_targets, stratified_visits


def test_radial_change_of_variables_and_pair_symmetry():
    for z in ([0.0, 0.0], [0.5, -0.3], [100.0, 1.0]):
        point = torch.tensor(z, dtype=torch.float64)
        movement = bounded_motion(point)
        factor = 1 - movement.square().sum()
        torch.testing.assert_close(movement / factor.sqrt(), point)
        jac = torch.autograd.functional.jacobian(bounded_motion, point)
        torch.testing.assert_close(jac.det(), factor**2, rtol=1.0e-9, atol=1.0e-17)
    torch.manual_seed(73)
    mean = torch.randn(4, 2, 2, dtype=torch.float64)
    scale = 0.2 + torch.rand_like(mean)
    mix = torch.randn(4, dtype=torch.float64)
    delta = bounded_motion(mean[0])
    for paired in (torch.tensor(True), torch.tensor(False)):
        ll = log_motion(mix, mean, scale, delta, paired)
        density = Normal(mean, scale).log_prob(mean[0]).sum(-1)
        density -= 2 * torch.log1p(-delta.square().sum(-1))
        reference = (mix.softmax(-1) * density[:, : 1 + int(paired)].sum(-1).exp()).sum().log()
        torch.testing.assert_close(ll, reference)
        if paired:
            other = log_motion(mix, mean.flip(1), scale.flip(1), delta.flip(0), paired)
            torch.testing.assert_close(ll, other)
    with pytest.raises(ValueError):
        log_motion(mix, mean, scale, torch.eye(2), paired)


def test_reversals_and_observed_group_balance():
    scores = torch.tensor([[4.0, -5.0], [2.0, -1.0]])
    assert preference_shift(scores) == 6
    assert preference_shift(scores.flip(0)) == preference_shift(scores.flip(1)) == -6
    assert preference_shift(scores.flip((0, 1))) == 6
    assert preference_shift(scores + torch.tensor([[100.0, -9.0]])) == 6
    rng = np.random.default_rng(0)
    utilities = np.tile([[[1.0, 1.0, 1.0, 0.2], [0.8, 0.6, 0.7, 1.0]]], (12000, 1, 1))
    margin = np.ones_like(utilities)
    margin[:, 0, 1] = 0.05
    selected, mask, multiple = preference_targets([0, 0, 1, 1], utilities, margin, rng)
    assert mask.all() and multiple.all()
    assert 0.48 < (selected[:, 0] == 2).mean() < 0.52
    assert np.all(selected[:, 1] == 3) and np.all(selected[:, 2] != 1)
    assert np.all(selected[:, 3] == 3)
    visits, branch = stratified_visits(mask[:, 2], multiple, rng)
    np.testing.assert_array_equal(np.bincount(branch), [3000, 6000, 3000])
    assert len(visits) == len(branch)
    _, branch = stratified_visits(~mask[:, 2], ~multiple, rng)
    assert not branch.any()


def fixture(order=(0, 1, 2, 3), probe_mode="observed"):
    xy = np.array([[0.0, 0.0], [2.0, 1.0], [4.0, 1.0], [3.0, 5.0]])
    weights = np.arange(24).reshape(3, 2, 4) / 100
    root = {
        "values": np.array([3.0, 2.0, 1.0]),
        "receiver_distance": 1 + weights[:, :, order],
        "receiver_mass": weights[:, :, order],
        "receiver_xy": np.array([[1.0, 1.0], [3.0, 1.0]]),
        "receiver_role": [0, 1],
        "measurement_xy": xy[:3],
    }
    probes = intervention_menu(xy, [0, 1, 2], 5, xy[:2], lambda d: True)
    for j, move in enumerate(probes[:8]):
        move.update(
            layout=move["layout"][list(order)],
            status="observed" if j else "illegal",
            observation={"values": root["values"] + j},
        )
    prefix = [{"observation": root}, *probes[:8]]
    args = {
        "xy": xy[list(order)],
        "available": [order.index(i) for i in range(3)],
        "attributes": np.zeros((4, 1)),
        "measurements": xy[:3],
        "response_scale": 1.0,
        "route": "organized",
        "ordinal": 5,
        "members": 4,
        "fields": 3,
        "probe_mode": probe_mode,
    }
    return prefix, args


def test_no_control_leak_and_null_inputs():
    prefix, args = fixture()
    state = public_context(prefix, **args)
    assert not state["change"][0].any() and not state["valid"][0]
    prefix[1]["observation"]["values"] += 100
    np.testing.assert_array_equal(public_context(prefix, **args)["change"], state["change"])
    with pytest.raises(ValueError):
        public_context(prefix + [prefix[2]], **args)
    with pytest.raises(ValueError):
        public_context(prefix, **dict(args, available=[2]))
    root = prefix[0]["observation"]
    geometric = receiver_features(root, "geometry")
    learned = receiver_features(root, "organized")
    root["receiver_mass"].fill(0)
    np.testing.assert_array_equal(geometric, receiver_features(root, "geometry"))
    assert not np.array_equal(learned, receiver_features(root, "organized"))
    assert not receiver_features(root, "organized").any()
    group = np.array(prefix[1]["layout"])
    boundary = np.zeros_like(group)
    boundary[0, 0] = 1
    actions = [
        {"status": "observed", "layout": d}
        for d in (group, group * 1.01, boundary, group * 2, group * 2, group * 0)
    ]
    assert [row[2] for row in observed_menu(prefix, actions, 4)] == [3]


def example(order=(0, 1, 2, 3)):
    prefix, args = fixture(order)
    state = public_context(prefix, **args)
    goal = RelocationRequest(np.eye(3), (False, True), 1.0)
    opposite = RelocationRequest(np.diag([-1.0, 1.0, 1.0]), (False, True), 1.0)
    return {k: torch.from_numpy(v[None]) for k, v in state.items()}, torch.tensor(
        np.stack([request_rows(request, 3, 3) for request in (goal, opposite)])[None]
    )


def test_equivariance_masking_and_common_noise():
    torch.manual_seed(0)
    model = RelocationEditor(5, 2, 4)
    baseline = model(*example())
    assert baseline[0].softmax(-1)[0, :, 3].sum() == 0
    assert not torch.equal(baseline[0][:, 0], baseline[0][:, 1])
    order = (2, 0, 3, 1)
    permuted = model(*example(order))
    groups = model.groups.tolist()
    indices = [groups.index(sorted([order[i] for i in group])) for group in groups]
    torch.testing.assert_close(permuted[0], baseline[0][:, :, indices])
    repeated = model.draw(permuted, count=4, seed=0, identities=order)
    draws = model.draw(baseline, count=4, seed=0)
    assert len({g for _, g, _ in draws[:4]}) == 4
    for (original, _, meta), (moved, _, _) in zip(draws, repeated, strict=True):
        np.testing.assert_allclose(original[list(order)], moved, atol=2.0e-6)
        assert not original[3].any() and np.isfinite(meta["log_density"])


def test_missing_evidence_has_zero_gradient_and_single_group_has_zero_group_loss():
    model = RelocationEditor(5, 2, 4)
    state, requests = example()
    targets = {
        "requests": requests,
        "indices": torch.zeros((1, 2, 4), dtype=torch.long),
        "delta": torch.zeros((1, 2, 4, 2, 2)),
        "tested": torch.zeros((1, 2, 10), dtype=torch.bool),
        "active": torch.zeros((1, 2, 3), dtype=torch.bool),
    }
    values, _ = editor_losses(model, state, targets)
    assert not values.any()
    values.sum().backward()
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())
    targets["tested"][:, 0, 0] = True
    targets["active"][:, 0, :2] = True
    values, info = editor_losses(model, state, targets)
    assert values[0, 0] == 0 and values[0, 1] != 0 and info["weights"][0, 0] == 1
    schedule = balanced_order(192, 16, torch.Generator())
    assert torch.equal(schedule.flatten().sort().values, torch.arange(192))
    assert ((schedule < 96).sum(1) == 8).all()


def test_callback_retains_rejections_and_every_common_attempt():
    class Observer:
        def legal(self, delta):
            return not delta.any()

        def read(self, deltas, paths=False):
            return [
                {"values": np.zeros(2), "mass": np.ones((2, 4)), "distance": np.ones((2, 4))} for _ in deltas
            ]

    def propose(request, prefix, available):
        assert len(prefix) == 9 and all(r["status"] == "illegal" for r in prefix[1:])
        for _ in range(8):
            yield np.eye(4, 2) / 2, (0, 1), {}

    result = search_relocations(
        Observer(),
        RelocationRequest(np.eye(2), (True,), 1.0),
        np.zeros((4, 2)),
        range(4),
        ordinal=0,
        policy="editor",
        propose=propose,
    )
    assert all(r["status"] == "illegal" for r in result["bank"][9:17])
    assert all(s["primary"] == 0 for s in result["snapshots"])


def test_deployment_api_uses_permitted_groups_with_padding_and_missing_probes():
    from honf_inverse_core.assembly.relocation_editor import propose_relocations

    prefix, args = fixture()
    for row in prefix[1:]:
        row.update(status="illegal", observation=None)
    state = public_context(prefix, **dict(args, members=6, fields=5))
    model = RelocationEditor(5, 2, 6).eval()
    request = RelocationRequest(np.eye(3), (False, True), 1.0)
    diagnostics = {}
    first = propose_relocations(model, state, request, seed=42, diagnostics=diagnostics)
    second = propose_relocations(model, state, request, seed=42)
    probability = diagnostics["probability"]
    np.testing.assert_allclose(probability.sum(), 1.0, atol=1.0e-6)
    np.testing.assert_array_equal(probability > 0, (model.groups.numpy() < 3).all(1))
    assert len(first) == 8
    for (motion, group, info), (other, _, _) in zip(first, second, strict=True):
        np.testing.assert_array_equal(motion, other)
        assert motion.shape == (4, 2) and not motion[3].any()
        assert 1 <= len(group) <= 2 and np.isfinite(info["log_density"])


def test_separate_preferences_expose_compensating_errors():
    from honf_inverse_core.assembly.relocation_objective import exchange_penalty

    scores = torch.tensor([[10., 2.], [0., 0.]], requires_grad=True)
    relative = exchange_penalty(scores, scores, "relative")
    separate = exchange_penalty(scores, scores, "bidirectional")
    assert relative < .001 and separate > 2
    assert torch.autograd.grad(separate, scores)[0][0, 1] > .98
    balanced = torch.tensor([[2., 0.], [0., 2.]])
    torch.testing.assert_close(exchange_penalty(balanced, scores, "relative"),
                               exchange_penalty(balanced, scores, "bidirectional"))
    assert exchange_penalty(balanced, scores, "conditional") > 1
    with pytest.raises(ValueError):
        exchange_penalty(scores, scores, "invalid")


def test_early_request_paths_do_not_share_goal_information_between_requests():
    torch.manual_seed(1)
    state, requests = example()
    model = RelocationEditor(5, 2, 4, early_request=True)
    requests[:, 1, 0, :3] = torch.tensor([0., 0., -1.])
    joint = model(state, requests)
    for j in range(2):
        single = model(state, requests[:, j:j+1])
        for joined, separate in zip(joint, single, strict=True):
            torch.testing.assert_close(joined[:, j:j+1], separate, atol=1.e-5, rtol=1.e-5)
    baseline = RelocationEditor(5, 2, 4)
    baseline.load_state_dict(model.state_dict())
    assert not torch.equal(joint[0], baseline(state, requests)[0])


def test_archived_signed_motion_applies_only_to_measured_source():
    torch.manual_seed(71)
    model = RelocationEditor(5, 2, 4)
    state, requests = example()
    targets = {
        "requests": requests,
        "indices": torch.zeros((1, 2, 4), dtype=torch.long),
        "delta": torch.zeros((1, 2, 4, 2, 2)),
        "tested": torch.zeros((1, 2, 10), dtype=torch.bool),
        "active": torch.zeros((1, 2, 3), dtype=torch.bool),
        "signed_indices": torch.zeros(1, dtype=torch.long),
        "signed_delta": torch.full((1, 2, 2), .12),
        "signed_direction": torch.ones(1),
        "signed_active": torch.ones(1, dtype=torch.bool),
    }
    targets["tested"][..., 0] = True
    loss, info = editor_losses(model, state, targets)
    assert info["components"][0, 0].sum() == 0
    assert loss[0, 2] > 0
    loss.sum().backward()
    assert model.decode[-1].weight.grad.norm() > 0
    targets["signed_active"].zero_()
    assert editor_losses(model, state, targets)[0].sum() == 0


def test_selective_reversals_preserve_same_movers_or_two_preferred_winners():
    from honf_inverse_core.assembly.relocation_targets import selective_reversals, signed_responses

    utility = np.array([[[1., .4, .1, 0.], [0., .1, .4, 1.]]] * 2)
    margin = np.ones_like(utility)
    margin[1, 1] = .05
    rng = np.random.default_rng(0)
    for rule, expected in (("within", [1, 2]), ("preferred", [0, 3])):
        rows, pair = selective_reversals([1, 2, 2, 3], utility, margin, rng, selection=rule)
        np.testing.assert_array_equal(rows, [0])
        np.testing.assert_array_equal(pair, [expected])
        rows, pair = selective_reversals([], utility[..., :0], margin[..., :0], rng, selection=rule)
        assert len(rows) == 0 and pair.shape == (0, 2)
    rows, index, direction = signed_responses(utility[:, ::-1], margin)
    np.testing.assert_array_equal([rows, index, direction], [[0], [0], [-1]])
    assert not len(signed_responses(utility + 1, margin)[0])
