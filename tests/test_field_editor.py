from dataclasses import replace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_collection import collect_menu, legal_pool, movers, select_allocation
from honf_inverse_core.assembly.field_control import FieldLimits
from honf_inverse_core.assembly.field_editor import CalibratedMotion, FieldEditor, adjust_motion, feasible_motion
from honf_inverse_core.assembly.field_examples import compile_menu, correction_labels
from honf_inverse_core.assembly.field_learning import correction_loss, objective, utilities, visit_schedule
from honf_inverse_core.assembly.field_slope import BASIS, EditorScene, calibrate
from honf_inverse_core.assembly.guarded_motion import receiver_directions
from honf_inverse_core.assembly.relocation_context import group_index


def scene_example():
    rng = np.random.default_rng(61)
    scene = EditorScene(
        xy=rng.uniform(0, 4, (4, 2)), allowed=np.array([True, False, True, True]),
        bounds=np.ones((4, 4)), power=np.arange(4), named=np.array([1, 0, 1, 0]), flow=.9,
        quantities=np.zeros(4, int), measures=np.ones(4), strips=np.linspace(-1., 1., 4),
        frames=np.broadcast_to(np.eye(2), (4, 2, 2)), values=np.array([1., 2., 3., 4.]),
        measurement_xy=rng.uniform(0, 4, (4, 2)), receiver_xy=rng.uniform(0, 4, (6, 2)),
        receiver_mass=rng.uniform(0, .1, (4, 6, 4)))
    slope = rng.normal(size=(4, 4, 2))
    limits = [FieldLimits(np.eye(4), [0., 1., 4., 5.], np.ones(4), [False, False, True, True]),
              FieldLimits(np.eye(4)[::-1], [2., 2., 4., 5.], np.ones(4), [True, True, False, False])]

    def read(moves):
        return scene.values + np.einsum("and,npd->ap", moves, slope)

    return scene, read, limits


def ident(move):
    return move.tobytes()


def permitted(move):
    return not move[1].any() and np.max(abs(move)) <= .8


@pytest.mark.parametrize("pooling", ["original", "attention", "feedforward"])
def test_mixed_operator_batched_agrees_with_single_requests_and_padding(pooling):
    torch.manual_seed(2)
    model = CalibratedMotion(7, width=10, pooling=pooling)
    groups = torch.triu_indices(3, 3).T
    edge, slope = torch.randn(2, 3, 4, 7), torch.randn(2, 3, 4, 2)
    affinity, coordinates = torch.rand(2, 4, 3, 3), torch.randn(2, 3, 2)
    allowed = torch.ones(2, 3, dtype=torch.bool)
    allowed[:, 0] = False
    matrix = torch.randn(2, 3, 6, 4)
    deficits, flags = torch.randn(2, 3, 6), torch.rand(2, 3, 6)
    live = torch.arange(6)[None, None] < torch.tensor([[5, 4, 1], [2, 6, 3]])[..., None]
    outputs = model(edge, slope, affinity, matrix, deficits, flags, coordinates, groups, allowed, row_mask=live)
    for i in range(2):
        for j in range(3):
            rows = torch.where(live[i, j])[0].flip(0)
            logits, action, response = model(
                edge[i:i+1], slope[i:i+1], affinity[i:i+1], matrix[i, j, rows],
                deficits[i:i+1, j:j+1, rows], flags[i:i+1, j:j+1, rows], coordinates[i:i+1], groups,
                allowed[i:i+1])
            torch.testing.assert_close(logits[0, 0], outputs[0][i, j])
            torch.testing.assert_close(action[0, 0], outputs[1][i, j])
            torch.testing.assert_close(response[0], outputs[2][i])
    assert (outputs[0][:, :, groups[:, 0] == 0] < -1.e5).all()
    output = model(edge, slope, affinity, matrix, deficits, flags, coordinates, groups, allowed,
                   row_mask=torch.zeros_like(live))
    assert all(torch.isfinite(tensor).all() for tensor in output)


@pytest.mark.parametrize("route", ["applied", "distance"])
@pytest.mark.parametrize("receiver_transport", [False, True])
def test_zero_prior_attention_uses_learned_response_without_linear_coefficients(route, receiver_transport):
    scene, _, limits = scene_example()
    normalization = dict(basis=BASIS, center=[0.], scale=[1.], response=[1.])
    edges, _ = scene.edges(normalization, route)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = CalibratedMotion(edges.shape[-1], pooling="attention", route=route, zero_prior=True,
                                 receiver_transport=receiver_transport)
    editor = FieldEditor(model, normalization)
    moves, info = editor.propose(scene, limits[0])
    assert not info["tangent"].any()
    with torch.no_grad():
        expected = .35 * model.edge(torch.as_tensor(edges[None], dtype=torch.float32))[0, ..., :2]
    assert expected.abs().sum() > 0
    np.testing.assert_allclose(info["response"], expected.numpy(), atol=1.e-7)
    modified = replace(scene, receiver_mass=np.roll(scene.receiver_mass, 1, -1))
    changed, alternative = editor.propose(modified, limits[0])
    if route == "distance":
        np.testing.assert_array_equal(moves, changed)
        for key in ("groups", "probabilities", "response"):
            np.testing.assert_array_equal(info[key], alternative[key])
    else:
        assert not np.allclose(info["response"], alternative["response"])


def test_exact_proposal_offsets_do_not_repeat_groups_when_batch_size_changes():
    scene, _, limits = scene_example()
    normalization = dict(basis=BASIS, center=[0.], scale=[1.], response=[1.])
    channels = scene.edges(normalization, "applied")[0].shape[-1]
    editor = FieldEditor(CalibratedMotion(channels, zero_prior=True), normalization)
    expected, full = editor.propose(scene, limits[0], count=6)
    first, first_info = editor.propose(scene, limits[0], count=4, exact_offset=True)
    second, second_info = editor.propose(scene, limits[0], offset=4, count=3, exact_offset=True)
    empty, exhausted = editor.propose(scene, limits[0], offset=6, count=1, exact_offset=True)
    np.testing.assert_array_equal(np.concatenate([first, second]), expected)
    np.testing.assert_array_equal(np.concatenate([first_info["groups"], second_info["groups"]]), full["groups"])
    assert empty.shape == (0, len(scene.xy), 2) and exhausted["groups"].shape == (0, 2)


def test_joint_slope_fit_routing_and_fixed_correction():
    scene, read, limits = scene_example()
    moves = np.stack(legal_pool(scene.allowed, permitted, ident, np.random.default_rng(5), count=60))
    menu = dict(scene=scene, moves=moves, values=read(moves), split="fit", depth=-1, owner="example", ordinal=0)
    norm = calibrate([menu])
    assert norm["basis"] == BASIS
    for route in ("applied", "distance", "independent"):
        basis = scene.basis(norm, route)
        assert basis.shape[-1] == len(BASIS["relative"]) * len(BASIS["context"])
        jac = scene.slope(norm, route)
        fit = np.einsum("and,npd->ap", moves, jac)
        truth = (read(moves) - scene.values) / scene.scale(norm)
        assert np.mean((fit - truth)**2) < .05
        assert norm["linear"][route]["0"]["regularized_condition"] > 1.
    with pytest.raises(ValueError, match="FIT coverage"):
        calibrate([dict(menu, split="development")])
    edges = scene.edges(norm, "applied")[0]
    editor = FieldEditor(CalibratedMotion(edges.shape[-1]), norm)
    distance = FieldEditor(CalibratedMotion(edges.shape[-1], route="distance"), norm)
    modified = replace(scene, receiver_mass=np.roll(scene.receiver_mass, 1, -1))
    control = distance.propose(scene, limits[0])
    perturbed = distance.propose(modified, limits[0])
    np.testing.assert_array_equal(control[0], perturbed[0])
    np.testing.assert_array_equal(control[1]["response"], perturbed[1]["response"])
    np.testing.assert_array_equal(editor.force(scene, limits[0]), distance.force(scene, limits[0]))
    raw, baseline = editor.propose(scene, limits[0])
    assert not raw[:, ~scene.allowed].any()
    _, feature = editor.propose(scene, limits[0], feature_route="distance")
    np.testing.assert_array_equal(baseline["response"], feature["response"])
    _, slope = editor.propose(scene, limits[0], slope_route="distance")
    assert not np.allclose(baseline["response"], slope["response"])
    locked = replace(scene, allowed=np.array([False, False, True, True]))
    delta, changed = editor.propose(locked, limits[1])
    assert not delta[:, ~locked.allowed].any()
    np.testing.assert_array_equal(changed["response"], baseline["response"])
    empty = replace(scene, receiver_mass=np.zeros_like(scene.receiver_mass))
    assert np.isfinite(editor.propose(empty, limits[0])[0]).all()
    no_move = replace(scene, allowed=np.zeros_like(scene.allowed))
    assert len(editor.propose(no_move, limits[0])[0]) == 0

    requests = []
    def observe(items):
        requests.extend(items)
        return read(items)

    active = collect_menu(editor, scene, limits[0], permitted, ident, observe, np.random.default_rng(5))
    assert len(requests) == len(set(ident(move) for move in requests)) <= 31
    assert active["common"] == 15
    for allocation in ("uniform", "targeted"):
        selected = select_allocation(active, allocation)
        np.testing.assert_array_equal(selected["moves"][:15], active["moves"][:15])
        assert len(selected["moves"]) == 23
    active = dict(active, scene=scene, split="fit", depth=0, owner="example", ordinal=0, priority="lower")
    compiled, stats = compile_menu(active, limits, norm, members=5, count=120)
    assert stats["actions"] == len(requests) and compiled["benefit"].shape == (64, 4, 4, 4)
    for choice in ("uniform", "targeted"):
        subset = select_allocation(active, choice)
        paired, _ = compile_menu(subset, limits, norm, members=5, count=120)
        for key in ("benefit", "signed", "guard", "nominal"):
            assert torch.equal(compiled[key], paired[key])
    source = {k: (v[[0, 3]] if k in ("benefit", "guard", "signed", "nominal") else torch.stack([v, v]))
              for k, v in compiled.items() if not k.endswith("_distance")}
    batch = {k.removesuffix("_applied"): v for k, v in source.items()}
    groups = torch.as_tensor(group_index(5))
    model = CalibratedMotion(edges.shape[-1])
    losses = objective(model, (batch, groups, True))
    total = sum(value.mean() for value, mask in losses.values())
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    expected = limits[0].measure(active["values"])
    root = limits[0].measure(scene.values)
    damage = np.linalg.norm((expected["violation"] - root["violation"]).clip(0) * limits[0].protection, axis=-1)
    np.testing.assert_allclose(utilities(batch)[0, 0, :len(requests)], root["distance"] - expected["distance"]
                               - .5 * damage, atol=1.e-5)


def test_correction_uses_original_movers_request_and_guard_budget():
    scene, _, _ = scene_example()
    rule = FieldLimits(np.eye(4), [0., 3., 4., 5.], np.ones(4), [False, True, True, True])
    moves = np.zeros((5, 4, 2))
    moves[:, [0, 2], 0] = np.arange(1, 6)[:, None] / 6.
    moves[3, 2] = 0.
    values = np.tile(scene.values, (5, 1))
    values[:, 0] = [.9, .8, .5, .1, .1]
    values[4, 1] = 3.01
    menu = dict(scene=scene, moves=moves, values=values, adjustments=[
        dict(group=[0, 2], indices=[0, 1, 2]), dict(group=[0, 2], indices=[0, 3, 4])])
    selected, audit = correction_labels(menu, rule)
    assert len(selected) == 1 and selected[0][0] == 2 and audit[0]["movers"] == 2
    assert selected[0][1] == pytest.approx(.4)
    proposals = torch.zeros(2, 1, 1, 2, 2)
    target = torch.zeros(2, 1, 2, 2)
    target[:, :, 0, 0] = torch.tensor([[.5], [1.]])
    inputs = dict(teaching=torch.tensor([[[.25]], [[.75]]]), nominal=torch.tensor([True, True]),
                  group_ids=torch.zeros(2, 1, dtype=torch.long), targets=target)
    loss, valid = correction_loss(proposals, inputs)
    assert loss.mean() == pytest.approx(.25 * 1.25 + .75 * 2.)
    inputs["nominal"][1] = False
    loss, valid = correction_loss(proposals, inputs)
    assert loss.mean() == pytest.approx(1.25) and valid.tolist() == [True, False]
    inputs["nominal"][0] = False
    assert correction_loss(proposals, inputs)[0].sum() == 0.


def test_geometry_and_schedule():
    motion = np.array([[.8, 0.], [0., 0.], [0., .8]])
    force = np.array([[0., 1.], [0., 0.], [0., -1.]])
    result = adjust_motion(force, motion[None], permitted)[0]
    assert movers(result) == (0,)
    assert np.arctan2(*result[0, ::-1]) == pytest.approx(np.pi / 6)
    reduced, fraction = feasible_motion(motion * 2., permitted)
    assert fraction == .75 and np.max(reduced) == .75
    indices, requests = visit_schedule(96, 1000, True)
    assert np.all((indices < 96).sum(1) == 48)
    assert np.all((indices < 96).sum(0) == 500)
    assert len(np.unique(requests)) == 64
    for owner in range(96):
        assert set(indices[:, owner]) == {owner, *(96 + 4 * owner + depth for depth in range(4))}
        assert (indices[:, owner] == 96 + 4 * owner).sum() == 125


@pytest.mark.parametrize("pooling", ["original", "attention", "feedforward"])
def test_member_permutation_and_parameter_match(pooling):
    torch.manual_seed(11)
    model = CalibratedMotion(6, pooling=pooling).eval()
    group = torch.as_tensor(group_index(4))
    edge, slope = torch.randn(1, 4, 5, 6), torch.randn(1, 4, 5, 2)
    overlap = torch.rand(1, 5, 4, 4)
    overlap = overlap + overlap.transpose(2, 3)
    xy, allowed = torch.rand(1, 4, 2), torch.tensor([[True, True, False, True]])
    inputs = (torch.randn(1, 2, 6, 5), torch.randn(1, 2, 6), torch.rand(1, 2, 6))
    logits, vectors, response = model(edge, slope, overlap, *inputs, xy, group, allowed)
    order = torch.tensor([3, 2, 0, 1])
    remapped = order.argsort()[group]
    new_logits, new_vectors, new_response = model(
        edge[:, order], slope[:, order], overlap[:, :, order][:, :, :, order], *inputs,
        xy[:, order], remapped, allowed[:, order])
    torch.testing.assert_close(new_logits, logits)
    torch.testing.assert_close(new_vectors, vectors)
    torch.testing.assert_close(new_response, response[:, order])
    if pooling == "attention":
        comparable = CalibratedMotion(6, pooling="feedforward")
        count = sum(p.numel() for p in model.parameters())
        other = sum(p.numel() for p in comparable.parameters())
        assert abs(other - count) / count < .1


def test_checkpoint_independent_of_bank_and_provider(tmp_path):
    from honf_inverse_core.assembly.field_editor import SCHEMA

    scene, read, limits = scene_example()
    moves = np.stack(legal_pool(scene.allowed, permitted, ident, np.random.default_rng(8), count=12))
    norm = calibrate([dict(scene=scene, moves=moves, values=read(moves), split="fit", depth=-1)])
    dims = dict(channels=scene.edges(norm, "applied")[0].shape[-1], width=12, route="distance")
    model = CalibratedMotion(**dims)
    path = tmp_path / "editor.pt"
    torch.save(dict(model=model.state_dict(), dimensions=dims, schema=SCHEMA, normalization=norm,
                    bank="missing", provider="missing"), path)
    fresh = FieldEditor.load(path)
    original = FieldEditor(model, norm)
    np.testing.assert_array_equal(fresh.propose(scene, limits[1])[0], original.propose(scene, limits[1])[0])


def test_owner_schedule_never_uses_later_diagnostics_for_updates(tmp_path):
    from honf_inverse_core.assembly.field_learning import FieldMenus

    def packed(count):
        return {"nominal": torch.ones(count, 64, dtype=torch.bool),
                "teaching": torch.ones(count, 4, 1), "targets": torch.ones(count, 1, 2, 2),
                "edges_applied": torch.arange(count), "edges_distance": torch.full((count,), -1)}

    broad = tmp_path / "coverage.pt"
    active = tmp_path / "collection.pt"
    owners = ["first", "second"]
    rows = [[uid, "fit", -1] for uid in owners]
    held = [["first", "fit", -2], ["monitor", "development", -1], ["monitor", "development", -2]]
    visits = [[uid, "fit", depth] for uid in owners for depth in range(4)]
    torch.save({"checkpoint": "common", "owners": owners, "normalization": {}, "diagnostics": ["first"],
                "monitor": ["monitor"], "members": 2, "rows": rows + held, "pack": packed(5)}, broad)
    torch.save({"checkpoint": "common", "members": 2, "rows": visits, "coverage": str(broad),
                "allocation": "uniform", "pack": packed(8)}, active)
    data = FieldMenus(broad, collection=active, teaching=True, device="cpu")
    assert not set(data.states.flatten().tolist()) & {2, 3, 4}
    assert data.selection["monitoring"].tolist() == [3, 4]
    assert data.selection["training_diagnostic"].tolist() == [0, 2]
    assert "edges_distance" not in data.inputs
    exposure = data.teaching_exposure(8)
    assert len(exposure["states"]) == 8 and all(row["active_visits"] == 1 for row in exposure["states"])


def test_receiver_groups_bound_signed_vectors_before_reducing():
    response = torch.tensor([[[[2., 0.], [0., 4.]], [[1., 0.], [1., 0.]]]])
    grouped = torch.tensor([[[[1., 0.], [0., 0.]], [[1., 0.], [0., 0.]]]])
    separated = grouped.clone()
    separated[:, 1] = separated[:, 1].flip(1)
    assert torch.equal(grouped.sum(2), separated.sum(2))
    weights = torch.ones(1, 2, 1, 1)
    demand = torch.tensor([[1., -1.]])
    actual = receiver_directions(response, grouped, demand, weights)
    separate = receiver_directions(response, separated, demand, weights)
    torch.testing.assert_close(actual[0, 0, 0, 0], torch.tensor([2., -4.]) / (1 + np.sqrt(5.)))
    torch.testing.assert_close(separate[0, 0, 0, 0], torch.tensor([2. / 3., -4. / 5.]))
    assert not torch.allclose(actual, separate)
    assert actual[..., 1, :].count_nonzero() == 0
    flipped = receiver_directions(response, grouped, -demand, weights)
    torch.testing.assert_close(flipped, -actual)
    torch.testing.assert_close(receiver_directions(response.flip(1), grouped.flip(-1), demand, weights),
                               actual.flip(-2))
    single = torch.tensor([[0., -1.]])
    torch.testing.assert_close(receiver_directions(response, grouped, single, weights),
                               receiver_directions(response, separated, single, weights))
    opposing = response.clone()
    opposing[:, :, 1] = response[:, :, 0]
    assert receiver_directions(opposing, grouped, demand, weights).count_nonzero() == 0


def test_field_matching_respects_request_specific_movers_and_keeps_response_observation():
    from honf_inverse_core.assembly.field_learning import request_targets

    inputs = dict(
        signed=torch.tensor([[[-1.1, .9, -.2], [-1.1, .9, -.2]]]),
        guard=torch.tensor([[[False, False, True], [False, False, True]]]),
        benefit=torch.tensor([[[[-1., 0.], [1., 0.], [0., 1.]], [[-1., 0.], [1., 0.], [0., 1.]]]]),
        observations=torch.tensor([[[1., 0.], [1., 0.], [1., -.3], [3., 0.], [.7, 0.]]]),
        band_target=torch.tensor([[[1., 0.], [1., 0.]]]),
        band_readings=torch.tensor([[[True, False], [True, False]]]),
        row_mask=torch.ones(1, 2, 3, dtype=torch.bool),
        request_allowed=torch.tensor([[[True, True], [True, False]]]),
        transformed=torch.ones(1, 2, dtype=torch.bool),
        group_ids=torch.tensor([[0, 0, 1, 2, 2]]),
        targets=torch.tensor([[[[.6, 0.], [0., 0.]], [[-.6, 0.], [0., 0.]], [[.4, 0.], [.3, 0.]],
                               [[.8, 0.], [0., 0.]], [[.4, 0.], [0., 0.]]]]),
        design=torch.tensor([[[[.6, 0.], [0., 0.]], [[-.6, 0.], [0., 0.]], [[.4, 0.], [.3, 0.]],
                              [[0., 0.], [.8, 0.]], [[0., 0.], [.4, 0.]]]]),
        valid=torch.ones(1, 5, dtype=torch.bool), field_match=True)
    weights, support, useful, motion = request_targets(inputs, 3)
    assert useful.all()
    assert torch.equal(support, torch.tensor([[[True, True, True], [True, False, False]]]))
    assert (weights[..., 2:4] == 0.).all()
    assert weights[0, 0, 4] > 0 and weights[0, 1, 4] == 0
    assert (weights[..., :2] > 0.).all()
    assert (motion[..., 1] == 0.).all()
    torch.testing.assert_close(motion[..., 0], weights[..., :2].sum(-1))
    assert inputs["valid"].all() and inputs["observations"][0, 2, 1] < 0


def test_protected_later_targets_keep_masks_and_recompute_motion_representatives(monkeypatch):
    from honf_inverse_core.assembly import field_learning
    from honf_inverse_core.assembly.field_learning import request_targets

    vectors = torch.tensor([[[[.6, 0.], [0., 0.]], [[-.6, 0.], [0., 0.]], [[.4, 0.], [.3, 0.]],
                             [[-.4, 0.], [-.3, 0.]], [[0., 0.], [.6, 0.]], [[0., 0.], [0., 0.]]]])
    observations = torch.tensor([[[.7, -.05, 0., -1.], [.7, .01, 0., -1.], [.7, -.12, 0., -1.],
                                  [.7, .03, 0., -1.], [.7, .40, 0., -1.], [0., 0., 0., 0.]]])
    rows = torch.tensor([[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., -1., 0., 0.],
                          [0., 0., 1., 0.], [0., 0., 0., 1.]]])
    allowed = torch.tensor([[[True, True], [True, False], [True, True], [True, True]]])
    inputs = dict(signed=torch.tensor([[[.8, -.08, -.22, .2, -.01]]]).expand(1, 4, 5),
                  guard=torch.tensor([[[False, True, True, True, True]]]).expand(1, 4, 5),
                  row_mask=torch.tensor([[[True, True, True, True, False]]]).expand(1, 4, 5),
                  benefit=rows.expand(1, 4, 5, 4), observations=observations,
                  band_target=torch.tensor([[[.7, 0., 0., 0.]]]).expand(1, 4, 4),
                  band_readings=torch.tensor([[[True, False, False, False]]]).expand(1, 4, 4),
                  request_allowed=allowed, transformed=torch.tensor([[False, False, True, False]]),
                  group_ids=torch.tensor([[0, 0, 1, 1, 2, 0]]),
                  design=vectors, targets=vectors, valid=torch.tensor([[True, True, True, True, True, False]]),
                  field_match=True)
    original, support, helpful, original_motion = request_targets(inputs, 3)
    changed, new_support, new_helpful, motion, audit = request_targets(
        dict(inputs, protected_later_depth=torch.tensor([2])), 3, audit=True)
    assert torch.equal(new_support, support) and torch.equal(new_helpful, helpful)
    assert support[0, 0, 2] and changed[0, 0, 4] == 0.  # Unsafe singleton stays in the denominator.
    assert not support[0, 1, 1] and changed[0, 1, 3] == 0.  # A locked member removes the pair.
    assert changed[0, 0, 2] == 0. and changed[0, 0, 3] > 0.  # Two distinct joint actions.
    assert audit["crossing"][0, 0].tolist() == [False, False, True, False, True, False]
    assert torch.equal(motion[:, :2], changed[:, :2])
    expected = original[0, 0] * torch.tensor([np.exp(-.5), 1., 0., 1., 0., 1.])
    torch.testing.assert_close(changed[0, 0].double(), expected / expected.sum())
    torch.testing.assert_close(changed.sum(-1), torch.ones_like(changed.sum(-1)))
    assert original_motion[0, 2, 0] > 0. and motion[0, 2, 0] == 0. and motion[0, 2, 1] > 0.
    assert torch.equal(inputs["valid"], torch.tensor([[True, True, True, True, True, False]]))
    fitted = (torch.zeros(1, 4, 3), torch.zeros(1, 4, 3, 2, 2), torch.zeros(1, 2, 4, 2))
    monkeypatch.setattr(field_learning, "predict", lambda *_: fitted)
    baseline = objective(None, (inputs, None, False))
    protected = objective(None, (dict(inputs, protected_later_depth=torch.tensor([2])), None, False))
    assert all(torch.equal(left, right) for left, right in zip(baseline["response"], protected["response"]))
    for depth in (-2, -1, 0, 4):
        untouched = request_targets(dict(inputs, protected_later_depth=torch.tensor([depth])), 3)
        assert all(torch.equal(before, after) for before, after in zip(
            (original, support, helpful, original_motion), untouched, strict=True))


def test_protected_later_weights_preserve_fallbacks_and_equal_distributions():
    from honf_inverse_core.assembly.field_learning import protected_later_weights

    inputs = dict(
        protected_later_depth=torch.tensor([1]), signed=torch.tensor([[[.6, -.08], [.6, -.08], [.6, -.08],
                                                                      [0., -.08], [.6, .08]]]),
        row_mask=torch.ones(1, 5, 2, dtype=torch.bool),
        guard=torch.tensor([[[False, True]]]).expand(1, 5, 2),
    )
    original = torch.tensor([[[.3, .7], [0., 0.], [.3, .7], [.3, .7], [.3, .7]]])
    after = torch.tensor([[[[0., .02], [0., .10]], [[0., .02], [0., .10]], [[0., -.07], [0., -.07]],
                           [[0., .02], [0., .10]], [[0., .20], [0., .30]]]])
    revised, audit = protected_later_weights(inputs, original, torch.ones_like(original, dtype=torch.bool), after)
    assert torch.equal(original, revised)
    assert not audit["changed"].any()
    assert audit["all_unsafe"].tolist() == [[True, False, False, False, False]]
    assert audit["empty"].tolist() == [[False, True, False, False, False]]


def test_protected_later_depth_uses_the_selected_row_after_the_monitor_gap(tmp_path):
    from honf_inverse_core.assembly.field_learning import ACHIEVED_KEYS, FieldMenus

    def packed(size):
        changed = {name: torch.zeros(size, 64, 4) for name in
                   ("changed_signed", "changed_benefit", "changed_guard", *ACHIEVED_KEYS)}
        return dict(changed, nominal=torch.zeros(size, 64, dtype=torch.bool),
                    slope_applied=torch.ones(size, 1), edges_applied=torch.zeros(size, 1))

    coverage, collection = (tmp_path / name for name in ("coverage.pt", "uniform.pt"))
    owners = ["first", "second"]
    rows = [[owner, "fit", -1] for owner in owners]
    monitor = [["first", "fit", -2], ["monitor", "development", -1], ["monitor", "development", -2]]
    states = [[owner, "fit", depth] for owner in owners for depth in range(4)]
    common = dict(checkpoint="common", members=2)
    torch.save(dict(common, owners=owners, diagnostics=["first"], monitor=["monitor"],
                    normalization={}, rows=rows + monitor, pack=packed(5)), coverage)
    torch.save(dict(common, rows=states, coverage=str(coverage), allocation="uniform", pack=packed(8)), collection)
    data = FieldMenus(coverage, collection=collection, zero_prior=True, requests="field-matched",
                      protected_later_targets=True, device="cpu")
    np.testing.assert_array_equal(data.requests, np.random.default_rng(608).integers(64, size=(1000, 2)))
    assert set(data.requests.flatten().tolist()) == set(range(64))
    assert data.depths.tolist() == [-1, -1, -2, -1, -2, 0, 1, 2, 3, 0, 1, 2, 3]
    for epoch in range(1, 9):
        inputs, _, _ = data.batch("training", torch.arange(2), epoch=epoch, device="cpu")
        assert inputs["protected_later_depth"].tolist() == [
            (rows + monitor + states)[index][2] for index in data.states[epoch - 1]]
    inputs, _, _ = data.batch("monitoring", torch.arange(2), epoch=1, device="cpu")
    assert inputs["protected_later_depth"].tolist() == [-1, -2]


def test_permission_mask_changes_only_its_request_group_logits():
    groups = torch.as_tensor(group_index(2))
    model = CalibratedMotion(6, pooling="attention")
    edges, tangent = torch.randn(1, 2, 2, 6), torch.randn(1, 2, 2, 2)
    overlap, xy = torch.rand(1, 2, 2, 2), torch.randn(1, 2, 2)
    benefit = torch.eye(2).expand(1, 2, 2, 2)
    deficit = torch.ones(1, 2, 2)
    guard = torch.zeros_like(deficit, dtype=torch.bool)
    allowed = torch.tensor([[[True, True], [True, False]]])
    logits, _, response = model(edges, tangent, overlap, benefit, deficit, guard, xy, groups, allowed)
    assert (logits[0, 0] > -1.e5).all()
    torch.testing.assert_close(logits[0, 1, 0], logits[0, 0, 0])
    assert (logits[0, 1, 1:] < -1.e5).all()
    assert response.shape == tangent.shape
