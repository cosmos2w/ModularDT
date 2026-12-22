"""Synthetic examples check private-label isolation, weight reduction and exact noise pairing."""

from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_bank_sampling import ExposureDisplacement, FlowExample, PairedExample, FieldVisit
from honf_inverse_core.assembly.field_bridge import bridge_targets
from honf_inverse_core.assembly.field_encoding import (
    GEOMETRY, FieldObservation, FieldRequest, FieldScene, prepare_field_scene,
)
from honf_inverse_core.assembly.field_flow import FieldFlow
from honf_inverse_core.assembly.field_objective import FIELD_VELOCITY_LOSS_WEIGHTS, field_edit_objective
from honf_inverse_core.assembly.field_visits import QuestionVisitBridgeSchedule, pack_visits, visit_bridge_draws, visit_noise
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def _fixture():
    positions = np.arange(6).reshape(3, 2).astype(float)
    obs = FieldObservation(np.ones((3, 1)), np.ones((3, 1), bool), positions, np.array([1., 2., 2.]))
    scene = FieldScene(obs, positions, positions, np.ones((3, 2), bool), np.ones(2), np.eye(6), positions)
    prepared = prepare_field_scene(scene, GEOMETRY)
    row = SpatialRow((SpatialTerm(0, (0,), 1.),), "velocity", 1., .5, 1.5)
    packets = [prepared.pack(FieldRequest(compile_rows([r]))) for r in (row, replace(row, low=-1.5, high=-.5))]
    action = np.arange(6).reshape(3, 2) / 5
    flow = FlowExample(0, 0, "first", action, .5, .7, True)
    paired = PairedExample((0, 1), (0, 1), ("first", "second"), np.stack([action, -action]),
                           np.array([[.7, .3], [.1, .9]]), .5, True, False)
    return packets, flow, paired


def test_private_labels_cannot_change_flow_inputs_or_noise():
    packets, flow, pair = _fixture()
    noise, times = visit_noise(2, 100, 4, 3, 2)

    def batch(item, comparison):
        visit = FieldVisit((item,), (comparison,), {})
        return pack_visits([(2, visit)], lambda _, key: packets[key], noise, times, device="cpu")

    original, paired = batch(flow, pair)
    altered, changed = batch(replace(flow, action=-flow.action, answer_id="hidden"),
                             replace(pair, probabilities=pair.probabilities[::-1]))
    for first, second in ((original, altered), (paired, changed)):
        for key, tensor in first.conditions.items():
            if key == "edge_map":
                torch.testing.assert_close(tensor.to_dense(), second.conditions[key].to_dense(), rtol=0, atol=0)
            else:
                torch.testing.assert_close(tensor, second.conditions[key], rtol=0, atol=0)
        assert torch.equal(first.noise, second.noise)
    assert not torch.equal(paired.noise[0, 0], paired.noise[0, 1])
    assert not torch.equal(original.target, altered.target)
    assert not torch.equal(paired.probabilities, changed.probabilities)
    model = FieldFlow.from_conditions(original.conditions)
    loss = field_edit_objective(model, original, paired, sources=1)
    full, double = batch(replace(flow, weight=1.), replace(pair, weight=1.))
    baseline = field_edit_objective(model, full, double, sources=1)
    torch.testing.assert_close(loss.total, .5 * baseline.total)
    assert loss.measured_flow == loss.measured_pair == 0
    loss.total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_bridge_draws_follow_original_source_and_fidelity_slots():
    packets, flow, pair = _fixture()
    count = 5
    noise, time = visit_noise(7, 2, count, 3, 2)
    bridge = visit_bridge_draws(7, 2, count)
    epochs = np.stack([visit_bridge_draws(7, epoch, count)[0] for epoch in (1, 2, 3)])
    np.testing.assert_array_equal(np.sort(epochs, axis=0), np.broadcast_to(
        np.array([0., .125, .25])[:, None, None], epochs.shape))
    first = FieldVisit((flow,), (pair, replace(pair, weak=False)), {})
    second = FieldVisit((), (pair,), {})
    empty = FieldVisit((), (), {})

    def batch(rows, *, draws):
        return pack_visits(rows, lambda _, key: packets[key], noise, time, device="cpu", bridge_draws=draws)

    direct, paired = batch([(3, first), (2, empty), (0, second)], draws=bridge)
    repeated_direct, repeated = batch([(0, second), (3, first)], draws=visit_bridge_draws(7, 2, count))
    legacy_direct, legacy = batch([(3, first), (0, second)], draws=None)
    torch.testing.assert_close(direct.time, legacy_direct.time, rtol=0, atol=0)
    torch.testing.assert_close(direct.noise, repeated_direct.noise, rtol=0, atol=0)
    torch.testing.assert_close(paired.noise, legacy.noise, rtol=0, atol=0)
    torch.testing.assert_close(paired.bridge.time, repeated.bridge.time[[1, 2, 0]], rtol=0, atol=0)
    torch.testing.assert_close(paired.bridge.uniforms, repeated.bridge.uniforms[[1, 2, 0]], rtol=0, atol=0)
    np.testing.assert_array_equal(paired.bridge.time, bridge[0][[3, 3, 0], [1, 0, 1]])
    np.testing.assert_array_equal(paired.bridge.uniforms, bridge[1][[3, 3, 0], [1, 0, 1]])
    np.testing.assert_array_equal(paired.noise, [noise[3, 14:16], noise[3, 12:14], noise[0, 14:16]])


def test_bridge_rotation_handles_periodic_focused_questions_and_preserves_draws():
    packets, flow, pair = _fixture()
    schedule = QuestionVisitBridgeSchedule()
    count, source = 4, 3
    ordinary = FieldVisit((flow,), (pair,), {})
    displacement = ExposureDisplacement(flow, pair, False, (0, 1), 0)
    measured = replace(pair, weak=False)
    focused = FieldVisit((flow,), (measured, pair), {}, displacement)
    original_times, rotated_times = [], []
    for epoch in (18, 42, 66):
        draws = visit_bridge_draws(7, epoch, count)
        original_times.append(draws[0][source].copy())
        visits = [(source, focused)]
        changed = schedule.draws(draws, visits)
        rotated_times.append(changed[0][source, 1])
        if epoch == 42:
            noise, time = visit_noise(7, epoch, count, 3, 2)
            inputs = (visits, lambda _, key: packets[key], noise, time)
            direct, paired = pack_visits(*inputs, bridge_draws=draws, device="cpu")
            rotated_direct, rotated_pair = pack_visits(*inputs, bridge_draws=changed, device="cpu")
            assert torch.equal(direct.time, rotated_direct.time)
            assert torch.equal(direct.noise, rotated_direct.noise)
            assert torch.equal(paired.noise, rotated_pair.noise)
            assert torch.equal(paired.actions, rotated_pair.actions)
            assert torch.equal(paired.probabilities, rotated_pair.probabilities)
            assert torch.equal(paired.bridge.uniforms, rotated_pair.bridge.uniforms)
            assert not torch.equal(paired.bridge.time, rotated_pair.bridge.time)
        assert changed[1] is draws[1]
        np.testing.assert_array_equal(draws[0][source], original_times[-1])
        # An ordinary visit to the same question and a visit to a different source leave its focus phase alone.
        schedule.draws(visit_bridge_draws(7, epoch + 1, count), [(source, ordinary), (0, focused)])
    np.testing.assert_array_equal(original_times, np.broadcast_to(original_times[0], (3, 2)))
    np.testing.assert_array_equal(rotated_times, [.125, .25, 0.])


def test_bridge_rotation_replays_saved_question_visits():
    schedule = QuestionVisitBridgeSchedule()
    assert schedule.next_time(5, (8, 9), weak=True, focused=True) == 0.
    assert schedule.next_time(5, (8, 10), weak=True, focused=True) == 0.
    assert schedule.next_time(5, (8, 9), weak=True, focused=False) == 0.
    assert schedule.next_time(5, (8, 9), weak=False, focused=False) == .25
    saved = json.loads(json.dumps(schedule.state_dict()))
    resumed = QuestionVisitBridgeSchedule()
    resumed.load_state_dict(saved)
    for weak, focused in [(True, True), (True, False), (False, False), (True, True)]:
        expected = schedule.next_time(5, (8, 9), weak=weak, focused=focused)
        assert resumed.next_time(5, (9, 8), weak=weak, focused=focused) == expected
    assert resumed.state_dict() == schedule.state_dict()


def test_same_state_velocity_reuses_encoding_and_preserves_neutral_denominator(monkeypatch):
    packets, _, pair = _fixture()
    pair = replace(pair, kind="preference")
    noise, time = visit_noise(2, 2, 4, 3, 2)
    bridge = visit_bridge_draws(2, 2, 4)
    pooled = np.repeat(pair.probabilities.mean(0, keepdims=True), 2, 0)

    def packed(item, *, bridge_draws=bridge):
        visit = FieldVisit((), (item,), {})
        return pack_visits([(2, visit)], lambda _, key: packets[key], noise, time, device="cpu",
                           bridge_draws=bridge_draws)[1]

    oriented = packed(pair)
    neutral = packed(replace(pair, probabilities=pooled, oriented_probabilities=pair.probabilities))
    for name in oriented.conditions:
        assert torch.equal(oriented.conditions[name], neutral.conditions[name])
    assert torch.equal(oriented.bridge.time, neutral.bridge.time)
    assert torch.equal(oriented.bridge.uniforms, neutral.bridge.uniforms)
    assert torch.equal(oriented.noise, neutral.noise)
    assert torch.equal(oriented.weight, neutral.weight)
    torch.manual_seed(37)
    model = FieldFlow.from_conditions(oriented.conditions, width=16)
    sources = 3
    archived = field_edit_objective(model, None, packed(pair, bridge_draws=None), sources=sources)
    diagnostic = field_edit_objective(model, None, oriented, sources=sources, pair_diagnostics=True)
    assert all(torch.equal(left, right) for left, right in zip(archived, diagnostic[:7], strict=True))
    assert diagnostic.pair_diagnostics["weak_preference_pair_mass"] == pair.weight / sources
    assert diagnostic.pair_diagnostics["weak_hard_reversal_pair_mass"] == 0
    with pytest.raises(ValueError, match="private source-aligned"):
        field_edit_objective(model, None, packed(pair, bridge_draws=None), sources=sources, paired_velocity=True)

    tracked_contexts, tracked_velocities = [], []
    encode, velocity = model.encode, model.velocity

    def record_encoding(conditions):
        context = encode(conditions)
        tracked_contexts.append(context)
        return context

    def record_velocity(context, state, flow_time):
        estimate = velocity(context, state, flow_time)
        tracked_velocities.append((context, state, flow_time, estimate))
        return estimate

    monkeypatch.setattr(model, "encode", record_encoding)
    monkeypatch.setattr(model, "velocity", record_velocity)
    original = field_edit_objective(model, None, oriented, sources=sources, paired_velocity=True, pair_diagnostics=True)
    assert len(tracked_contexts) == 1 and len(tracked_velocities) == 9
    assert all(context is tracked_contexts[0] for context, *_ in tracked_velocities)
    context, state, flow_time, velocity_at_state = tracked_velocities[-1]
    assert torch.equal(state[0], state[1])
    assert torch.equal(flow_time, oriented.bridge.time.repeat_interleave(2))
    assert torch.equal(archived.weak_pair, original.weak_pair)
    assert torch.equal(archived.weak_discrepancy, original.weak_discrepancy)
    assert original.measured_velocity == 0
    torch.testing.assert_close(original.total, archived.total + FIELD_VELOCITY_LOSS_WEIGHTS[1] * original.weak_velocity)
    diagnostics = original.pair_diagnostics
    torch.testing.assert_close(
        original.weak_pair,
        diagnostics["weak_preference_kernel_generated"] - diagnostics["weak_preference_kernel_cross"]
        + diagnostics["weak_preference_kernel_target"],
    )
    torch.testing.assert_close(original.weak_velocity, diagnostics["weak_preference_velocity_loss"])

    labels = (neutral.actions, neutral.probabilities, neutral.noise,
              neutral.bridge.time, neutral.bridge.uniforms, neutral.bridge.oriented_probabilities)
    for label in labels:
        label.requires_grad_(True)
    control = field_edit_objective(model, None, neutral, sources=sources, paired_velocity=True, pair_diagnostics=True)
    assert torch.equal(state, tracked_velocities[-1][1])
    assert torch.equal(velocity_at_state, tracked_velocities[-1][3])
    assert control.pair_diagnostics["weak_preference_velocity_reference_sq"] == 0
    assert diagnostics["weak_preference_velocity_reference_sq"] > 0
    for name in ("velocity_overlap", "velocity_oriented_target_sq", "velocity_predicted_sq"):
        metric = f"weak_preference_{name}"
        assert torch.equal(diagnostics[metric], control.pair_diagnostics[metric])

    target = bridge_targets(context.projector[:1], oriented.conditions["rank"][:1],
                            oriented.actions, oriented.probabilities, oriented.noise, oriented.bridge)
    error = (velocity_at_state[0] - velocity_at_state[1]).square().sum((-1, -2)) / oriented.conditions["rank"][0]
    expected = (target.overlap * error / (.01 + target.oriented_energy)).mean() * pair.weight / sources
    torch.testing.assert_close(control.weak_velocity, expected)
    control.weak_velocity.backward()
    assert all(label.grad is None for label in labels)
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)


def test_replay_uses_fixed_private_noise_and_confidence_once():
    from honf_inverse_core.assembly.field_replay import PreferenceReplay, replay_batch, replay_loss

    packets, _, pair = _fixture()
    examples = [(5, FieldVisit((), (pair,), {}))] * 3
    lesson = PreferenceReplay(examples, lambda _, key: packets[key], seed=0, device="cpu", batches=2)
    assert lesson.size == 3
    offset, batch = lesson.batches[1]
    model = FieldFlow.from_conditions(batch.conditions)
    state = torch.get_rng_state()

    def draws(epoch, monitor=False):
        return replay_batch(batch, seed=0, epoch=epoch, index=1, offset=offset, monitor=monitor)

    comparison, uniforms, times = draws(10)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(draws(10)[0].noise, comparison.noise)
    assert not torch.equal(draws(11)[0].noise, comparison.noise)
    assert torch.equal(draws(10, True)[0].noise, draws(76, True)[0].noise)
    assert {draws(epoch)[0].bridge.time[0].item() for epoch in range(1, 4)} == {0., .125, .25}
    flow, velocity = replay_loss(model, comparison, uniforms, times)
    full = replace(comparison, weight=torch.ones_like(comparison.weight))
    strong_flow, strong_velocity = replay_loss(model, full, uniforms, times)
    torch.testing.assert_close(flow, strong_flow / 2)
    torch.testing.assert_close(velocity, strong_velocity / 2)
    target = np.stack([pair.actions[0], pair.actions[1]])
    chosen = (uniforms.numpy() >= pair.probabilities[None, :, :1]).astype(int)
    terminal = torch.as_tensor(target[chosen], dtype=torch.float32).flatten(0, 1)
    origin = comparison.noise.repeat_interleave(2, 0)
    time = times.repeat_interleave(2, 0)
    v = terminal - origin
    pred = model.velocity(model.encode(comparison.conditions), origin + time[..., None, None] * v, time)
    torch.testing.assert_close(strong_flow, (pred - v).square().mean())
    (flow + velocity).backward()
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.parameters())


def test_neutral_replay_retains_teacher_state_and_removes_direction():
    from honf_inverse_core.assembly.field_replay import PreferenceReplay, replay_batch

    packets, _, pair = _fixture()
    distribution = np.broadcast_to(pair.probabilities.mean(0), pair.probabilities.shape).copy()
    neutral = replace(pair, probabilities=distribution, oriented_probabilities=pair.probabilities)

    def target(item):
        samples = [(0, FieldVisit((), (item,), {}))]
        lesson = PreferenceReplay(samples, lambda _, key: packets[key], seed=0, device="cpu", batches=1)
        batch, _, _ = replay_batch(lesson.batches[0][1], seed=0, epoch=3, index=0, offset=0, monitor=False)
        return bridge_targets(batch.conditions["projector"][::2], batch.conditions["rank"][::2],
                              batch.actions, batch.probabilities, batch.noise, batch.bridge)

    oriented, pooled = target(pair), target(neutral)
    assert torch.equal(oriented.state, pooled.state)
    assert torch.equal(oriented.oriented_energy, pooled.oriented_energy)
    assert torch.equal(oriented.overlap, pooled.overlap)
    assert not pooled.difference.any() and oriented.difference.any()


def test_analytic_replay_matches_explicit_scalar_mixture_paths_for_both_signs():
    from honf_inverse_core.assembly.field_replay import analytic_path_targets

    projector = torch.eye(2, dtype=torch.float64)[None]
    projector[0, 1, 1] = 0.
    support = torch.tensor([[[[-1., 0.]], [[2., 0.]], [[0., 0.]]]], dtype=torch.float64)
    p = torch.tensor([[[.8, .2, 0.], [.1, .9, 0.]]], dtype=torch.float64)
    noise = torch.zeros(2, 8, 1, 2, dtype=torch.float64)
    noise[:, :, 0, 0] = torch.linspace(-2., 2., 8)
    time = torch.tensor([[.6, .4, .1, .7, .3, .9, .8, .2]], dtype=torch.float64)
    state, target, times = analytic_path_targets(projector, support, p, noise.requires_grad_(), time)
    assert not state.requires_grad and not target.requires_grad
    assert not target[..., 1].any() and not state[..., 1].any()
    assert torch.equal(times[0], times[1])
    assert sorted(times[0].tolist()) == [i / 8 for i in range(8)]
    for sign in range(2):
        for draw in range(8):
            u = noise[sign, draw, 0, 0].item()
            for i in range(8):
                t = i / 8
                actions = np.array([-1., 2.])
                weights = p[0, sign, :2].numpy() * np.exp(-.5 * ((u - t * actions) / (1 - t)) ** 2)
                v = (np.average(actions, weights=weights) - u) / (1 - t)
                if times[sign, draw] == t:
                    np.testing.assert_allclose([state[sign, draw, 0, 0], target[sign, draw, 0, 0]], [u, v],
                                               atol=1.e-12)
                u += v / 8
    pooled = p.mean(1, keepdim=True).expand_as(p)
    neutral = analytic_path_targets(projector, support, pooled, noise, time)
    for values in neutral:
        assert torch.equal(values[0], values[1])
