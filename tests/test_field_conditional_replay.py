"""Conditional replay uses complete laws, packed independently of their draw addresses."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_bridge import bridge_targets
from honf_inverse_core.assembly.field_conditional_replay import (
    REPLAY_EXPOSURE,
    ConditionalReplaySampler,
    ReplayQuestion,
    exposure_rows,
    make_replay_pair,
    replay_values,
)
from honf_inverse_core.assembly.field_encoding import (
    GEOMETRY,
    FieldObservation,
    FieldRequest,
    FieldScene,
    prepare_field_scene,
)
from honf_inverse_core.assembly.field_replay_allocation import (
    MULTI_REQUEST_REPLAY,
    POOLED_MULTI_REQUEST_REPLAY,
    REPEATED_ANCHOR_REPLAY,
    StratifiedReplay,
    SupplementalReplay,
)
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def _scene(member_ids):
    positions = np.array([[0., 0.], [1., 0.], [0., 1.]])
    observations = FieldObservation(np.ones((3, 1)), np.ones((3, 1), bool), positions, np.ones(3))
    order = ["member_left", "member_middle", "member_right"].index
    members = positions[list(map(order, member_ids))]
    source = FieldScene(observations, members, members, np.ones((len(members), 2), bool), np.ones(2),
                        np.eye(2 * len(members)), positions, member_ids=member_ids)
    return prepare_field_scene(source, GEOMETRY)


def _question(source=0, *, request=(20, 21), slot="original", member_ids=("member_left", "member_middle")):
    chart = _scene(member_ids)
    # Both laws have zero mean. The first concentrates more probability on either extreme.
    actions = np.zeros((3, len(member_ids), 2))
    if "member_left" in member_ids:
        actions[:, member_ids.index("member_left"), 0] = [-2., 0., 2.]
    pair = make_replay_pair(request, ("left", "hold", "right"), actions, [[.45, .10, .45], [.10, .80, .10]],
                            weight=.6, answer_indices=(31, 7, 44))
    packets = {}
    for index in (*request, 22, 23):
        hard = SpatialRow((SpatialTerm(0, (0,), 1.),), "velocity", 1., index / 20., index / 20.)
        packets[index] = chart.pack(FieldRequest(compile_rows([hard])))
    return ReplayQuestion(source, (20, 21), slot, pair), packets


def test_finite_bridge_matches_enumerated_posterior_and_action_selection():
    question, packets = _question()
    sampler = ConditionalReplaySampler(seed=42)
    sample = sampler.draw([question], lambda _, index: packets[index])
    batch = sample.batch
    time = batch.bridge.time.item()
    assert time > 0
    calculated = bridge_targets(batch.conditions["projector"][::2], batch.conditions["rank"][::2],
                                batch.actions, batch.probabilities, batch.noise, batch.bridge)
    actions, laws = question.pair.actions.astype(float), question.pair.probabilities
    assert np.allclose(laws @ actions.reshape(3, -1), 0.)
    expected_delta, expected_overlap, expected_state, expected_edits = [], [], [], []
    for noise, uniform in zip(batch.noise[0].numpy(), batch.bridge.uniforms[0].numpy(), strict=True):
        index = np.searchsorted(laws.mean(0).cumsum(), uniform, side="right")
        state = (1. - time) * noise + time * actions[index]
        density = np.exp(-np.square((state - time * actions) / (1. - time)).sum((1, 2)) / 2.)
        weighted = laws * density
        normalizer = weighted.sum(1)
        means = np.einsum("sk,kma->sma", weighted / normalizer[:, None], actions)
        expected_delta.append((means[0] - means[1]) / (1. - time))
        expected_overlap.append(2 * min(normalizer) / sum(normalizer))
        expected_state.append(state)
        expected_edits.append(question.pair.answer_indices[index])
    np.testing.assert_allclose(calculated.state[0], expected_state, atol=1e-6)
    np.testing.assert_allclose(calculated.difference[0], expected_delta, atol=1e-6)
    np.testing.assert_allclose(calculated.overlap[0], expected_overlap, atol=1e-6)
    assert np.max(np.abs(expected_delta)) > .1
    rows = exposure_rows(sample, 17)
    np.testing.assert_array_equal(rows["bridge_edits"][0], expected_edits)
    for sign, law in enumerate(laws):
        indices = np.searchsorted(law.cumsum(), sample.uniforms[0, sign].numpy(), side="right")
        np.testing.assert_array_equal(rows["absolute_edits"][0, sign], np.array(question.pair.answer_indices)[indices])
    assert rows["epoch"].item() == 17
    assert REPLAY_EXPOSURE.itemsize * 1930 * 1000 < 2**30

    swapped = replace(question, pair=replace(question.pair, request_indices=(21, 20), probabilities=laws[::-1]))
    exchange = ConditionalReplaySampler(42).draw([swapped], lambda _, index: packets[index])
    new = exchange.batch
    reversed_target = bridge_targets(new.conditions["projector"][::2], new.conditions["rank"][::2],
                                     new.actions, new.probabilities, new.noise, new.bridge)
    torch.testing.assert_close(reversed_target.state, calculated.state, rtol=0, atol=0)
    torch.testing.assert_close(reversed_target.difference, -calculated.difference, rtol=0, atol=0)
    assert torch.equal(exchange.uniforms[:, [1, 0]], sample.uniforms)
    identical = replace(swapped, pair=replace(swapped.pair, probabilities=np.broadcast_to(laws[0], laws.shape)))
    same = ConditionalReplaySampler(42).draw([identical], lambda _, index: packets[index]).batch
    neutral = bridge_targets(same.conditions["projector"][::2], same.conditions["rank"][::2],
                             same.actions, same.probabilities, same.noise, same.bridge)
    assert not neutral.difference.any()


def test_draw_address_survives_padding_repacking_permutations_and_saved_state():
    question, packets = _question()
    extra, other = _question(5, member_ids=("member_left", "member_middle", "member_right"))
    permutation = (1, 0)
    permuted, permuted_packets = _question(member_ids=("member_middle", "member_left"))
    pair = permuted.pair
    order = [2, 0, 1]
    permuted = replace(permuted, pair=make_replay_pair(
        pair.request_indices, np.asarray(pair.answer_ids)[order], pair.actions[order], pair.probabilities[:, order],
        weight=pair.weight, answer_indices=np.asarray(pair.answer_indices)[order],
    ))
    first = ConditionalReplaySampler(0).draw([question], lambda _, index: packets[index])
    reordered = ConditionalReplaySampler(0).draw([extra, permuted], lambda source, index: (
        permuted_packets if source == 0 else other)[index])
    assert torch.equal(reordered.batch.noise[1, :, permutation], first.batch.noise[0])
    assert torch.equal(reordered.batch.actions[1, :, permutation], first.batch.actions[0])
    assert torch.equal(reordered.batch.probabilities[1], first.batch.probabilities[0])
    assert torch.equal(reordered.uniforms[1], first.uniforms[0])
    assert torch.equal(reordered.times[1], first.times[0])

    def packet(_, index):
        return packets[index]

    concentrated = replace(question, slot="concentrated")
    supplemental = replace(concentrated, pair=replace(question.pair, request_indices=(22, 23)))
    given_alone = ConditionalReplaySampler(0).draw([concentrated], packet)
    given_together = ConditionalReplaySampler(0).draw([supplemental, concentrated], packet)
    assert torch.equal(given_alone.batch.noise[0], given_together.batch.noise[1])
    assert torch.equal(given_alone.uniforms[0], given_together.uniforms[1])

    sampler = ConditionalReplaySampler(3)
    a = sampler.draw([question], packet)
    sampler.draw([replace(question, slot="supplemental")], packet)
    monitor = sampler.draw([question], packet, monitor=True)
    restored = ConditionalReplaySampler(3)
    restored.load_state_dict(json.loads(json.dumps(sampler.state_dict())))
    assert torch.equal(restored.draw([question], packet, monitor=True).batch.noise, monitor.batch.noise)
    visits = [a.batch.bridge.time.item()]
    for _ in range(2):
        expected = sampler.draw([question], packet)
        actual = restored.draw([question], packet)
        assert torch.equal(expected.batch.noise, actual.batch.noise)
        assert torch.equal(expected.batch.bridge.time, actual.batch.bridge.time)
        np.testing.assert_array_equal(exposure_rows(actual, 99), exposure_rows(expected, 99))
        visits.append(actual.batch.bridge.time.item())
    assert sorted(visits) == [0., .125, .25]
    assert sampler.state_dict() == restored.state_dict()


class _Velocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rate = torch.nn.Parameter(torch.tensor(.7))

    def encode(self, conditions):
        return SimpleNamespace(projector=conditions["projector"])

    def velocity(self, context, state, time):
        return self.rate * state


def test_strata_scaling_matches_unequal_batches_and_draws_across_arms():
    question, packets = _question()
    ordinary = [replace(question, source=i) for i in range(4)]
    hard = [replace(item, slot="hard", pair=replace(item.pair, progress=bool(item.source))) for item in ordinary[:2]]
    new = replace(question, slot="supplemental", pair=replace(question.pair, request_indices=(22, 23)))
    direct = replace(new, pair=replace(new.pair, request_indices=(20, 22)), direct_patterns=True)
    repeated = replace(question, slot="supplemental")
    supplemental = SupplementalReplay.with_patterns(repeated, [(new, direct)])

    def packet(_, index):
        return packets[index]

    def allocation(recipe):
        return StratifiedReplay(ordinary, (supplemental, None), hard, packet, allocation=recipe, batches=3, seed=0,
                                device="cpu")

    model = _Velocity()
    stratified, pooled, repeated = map(allocation, (MULTI_REQUEST_REPLAY, POOLED_MULTI_REQUEST_REPLAY,
                                                  REPEATED_ANCHOR_REPLAY))
    observed = [stratified.calculate(model, batch, 1, monitor=False) for batch in range(3)]
    comparison = [pooled.calculate(model, batch, 1, monitor=False) for batch in range(3)]
    for first, second in zip(observed, comparison, strict=True):
        np.testing.assert_array_equal(first.exposure, second.exposure)
    assert sum(group.scheduled for group in observed) == 8
    assert sum(len(group.exposure) for group in observed) == 7
    assert sum(group.statistics["replay_hard_exact_drawn"] for group in observed) == 1
    assert sum(group.statistics["replay_hard_partial_drawn"] for group in observed) == 1

    sample = ConditionalReplaySampler(0, match_slot_time=True).draw([*ordinary, new, *hard], packet)
    losses = torch.stack(replay_values(model, sample)) * sample.batch.weight
    exact = (losses[:, :4].sum(1) * .4 / 4 + losses[:, 4] * .2 / 2 + losses[:, 5:].sum(1) * .4 / 2)
    computed = torch.stack([torch.stack(group.losses) for group in observed]).mean(0)
    torch.testing.assert_close(computed, exact)
    torch.testing.assert_close(torch.autograd.grad(computed.sum(), model.rate)[0],
                               torch.autograd.grad(exact.sum(), model.rate)[0])
    torch.testing.assert_close(torch.stack([torch.stack(group.losses) for group in comparison]).mean(0),
                               losses.sum(1) / 8)

    seen = {False: [], True: []}
    for epoch in range(1, 8):
        if epoch > 1:
            observed = [stratified.calculate(model, batch, epoch, monitor=False) for batch in range(3)]
        control = [repeated.calculate(model, batch, epoch, monitor=False) for batch in range(3)]
        exposed, matched = [np.concatenate([group.exposure for group in groups]) for groups in (observed, control)]
        np.testing.assert_array_equal(exposed["bridge_time"], matched["bridge_time"])
        slot = exposed[exposed["slot"] == 1][0]
        seen[bool(slot["flags"] & 8)].append(float(slot["bridge_time"]))
    assert set(seen[False]) == set(seen[True]) == {0., .125, .25}


def test_action_subset_preserves_identities_and_normalizes_each_law():
    question, _ = _question()
    pair = question.pair
    restricted = make_replay_pair(pair.request_indices, pair.answer_ids, pair.actions, pair.probabilities,
                                  weight=pair.weight, answer_indices=pair.answer_indices, keep_ids=("hold", "right"))
    assert restricted.answer_indices == (7, 44)
    np.testing.assert_allclose(restricted.probabilities, [[.1 / .55, .45 / .55], [.8 / .9, .1 / .9]])
    with pytest.raises(ValueError, match="positive mass"):
        make_replay_pair(pair.request_indices, pair.answer_ids, pair.actions, pair.probabilities,
                         weight=pair.weight, keep_ids=("unavailable edit",))
    with pytest.raises(ValueError, match="Invalid request"):
        make_replay_pair(pair.request_indices, ("hold", "hold", "right"), pair.actions, pair.probabilities,
                         weight=pair.weight)
