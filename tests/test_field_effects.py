from copy import deepcopy
from dataclasses import replace

import numpy as np
import torch
from test_field_flow import _permuted
from test_field_flow import requests as requests
from test_field_flow import scene as scene

from honf_inverse_core.assembly.field_effects import (
    FiniteEffectDecoder, FiniteEffectEncoder, KnownEditScorer, finite_effect_loss,
    known_edit_order_loss, score_effect_predictions, stack_effect_sites,
)
from honf_inverse_core.assembly.field_encoding import prepare_field_scene
from honf_inverse_core.assembly.field_flow import FieldFlow, integrate_field_flow, stack_field_conditions
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def _values(scene, seed=24):
    values = np.random.default_rng(seed).normal(size=(*scene.paths.contrasts.shape[1:], 7)).astype("f")
    return replace(scene, paths=replace(scene.paths, projected_values=values))


def _actions():
    # These moves respect the locked axis of the first member and conserve
    # the sum of the first coordinate over all members.
    return torch.tensor([
        [[0., 0.], [0., 0.], [0., 0.]],
        [[0., 0.], [0., .8], [0., 0.]],
        [[.4, 0.], [.1, .8], [-.5, -.6]],
    ])


def test_finite_effects_are_local_in_site_order_and_share_member_identity(scene):
    torch.manual_seed(30)
    scene = _values(scene)
    original = prepare_field_scene(scene)
    order = np.array([2, 0, 1])
    permuted = _permuted(scene, order, np.array([2, 0, 3, 1]))
    permuted = replace(permuted, paths=replace(permuted.paths, projected_values=scene.paths.projected_values[order]))
    permuted = prepare_field_scene(permuted)
    conversion = np.array([3., 17.])
    converted_observation = replace(scene.observation, values=scene.observation.values * conversion)
    converted = prepare_field_scene(replace(scene, field_scale=conversion, observation=converted_observation))
    site_sets = [[1, 3, 5], [5, 0, 1, 3, 3], [1, 3, 5]]
    batch = stack_effect_sites([original, permuted, converted], site_sets)
    encoder = FiniteEffectEncoder.from_sites(batch, width=8)
    decoder = FiniteEffectDecoder(8, 2)
    with torch.no_grad():
        decoder.interaction[0].weight.mul_(4.)
        decoder.interaction[-1].weight.mul_(4.)
    edits = _actions()
    actions = torch.stack([edits, edits[:, order], edits])
    values, direct, coupled = decoder(encoder, batch, actions, return_parts=True)
    torch.testing.assert_close(values, direct + coupled)
    assert not values[:, 0].any()
    assert not coupled[:, :2].any()
    assert coupled[:, 2].abs().max() > 1.e-6
    torch.testing.assert_close(values[0, :, :3], values[1, :, [2, 3, 0]])
    torch.testing.assert_close(values[1, :, 3], values[1, :, 4])
    torch.testing.assert_close(values[0], values[2])
    assert not values[0, :, 3:].any()
    wrong = actions.clone()
    wrong[:, :, :, 1] += (~batch.free[:, None, :, 1]) * 20.
    torch.testing.assert_close(decoder(encoder, batch, wrong), values, atol=0, rtol=0)
    torch.testing.assert_close(original.effect_incidence.sum(1), np.ones(len(original.receivers), dtype="f"))


def test_public_response_lobes_and_unavailable_projected_values(scene, requests):
    torch.manual_seed(71)
    scene = _values(scene)
    present = prepare_field_scene(scene)
    missing = prepare_field_scene(replace(scene, paths=replace(scene.paths, projected_values=None)))
    first, second = requests
    preference, = first.preferences
    flat = replace(first, preferences=(replace(preference, desired=np.zeros_like(preference.desired)),))
    absent = replace(first, preferences=())
    packets = [present.pack(request) for request in (first, second, flat, absent)]
    packets.append(missing.pack(first))
    batch = stack_field_conditions(packets, response=True)
    assert batch["projected_values_available"][:4].all()
    assert not batch["projected_values_available"][4].any()
    model = FieldFlow.from_conditions(batch, width=16, response_width=8)
    state, member, receiver = batch["effect_request"]
    rows = batch["rows"].shape[1]
    lobes = model.response.request_contractions(model.response(state), state, member, receiver, rows)
    signed = lobes[..., 2, :] - lobes[..., 3, :]
    torch.testing.assert_close(signed[0, -1], -signed[1, -1], atol=1.e-7, rtol=1.e-6)
    assert signed[0, -1].abs().max() > 1.e-5
    assert not signed[2:4, -1].any()
    assert lobes[2, -1].abs().max() > 1.e-5
    assert not lobes[3, -1].any()
    guard, = torch.nonzero(batch["rows"][0, :, 12], as_tuple=True)
    assert batch["rows"][0, guard, 3:5].min() > 0
    assert not signed[0, guard].any()
    assert lobes[0, guard].abs().max() > 1.e-5
    noise = torch.randn(1, 2, 3, 2).expand(len(packets), -1, -1, -1)
    actions = integrate_field_flow(model, batch, noise)
    assert (actions[0] - actions[1]).abs().max() > 1.e-6
    torch.testing.assert_close(actions[..., 0].sum(-1), torch.zeros(5, 2), atol=1.e-6, rtol=0)
    plain_batch = stack_field_conditions([missing.pack(first)], response=True)
    plain = FieldFlow.from_conditions(plain_batch, width=16)
    assert integrate_field_flow(plain, plain_batch, noise[:1]).isfinite().all()


def test_detached_effect_loss_keeps_public_update_and_trains_private_maps(scene, requests):
    torch.manual_seed(50)
    prepared = prepare_field_scene(_values(scene))
    batch = stack_field_conditions([prepared.pack(requests[0])], response=True)
    flow = FieldFlow.from_conditions(batch, width=16, response_width=8)
    state = stack_effect_sites([prepared], [[0, 1, 3]])
    decoder = FiniteEffectDecoder(8, 2)
    actions = _actions()[None]
    labels = torch.randn(1, 3, 3, 2)
    mask = state.valid[:, None].expand_as(labels)
    weights = torch.tensor([[1., 2., 9.]])
    noise = torch.randn(1, 3, 2)

    def step(model, readout, optimizer, private):
        optimizer.zero_grad(set_to_none=True)
        edited = integrate_field_flow(model, batch, noise, steps=2)
        loss = (edited - actions[:, 2]).square().mean()
        if private:
            response = readout(model.response, state, actions, detached=True)
            loss = loss + finite_effect_loss(response, labels, mask, weights).total.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
        torch.nn.utils.clip_grad_norm_(readout.parameters(), .1)
        optimizer.step()

    optimizer = torch.optim.AdamW([*flow.parameters(), *decoder.parameters()], lr=.02)
    step(flow, decoder, optimizer, True)
    twin, twin_decoder = deepcopy(flow), deepcopy(decoder)
    twin_optimizer = torch.optim.AdamW([*twin.parameters(), *twin_decoder.parameters()], lr=.02)
    twin_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
    decoder_before = {key: value.clone() for key, value in decoder.state_dict().items()}
    step(flow, decoder, optimizer, True)
    step(twin, twin_decoder, twin_optimizer, False)
    assert all(torch.equal(param, twin.state_dict()[key]) for key, param in flow.state_dict().items())
    for kind in ("fusion", "interaction"):
        assert any(not torch.equal(value, decoder_before[key]) for key, value in decoder.state_dict().items()
                   if key.startswith(kind))

    flow.zero_grad(set_to_none=True)
    response = decoder(flow.response, state, actions)
    finite_effect_loss(response, labels, mask, weights).total.mean().backward()
    for tensor in (flow.response.axis_basis.weight, flow.response.site_receiver.weight, flow.response.value.weight):
        assert tensor.grad.norm() > 0.
    assert flow.signed_receiver.response_motion.output[0].weight.grad is None


def test_effect_loss_matches_masked_quadrature_and_pair_enumeration():
    prediction = torch.tensor([[[[.1, 2.], [.3, .5]], [[.4, -.6], [1.2, .7]], [[4., 4.], [4., 4.]]]])
    weights = torch.tensor([[1., 3.]])
    valid = torch.tensor([[[[1, 1], [0, 1]], [[1, 1], [1, 0]], [[1, 1], [1, 1]]]]).bool()
    available = torch.tensor([[True, True, False]])
    changes = torch.where(valid, torch.zeros_like(prediction), float("nan"))
    loss = finite_effect_loss(prediction, changes, valid, weights, action_valid=available)

    def huber(value):
        return .5 * value**2 if abs(value) <= 1. else abs(value) - .5

    absolute = ((huber(.1) + huber(.4) + 3 * huber(1.2)) / 5
                + (huber(2.) + huber(-.6) + 3 * huber(.5)) / 5) / 2
    contrast = (huber(.1 - .4) + huber(2. - (-.6))) / 2
    torch.testing.assert_close(loss.absolute, torch.tensor([absolute]))
    torch.testing.assert_close(loss.contrast, torch.tensor([contrast]))
    torch.testing.assert_close(loss.total, torch.tensor([absolute + .5 * contrast]))
    singleton = finite_effect_loss(prediction[:, :1], changes[:, :1], valid[:, :1], weights)
    assert singleton.contrast.item() == 0.


def test_direct_scorer_and_order_loss_respect_actions_requests_and_owners(scene, requests):
    torch.manual_seed(17)
    prepared = prepare_field_scene(scene)
    batch = stack_field_conditions([prepared.pack(requests[0]), prepared.pack(requests[1])])
    model = FieldFlow.from_conditions(batch, width=16)
    scorer = KnownEditScorer(16, 2)
    tokens = model.encode(batch)
    actions = _actions().expand(2, -1, -1, -1)
    scores = scorer(tokens, actions)
    swapped = torch.tensor([1, 2, 0])
    torch.testing.assert_close(scores[:, swapped], scorer(tokens, actions[:, swapped]))
    assert (scores[0] - scores[1]).abs().max() > 0.
    votes = torch.zeros(3, 3, 3)
    votes[0, 0, 1], votes[0, 1, 2] = 1., .5
    votes[1, 1, 0], votes[2, 2, 0] = 1., .5
    scores = torch.tensor([[3., 2., 1.], [3., 2., 1.], [3., 2., 1.]], requires_grad=True)
    loss = known_edit_order_loss(scores, votes, torch.tensor([10, 10, 12]))
    expected = (torch.nn.functional.softplus(torch.tensor([-1., 1.])).mean()
                + torch.nn.functional.softplus(torch.tensor(2.))) / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert scores.grad[0, 0] < 0. and scores.grad[1, 0] > 0.
    torch.testing.assert_close(known_edit_order_loss(scores[:, swapped], votes[:, swapped][:, :, swapped]),
                               known_edit_order_loss(scores, votes))


def test_response_scoring_keeps_unknown_guard_and_rejected_edits_distinct(scene, requests):
    request = requests[0]
    hard = SpatialRow((SpatialTerm(5, (0,), 1.),), "protected", .1, -.1, .1, role="guard")
    request = replace(request, hard=compile_rows((hard,)))
    changes = np.zeros((3, *scene.observation.values.shape))
    preference, = request.preferences
    changes[0, preference.sites, preference.factor] = preference.desired
    changes[1, preference.sites, preference.factor] = -preference.desired
    changes[1, 5, 0] = .2
    valid = np.broadcast_to(scene.observation.valid, changes.shape).copy()
    valid[2, 5, 0] = False
    scores = score_effect_predictions(scene.observation, request, changes, valid)
    np.testing.assert_array_equal(scores.eligible, [True, False, False])
    np.testing.assert_array_equal(scores.hard_known, [True, True, False])
    assert scores.scores[0] > scores.scores[1]
    assert scores.preference_known.all()


def test_spatial_contrast_centers_common_sites_and_preserves_absolute_supervision():
    # Only the first two actions are available. Their common sites carry unequal weights.
    truth = torch.tensor([[[[1.], [1.], [12.]], [[1.], [5.], [float("nan")]], [[7.], [1.], [0.]]]])
    valid = truth.isfinite()
    weights = torch.tensor([[1., 3., 80.]])
    available = torch.tensor([[True, True, False]])
    predicted = torch.zeros_like(truth, requires_grad=True)
    args = dict(valid=valid, weights=weights, action_valid=available)
    baseline = finite_effect_loss(predicted, truth, **args)
    actual = finite_effect_loss(predicted, truth, **args, spatial_contrast=True)
    torch.testing.assert_close(actual.absolute, baseline.absolute, rtol=0., atol=0.)
    # Difference (0,-4), weighted mean -3 and RMS sqrt(3). Huber errors on (sqrt(3), -1/sqrt(3)).
    expected = (3.**.5 - .5 + 3. * (1. / 6.)) / 4.
    torch.testing.assert_close(actual.contrast, torch.tensor([expected]))
    actual.total.sum().backward()
    assert predicted.grad.isfinite().all()
    assert not predicted.grad[0, 1, 2].any() and not predicted.grad[0, 2].any()
    offsets = torch.tensor([10., -2., 6.])[None, :, None, None]
    shifted = finite_effect_loss(predicted + offsets, truth, **args, spatial_contrast=True)
    torch.testing.assert_close(actual.contrast, shifted.contrast)
    assert not torch.equal(actual.absolute, shifted.absolute)
    tiny = finite_effect_loss(predicted, truth * .001, **args, spatial_contrast=True)
    torch.testing.assert_close(tiny.contrast, torch.tensor([.00015]))
    singleton = finite_effect_loss(predicted[:, :1], truth[:, :1], valid[:, :1], weights, spatial_contrast=True)
    assert singleton.contrast.item() == 0.
