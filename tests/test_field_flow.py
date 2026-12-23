from dataclasses import replace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.field_encoding import (
    DERIVATIVE,
    GEOMETRY,
    REASSIGNED,
    FieldDerivatives,
    FieldObservation,
    FieldPaths,
    FieldPreference,
    FieldRequest,
    FieldScene,
    prepare_field_scene,
)
from honf_inverse_core.assembly.field_flow import (
    FieldFlow, ScaleConditionalFieldFlow, field_model_dimensions, integrate_field_flow, stack_field_conditions,
)
from honf_inverse_core.assembly.field_objective import (
    FlowMatchingBatch,
    PairedFieldBatch,
    field_edit_objective,
    flow_matching,
    paired_comparison,
    paired_kernel_loss,
)
from honf_inverse_core.assembly.joint_coordinates import tangent
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


@pytest.fixture
def scene():
    rng = np.random.default_rng(15)
    n, receivers, sites = 3, 4, 7
    positions = rng.uniform(size=(sites, 3))
    observed = FieldObservation(rng.uniform(size=(sites, 2)), np.ones((sites, 2), bool),
                                positions, np.geomspace(.25, 4., sites))
    member_positions = rng.uniform(size=(n, 3))
    receiver_positions = rng.uniform(size=(receivers, 3))
    members = rng.uniform(size=(n, 4))
    free = np.array([[True, False], [True, True], [True, True]])
    scales = np.full((n, 2), [.17, .45])
    equality = [np.tile([1., 0.], (n, 1))]
    paths = np.array([[site, receiver, donor] for site in range(sites)
                      for receiver in range(receivers) for donor in range(n + receivers)])
    weights = rng.uniform(.001, .05, size=len(paths))
    coefficients = rng.normal(size=(receivers, n, 3))
    return FieldScene(observed, members, member_positions, free, scales, tangent(free, scales, equality),
                      receiver_positions, FieldPaths(paths, weights, coefficients))


@pytest.fixture
def requests():
    row = SpatialRow((SpatialTerm(1, (0,), -.2), SpatialTerm(3, (0,), .8)), "measurement", 1., -.2, .4)
    guard = SpatialRow((SpatialTerm(5, (0,), 1.),), "measurement", .1, -.1, .2, role="guard")
    hard = compile_rows((row, guard))
    preferred = FieldPreference((1, 3, 4), 1, [1., -.8, .2], [1., .1, 2.], scale=.7)
    return FieldRequest(hard, (preferred,)), FieldRequest(hard, (replace(preferred, desired=-preferred.desired),))


def _permuted(scene, owners, receivers):
    owner_index = np.argsort(owners)
    receiver_index = np.argsort(receivers)
    indices = scene.paths.indices.copy()
    indices[:, 1] = receiver_index[indices[:, 1]]
    donor_index = np.r_[owner_index, receiver_index + len(owners)]
    indices[:, 2] = donor_index[indices[:, 2]]
    coordinates = (2 * owners[:, None] + np.arange(2)).ravel()
    return replace(
        scene, members=scene.members[owners], member_positions=scene.member_positions[owners],
        scales=scene.scales[owners], free=scene.free[owners], receivers=scene.receivers[receivers],
        projector=scene.projector[np.ix_(coordinates, coordinates)],
        paths=replace(scene.paths, indices=indices, contrasts=scene.paths.contrasts[receivers][:, owners]),
    )


@torch.no_grad()
def test_same_noise_profile_reversal_and_equivariance(scene, requests):
    torch.manual_seed(1)
    prepared = prepare_field_scene(scene)
    first, second = requests
    owners = np.array([2, 0, 1])
    receivers = np.array([2, 0, 3, 1])
    permuted = prepare_field_scene(_permuted(scene, owners, receivers))
    permuted_request = replace(first, hard=replace(first.hard, rows=tuple(reversed(first.hard.rows))))
    packets = [prepared.pack(first), prepared.pack(second), permuted.pack(permuted_request)]
    stacked = stack_field_conditions(packets, owners=5)
    model = FieldFlow.from_conditions(stacked, width=16).eval()
    noise = torch.randn(2, 5, 2)
    mapped_noise = noise.clone()
    mapped_noise[:, :3] = noise[:, owners]
    combined = torch.stack((noise, noise, mapped_noise))
    proposed, path, velocity = integrate_field_flow(model, stacked, combined, return_trace=True)
    assert path.shape == (3, 2, 9, 5, 2)
    assert velocity.shape == (3, 2, 8, 5, 2)
    assert torch.equal(path[0, :, 0], path[1, :, 0])
    assert (proposed[0] - proposed[1]).abs().max() > 1.e-5
    torch.testing.assert_close(proposed[0, :, owners], proposed[2, :, :3])
    assert not proposed[:, :, 3:].any()
    assert not proposed[:2, :, 0, 1].any()
    torch.testing.assert_close(proposed[:, :, :3, 0].sum(-1), torch.zeros(3, 2), atol=1e-6, rtol=0)
    reversed_batch = stack_field_conditions(packets[::-1], owners=5)
    repeated = integrate_field_flow(model, reversed_batch, combined.flip(0))
    torch.testing.assert_close(proposed, repeated.flip(0))


@torch.no_grad()
def test_geometry_with_ragged_counts_and_zero_rank(scene, requests):
    first, second = requests
    full = prepare_field_scene(replace(scene, paths=None), GEOMETRY)
    locked = prepare_field_scene(replace(
        scene, members=scene.members[:1], member_positions=scene.member_positions[:1],
        free=np.zeros((1, 2), bool), scales=np.ones((1, 2)), projector=np.zeros((2, 2)),
        receivers=scene.receivers[:0], paths=None,
    ), GEOMETRY)
    packet = locked.pack(second)
    batch = stack_field_conditions([full.pack(first), packet])
    model = FieldFlow.from_conditions(batch, width=16).eval()
    noise = torch.randn(2, 3, 2)
    proposals, trace, velocity = integrate_field_flow(model, batch, noise, return_trace=True)
    assert batch["rank"].tolist() == [4, 0]
    assert torch.isfinite(proposals).all()
    assert not trace[1].any() and not velocity[1].any()
    with pytest.raises(ValueError, match="Applied paths are unavailable"):
        prepare_field_scene(replace(scene, paths=None))


def test_equivalent_polynomial_scaling_and_sparse_preference(scene, requests):
    prepared = prepare_field_scene(scene)
    shifted = SpatialRow((SpatialTerm(2, (0, 1), 2., reference=3.),), "product", 3., .5, 1.5)
    expanded = SpatialRow((SpatialTerm(2, (0, 1), 8.), SpatialTerm(2, (0,), -24.)), "product", 12., 2., 6.)
    preference = requests[0].preferences
    packet1 = prepared.pack(FieldRequest(compile_rows([shifted]), preference))
    packet2 = prepared.pack(FieldRequest(compile_rows([expanded]), preference))
    np.testing.assert_allclose(packet1.rows, packet2.rows)
    np.testing.assert_allclose(packet1.atoms, packet2.atoms)
    np.testing.assert_allclose(packet1.atom_mass, packet2.atom_mass)
    np.testing.assert_array_equal(packet1.edge_index, packet2.edge_index)
    np.testing.assert_allclose(packet1.edge_map.toarray(), packet2.edge_map.toarray())

    zero = (replace(preference[0], desired=0., projection="full", specified_mean=True),)
    absent = prepared.pack(FieldRequest(compile_rows([shifted])))
    explicit = prepared.pack(FieldRequest(compile_rows([shifted]), zero))
    assert len(absent.rows) == 1 and len(explicit.rows) == 2
    assert explicit.atom_mass.sum() > absent.atom_mass.sum()
    with pytest.raises(ValueError, match="Conflicting assignments"):
        FieldRequest(compile_rows([shifted]), preference + zero)


def test_missing_support_and_unavailable_derivatives(scene, requests):
    observed = replace(scene.observation, valid=np.zeros_like(scene.observation.valid))
    source = replace(scene, observation=observed)
    packed = prepare_field_scene(source).pack(requests[0])
    assert not packed.atom_mass.any()
    assert not packed.edge_index.size
    empty = stack_field_conditions([packed])
    model = FieldFlow.from_conditions(empty, width=16)
    assert torch.isfinite(integrate_field_flow(model, empty, torch.ones(1, 3, 2))).all()
    der = FieldDerivatives(np.ones((2, 3, 2)), np.array([True, False]))
    with pytest.raises(ValueError, match="exclusive"):
        prepare_field_scene(scene).pack(requests[0], derivative=der)
    baseline = prepare_field_scene(scene).pack(requests[0])
    assisted = prepare_field_scene(scene, DERIVATIVE).pack(requests[0], derivative=der)
    np.testing.assert_array_equal(baseline.atoms, assisted.atoms)
    assert not baseline.derivative_available.any()
    assert assisted.derivative_available.tolist() == [True, False, False]
    geometry = prepare_field_scene(scene, GEOMETRY).pack(requests[0])
    reassigned = prepare_field_scene(scene, REASSIGNED).pack(requests[0])
    assert not geometry.source.contrast_valid.any()
    # Only the two owners with the same locks exchange coefficients.
    np.testing.assert_array_equal(reassigned.source.contrast, baseline.source.contrast[:, [0, 2, 1]])
    native = baseline.source.paths.reshape((-1, 7)).toarray()
    changed = reassigned.source.paths.reshape((-1, 7)).toarray()
    np.testing.assert_allclose(native[:, [0, 2, 1, 3, 4, 5, 6]], changed)


def test_paired_kernel_matches_direct_two_draw_inner_product():
    proposals = torch.tensor([[[[[-1.]], [[.4]]], [[[1.5]], [[-.7]]]]], dtype=torch.float64, requires_grad=True)
    actions = torch.tensor([[[[-1.]], [[0.]], [[1.]]]], dtype=torch.float64)
    probabilities = torch.tensor([[[.5, 0., .5], [0., 1., 0.]]], dtype=torch.float64)
    signed, descriptive = paired_kernel_loss(proposals, actions, probabilities, torch.ones(1))
    trial_left = torch.cat((proposals[0, 0, :, 0, 0], actions[0, :, 0, 0]))
    trial_right = torch.cat((proposals[0, 1, :, 0, 0], actions[0, :, 0, 0]))
    weights = torch.cat((proposals.new_tensor([1., -1.]), probabilities[0, 1] - probabilities[0, 0]))
    delta = trial_left[:, None] - trial_right
    kernel = torch.exp(-.5 * (delta[..., None] / proposals.new_tensor([.25, 1., 4.])).square()).mean(-1)
    torch.testing.assert_close(signed[0], weights @ kernel @ weights)
    assert descriptive.item() >= 0.
    signed.backward()
    assert proposals.grad.abs().sum() > 0.
    opposing = torch.tensor([[[[[-1.]], [[1.]]], [[[1.]], [[-1.]]]]])
    signs, desc = paired_kernel_loss(opposing, actions.float(), probabilities.float().mean(1, keepdim=True).expand(-1, 2, -1),
                                    torch.ones(1))
    assert signs.item() < 0.
    torch.testing.assert_close(desc, torch.zeros_like(desc))


def test_source_balanced_loss_and_contrast_gradient(scene, requests):
    torch.manual_seed(33)
    source = prepare_field_scene(scene)
    conditions = stack_field_conditions([source.pack(request) for request in requests])
    model = FieldFlow.from_conditions(conditions, width=16)
    noise = torch.randn(2, 2, 3, 2)
    flow = FlowMatchingBatch(conditions, torch.randn(2, 3, 2), noise[:, 0], torch.rand(2),
                             torch.tensor([False, True]), torch.tensor([1., .25]))
    pairs = PairedFieldBatch(conditions, torch.randn(1, 3, 3, 2),
                             torch.tensor([[[.5, 0., .5], [0., 1., 0.]]]), noise[:1],
                             torch.tensor([True]), torch.tensor([.15]))
    result = field_edit_objective(model, flow, pairs, sources=3)
    result.total.backward()
    assert result.measured_pair.item() == 0.
    assert result.weak_pair.isfinite()
    assert torch.count_nonzero(model.contrast.weight.grad)
    assert torch.count_nonzero(model.site.weight.grad)
    changed = field_edit_objective(model, replace(flow, weight=torch.ones(2)), replace(pairs, weight=torch.ones(1)),
                                   sources=1)
    torch.testing.assert_close(result.measured_flow, changed.measured_flow / 3)
    torch.testing.assert_close(result.weak_flow, .25 * changed.weak_flow / 3)
    torch.testing.assert_close(result.weak_pair, .15 * changed.weak_pair / 3)


def test_scale_conditioning_keeps_common_initialization_and_stops_kernel_gate_gradient(scene, requests):
    source = prepare_field_scene(scene)
    conditions = stack_field_conditions([source.pack(request) for request in requests])
    dimensions = field_model_dimensions(conditions, width=16)
    torch.manual_seed(91)
    base = FieldFlow(**dimensions)
    original_next = torch.random.get_rng_state()
    torch.manual_seed(91)
    model = ScaleConditionalFieldFlow(**dimensions, scale_classes=("hold", "close", "wide"))
    assert torch.equal(original_next, torch.random.get_rng_state())
    assert all(torch.equal(weight, model.state_dict()[name]) for name, weight in base.state_dict().items())
    context = model.encode(conditions)
    z = torch.randn(1, 2, 3, 2)
    uniforms = torch.tensor([[.25, .95]])
    indices = model.sample_rollout_scale(context, uniforms.expand(2, -1))
    assert indices.tolist() == [[0, 2], [0, 2]]
    raw = integrate_field_flow(base, conditions, z.expand(2, -1, -1, -1))
    scaled = integrate_field_flow(model, model.condition_rollout_scale(context, indices), z.expand(2, -1, -1, -1))
    assert torch.equal(raw, scaled)
    train = FlowMatchingBatch(conditions, torch.randn(2, 3, 2), z[0], torch.rand(2),
                              torch.tensor([True, True]), torch.ones(2), torch.tensor([1, 1]))
    loss = flow_matching(model, conditions, train.target, train.noise, train.time, action_scale=train.action_scale).sum()
    gradient, = torch.autograd.grad(loss, model.scale_embedding.weight)
    assert not gradient[0].any() and not gradient[2].any() and gradient[1].abs().sum() > 0
    compare = PairedFieldBatch(conditions, torch.randn(1, 3, 3, 2), torch.tensor([[[.3, .3, .4], [.8, .2, 0.]]]),
                               z, torch.tensor([True]), torch.ones(1), scale_uniforms=uniforms)
    discrepancy = paired_comparison(model, compare, context=context)[0].sum()
    gate, embed = torch.autograd.grad(discrepancy, (model.scale_gate.weight, model.scale_embedding.weight),
                                     allow_unused=True)
    assert gate is None and embed.abs().sum() > 0
    assert not embed[1].any()


def test_scaled_and_original_checkpoints_load_through_the_public_reader(tmp_path, scene, requests):
    from honf_inverse_core.assembly.field_fit import CHECKPOINT_SCHEMA, restore_model
    from honf_inverse_core.assembly.field_recipes import ORGANIZED

    scene = prepare_field_scene(scene)
    conditions = stack_field_conditions([scene.pack(request) for request in requests])
    dimensions = field_model_dimensions(conditions, width=16)
    for label, cls in (("original", FieldFlow), ("scaled", ScaleConditionalFieldFlow)):
        model_dimensions = dict(dimensions)
        if label == "scaled":
            model_dimensions["scale_classes"] = ["hold", "close", "wide"]
        model = cls(**model_dimensions).eval()
        path = tmp_path / f"{label}.pt"
        torch.save(dict(schema=CHECKPOINT_SCHEMA, dimensions=model_dimensions, model=model.state_dict(),
                        configuration=ORGANIZED, normalization={}, seed=0, epoch=0), path)
        restored, _, _, _, _ = restore_model(path, "cpu")
        assert type(restored) is cls
        assert all(torch.equal(value, restored.state_dict()[name]) for name, value in model.state_dict().items())
        if label == "scaled":
            torch.testing.assert_close(restored.rollout_scale_distribution(restored.encode(conditions)),
                                       torch.full((2, 3), 1 / 3))


def test_signed_message_addition_starts_at_identity_and_preserves_permissions(scene, requests):
    from honf_inverse_core.assembly.field_recipes import SIGNED

    values = np.random.default_rng(12).normal(size=(3, 3, 7)).astype("f")
    extended = replace(scene, paths=replace(scene.paths, projected_values=values))
    aligned = prepare_field_scene(extended, SIGNED)
    plain = prepare_field_scene(scene)
    signed = stack_field_conditions([aligned.pack(request) for request in requests])
    historical = stack_field_conditions([plain.pack(request) for request in requests])
    torch.manual_seed(43)
    original = FieldFlow.from_conditions(historical, width=32)
    torch.manual_seed(43)
    current = FieldFlow.from_conditions(signed, width=32)
    assert all(torch.equal(t, current.state_dict()[k]) for k, t in original.state_dict().items())
    noise = torch.randn(2, 3, 2).expand(2, 2, 3, 2).contiguous()
    assert torch.equal(integrate_field_flow(original, historical, noise), integrate_field_flow(current, signed, noise))
    with pytest.raises(ValueError, match="projected values"):
        current.encode(historical)
    with torch.no_grad():
        current.signed_receiver.output.weight.normal_()
    sample = integrate_field_flow(current, signed, noise)
    assert not torch.any(sample[:, :, 0, 1])
    torch.testing.assert_close(sample[..., 0].sum(-1), torch.zeros(2, 2), atol=3.e-6, rtol=0.)
    sample.square().mean().backward()
    assert current.signed_receiver.value.weight.grad.abs().sum() > 0
    assert current.signed_receiver.noisy.weight.grad.abs().sum() > 0
    geometry = prepare_field_scene(extended, GEOMETRY)
    assert not geometry.projected_values.any() and not geometry.contrast_valid.any()
    reassigned = prepare_field_scene(extended, REASSIGNED, key=("example", 1))
    assert not np.array_equal(aligned.projected_values, reassigned.projected_values)
    for index, value in enumerate(reassigned.projected_values):
        source, = np.flatnonzero((values == value).all((1, 2)))
        np.testing.assert_array_equal(reassigned.contrast[:, index], aligned.contrast[:, source])
    updated = replace(extended, paths=replace(extended.paths, projected_values=2*values))
    changed = stack_field_conditions([prepare_field_scene(updated).pack(request) for request in requests])
    assert (integrate_field_flow(current, changed, noise) - sample).abs().max() > 1.e-7
    perm = np.array([2, 0, 1])
    rotated = _permuted(extended, perm, np.array([1, 2, 3, 0]))
    rotated = replace(rotated, paths=replace(rotated.paths, projected_values=values[perm]))
    rotated_batch = stack_field_conditions([prepare_field_scene(rotated).pack(request) for request in requests])
    torch.testing.assert_close(integrate_field_flow(current, rotated_batch, noise[:, :, perm]),
                               sample[:, :, perm], atol=3e-6, rtol=1e-5)


def test_projected_head_values_reconstruct_each_native_message():
    from types import SimpleNamespace
    from honf_inverse_core.assembly.field_relations import projected_donor_values, check_projected_message

    values = torch.randn(1, 2, 3, 4, requires_grad=True)
    weight = torch.randn(7, 12, requires_grad=True)
    prepared = SimpleNamespace(receiver_specific_message=SimpleNamespace(donor_values=values, output_weight=weight))
    projected = projected_donor_values(prepared)
    assert not projected.requires_grad and projected.shape == (1, 2, 3, 7)
    contrast = torch.randn(1, 2, 2, 3)
    edge = torch.tensor([.3, .7])
    native = torch.nn.functional.linear((values[0] * contrast[0, [0, 1], [1, 0]].flip(0)[:, :, None]
                                         * edge.flip(0)[:, None, None]).sum(0).flatten(), weight)
    check_projected_message(SimpleNamespace(batch_size=1, num_queries=1), native[None, None],
                            contrast, projected, torch.zeros(2, 3, dtype=torch.long), torch.arange(2),
                            torch.arange(2), torch.tensor([1, 0]), None, torch.ones(2, dtype=torch.bool),
                            edge, None, None)
