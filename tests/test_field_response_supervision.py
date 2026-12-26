from collections import Counter
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
from test_field_flow import scene as scene

from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites
from honf_inverse_core.assembly.field_effect_scoring import functional_effect_loss, paired_effect_components
from honf_inverse_core.assembly.field_encoding import (
    ALIGNED_RESPONSE, GEOMETRIC_RESPONSE, REASSIGNED_RESPONSE, SAME_SUPPORT_GEOMETRIC_RESPONSE, FieldObservation,
    prepare_field_scene, prepare_response_scene,
)
from honf_inverse_core.assembly.field_response_supervision import (
    decision_response_loss, decision_response_sites, response_sites, rotating_effect_actions,
)


def test_complete_cycles_change_partners_and_preserve_action_counts_and_partial_cycle():
    actions = tuple(range(31))

    def schedule(rotate):
        return [rotating_effect_actions(actions, 4, visit, horizon=600, seed=2, parent_identity="parent",
                                        fidelity="weak", rotate=rotate) for visit in range(1, 601)]

    fixed, rotated = schedule(False), schedule(True)
    assert all(len(set(group)) == 4 for group in rotated)
    assert Counter(sum(fixed, ())) == Counter(sum(rotated, ()))
    assert fixed[-11:] == rotated[-11:]
    assert len({edge for group in rotated for edge in combinations(sorted(group), 2)}) > 3 * len({
        edge for group in fixed for edge in combinations(sorted(group), 2)
    })


def test_effect_operator_balances_shared_coordinate_lobes_and_preserves_missing_sites():
    coordinates = np.stack(np.meshgrid(np.arange(8.), np.arange(4.)), axis=-1).reshape(-1, 2)
    observation = FieldObservation(np.zeros((32, 2)), np.ones((32, 2), bool), coordinates, np.ones(32))
    region = (np.arange(32), coordinates.mean(0), 3.)
    sampled = response_sites(observation, 12, np.random.default_rng(44), compact=(region, region))
    difference = sampled.operators[-1]
    assert ((difference > 0.).sum(), (difference < 0.).sum()) == (16, 16)
    np.testing.assert_allclose((difference[difference > 0.].sum(), difference[difference < 0.].sum()), (1., -1.))

    changes = torch.zeros((1, 2, 32, 2))
    changes[:, 0] = 2.
    measured = torch.ones_like(changes, dtype=torch.bool)
    measured[:, 0, 0, 1] = False
    operators = torch.as_tensor(sampled.operators[None], dtype=torch.float32)
    margins = torch.full((1, 1, 5, 2), float("nan"))
    margins[:, :, 0, 0] = 4.
    loss = functional_effect_loss(torch.zeros_like(changes), changes, measured, operators,
                                  torch.ones((1, 2), dtype=torch.bool), margins)
    assert loss.available[0, 0, 0].tolist() == [True, False]
    assert loss.calibrated.sum() == 1
    torch.testing.assert_close(loss.weight[0, 0, 0, 0], torch.tensor(.5))
    assert loss.value.item() > 0.

    energies = paired_effect_components(torch.zeros_like(changes), changes, measured,
                                        torch.as_tensor(sampled.quadrature[None]))
    for values in energies[:2]:
        torch.testing.assert_close(values[..., 0] + .25 * values[..., 1], values[..., 2])


def test_geometry_preserves_site_role_mass_and_reassignment_preserves_donor_bundles(scene):
    axes = np.ones_like(scene.free)
    projected = np.arange(np.prod((*scene.paths.contrasts.shape[1:], 2)), dtype="f").reshape(
        *scene.paths.contrasts.shape[1:], 2,
    )
    physical = replace(scene, free=axes, projector=np.eye(axes.size), owner_classes=np.array([0, 0, 1]),
                       paths=replace(scene.paths, projected_values=projected))
    aligned = prepare_response_scene(physical, ALIGNED_RESPONSE, key=42)
    geometric = prepare_response_scene(physical, GEOMETRIC_RESPONSE, key=42)
    reassigned = prepare_response_scene(physical, REASSIGNED_RESPONSE, key=42)
    selected = np.array([0, 2, 3])
    roles = np.r_[0, 0, 1, np.full(len(aligned.environment), 2)]

    def totals(prepared):
        row, _, donor, mass = prepared.effect_paths(selected)
        return np.bincount(row * 3 + roles[donor], mass, minlength=len(selected) * 3)

    np.testing.assert_allclose(totals(aligned), totals(geometric), atol=1.e-7)
    np.testing.assert_allclose(totals(aligned), totals(reassigned), rtol=0., atol=0.)
    assert reassigned.donor_assignment.tolist() == [1, 0, 2]
    np.testing.assert_array_equal(reassigned.contrast[:, reassigned.donor_assignment], aligned.contrast)
    np.testing.assert_array_equal(reassigned.projected_values[reassigned.donor_assignment], projected)
    masked = stack_effect_sites([geometric], [selected])
    assert not masked.projected_valid.any()
    assert not masked.gamma_valid.any()


def test_same_support_geometry_changes_only_path_weights_in_both_readers(scene):
    shape = scene.paths.contrasts.shape
    projected = np.arange(shape[1] * shape[2] * 2, dtype="f").reshape(shape[1], shape[2], 2)
    bound = replace(scene, owner_classes=np.array([0, 0, 1]), geometry_length=.35,
                    paths=replace(scene.paths, projected_values=projected))
    aligned = prepare_response_scene(bound, ALIGNED_RESPONSE)
    selected = np.arange(len(aligned.position))
    sites, receivers, donors, native = aligned.effect_paths(selected)
    coordinates = np.concatenate((aligned.member_positions, aligned.environment))
    roles = np.r_[0, 0, 1, np.full(len(aligned.environment), 2)]
    groups = sites * 3 + roles[donors]
    distance = ((aligned.position[sites] - aligned.receivers[receivers]) ** 2
                + (aligned.receivers[receivers] - coordinates[donors]) ** 2).sum(1)
    for prepare in (prepare_field_scene, prepare_response_scene):
        changed = prepare(bound, SAME_SUPPORT_GEOMETRIC_RESPONSE)
        for field in ("standard", "context", "contrast", "contrast_valid", "projected_values", "donor_assignment"):
            np.testing.assert_array_equal(getattr(aligned, field), getattr(changed, field))
        routes = changed.effect_paths(selected)
        for original, new in zip((sites, receivers, donors), routes[:3], strict=True):
            np.testing.assert_array_equal(original, new)
        assert (routes[3] > 0.).all()
        assert np.any(native != routes[3])
        for group in np.unique(groups):
            keep = groups == group
            kernel = np.exp(-.5 * (distance[keep] - distance[keep].min()) / .35 ** 2)
            expected = kernel / kernel.sum() * native[keep].sum()
            np.testing.assert_allclose(routes[3][keep], expected, rtol=2.e-6, atol=1.e-8)


def test_projected_measurements_and_edge_losses_keep_missing_and_weak_mass_separate():
    target = torch.tensor([[[[2.], [0.]], [[0.], [0.]]]])
    prediction = target.clone()
    prediction[0, 0, 0, 0] += 1.
    valid = torch.ones_like(target, dtype=torch.bool)
    valid[0, 1, 1, 0] = False
    rows = torch.eye(2)[None]
    requested = torch.ones((1, 2, 1), dtype=torch.bool)
    scales = torch.full((1, 2, 1), 2.)
    edges = torch.tensor([[[[1., 3.]], [[-1., 1.]]]])
    widths = torch.tensor([[[.5], [float("nan")]]])
    forecast = decision_response_loss(prediction, target, valid, rows, requested, scales, edges, widths)
    assert forecast.available.flatten().tolist() == [True, True, True, False]
    assert forecast.paired_available.flatten().tolist() == [True, False]
    assert forecast.edge_available.sum() == 2
    torch.testing.assert_close(forecast.single, torch.tensor([.03125]))
    torch.testing.assert_close(forecast.paired, torch.tensor([.0625]))
    below_and_above = torch.sigmoid(torch.tensor([4., 0.])) - torch.sigmoid(torch.tensor([2., 2.]))
    torch.testing.assert_close(forecast.demand, below_and_above.square().mean()[None] / 2.)
    torch.testing.assert_close(forecast.guard, torch.zeros(1))
    weak = decision_response_loss(prediction, target, valid, rows, requested, scales, edges, widths,
                                  weak=True, uncertainty=torch.full((1, 2, 1), 4.))
    torch.testing.assert_close(weak.paired_weight.flatten(), torch.tensor([.25, 0.]))
    torch.testing.assert_close(weak.paired, forecast.paired / 4.)
    permuted = decision_response_loss(prediction.flip(1), target.flip(1), valid.flip(1), rows * 7., requested,
                                     scales * 7., edges * 7., widths * 7.)
    for component, transformed in zip(forecast[:4], permuted[:4], strict=True):
        torch.testing.assert_close(component, transformed)


def test_decision_footprints_preserve_global_quadrature_and_physical_line_integral():
    positions = np.column_stack((np.arange(200, dtype=float), np.zeros(200)))
    observation = FieldObservation(np.zeros((len(positions), 1)), np.ones((len(positions), 1), bool), positions,
                                   np.full(len(positions), .5))
    first = (np.arange(90), positions[44], 90., np.array([1., 0.]))
    second = (np.arange(90, 180), positions[134], 90., np.array([1., 0.]))
    selection = decision_response_sites(observation, np.random.default_rng(123), (first, second), "protected",
                                        guard_measure_factor=2., center_probabilities=(.2, .4))
    assert len(selection.indices) <= 128
    np.testing.assert_allclose(selection.quadrature.sum(), 100.)
    np.testing.assert_allclose(selection.operators.sum(1), [1., 0., 0., 1., 0., 0., 0., 90.], atol=1.e-12)
    np.testing.assert_allclose(selection.inclusion[0], 64 / 200)
    np.testing.assert_allclose(selection.inclusion[1], 32 / 90)
    np.testing.assert_allclose(selection.inclusion[2], 32 / 90)
    np.testing.assert_array_equal(selection.draw_sites[0], selection.indices[selection.quadrature > 0.])
    np.testing.assert_array_equal(selection.draw_sites[1], selection.indices[selection.operators[0] != 0.])
    np.testing.assert_array_equal(selection.draw_sites[2], selection.indices[selection.operators[3] != 0.])
    np.testing.assert_array_equal(selection.region_centers, (positions[44], positions[134]))
