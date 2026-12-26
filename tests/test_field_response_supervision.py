from collections import Counter
from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
from test_field_flow import scene as scene

from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites
from honf_inverse_core.assembly.field_effect_scoring import functional_effect_loss, paired_effect_components
from honf_inverse_core.assembly.field_encoding import (
    ALIGNED_RESPONSE, GEOMETRIC_RESPONSE, REASSIGNED_RESPONSE, FieldObservation, prepare_response_scene,
)
from honf_inverse_core.assembly.field_response_supervision import response_sites, rotating_effect_actions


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
