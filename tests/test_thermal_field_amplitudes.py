from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.field_amplitudes import prescribed_draws, thermal_radii
from channelthermal.inverse.field_progress import admissible_distance
from channelthermal.inverse.field_questions import covers_held_redistribution
from channelthermal.inverse.field_redistribution import CONTRASTS, DIRECTIONS, redistribution_support
from channelthermal.inverse.inventory_encoding import SLOTS
from channelthermal.inverse.inventory_geometry import UPPER
from honf_inverse_core.assembly.field_metrics import spatial_response_matrix


@pytest.fixture
def source():
    return dict(members=[[2 + 1.6 * i, 2., 1.25] for i in range(5)],
                locked_axes=np.zeros((5, 3), bool), locked_survival=np.zeros(5, bool),
                member_ids=[f'owner:{i}' for i in range(5)], power_bounds=[6.25, 6.25],
                allowed_counts=[5], power_mode='fixed', reynolds=120.)


def test_direction_budget_projection_and_unavailable_motion(source):
    hard = SimpleNamespace(required_sites=())
    scales = np.ones((SLOTS, 3))
    direction = np.random.default_rng(14).normal(size=(5, 3))
    source['locked_axes'][0] = True
    assigned = [.015, .025]
    draw, = prescribed_draws(source, hard, scales, [direction], [assigned])
    members = np.asarray(draw['initial']['members'])
    np.testing.assert_allclose(thermal_radii(source, members), assigned, atol=1.e-12)
    np.testing.assert_array_equal(members[0], source['members'][0])
    assert members[:, 2].sum() == pytest.approx(6.25)
    source['locked_axes'][:] = True
    missing, zero = prescribed_draws(source, hard, scales, [direction] * 2, [None, assigned])
    assert zero['rank'] == 0 and zero['initial']['reason'] == 'zero_direction'
    assert missing['initial']['reason'] == 'no_matching_radii'
    source['locked_axes'][-1, 0] = False
    source['members'][-1][0] = UPPER[0]
    clipped, = prescribed_draws(source, hard, scales, [np.ones_like(direction)], [[.02, 0.]])
    assert clipped['initial']['reason'] == 'amplitude_changed'
    np.testing.assert_allclose(clipped['mapped_radii'], 0.)


def test_member_assignment_does_not_exchange_a_locked_identity(source):
    x = np.array(source['members'])
    assert admissible_distance(source, x, x[::-1]) == 0.
    source['locked_axes'][0, 2] = True
    assert admissible_distance(source, x, x[::-1]) > 0.


def test_redistribution_excludes_rotated_rows_and_obeys_spatial_nulls(source):
    support = redistribution_support(source)
    assert support['count'] == 3
    sites = np.ravel(support['sites'])
    hard = SimpleNamespace(rows=[SimpleNamespace(terms=[SimpleNamespace(site=i, factors=(4,)) for i in sites[::-1]])])
    assert covers_held_redistribution(SimpleNamespace(hard=hard, preferences=[]))
    np.testing.assert_allclose(CONTRASTS @ CONTRASTS.T, np.eye(2), atol=1.e-12)
    for transform, expected in [(np.eye(2), [1., 1.]), (np.diag([1., 0.]), [0., 1.]), (-np.eye(2), [-1., -1.])]:
        response = spatial_response_matrix((DIRECTIONS @ transform)[None], DIRECTIONS)
        np.testing.assert_allclose(response['eigenvalues'], expected, atol=1.e-12)
    scrambled = spatial_response_matrix(DIRECTIONS[[1, 2, 0]][None], DIRECTIONS)
    np.testing.assert_allclose(scrambled['eigenvalues'], [-.5, -.5])
    incomplete = np.stack([DIRECTIONS, DIRECTIONS])
    incomplete[0, 1] = np.nan
    result = spatial_response_matrix(incomplete, DIRECTIONS)
    np.testing.assert_allclose(result['scheduled'], .5 * np.eye(2), atol=1.e-12)


def test_distance_gradient_with_conservation_and_a_clipped_position(source):
    import torch

    from channelthermal.inverse.field_progress import ThermalFiniteMotion
    from channelthermal.inverse.joint_chart import chart

    source['locked_axes'][0] = True
    n = len(source['members'])
    final = np.arange(SLOTS) < n
    active = np.zeros((SLOTS, 3), bool)
    active[:n] = ~source['locked_axes']
    scales = np.broadcast_to([1.7, .55, .8], active.shape).copy()
    reference, projector = chart(source, final, active, scales)
    adapter = ThermalFiniteMotion(SimpleNamespace(source=source, final=final, active=active,
                                  scales=scales[:n], reference=reference[:n], projector=projector[:3*n, :3*n]))
    moves = torch.zeros((2, n, 3), dtype=torch.float64)
    moves[0, -1] = torch.tensor([2., .2, 1.75])
    moves[1, 2] = torch.tensor([.2, -.1, .1])
    moves.requires_grad_()
    realized = adapter.realize(moves)
    assert realized.legal.all()
    assert realized.physical[0, -1, 0] == UPPER[0]
    assert realized.physical[0, -1, 2] == UPPER[2]
    np.testing.assert_allclose(realized.physical[:, :, 2].sum(1), 6.25, atol=1.e-12)
    result = adapter.separation_squared(realized, 0, 1)
    assert result.item() == pytest.approx(admissible_distance(source, *realized.physical)**2)
    grad, = torch.autograd.grad(result, moves)
    assert not grad[:, 0].any() and grad[0, -1, 0] == 0.
    torch.testing.assert_close(grad[:, :, 2].sum(1), torch.zeros(2, dtype=moves.dtype))
    assert torch.autograd.gradcheck(lambda x: adapter.separation_squared(adapter.realize(x), 0, 1), moves)
