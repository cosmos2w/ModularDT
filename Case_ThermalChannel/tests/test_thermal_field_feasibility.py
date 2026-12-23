"""The terminal geometry loss uses the same projection and validator as inference."""

import numpy as np
import torch

from honf_inverse_core.assembly.field_encoding import FieldRequest
from honf_inverse_core.assembly.spatial_conditions import SpatialCondition

from channelthermal.inverse.field_feasibility import ThermalFieldFeasibility
from channelthermal.inverse.field_flow import ThermalFieldBinding
from channelthermal.inverse.inventory_encoding import SLOTS
from channelthermal.inverse.inventory_geometry import LOWER, MIN_CENTER_DISTANCE, REQUIRED_FLUID_DISTANCE
from channelthermal.inverse.joint_chart import chart
from channelthermal.inverse.spatial_conditions import XY


def _chart(*, locked=False, fixed=False):
    members = np.array([[LOWER[0] + 2, 2.4, 1.2], [LOWER[0] + .1, 1.65, 1.2], [8., 4.5, 1.2]])
    source = dict(members=members, allowed_counts=[3], locked_survival=np.ones(3, bool),
                  locked_axes=np.array([[locked, locked, False], [True, True, False], [True, True, True]]),
                  power_mode="fixed" if fixed else "bounded",
                  power_bounds=[3.6, 3.6] if fixed else [3.2, 3.8],
                  member_ids=["free_member", "locked_neighbor", "locked_distant"], reynolds=70.)
    final = np.arange(SLOTS) < len(members)
    active = np.zeros((SLOTS, 3), bool)
    active[final] = ~source["locked_axes"]
    scales = np.broadcast_to([1.2, 1.4, .6], (SLOTS, 3))
    reference, projector = chart(source, final, active, scales)
    return ThermalFieldBinding(source, None, reference[final], projector[:9, :9], scales[final],
                               scales, final, active)


def _loss(adapter, motions, requests):
    result = adapter(motions, requests)
    return result.residuals.masked_fill(~result.free, 0.).clamp_min(0).square().sum() / result.free.sum().clamp_min(1)


def test_terminal_constraints_match_the_native_projection_and_analytic_gradient():
    binding = _chart()
    protected = np.argmin(np.linalg.norm(XY - [LOWER[0] + .1, 2.25], axis=1))
    unreachable = np.argmin(np.linalg.norm(XY - [0.1, 0.1], axis=1))
    request = FieldRequest(SpatialCondition((), (int(protected), int(unreachable))))
    adapter = ThermalFieldFeasibility(lambda *_: (binding, request))
    # x and heat are over bounds before decoding. The clipped x still has an
    # independently movable y that can improve both remaining clearances.
    motion = torch.tensor([[[-3., 0., 7.], [9., 0., 0.], [0., 9., 0.]]], dtype=torch.float64, requires_grad=True)
    identity = ((12, 25),)
    actual = adapter(motion, identity)
    initial = binding.decode(request, motion[0].detach().numpy())
    assert not initial["legal"]
    assert set(initial["failures"]) == {"disk_clearance", "required_fluid"}
    assert actual.legal == 0
    assert actual.totals["feasibility_required_site_failures"] == 1
    assert actual.totals["feasibility_overlap_failures"] == 1
    assert actual.totals["feasibility_preclip_bound_sq_sum"] > 0
    assert actual.totals["feasibility_preclip_power_sq_sum"] > 0
    np.testing.assert_array_equal(actual.free.numpy(), [[True, True, False, True, False, False]])
    positions = np.asarray(initial["members"])[:, :2]
    expected_pair = 1 - np.linalg.norm(positions[0] - positions[1]) / MIN_CENTER_DISTANCE
    expected_site = 1 - np.linalg.norm(positions[0] - XY[protected]) / REQUIRED_FLUID_DISTANCE
    np.testing.assert_allclose(actual.residuals.detach().numpy()[0, [0, 3]], [expected_pair, expected_site], rtol=0, atol=1e-15)

    analytic, = torch.autograd.grad(_loss(adapter, motion, identity), motion)
    assert analytic[0, 0, 1] < 0
    assert torch.count_nonzero(analytic) == 1
    shift = torch.zeros_like(motion)
    shift[0, 0, 1] = 1e-5
    numeric = (_loss(adapter, motion + shift, identity) - _loss(adapter, motion - shift, identity)) / 2e-5
    torch.testing.assert_close(analytic[0, 0, 1], numeric)
    clear = adapter(torch.zeros_like(motion), identity)
    assert clear.legal == 1
    assert not clear.residuals[clear.free].clamp_min(0.).any()


def test_padding_fixed_power_and_immutable_groups_keep_exact_legality_separate():
    binding = _chart(locked=True, fixed=True)
    blocked = int(np.argmin(np.linalg.norm(XY - binding.reference[1, :2], axis=1)))
    request = FieldRequest(SpatialCondition((), (blocked,)))
    adapter = ThermalFieldFeasibility(lambda *_: (binding, request))
    motion = torch.tensor([[[5., 8., 6.], [0., 1., 9.], [4., -9., 10.], [50., 50., 50.]]], requires_grad=True)
    identity = ((7, 10),)
    initial = binding.decode(request, motion[0, :3].detach().numpy())
    assert initial["failures"] == ["required_fluid"]
    assert np.isclose(initial["power_total"], 3.6, atol=1e-8, rtol=0)
    actual = adapter(motion, identity)
    assert not actual.free.any()
    assert actual.legal == 0
    assert actual.totals["feasibility_required_site_failures"] == 1
    assert _loss(adapter, motion, identity).item() == 0
    torch.testing.assert_close(torch.autograd.grad(_loss(adapter, motion, identity), motion)[0], torch.zeros_like(motion))
