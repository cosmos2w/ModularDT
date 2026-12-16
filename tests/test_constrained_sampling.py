"""Physical increments, returned samples and fixed-coordinate behavior."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from channelthermal.inverse.constrained_geometry import DiskProtection, disk_region
from channelthermal.inverse.local_assembly import ThermalLocalRequest, ThermalLocalScales, thermal_geometry
from honf_inverse_core.assembly.constrained_sampling import AffineRegion, integrate
from honf_inverse_core.assembly.local_types import LocalInitial, LocalPublic, LocalSpec


def test_projection_on_nonthermal_fixed_budget_with_inactive_variable():
    region = AffineRegion(
        np.zeros(2), np.array([5.0, 100.0]), np.array([[-1.0, 0.0, -1.0, 0.0]]), np.array([1.0]), ("mass",), 0.0
    )
    state = np.array([[1.0, 2.0], [2.0, 5.0]])
    free = np.array([[False, True], [True, True]])
    delta = region.project(state, state + 20, free)
    np.testing.assert_allclose(delta, [[0.0, 20.0], [1.0, 20.0]], atol=1e-7)


def test_coupled_disk_projection_preserves_near_contact_and_pins():
    state = np.array([[2.0, 2.0, 1.25], [3.10003, 2.0, 1.25]])
    free = np.ones_like(state, dtype=bool)
    free[0, 0] = False
    region = disk_region(state, (2.0, 3.0))
    proposed = state + np.array([[0.0, 0.0, 2.0], [-1.0, 0.0, 2.0]])
    accepted = state + region.project(state, proposed, free)
    assert not thermal_geometry(accepted, 2)[1]
    assert accepted[0, 0] == state[0, 0]
    assert accepted[1, 0] == pytest.approx(3.10001)
    assert accepted[:, 2].sum() == pytest.approx(2.99999)


def test_integrator_rechecks_decoded_state_and_counts_failed_attempt(monkeypatch):
    request = ThermalLocalRequest(2, 90, ())
    protect = DiskProtection(request)
    x = torch.tensor(
        ThermalLocalScales.encode_members(np.array([[2.0, 2.0, 1.25], [3.10003, 2.0, 1.25]])), dtype=torch.float32
    )[None]
    x = torch.cat((x, torch.zeros(1, 1, 3)), 1)
    active = torch.tensor([[True, True, False]])
    free = active[..., None].expand_as(x).clone()
    free[0, 0, 0] = False
    public = LocalPublic(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, dtype=torch.bool),
        torch.zeros(1, 1, 2),
        torch.ones(1, 1),
        torch.ones(1, 1, 1, dtype=torch.bool),
        torch.full((1, 1, 1), 3.0),
        torch.zeros(1, 3, dtype=torch.long),
        active,
        x,
        free,
        torch.zeros(1, 0),
    )

    class ConstantVelocity:
        spec = LocalSpec(2, 3, 1, 1, 1, 0)

        def __call__(self, public, members, fields, time, **kwargs):
            velocity = torch.zeros_like(members)
            velocity[..., 0] = -1.0
            velocity[..., 2] = 3.0
            return SimpleNamespace(member_velocity=velocity, field_velocity=torch.ones_like(fields))

    initial = LocalInitial(x, torch.zeros(1, 1, 1))
    result = integrate(ConstantVelocity(), public, initial, protect=protect)
    assert not result.failure and len(result.steps) == 8
    assert result.fields.item() == 3 and result.members[0, 0, 0] == x[0, 0, 0]
    assert not result.members[0, 2].any()
    assert not thermal_geometry(ThermalLocalScales.decode_members(result.members[0, :2]).numpy(), 2)[1]

    monkeypatch.setattr(AffineRegion, "project", lambda self, start, raw, free: raw - start)
    failed = integrate(ConstantVelocity(), public, initial, protect=protect)
    assert failed.failure and len(failed.steps) == 1 and failed.steps[0]["solve"]
    assert torch.equal(failed.members, x)
