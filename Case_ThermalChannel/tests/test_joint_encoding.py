"""Joint row derivatives, projections and resource envelopes."""

from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.joint_coordinates import tangent
from honf_inverse_core.assembly.spatial_response import EditPotential
from channelthermal.inverse.joint_chart import chart, project
from channelthermal.inverse.joint_encoding import JointEncoder
from channelthermal.inverse.inventory_encoding import SLOTS
from channelthermal.inverse.spatial_conditions import compile_condition, legacy_functional, linear_row
from channelthermal.inverse.spatial_population import policy_source
from channelthermal.inverse.spatial_response_fit import DIMENSIONS
from test_spatial_encoding import NORMALIZATION, _snapshot


def test_free_chart_unequal_scaling_and_rank():
    active = np.array([[True, False], [True, True]])
    scales = np.array([[1., 2.], [3., 4.]])
    equations = np.array([[1., 1., 1., 0.], [2., 2., 2., 0.]])
    projection = tangent(active, scales, equations)
    np.testing.assert_allclose(equations * scales.ravel() @ projection, 0, atol=1e-14)
    np.testing.assert_allclose(projection @ projection, projection, atol=1e-14)
    assert np.linalg.matrix_rank(projection) == 2
    np.testing.assert_array_equal(tangent(active, scales), np.diag(active.ravel()))


@pytest.mark.parametrize("free", [0, 1, 2, 3])
def test_conservation_locked_and_saturated(free):
    source = policy_source(_snapshot().source, "fixed")
    final = np.arange(SLOTS) < 3
    active = np.zeros((SLOTS, 3), bool)
    active[:free, 2] = True
    scales = np.arange(1, 1 + active.size).reshape(active.shape)
    ref, projector = chart(source, final, active, scales)
    assert np.isclose(projector.trace(), max(0, free - 1))
    rng = np.random.default_rng(263)
    for _ in range(8):
        step = scales * (projector @ rng.normal(size=active.size)).reshape(active.shape)
        assert abs(step[:, 2].sum()) < 1e-10
        result = project(source, final, active, ref + step)
        np.testing.assert_array_equal(result[~active], ref[~active])
        assert abs(result[final, 2].sum() - 3.9) < 1e-8
        assert np.all((result[final, 2] >= .5) & (result[final, 2] <= 2.))


def test_birth_and_deletion_capacity():
    snapshot = _snapshot()
    source = policy_source(snapshot.source, "fixed")
    final = np.arange(SLOTS) < 3
    final[-1] = True
    with pytest.raises(ValueError, match="Infeasible"):
        chart(source, final, np.repeat(final[:, None], 3, 1), np.ones(3))
    for power, added in ((1.4, True), (1., False)):
        members = snapshot.source["members"].copy()
        members[:, 2] = power
        current = policy_source({**source, "members": members}, "fixed")
        final[-1], final[2] = added, added
        ref, _ = chart(current, final, np.repeat(final[:, None], 3, 1), np.ones(3))
        assert abs(ref[final, 2].sum() - 3 * power) < 1e-8
        assert (ref[final, 2] >= .5).all()


def test_frozen_differentiation_and_abatement():
    torch.manual_seed(21)
    model = EditPotential(**DIMENSIONS).eval().requires_grad_(False)
    guidance = SimpleNamespace(device="cpu", model=model, scale=torch.tensor([2., 3., 4., 10.]))
    snapshot = _snapshot()
    encoder = JointEncoder(snapshot, NORMALIZATION, "Routed_Ordered_Flow", guidance)
    row = linear_row((3015, 3016), 4, low=1., high=2.)
    guard = replace(legacy_functional("transport"), low=-1., high=1., role="guard")
    request = compile_condition([row, guard])
    with torch.inference_mode():
        packed = encoder.pack(request)
        response = encoder.response(request)
        mask = torch.arange(SLOTS)[None] < 3
        x = torch.zeros(1, SLOTS, 3)
        x[0, :3] = torch.as_tensor(snapshot.source["members"])
        h, jac = response.evaluate(x, mask)
        delta = torch.zeros_like(x)
        delta[0, 1, 2] = .01
        plus = response.evaluate(x + delta, mask)[0]
        minus = response.evaluate(x - delta, mask)[0]
    torch.testing.assert_close(h, torch.zeros_like(h), atol=1e-6, rtol=0.)
    np.testing.assert_allclose(packed["jacobian"], jac[0].numpy(), rtol=2e-4, atol=2e-6)
    torch.testing.assert_close((plus - minus) / .02, jac[:, :, 1, 2], atol=1e-4, rtol=.03)
    assert np.linalg.norm(packed["jacobian"][packed["residual"] == 0]) > 0
    opposed = compile_condition([replace(row, low=-2., high=-1.), guard])
    np.testing.assert_array_equal(packed["residual"], -encoder.pack(opposed)["residual"])
    first = encoder.pack(request, ignore_intervals=True)
    second = encoder.pack(opposed, ignore_intervals=True)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
