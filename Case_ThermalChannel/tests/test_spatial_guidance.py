"""The guided generator must respect original permissions and keep every draw."""

from types import SimpleNamespace

import numpy as np
import torch

from channelthermal.inverse.inventory_encoding import SLOTS
from channelthermal.inverse.spatial_conditions import compile_condition, linear_row
from channelthermal.inverse.spatial_guidance import SpatialGuidance
from channelthermal.inverse.spatial_service import _Packet
from honf_inverse_core.assembly.spatial_response import EditPotential


def test_guidance_respects_locks_and_preserves_autonomous_noise_under_inference_mode():
    torch.manual_seed(3)
    guide = SpatialGuidance(None, "cpu")
    guide.model = EditPotential(2, 1, 1, 4).requires_grad_(False)
    guide.scale = torch.ones(4)
    members = [[2.3, 1.5, 1.1], [6.4, 4.1, 1.3], [8.2, 2.3, 1.4]]
    source = dict(members=members, power_bounds=(3., 4.5), power_mode="bounded", reynolds=90.)
    field = SimpleNamespace(fields=np.zeros((8192, 5)))
    snapshot = SimpleNamespace(source=source, observation=SimpleNamespace(field=field))
    packet = _Packet(compile_condition([linear_row([2100, 2101], 4, low=.5, high=1.5)]))
    final = np.arange(SLOTS)[None] < 3
    active = np.broadcast_to(final[:, :, None], (1, SLOTS, 3)).copy()
    active[0, 0] = False
    active[0, 1, 0] = False
    proposed = np.zeros((1, SLOTS, 3))
    proposed[0, :3] = np.asarray(members) + .2
    with torch.inference_mode():
        uniform = torch.rand(1, SLOTS)
        output, chosen, trace = guide(snapshot, packet, final, active, proposed, uniform, True)
        repeat = guide(snapshot, packet, final, active, proposed, uniform, False)
    assert np.array_equal(output, repeat[0]) and np.array_equal(chosen, repeat[1])
    assert not (chosen & ~active).any()
    assert np.array_equal(output[0, 0], members[0]) and output[0, 1, 0] == members[1][0]
    assert 3. <= output[0, :3, 2].sum() <= 4.5
    assert trace[0]["response_path"].shape == (9, SLOTS, 3)
    assert np.isfinite(trace[0]["response_residuals"]).all()
