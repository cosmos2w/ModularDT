"""Synthetic examples check private-label isolation, weight reduction and exact noise pairing."""

from dataclasses import replace

import numpy as np
import torch

from honf_inverse_core.assembly.field_bank_sampling import FlowExample, PairedExample, FieldVisit
from honf_inverse_core.assembly.field_encoding import (
    GEOMETRY, FieldObservation, FieldRequest, FieldScene, prepare_field_scene,
)
from honf_inverse_core.assembly.field_flow import FieldFlow
from honf_inverse_core.assembly.field_objective import field_edit_objective
from honf_inverse_core.assembly.field_visits import pack_visits, visit_noise
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def _fixture():
    positions = np.arange(6).reshape(3, 2).astype(float)
    obs = FieldObservation(np.ones((3, 1)), np.ones((3, 1), bool), positions, np.array([1., 2., 2.]))
    scene = FieldScene(obs, positions, positions, np.ones((3, 2), bool), np.ones(2), np.eye(6), positions)
    prepared = prepare_field_scene(scene, GEOMETRY)
    row = SpatialRow((SpatialTerm(0, (0,), 1.),), "velocity", 1., .5, 1.5)
    packets = [prepared.pack(FieldRequest(compile_rows([r]))) for r in (row, replace(row, low=-1.5, high=-.5))]
    action = np.arange(6).reshape(3, 2) / 5
    flow = FlowExample(0, 0, "first", action, .5, .7, True)
    paired = PairedExample((0, 1), (0, 1), ("first", "second"), np.stack([action, -action]),
                           np.array([[.7, .3], [.1, .9]]), .5, True, False)
    return packets, flow, paired


def test_private_labels_cannot_change_flow_inputs_or_noise():
    packets, flow, pair = _fixture()
    noise, times = visit_noise(2, 100, 4, 3, 2)

    def batch(item, comparison):
        visit = FieldVisit((item,), (comparison,), {})
        return pack_visits([(2, visit)], lambda _, key: packets[key], noise, times, device="cpu")

    original, paired = batch(flow, pair)
    altered, changed = batch(replace(flow, action=-flow.action, answer_id="hidden"),
                             replace(pair, probabilities=pair.probabilities[::-1]))
    for first, second in ((original, altered), (paired, changed)):
        for key, tensor in first.conditions.items():
            if key == "edge_map":
                torch.testing.assert_close(tensor.to_dense(), second.conditions[key].to_dense(), rtol=0, atol=0)
            else:
                torch.testing.assert_close(tensor, second.conditions[key], rtol=0, atol=0)
        assert torch.equal(first.noise, second.noise)
    assert not torch.equal(paired.noise[0, 0], paired.noise[0, 1])
    assert not torch.equal(original.target, altered.target)
    assert not torch.equal(paired.probabilities, changed.probabilities)
    model = FieldFlow.from_conditions(original.conditions)
    loss = field_edit_objective(model, original, paired, sources=1)
    full, double = batch(replace(flow, weight=1.), replace(pair, weight=1.))
    baseline = field_edit_objective(model, full, double, sources=1)
    torch.testing.assert_close(loss.total, .5 * baseline.total)
    assert loss.measured_flow == loss.measured_pair == 0
    loss.total.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
