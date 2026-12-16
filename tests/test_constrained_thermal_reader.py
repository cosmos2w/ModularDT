"""Applied reader weights preserve native tiles, original IDs and field outputs."""

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import torch

from channelthermal.inverse.constrained_reader import _NativeReadCapture, _organization_evidence, save_organization
from honf_forward_core.content_hypergraph.query_chunks_v1 import slice_query_v1
from honf_forward_core.interaction_reused_member_routing.anchored import (
    AnchoredMemberRoutingCore,
    observe_applied_member_reads,
)
from honf_viz.organization_data import load_scene
from tests.anchored_fixtures import _base_config, _query, _scene


@torch.no_grad()
def test_actual_member_weights_on_requested_cells_across_tiles(tmp_path):
    model = AnchoredMemberRoutingCore(_base_config(), locator_mode="local_e_cover", query_tile_size=2).eval()
    scene = _scene()
    scene = replace(
        scene,
        **{field.name: value[:1] for field in fields(scene) if torch.is_tensor(value := getattr(scene, field.name))},
    )
    query = _query()
    query = replace(
        query,
        coordinates=query.coordinates[:1],
        query_mask=query.query_mask[:1],
        query_ids=torch.tensor([[17, 2, 5, 8]]),
        anchor_indices=torch.tensor([[[0, 1], [0, 1], [1, 2], [1, 2]]]),
        anchor_weights=torch.tensor([[[0.3, 0.7], [0.5, 0.5], [0.1, 0.9], [0.4, 0.6]]]),
    )
    public_order = [3, 0, 2]
    domain = {"nx": 8, "ny": 4, "lx": 2, "ly": 1, "module_radius": 0.1}
    compiler = SimpleNamespace(
        domain=domain,
        cell_indices=query.query_ids[0, public_order].numpy(),
        positions=query.coordinates[0, public_order].numpy(),
    )
    capture = _NativeReadCapture(compiler, organization=True)
    prepared = model.prepare(scene)
    ordinary = model.decode(prepared, query)
    with observe_applied_member_reads(capture):
        observed = model.decode(prepared, query)
    torch.testing.assert_close(ordinary.joint_fields, observed.joint_fields, rtol=0, atol=0)
    assert ordinary.work_counts == observed.work_counts

    traces = [
        model.decode(prepared, slice_query_v1(query, start, start + 2), return_trace=True).trace for start in (0, 2)
    ]
    assert capture.tiles == 2
    readout = capture.readout([[True], [False], [True]])
    assert readout["module_ids"].tolist() == [27, 34, 58]
    assert readout["environment_ids"].tolist() == [110, 114, 121, 130]
    assert readout["available"].tolist() == [True, False, True]
    for role, column in (("M", "module_coefficients"), ("E", "environment_coefficients")):
        expected = torch.cat([trace[f"member_weights_{role}"][0] for trace in traces])[public_order].numpy()
        np.testing.assert_array_equal(readout[column], expected)
    np.testing.assert_allclose(readout["shares"].sum(-1), 1)
    np.testing.assert_allclose(readout["strength"], readout["module_coefficients"].sum(-1), rtol=1e-6)
    np.testing.assert_allclose(readout["environment_strength"], readout["environment_coefficients"].sum(-1), rtol=1e-6)

    evidence = _organization_evidence(capture.prepared, domain, {"case": "constrained_reader_fixture"})
    path = tmp_path / "candidate.npz"
    save_organization(evidence, path)
    exported = load_scene("candidate", path, directory_key="C_full")
    assert exported.m_ids == ("M27", "M34", "M58")
    assert exported.e_ids == ("E110", "E114", "E121", "E130")
    assert set(exported.gates) == {"mm", "em", "ee", "me"}
    for column, stage in exported.gates.items():
        np.testing.assert_array_equal(stage, prepared.final_applied_context_stages[column]["incidence"][0].numpy())
    native_row = prepared.e_access_directory.full.row(0, 2)
    assert np.count_nonzero(exported.C[2]) == len(native_row.member_index)
    np.testing.assert_array_equal(exported.C[2, native_row.member_index.numpy()], native_row.access_weight.numpy())


def test_semantically_empty_read_has_no_prior():
    compiler = SimpleNamespace(domain={"nx": 2, "ny": 2}, cell_indices=np.array([2]), positions=np.array([[1.0, 0.0]]))
    capture = _NativeReadCapture(compiler, organization=False)
    query = SimpleNamespace(
        batch_size=1,
        query_ids=torch.tensor([[2]]),
        query_mask=torch.tensor([[True]]),
        coordinates=torch.tensor([[[1.0, 0.0]]]),
    )
    scene = SimpleNamespace(module_ids=torch.tensor([[88]]), environment_ids=torch.tensor([[39]]))
    capture(SimpleNamespace(scene=scene), query, torch.tensor([1]), torch.tensor([0.3]))
    readout = capture.readout([[True]])
    assert not readout["available"].any()
    assert not readout["strength"].any()
    assert not readout["shares"].any()
    np.testing.assert_allclose(readout["environment_strength"], 0.3)
