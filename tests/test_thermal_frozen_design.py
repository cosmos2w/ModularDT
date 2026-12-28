"""Forward-only Thermal input, displacement and path contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse import transport_reader
from channelthermal.inverse.frozen_design import FrozenThermalReader, ThermalChart
from channelthermal.inverse.inventory_geometry import LOWER, UPPER
from channelthermal.inverse.spatial_reader import POSITIONS
from channelthermal.inverse.transport_reader import TransportReader
from honf_inverse_core.assembly.field_encoding import FieldPreference, FieldRequest
from honf_inverse_core.assembly.field_feedback_goals import evaluate_field_goal
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


def source():
    return dict(members=[[2., 2., 1.4], [6., 2., 1.2]], member_ids=["second", "first"],
                reynolds=40., locked_axes=[[False]*3]*2, locked_survival=[False, False],
                allowed_counts=[2], power_bounds=[2., 3.], power_mode="bounded")


def test_prescribed_dispatch_has_no_request_bank(monkeypatch, tmp_path):
    def forbidden(*args):
        raise AssertionError("A standalone read must not load fitted request metadata")

    monkeypatch.setattr(transport_reader, "RequestCompiler", forbidden)
    # Construct the physical binding only. Fake observations exercise dispatch separately.
    cells = np.array([8001, 25, 127])
    native = TransportReader.from_native_cells(__file__, cells, device="cpu")
    np.testing.assert_array_equal(native.compiler.positions, POSITIONS[cells])
    lookup, xy, corners, weights = native._capture_targets
    np.testing.assert_array_equal(xy[corners[:, 0]], POSITIONS[cells])
    np.testing.assert_array_equal(lookup[cells], corners[:, 0])
    assert (weights[:, 0] == 1).all()
    layout = source()
    config = native._design_config(np.asarray(layout["members"]), 40.)
    assert config["flow"] == dict(re=40., u_in=1.) and config["domain"]["module_radius"] == .45
    with pytest.raises(ValueError, match="Reynolds"):
        native._design_config(np.asarray(layout["members"]), 41.)
    reader = FrozenThermalReader(__file__, device="cpu", ledger=tmp_path/"issued.jsonl", quota=1)
    assert not hasattr(reader.native.compiler, "metadata")
    assert len(reader.native.compiler.cell_indices) == 8192


@pytest.mark.parametrize("cells", [[4, 4], [], [4.], [-1], [8192], [[4]], [True]])
def test_prescribed_stencil_requires_distinct_physical_indices(cells):
    with pytest.raises(ValueError, match="cell indices"):
        TransportReader.from_native_cells(__file__, cells, device="cpu")


def test_disjoint_preference_rows_are_not_fabricated(monkeypatch, tmp_path):
    reader = FrozenThermalReader(__file__, device="cpu", ledger=tmp_path/"issued.jsonl", quota=1)
    seen = []

    def observe(keys, layouts, controls, labels, rows):
        seen.append((keys, controls, labels, rows.tolist()))
        values = np.ones((1, len(rows), 5), np.float32)
        return SimpleNamespace(work={}, timing={}, fields=values, valid=np.ones_like(values, bool))

    monkeypatch.setattr(reader.query, "read", observe)
    scene = source()
    first, = reader.read(scene, [scene["members"]], [127, 7, 127], key="first")
    second, = reader.read(scene, [scene["members"]], [7], key="second")
    assert seen[0] == (["first:0"], [40.], [scene["member_ids"]], [7, 127])
    assert first.valid[127, 4] and not first.valid[125].any()
    assert not second.valid[127].any() and not second.values[127].any()
    hard = compile_rows([SpatialRow((SpatialTerm(7, (0,), 1.),), "velocity", 1., -.1, .1)])
    pref = FieldPreference((127,), 4, [1.], [1.], projection="full", mandatory=True)
    request = FieldRequest(hard, (pref,))
    assert evaluate_field_goal(request, first, first).available
    assert not evaluate_field_goal(request, first, second).available


def test_physical_projection_respects_locks_conservation_and_distance():
    scene = source()
    locked = dict(scene, locked_axes=[[True, True, False], [False]*3], power_mode="fixed",
                  power_bounds=[2.6, 2.6])
    chart = ThermalChart(locked)
    assert chart.linear is None
    np.testing.assert_allclose(chart.projector @ chart.projector, chart.projector, atol=1.e-15)
    assert np.linalg.matrix_rank(chart.projector) == 3
    assert np.array_equal(chart.realize(np.zeros(6)), chart.root)
    shifted = chart.realize([.5, 1., .15, .12, -.02, 0.])
    np.testing.assert_array_equal(shifted[0, :2], chart.root[0, :2])
    assert shifted[0, 2] > chart.root[0, 2] and shifted[1, 2] < chart.root[1, 2]
    assert shifted[:, 2].sum() == pytest.approx(2.6)
    assert not chart.failures(shifted)
    assert "locked_axis" in chart.failures(shifted[::-1])
    assert chart.distance(chart.root, chart.root[::-1]) > 0.
    assert ThermalChart(scene).distance(chart.root, chart.root[::-1]) == 0.
    np.testing.assert_allclose(chart.motion(shifted), chart.projector @ chart.motion(shifted), atol=1.e-14)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_resource_faces_and_site_clearance(sign):
    chart = ThermalChart(source())
    x = sign*np.array([0., 2., 2., 0., 2., 2.])
    layout = chart.realize(x)
    row, bounds = chart.linear
    face = int(sign > 0.)
    assert (row @ chart.motion(layout))[0] == pytest.approx(bounds[0, face])
    np.testing.assert_array_equal(layout[:, 1], [LOWER[1], UPPER[1]][face])
    # One inadmissible move cannot contaminate its legal sibling.
    contact = np.array([4./chart.scales[0, 0], 0., 0., 0., 0., 0.])
    assert chart.realize(contact) is None
    assert chart.realize(-contact) is not None
    target = int(np.linalg.norm(POSITIONS - [4., 2.], axis=1).argmin())
    restricted = ThermalChart(source(), sites=[target])
    assert chart.realize(contact/2) is not None
    assert restricted.realize(contact/2) is None


def test_mass_preserves_raw_weight_and_original_receiver_direction():
    paths = SimpleNamespace(field=SimpleNamespace(members=np.array(source()["members"])),
                            environment_positions=np.array([[2., 3.], [5., 2.]]),
                            indices=np.array([[127, 1, 0], [127, 1, 2], [124, 0, 1], [127, 0, 1]]),
                            coefficients=np.array([.8, .7, .4, .2]))
    mass, distance = FrozenThermalReader.mass(paths, {127: .25, 124: .75})
    np.testing.assert_allclose(mass, [[0., .35], [.20, 0.]])
    np.testing.assert_allclose(distance, [[1., np.sqrt(17.)], [3., 1.]])
