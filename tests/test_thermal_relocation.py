"""Relocation limits and independent material-coordinate verification."""

import numpy as np
import pytest

from channelthermal.inverse.assembly_bank import DOMAIN
from channelthermal.inverse.finite_request import interior_summary
from channelthermal.inverse.frozen_design import FrozenThermalReader, ThermalChart
from channelthermal.inverse.material_observation import bind_material_temperature, interior_temperatures
from channelthermal.inverse.spatial_verification import material_reference
from honf_inverse_core.assembly.field_feedback_goals import FieldSupportUnavailable


def case():
    return dict(members=[[2., 2., 1.4], [5., 2., 1.2], [8., 3., 1.8], [6., 4., 1.1]],
                member_ids=["second", "first", "third", "fixed"], reynolds=70.,
                locked_axes=[[False, False, True]] * 3 + [[True] * 3], locked_survival=[True] * 4,
                allowed_counts=[4], power_bounds=[5.5, 5.5], power_mode="fixed")


def fixture(members, scale):
    x, y = np.meshgrid((np.arange(128 * scale) + .5) * .09375 / scale,
                       (np.arange(64 * scale) + .5) * .09375 / scale)
    ids = np.full(x.shape, -1)
    for i, (cx, cy, _) in enumerate(members):
        ids[np.hypot(x - cx, y - cy) <= .45] = i
    fields = np.zeros((*x.shape, 5))
    fields[:, :, 0] = x
    fields[:, :, 4] = 2 * x - 3 * y + 5
    return fields, ids


def test_root_relative_relocation_is_exact_and_preserves_individual_powers():
    chart = ThermalChart(case())
    delta = np.zeros((4, 2))
    delta[0] = [.6, .8]
    delta[1] = [.5, 0.]
    layout = chart.relocate(delta)
    np.testing.assert_allclose(layout[:, :2] - chart.root[:, :2], .9 * delta)
    np.testing.assert_array_equal(layout[:, 2], chart.root[:, 2])
    delta[0, 0] += 1.e-4
    assert chart.relocate(delta) is None
    delta[0, 0] = .6
    delta[2, 0] = .001
    assert chart.relocate(delta) is None
    delta[:] = 0.
    delta[3, 0] = .01
    assert chart.relocate(delta) is None
    changed = chart.root.copy()
    changed[:2, 2] += [.1, -.1]
    assert "locked_axis" in chart.failures(changed)


@pytest.mark.parametrize("scale", [1, 2])
def test_two_disks_and_same_outlet_slab_at_either_resolution(scale):
    members = np.asarray(case()["members"])
    fields, ids = fixture(members, scale)
    reference = material_reference(fields, ids, members, [1, 0])
    np.testing.assert_allclose(reference["values"], [9., 3., 6 * (12. - .09375 / 2.)])
    np.testing.assert_allclose(reference["source_by_module"],
                               np.bincount(ids[ids >= 0]) * (.09375 / scale)**2 * members[:, 2])
    assert reference["points_per_disk"] == 1528
    np.testing.assert_allclose(reference["plane"], reference["regions"], atol=1.e-12)
    assert np.max(abs(reference["regions"][:, 2] - reference["regions"][:, 3])) < 1.e-12
    invalid = ids.copy()
    invalid[ids == 0] = 1
    with pytest.raises(ValueError, match="identity"):
        material_reference(fields, invalid, members, [1, 0])


def test_inside_radius_and_query_pullback_follows_the_named_solid():
    members = np.asarray(case()["members"])
    fields, ids = fixture(members, 1)
    names = ["first", "second"]
    obs = bind_material_temperature(fields.reshape(-1, 5), members, case()["member_ids"],
                                    domain=DOMAIN, scenario=70., requested_members=names)
    local, values, weights = interior_temperatures(obs, names, domain=DOMAIN)
    assert local.shape == (1528, 2)
    assert np.linalg.norm(.45 * local, axis=-1).max() <= .315
    summary = interior_summary(local, values)
    for k, original in enumerate([1, 0]):
        assert {ids.ravel()[index] for index in weights[k]} == {original}
        applied = sum(fields.reshape(-1, 5)[i, 4] * w for i, w in weights[k].items())
        assert applied == pytest.approx(summary["mean"][k])
    with pytest.raises(ValueError, match="IDs"):
        interior_temperatures(obs, names[::-1], domain=DOMAIN)
    with pytest.raises(FieldSupportUnavailable, match="solid"):
        interior_temperatures(obs, names, domain=DOMAIN, radius_fraction=1.)


def test_one_native_call_for_two_material_receivers(monkeypatch, tmp_path):
    from types import SimpleNamespace

    source = case()
    members = np.asarray(source["members"])
    fields, ids = fixture(members, 1)
    reader = FrozenThermalReader(__file__, device="cpu", ledger=tmp_path / "reads.jsonl", quota=1)
    seen = []

    def read_batch(layouts, controls, *, member_ids, case_keys, organization, native_grid):
        assert len(layouts) == 1 and controls == [70.] and native_grid and not organization
        seen.extend(case_keys)
        return [SimpleNamespace(members=members, member_ids=tuple(member_ids[0]), fields=fields.reshape(-1, 5),
                                valid=np.broadcast_to(ids.reshape(-1, 1) == -1, (8192, 5)))]

    monkeypatch.setattr(reader.native, "read_batch", read_batch)
    selected = ["second", "first"]
    material, = reader.materials(source, [members], selected, key="fixed_thermal")
    assert seen == ["fixed_thermal:0"]
    assert material.field.valid[127::128, 0][:64].all()
    _, temperatures, _ = interior_temperatures(material, selected, domain=DOMAIN)
    np.testing.assert_allclose(temperatures.mean(1), [3., 9.])


def test_cooling_priority_changes_only_the_requested_rows():
    from channelthermal.inverse.relocation import cooling_request

    initial, edited = [3., 9., 2.], [2., 9.25, 2.09]
    assert cooling_request(0).assess(initial, edited).metrics()["passed"]
    assert not cooling_request(1).assess(initial, edited).metrics()["passed"]
    assert cooling_request(0).assess(initial, [2., 9., 2.1]).metrics()["margin"] < 0.
