"""The paired site observer and the independent CFD reader share physical IDs only."""

from dataclasses import replace

import numpy as np
import pytest

from windfarm.data import NativeCase
from windfarm.geometry import environment_representation, global_geometry_features, module_geometry, support_geometry
from windfarm.inverse.site_design import WINDS, WindSite, choose_receivers, inflow_boxes, rotation
from windfarm.inverse.site_reference import FRAME, SCHEMA, UNITS, measure_site, site_changes


def cases():
    support = support_geometry([-1600, 2400], [-1520, 1520], [0, 500])
    xy = np.array([[5., 0.], [5., 4.], [0., 0.], [0., 4.], [-5., 0.]])
    for i, angle in enumerate(WINDS):
        centers, present, features = module_geometry(xy @ rotation(angle), len(xy))
        yield NativeCase(i, f"site_{angle}", "site", 0, angle, len(xy), None, support,
                         environment_representation(support), centers, present, features,
                         global_geometry_features(support, angle, len(xy)))


def test_shared_physical_site_uses_all_winds_and_locks_receivers():
    frames = list(cases())
    site = WindSite(None, frames, [0, 1])
    stats = choose_receivers(site.origins)
    assert stats["eligible_pairs"] and stats["exposure"] > 0
    delta = np.zeros((5, 2))
    delta[2:4, 1] = (.75, -.5)
    assert site.legal(delta)
    for wind, origin, edited in zip(WINDS, site.origins, site.coordinates(delta), strict=True):
        np.testing.assert_allclose((edited - origin) @ rotation(wind).T, delta, atol=1.e-14)
        np.testing.assert_array_equal(edited[:2], origin[:2])
    for member in (0, 1, 4):
        changed = delta.copy()
        changed[member, 0] = .01
        assert not site.legal(changed)
    delta[2:4, 1] = (1, -1)
    assert not site.legal(delta)  # 2D center spacing
    delta[2:4, 1] = (1.01, 0)
    assert not site.legal(delta)
    with pytest.raises(ValueError, match="three ordered"):
        WindSite(None, frames[:-1], [0, 1])
    frames[2] = replace(frames[2], module_centers=frames[2].module_centers[::-1])
    with pytest.raises(ValueError, match="order"):
        WindSite(None, frames, [0, 1])


def fixture():
    case = next(cases())
    centers = case.module_centers.astype(float)
    boxes, _ = inflow_boxes(centers[:2])
    params = dict(schema=SCHEMA, job="site_root", source_case=case.case, direction_deg=270,
                  D_m=80, hub_height_m=70, reference_wind_mps=9, member_ids=np.arange(5))
    job = dict(params, original_site_xyz_270_D=centers, receiver_ids_target_then_guard=[0, 1],
               proposed_inflow_boxes_xyz_D=boxes, nominal_all_xyz_wind_D=centers,
               displacements_in_270_axes_D=[], legacy_parity_boxes_xyz_D=None)
    data = dict(params, frame=FRAME, units=UNITS, centers_D=centers, run_id="root",
                mesh_id="source mesh", solver_id="source solver")
    axes = []
    for name, limits in zip("xyz", [(0, 800), (-160, 480), (0, 300)], strict=True):
        edges = np.linspace(*limits, 31)
        data[f"{name}_faces_m"] = edges
        data[f"{name}_m"] = .5 * (edges[1:] + edges[:-1])
        axes.append(data[f"{name}_m"])
    z, y, x = np.meshgrid(*reversed(axes), indexing="ij")
    data.update(velocity_mps=np.stack((5. + .001 * x + .002 * y + .003 * z, x, y), axis=-1),
                valid=np.ones(x.shape, bool))
    return job, data


def test_independent_extraction_distinguishes_affine_and_cell_integrals():
    job, data = fixture()
    results = measure_site(data, job)["measurements"]
    for method in ("quadrature", "trilinear"):
        np.testing.assert_allclose(results[method]["inflow"], [5.53, 6.17], atol=1.e-7)
    np.testing.assert_allclose(results["faces"]["quarters"], results["midpoint"]["quarters"])
    data["centers_D"] = data["centers_D"] + 9.e-7
    assert measure_site(data, job)["max_coordinate_error_D"] < 1.e-6


@pytest.mark.parametrize("key,value", [
    ("job", "site_repeat"), ("source_case", "other"), ("units", "m/s"), ("direction_deg", 300),
    ("frame", "site"), ("schema", "legacy"), ("member_ids", np.arange(4, -1, -1)),
    ("D_m", 70), ("x_m", [0., 1.]), ("z_faces_m", [0., 1.]), ("valid", np.zeros((30, 30, 30), bool)),
    ("centers_D", np.zeros((5, 3))), ("velocity_mps", np.zeros((30, 30, 30, 2))),
])
def test_mismatched_cfd_exports_are_rejected(key, value):
    job, data = fixture()
    with pytest.raises(ValueError):
        measure_site(dict(data, **{key: value}), job)


def test_old_job_list_and_incomplete_wind_set_are_rejected():
    _, data = fixture()
    with pytest.raises(ValueError, match="version"):
        measure_site(data, {"jobs": {}})
    with pytest.raises(ValueError, match="complete"):
        site_changes([], [])


def test_site_changes_require_one_physical_edit_and_unedited_counterparts():
    job, data = fixture()
    sample = measure_site(data, job)
    roots = [dict(sample, direction_deg=wind, run_id=f"root{wind}", source_case=f"site{wind}") for wind in WINDS]
    edits = [dict(row, run_id=f"edit{row['direction_deg']}", displacements=[[2, 0, .5]]) for row in roots]
    np.testing.assert_array_equal(site_changes(roots, edits), np.zeros((2, 3)))
    for key, value in (("run_id", "root270"), ("solver_id", "other solver"),
                       ("receiver_ids", [1, 0]), ("original_site_xyz_270_D", np.zeros((5, 3))),
                       ("source_case", "another wind"), ("displacements", [[2, 0, -.5]])):
        with pytest.raises(ValueError):
            site_changes(roots, [edits[0], dict(edits[1], **{key: value}), edits[2]])
    with pytest.raises(ValueError, match="unedited"):
        site_changes([dict(row, displacements=[[3, 0, .1]]) for row in roots], edits)
    with pytest.raises(ValueError, match="same physical"):
        unrelated = dict(original_site_xyz_270_D=np.zeros((5, 3)))
        site_changes([dict(roots[0], **unrelated), *roots[1:]], [dict(edits[0], **unrelated), *edits[1:]])


def test_resolution_screen_checks_guard_in_every_wind_and_integration_method():
    from windfarm.inverse.site_reference import screened_decisions

    methods = ("faces", "midpoint", "trilinear", "quadrature")
    changes = {key: [[.07] * 3, [.01, .01, -.02]] for key in methods}
    epsilon = np.full((2, 3), .0065)
    result = screened_decisions(changes, epsilon)
    assert result["nominal"]["decisions"]["0.05"] == ["hit", "miss"]
    assert result["double"]["decisions"]["0.05"] == ["unresolved"] * 2
    np.testing.assert_allclose(result["nominal"]["joint_excess_allowance_mps"], 4 * epsilon)
    changes["quadrature"][1][0] = -.08
    assert screened_decisions(changes, epsilon)["nominal"]["decisions"]["0.05"][0] == "unresolved"
    assert not screened_decisions(changes, np.full((2, 3), .0125))["nominal"]["adequate"]


def test_inflow_request_protects_each_wind_even_at_high_average_gain():
    from windfarm.inverse.site_request import inflow_request

    zero = np.zeros(6)
    assert inflow_request(0).assess(zero, [.16, 0., 0., 0., 0., 0.]).metrics()["passed"]
    assert not inflow_request(1).assess(zero, [.16, 0., 0., 0., 0., 0.]).metrics()["passed"]
    for axis in range(6):
        gain = np.full(6, .2)
        gain[axis] = -.051
        assert inflow_request(0).assess(zero, gain).metrics()["margin"] < 0.
