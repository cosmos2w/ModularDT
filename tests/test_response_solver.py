from channelthermal.inverse.response_motion_terms import response_outcome

"""Numerical qualification of finite response motions on public Thermal geometry."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from channelthermal.inverse.assembly_bank import FIELD_CHANNELS
from channelthermal.inverse.local_assembly import (
    AXIS_LENGTHS,
    DOMAIN,
    QUERY_IDS,
    ThermalLocalCompiler,
    ThermalLocalRequest,
    ThermalLocalScales,
    ThermalSupport,
    ThermalTerm,
)
from channelthermal.inverse.response_menu import rank_menu
from channelthermal.inverse.response_motion import (
    EIGHT_QUERY_COVARIANCE,
    EIGHT_QUERY_STABILITY,
    PUBLIC_QUERY_COVARIANCE,
    auxiliary_outcome,
    compile_response_terms,
    fit_response_covariance,
    persistent_mode,
    response_opportunity,
    response_step,
)
from channelthermal.inverse.transport_geometry import MEMBER_RANGE, SENSOR_DISTANCE, TransportGeometry
from channelthermal.inverse.transport_observations import ThermalObservations

from honf_inverse_core.assembly.response_covariance import ChangeCovariance, fit_change_covariance, lift_change
from honf_inverse_core.assembly.response_solver import (
    MOVEMENT_PENALTY,
    MotionRegion,
    OperationBands,
    mode_motion,
    nearest_joint_increment,
    primary_motion,
)

PRESSURE = FIELD_CHANNELS.index("p")
TEMPERATURE = FIELD_CHANNELS.index("temperature")


@pytest.fixture
def observations(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    iy = 20
    queries = [
        {
            "query_id": query,
            "ix": ix,
            "iy": iy,
            "xy": ((np.array([ix, iy]) + 0.5) * np.array(AXIS_LENGTHS) / [DOMAIN["nx"], DOMAIN["ny"]]).tolist(),
        }
        for query, ix in zip(QUERY_IDS, range(34, 66), strict=True)
    ]
    (dataset / "public_queries.json").write_text(json.dumps({"queries": queries}), encoding="utf-8")
    (dataset / "kpi_requests.json").write_text(
        json.dumps({"rectangles": {}, "grid_cells_by_support": {}, "minimum_requested_rectangle_fluid_fraction": 0.8}),
        encoding="utf-8",
    )
    compiler = ThermalLocalCompiler(tmp_path, ThermalLocalScales((0.0,) * 5, (1.0,) * 5))
    return ThermalObservations(
        compiler, {"demand": {"point_iqr": np.ones((32, 5)), "difference_iqr": np.ones((32, 32, 5))}}
    )


def demand(channel, *positions, **bounds):
    return ThermalTerm(
        "point" if len(positions) == 1 else "difference",
        channel,
        tuple(ThermalSupport("point", QUERY_IDS[i]) for i in positions),
        **bounds,
    )


def motion_region(geometry, members, radius=0.03):
    planes = geometry.current_planes(members)
    return MotionRegion(
        planes.matrix * MEMBER_RANGE, planes.slack, planes.labels, planes.power_rows, geometry.free, radius
    )


def test_complete_current_planes_and_signed_ray_budget():
    members = np.array([[2.0, 2.0, 1.0], [3.2, 2.0, 1.0]])
    geometry = TransportGeometry(ThermalLocalRequest(2, 90.0, ()), {"q15": (2.0, 2.5)}, member_ids=("west", "east"))
    planes = geometry.current_planes(members, clearance_buffer=0.0)
    assert planes.matrix.shape == (17, 2, 3)
    assert planes.labels[:5] == (
        ("pair", "west", "east"),
        ("sensor", "west", "q15"),
        ("sensor", "east", "q15"),
        ("power_lower",),
        ("power_upper",),
    )
    np.testing.assert_allclose(planes.slack[:5], [0.1, 0.5 - SENSOR_DISTANCE, 1.3 - SENSOR_DISTANCE, 0.0, 1.0])
    np.testing.assert_allclose(geometry.current_planes(members).slack[:3], planes.slack[:3] - 1e-5)
    exchange = np.array([[0, 0, -0.04], [0, 0, 0.04]])
    margins = planes.slack + np.einsum("rij,ij->r", planes.matrix, exchange)
    assert np.all(margins >= 0.0)
    exchange[1] = 0.0
    assert (planes.slack + np.einsum("rij,ij->r", planes.matrix, exchange))[planes.power_rows][0] < 0.0


def test_active_floor_solution_exchanges_power_and_free_mask_is_preserved():
    free = np.array([[False, False, True]] * 2)
    geometry = TransportGeometry(ThermalLocalRequest(2, 90.0, ()), {}, free=free)
    members = np.array([[2.0, 2.0, 1.0], [8.0, 4.0, 1.0]])
    region = motion_region(geometry, members)
    response = np.where(free[None], 0.0, np.nan)
    response[0, 0, 2] = -10.0
    bands = OperationBands(np.array([0.0]), np.array([0.2]), np.array([np.inf]), np.array([1.0]))
    with_budget = primary_motion(region, response, bands)
    relaxed = primary_motion(region, response, bands, include_power=False)
    coefficient = MOVEMENT_PENALTY / (free.size * region.step_fraction**2)
    with_expected = 2.0 / (100.0 + 2 * coefficient)
    without_expected = 2.0 / (100.0 + coefficient)
    np.testing.assert_allclose(with_budget.motion[:, 2], [-with_expected, with_expected], atol=3e-8)
    np.testing.assert_allclose(relaxed.motion[:, 2], [-without_expected, 0.0], atol=3e-8)
    assert with_budget.audit["success"] and ["power_lower"] in with_budget.audit["active_constraints"]
    assert relaxed.audit["included_aggregate_power"] is False
    assert np.array_equal(with_budget.motion[~free], np.zeros(4))
    moved = geometry.move(members, members + with_budget.motion * MEMBER_RANGE, step_fraction=region.step_fraction)
    assert moved.members is not None and moved.members[:, 2].sum() == 2.0


def test_blocked_power_and_relaxed_opportunity_are_prediction_only(observations):
    request = ThermalLocalRequest(2, 90.0, (demand("p", 0, lower=0.2),))
    free = np.array([[False, False, True], [False, False, False]])
    geometry = TransportGeometry.from_request(observations.compiler, request, free=free)
    members = np.array([[2.0, 2.0, 1.0], [8.0, 4.0, 1.0]])
    fields, valid = np.zeros((32, 5)), np.ones((32, 5), dtype=bool)
    jacobian = np.zeros((32, 5, 2, 3))
    jacobian[0, PRESSURE, 0, 2] = -10.0
    pure = response_opportunity(geometry, members, observations, fields, valid, jacobian)
    assert pure["with_aggregate_power"]["gain"] == pytest.approx(0.0, abs=1e-10)
    assert pure["with_aggregate_power"]["maximum"]["value"] == pytest.approx(0.0, abs=1e-10)
    assert pure["without_aggregate_power"]["maximum"]["value"] == pytest.approx(0.3)
    assert pure["with_aggregate_power"]["minimum"]["value"] == pytest.approx(-0.3)
    assert pure["aggregate_power_opportunity_loss"] == pytest.approx(0.22)
    step = response_step(geometry, members, observations, fields, valid, jacobian)
    assert step.members is not None and not geometry.check(step.members)[1]
    assert step.members[0, 2] >= members[0, 2] - 1e-15
    json.dumps(step.audit, allow_nan=False)


def test_single_power_clips_at_member_box_and_can_enter_budget_interior(observations):
    request = ThermalLocalRequest(2, 90.0, (demand("p", 0, lower=0.2),))
    free = np.array([[False, False, True], [False, False, False]])
    geometry = TransportGeometry.from_request(observations.compiler, request, free=free, member_ids=("west", "east"))
    fields, valid = np.zeros((32, 5)), np.ones((32, 5), dtype=bool)
    jacobian = np.zeros((32, 5, 2, 3))
    jacobian[0, PRESSURE, 0, 2] = 10.0
    members = np.array([[2.0, 2.0, 1.99], [8.0, 4.0, 0.51]])
    clipped = response_step(geometry, members, observations, fields, valid, jacobian)
    assert clipped.status == "move" and clipped.members[0, 2] == pytest.approx(2.0)
    assert ["member_upper", "west", "power"] in clipped.audit["primary"]["active_constraints"]
    members[:, 2] = 1.0
    inward = response_step(geometry, members, observations, fields, valid, jacobian)
    assert inward.status == "move" and inward.members[:, 2].sum() > request.budget[0]
    np.testing.assert_array_equal(inward.members[~free], members[~free])


def test_native_point_tolerance_open_boundary_protection_and_realized_gain(observations):
    members = np.array([[2.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    fields, valid = np.zeros((32, 5)), np.ones((32, 5), dtype=bool)
    point = ThermalLocalRequest(2, 90.0, (demand("p", 0, value=0.125, tolerance=0.125),))
    geometry = TransportGeometry.from_request(observations.compiler, point)
    hold = response_step(geometry, members, observations, fields, valid, None)
    assert hold.status == "hold" and not hold.audit["charged_slot"] and hold.audit["solves"] == 0
    assert np.array_equal(hold.members, members)

    request = ThermalLocalRequest(2, 90.0, (demand("p", 0, lower=0, upper=0.05, lower_closed=False),))
    geometry = TransportGeometry.from_request(observations.compiler, request)
    jacobian = np.zeros((32, 5, 2, 3))
    jacobian[0, PRESSURE, 0, 2] = 1.0
    move = response_step(
        geometry,
        members,
        observations,
        fields,
        valid,
        jacobian,
        roundtrip=lambda candidate: members + 0.5 * (candidate - members),
    )
    assert move.terms.to_record()["boundary_only_failure"]
    assert move.terms.planning.lower[0] == pytest.approx(0.0125)
    assert move.status == "move" and move.predicted_change[0] > 0
    assert move.audit["scaled_prediction_correction"] > 0
    assert move.audit["accepted_predicted_change"][0] == pytest.approx(move.audit["intended_predicted_change"][0] / 2)
    translated = fields.copy()
    translated[0, PRESSURE] = -0.015
    after = compile_response_terms(observations, request, translated, valid)
    outcome = response_outcome(move.terms, after, move.predicted_change, 0.03)
    assert outcome["wrong_sign_rows"] == [0]
    assert outcome["realized_gain"] == pytest.approx(-0.015)
    assert outcome["next_step_fraction"] == pytest.approx(0.015)
    assert outcome["finite_gain_bound_excess"] == 0.0
    json.dumps(outcome, allow_nan=False)


def test_uniform_contrast_reversal_and_conflicting_response_rows(observations):
    members = np.array([[2.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    fields, valid = np.zeros((32, 5)), np.ones((32, 5), dtype=bool)
    jacobian = np.zeros((32, 5, 2, 3))
    jacobian[[0, 1], PRESSURE, 0, 2] = 10.0
    pressure = demand("p", 0, 1, lower=0.2)
    demand_forward = ThermalLocalRequest(2, 90.0, (pressure,))
    geometry = TransportGeometry.from_request(observations.compiler, demand_forward)
    stall = response_step(geometry, members, observations, fields, valid, jacobian)
    assert stall.status == "stalled" and stall.audit["charged_slot"]
    assert np.array_equal(stall.members, members)
    assert np.array_equal(stall.predicted_change, np.zeros(1))

    jacobian[1, PRESSURE] = 0.0
    pressure_reversed = demand("p", 1, 0, lower=0.2)
    demand_reversed = ThermalLocalRequest(2, 90.0, (pressure_reversed,))
    reverse = compile_response_terms(observations, demand_reversed, fields, valid)
    np.testing.assert_array_equal(
        reverse.response_rows(jacobian, geometry.free), -stall.terms.response_rows(jacobian, geometry.free)
    )
    with pytest.raises(ValueError, match="Contradictory Thermal response bounds"):
        compile_response_terms(observations, ThermalLocalRequest(2, 90.0, (pressure, pressure_reversed)), fields, valid)

    jacobian[0, TEMPERATURE, 0, 2] = -10.0
    joint = ThermalLocalRequest(2, 90.0, (pressure, demand("temperature", 0, 1, lower=0.2)))
    joint_geometry = TransportGeometry.from_request(observations.compiler, joint)
    solve = response_step(joint_geometry, members, observations, fields, valid, jacobian)
    np.testing.assert_allclose(solve.predicted_change, [0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(solve.audit["primary"]["planning_slack"], [0.22, 0.22])


def test_rank_deficient_mode_and_covariance_lift_preserve_original_rows():
    members = np.array([[2.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    free = np.array([[False, True, True], [True, True, False]])
    ids = ("west", "east")
    geometry = TransportGeometry(ThermalLocalRequest(2, 90.0, ()), {}, free=free, member_ids=ids)
    mode = persistent_mode(ids, free, 71)
    assert np.sqrt(np.mean(mode[free] ** 2)) == pytest.approx(1.0)
    assert np.array_equal(mode, persistent_mode(ids[::-1], free[::-1], 71)[::-1])
    region = motion_region(geometry, members)
    response = np.zeros((2, 2, 3))
    response[:, 0, 2] = [1.0, -2.0]
    bands = OperationBands(np.array([0.0, 0.0]), np.array([0.003, -np.inf]), np.array([np.inf, -0.006]), np.ones(2))
    primary = primary_motion(region, response, bands)
    varied = mode_motion(region, response, bands, primary.motion, mode)
    assert varied.audit["response_rank"] == 1 and varied.audit["scaled_response_leakage"] < 1e-10
    assert np.max(np.abs(varied.motion - primary.motion)) <= 0.015 + 1e-10
    assert np.max(np.abs(varied.motion - primary.motion)) > 0.001
    assert not geometry.check(members + varied.motion * MEMBER_RANGE)[1]

    rows = np.array([[1.0, -1.0, 0.0], [-2.0, 2.0, 0.0]])
    desired, _ = nearest_joint_increment(bands, rows)
    np.testing.assert_allclose(desired, [0.003, -0.006], atol=1e-10)
    changes = np.array([[[2.0], [1.0], [0.2]], [[-2.0], [-1.0], [-0.2]]])
    covariance = fit_change_covariance(changes, np.ones_like(changes, dtype=bool), ["left", "right"], np.array([2.0]))
    lift, leakage = lift_change(covariance, rows, desired, bands.scales)
    np.testing.assert_allclose(rows @ (lift[:, 0] * 2.0), desired, atol=1e-12)
    assert np.max(np.abs(leakage)) < 1e-12


def test_fit_covariance_has_equal_base_mass_and_ignores_held_and_future_rows():
    shape = 32, 5
    eligible = np.zeros(shape, dtype=bool)
    eligible[:2, PRESSURE] = True

    def edit(base_id, value, family="mixed", missing=False):
        labels = np.full(shape, 900.0)
        labels[:2, PRESSURE] = value, 2 * value
        mask = np.ones(shape, dtype=bool)
        mask[1, PRESSURE] = not missing
        return SimpleNamespace(base_id=base_id, family=family, field_delta=labels, label_valid=mask)

    bank = SimpleNamespace(
        edits=(
            edit("first", 1.0, missing=True),
            edit("first", 3.0),
            edit("second", 7.0),
            edit("second", 99.0, family="hold"),
            edit("development", 99.0),
        ),
        field_label_mask=eligible,
        field_scales=np.ones(5),
        base_by_id={
            key: SimpleNamespace(partition=split)
            for key, split in (("first", "FIT"), ("second", "FIT"), ("development", "DEV"))
        },
    )
    covariance = fit_response_covariance(bank)
    assert (covariance.bases, covariance.edits) == (2, 3)
    assert covariance.mean_scaled_change[0, PRESSURE] == pytest.approx(4.5)
    assert covariance.mean_scaled_change[1, PRESSURE] == pytest.approx((0.25 * 6 + 0.5 * 14) / 0.75)
    np.testing.assert_array_equal(covariance.support_count[:2, PRESSURE], [3, 2])
    np.testing.assert_allclose(covariance.support_weight[:2, PRESSURE], [1, 0.75])
    np.testing.assert_array_equal(covariance.supported, eligible)
    assert np.linalg.eigvalsh(covariance.scaled).min() >= -1e-12
    roundtrip = ChangeCovariance.from_record(json.loads(json.dumps(covariance.to_record(), allow_nan=False)))
    np.testing.assert_array_equal(roundtrip.scaled, covariance.scaled)


def test_query_variants_share_selected_positions_and_measure_lost_optional_support(observations):
    members = np.array([[2.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    request = ThermalLocalRequest(2, 90.0, (demand("p", 0, 1, lower=0.15),))
    geometry = TransportGeometry.from_request(observations.compiler, request)
    fields, valid = np.zeros((32, 5)), np.ones((32, 5), dtype=bool)
    changes = np.zeros((2, 32, 5))
    available = np.zeros_like(changes, dtype=bool)
    available[:, :11, PRESSURE] = True
    changes[:, 0, PRESSURE] = [1.0, -1.0]
    changes[:, 2:11, PRESSURE] = changes[:, :1, PRESSURE]
    covariance = fit_change_covariance(changes, available, ["first", "second"], np.ones(5))
    jacobian = np.zeros((32, 5, 2, 3))
    jacobian[0, PRESSURE, 0, 2] = 10.0
    jacobian[2:11, PRESSURE, 1, 2] = 10.0
    steps = {
        variant: response_step(
            geometry, members, observations, fields, valid, jacobian, variant=variant, covariance=covariance
        )
        for variant in (EIGHT_QUERY_STABILITY, EIGHT_QUERY_COVARIANCE, PUBLIC_QUERY_COVARIANCE)
    }
    stability, expanded, public = steps.values()
    expected_ids = observations.compiler.cell_indices[2:8].tolist()
    assert stability.audit["auxiliary"]["selected_cell_ids"] == expected_ids
    assert expanded.audit["auxiliary"]["selected_cell_ids"] == expected_ids
    assert public.audit["auxiliary"]["selected_cell_ids"] == observations.compiler.cell_indices[2:11].tolist()
    assert expanded.audit["auxiliary"]["status"] == "applied"
    assert expanded.audit["auxiliary"]["total_measure"] == pytest.approx(6 * 2.25)
    assert expanded.members[1, 2] > stability.members[1, 2] + 0.01
    assert expanded.audit["auxiliary"]["weighted_mse_accepted"] < expanded.audit["auxiliary"]["weighted_mse_primary"]
    assert all(not geometry.check(step.members)[1] for step in steps.values())
    assert all(step.audit["auxiliary"]["unchanged_motion"] is False or step is stability for step in steps.values())

    observed = valid.copy()
    observed[2, PRESSURE] = False
    comparison = auxiliary_outcome(expanded, fields, valid, fields, observed)
    assert comparison["common_rows"] == 5
    assert comparison["vanished_cell_ids"] == expected_ids[:1]
    assert comparison["weighted_scaled_response_rmse"] > 0
    observed[0, PRESSURE] = False
    assert response_step(geometry, members, observations, fields, observed, None).audit["failure"] == (
        "required_observation_unavailable"
    )
    json.dumps(expanded.audit, allow_nan=False)


def test_finite_interval_gain_and_regret_bounds():
    rng = np.random.default_rng(87)
    original = rng.normal(size=(128, 1, 3))
    lower = rng.normal(size=(128, 1, 3))
    upper = lower + np.exp(rng.normal(size=(128, 1, 3)))
    scales = np.exp(rng.normal(size=(128, 1, 3)))
    observed = rng.normal(size=(128, 16, 3))
    estimated = observed + rng.normal(size=(128, 16, 3))
    observed[:, 0] = original[:, 0]
    estimated[:, 0] = original[:, 0]
    values = OperationBands(original, lower, upper, scales)
    actual = np.linalg.norm(values.violation(observed), axis=2)
    predicted = np.linalg.norm(values.violation(estimated), axis=2)
    error = np.linalg.norm((observed - estimated) / scales, axis=2)
    assert np.all(np.abs(predicted - actual) <= error + 1e-10)
    motion = np.zeros((16, 2, 3))
    motion[1:, 0, 2] = np.arange(1, 16) / 100
    selected = np.array([rank_menu(cost, motion)[0] for cost in predicted])
    best = np.array([rank_menu(cost, motion)[0] for cost in actual])
    menus = np.arange(len(actual))
    regret = actual[menus, selected] - actual[menus, best]
    assert (regret >= 0).all()
    assert np.all(regret <= error[menus, selected] + error[menus, best] + 1e-10)
    motion[1, 0, 2] = motion[2, 0, 2]
    assert rank_menu(np.zeros(len(motion)), motion)[:3].tolist() == [0, 1, 2]
