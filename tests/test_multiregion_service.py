"""Paid-path contract, no sibling readings, and strict Thermal evaluation."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from channelthermal.inverse.multiregion_forecast import prepare
from channelthermal.inverse.multiregion_inputs import encode_request
from channelthermal.inverse.multiregion_operations import (
    CELLS, INLET, NAMES, OUTLET, SECTION, Band, Request, evaluate, sensitivity, transport_terms,
)
from channelthermal.inverse.multiregion_policy import Policy, command_menu, feedback, operating_policy, rank
from channelthermal.inverse.multiregion_service import Trajectory, _execute, return_rule, run_batch
from honf_inverse_core.assembly.multiregion_support import analytic_lift

from test_multiregion_forecast import reader_observation, service_inputs, service_model


def test_gauge_signed_pairs_native_product_and_missing_required_cell():
    field = np.broadcast_to([2., 0., 1., 0., 3.], (len(CELLS), 5)).copy()
    valid = np.ones_like(field, bool)
    before = evaluate(field, valid)
    np.testing.assert_array_equal(before[:8], [0., 3., 2., 0., 12., 36., 0., 0.])
    field[INLET, 2] += 3.
    field[OUTLET[:32], 4] -= 2.
    field[SECTION[32:], 0] += .3
    result = evaluate(field)
    assert result[0] == result[7] == 2.
    assert result[3] == 3.
    field[:, 2] += 44.
    np.testing.assert_allclose(evaluate(field), result, atol=1e-13)
    valid[OUTLET[0, 0], 4] = False
    assert np.isnan(evaluate(field, valid)[1]) and np.isfinite(evaluate(field, valid)[3])
    after = field.copy()
    after[SECTION[32:], 0] += .4
    after[SECTION[32:], 4] -= 1.5
    after[SECTION[:32], 4] += .5
    terms = transport_terms(field, after)
    assert terms[1, 2] < -1.
    np.testing.assert_allclose(evaluate(after)[[5, 6]] - result[[5, 6]], [terms.sum(), np.diff(terms.sum(1))[0]])
    np.testing.assert_allclose((sensitivity(field)[5] * (after - field)).sum(), terms[:, :2].sum())


def test_equivalent_lift_and_direct_unconstrained_minimum_movement():
    rng = np.random.default_rng(2017)
    field = rng.normal(size=(6, 10))
    rows = rng.normal(size=(3, 6))
    metric_inverse = np.diag(np.linspace(.5, 1.5, 10))
    target = rng.normal(size=3) * 1e-5
    direct = rows @ field
    covariance = field @ metric_inverse @ field.T
    lift, leftover = analytic_lift(*map(torch.as_tensor, (rows, target, covariance)))
    np.testing.assert_allclose(leftover, 0., atol=1e-17)
    from_lift = metric_inverse @ field.T @ np.linalg.solve(covariance, lift.numpy())
    direct_solve = metric_inverse @ direct.T @ np.linalg.solve(direct @ metric_inverse @ direct.T, target)
    np.testing.assert_allclose(from_lift, direct_solve, atol=1e-17)
    assert np.abs(direct_solve).max() < .01


def test_exact_band_power_and_unissued_better_physical_state():
    obs, requests, *_ = service_inputs()
    req = replace(requests[0], terms=(Band("transport", 2., 2.+1e-9, False, True),))
    norm = service_model("Direct_Mass").normalization
    values = np.zeros(len(NAMES))
    values[5] = 2.
    assert not req.verify(req.start, values, norm["level"])
    values[5] += 1e-9
    assert req.verify(req.start, values, norm["level"])
    changed = np.asarray(req.start).copy()
    changed[0, 2] += 1e-7
    assert not req.verify(changed, values, norm["level"])
    assert 0 < encode_request(req, norm)["inset"][5] < 5e-10
    states = [dict(hit=True, margin=.02), dict(hit=True, margin=.03), dict(hit=False, margin=-.4)]
    assert return_rule(states, .05) == 1 and return_rule(states, .01) == 0
    assert return_rule(states, .1, first=True) == 0


class FixtureReader:
    def __init__(self):
        self.charges = []

    def read(self, keys, members, reynolds, member_ids):
        self.charges.extend(keys)
        return [reader_observation(x, shift=float(x[0, 1]) * .01) for x in members]


@pytest.mark.parametrize("configuration,policy", [
    ("Direct_Mass", Policy()), ("Adaptive_Field_Mass", Policy(history="stale")),
    ("Adaptive_Field_Mass", Policy(history="shuffled")), ("Direct_Mass", Policy(independent=True)),
    ("Safe_Relocation_Mass", operating_policy("Safe_Relocation_Mass")),
])
def test_batched_paid_children_only_and_scrubbed_payload(configuration, policy):
    _, requests, *_ = service_inputs()
    model = service_model(configuration)
    first, second = requests
    altered = Request.parse(dict(first.record(), witness="secret", difficulty="private"))
    assert altered == first
    reader = FixtureReader()
    results = run_batch(
        model, reader, [altered, second], policy, {"occlusion_cost": np.ones((56, 6))},
        cap=3, threshold=np.inf, tickets=["fixture1", "fixture2"], detail=True,
    )
    assert sum(r["paid"] for r in results) == len(set(reader.charges)) == len(reader.charges)
    for result in results:
        assert 1 <= result["paid"] <= 3 and result["elapsed"] > 0.
        assert result["paid"] == len(result["steps"]) + 1
        clock = result["observation_seconds"]
        assert len(clock) == result["paid"]
        assert np.all(np.diff([0., *clock, result["elapsed"]]) > 0.)
        for step, state in zip(result["steps"], result["states"][1:]):
            assert step["parent"] == state["parent"] < state["read"] - 1
            if not policy.independent:
                assert len(step["menu"]["motion"]) == 24
                assert step["menu"]["legal"][step["chosen"]]


def test_branch_shared_source_and_history_identity():
    _, requests, *_ = service_inputs()
    reader = FixtureReader()
    result, = run_batch(
        service_model("Adaptive_Field_Mass"), reader, requests[:1], Policy(), {"occlusion_cost": np.ones((56, 6))},
        cap=9, threshold=np.inf, tickets=["fixture"], branches=True,
    )
    assert result["paid"] == len(reader.charges) <= 9
    first_moves = [s for s in result["steps"] if s["parent"] == 0]
    assert {step["mode"] for step in first_moves} >= {0, 1}


def test_observed_harm_contraction_rollback_and_recovery():
    _, requests, *_ = service_inputs()
    model = service_model("Safe_Relocation_Mass")
    path = Trajectory(requests[0], operating_policy("Safe_Relocation_Mass"), model.normalization,
                      0, 5, .05, "test", 0, None, False)
    start = dict(merit=.4, damage=np.array([.4, 0]), raw_merit=.4, hit=False)
    harm = dict(merit=.6, damage=np.array([.6, .2]), raw_merit=.6, hit=False)
    end = dict(merit=0., damage=np.array([0., 0.]), raw_merit=0., hit=True)
    path.cache = [start, harm]
    step = dict(parent=0, predicted_merit=.3, teacher_merit=.3, preparing=False, completing=False, wide=True,
                motion=np.ones((2, 3)), near_limit=True)
    assert feedback(path, step, harm, [0, 0, 1]) == 0
    assert path.rung == 0 and step["guard_loss"] and step["rho"] < 0 and step["rollback"] == 0
    path.cache.append(end)
    assert feedback(path, dict(step, wide=False), end, [1, 0, 0]) == 2
    assert path.radius == .06


def test_completion_must_beat_the_cached_incumbent_or_improve_eligible_margin():
    _, requests, *_ = service_inputs()
    req = requests[1]
    model = service_model("Direct_Mass")
    path = Trajectory(req, Policy(completion=True), model.normalization, 0, 5, .05, "test", 0, None, False)
    path.completing = True
    path.steps = [None]

    def values(temperature):
        result = np.zeros(len(NAMES))
        result[NAMES.index("temperature_mean")] = temperature
        return result

    path.cache = [path.demand.measure(values(2.5), 0), path.demand.measure(values(2.0), 0)]
    path.cursor = 1
    menu = dict(
        current=path.cache[1], distance=np.zeros(2), valid=np.ones(2, bool),
        eligible=np.array([False, True]), wide=np.zeros(2, bool),
    )
    prediction = dict(
        values=np.stack([values(2.), values(2.25)]), error=np.zeros((2, len(NAMES))),
        risk=np.zeros(2), scale_valid=False, scale_advantage=0.,
    )
    result = rank(path, {"row_weight": None}, menu, prediction, None)
    assert result["choice"] is None and not result["eligible"][1]
    prediction["values"][1] = values(2.75)
    assert rank(path, {"row_weight": None}, menu, prediction, None)["choice"] == 1

    path.cache[0] = path.demand.measure(values(3.3), 0)
    prediction["values"][1] = values(3.45)
    result = rank(path, {"row_weight": None}, menu, prediction, None)
    assert result["cost"][1] == path.cache[0]["merit"] == 0
    assert result["choice"] == 1


def test_executed_gap_is_near_limit_only_when_it_approaches_a_positive_cap():
    observations, requests, *_ = service_inputs()
    obs, request = observations[1], requests[1]
    model = service_model("Safe_Relocation_Mass")
    path = Trajectory(request, Policy(widening="relocation"), model.normalization, 0, 5, np.inf, "test", 0, None, False)
    forecast = prepare(model, [obs], [request], [None], [4], [7])
    plan, = forecast.plans
    path.append(obs, evaluate(plan["corrected"], obs.valid), None)
    gaps = np.zeros((2, len(obs.members), 3))
    gaps[:, 0, 0] = [.05, .15]
    menu = command_menu(path, plan, gaps)
    prediction, = forecast.score(
        [menu["motion"]], [menu["valid"]], [menu["wide"]], [menu["distance"]],
        scale_eligible=[menu["eligible"]],
    )
    ranked = rank(path, plan, menu, prediction, np.ones((56, 6)))
    for slot, expected in ((22, False), (23, True)):
        assert menu["slots"][slot].eligible
        _, step = _execute(path, menu, prediction, dict(ranked, choice=slot), plan)
        assert step["near_limit"] is expected
        assert step["wide"] and bool(step["menu"]["scale_wide"][slot]) is expected
        np.testing.assert_array_equal(step["menu"]["scale_menu"], prediction["scale_menu"])
