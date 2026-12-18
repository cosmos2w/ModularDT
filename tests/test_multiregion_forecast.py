"""Public Thermal multi-region inference with synthetic native observations."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from channelthermal.inverse.multiregion_forecast import prepare
from channelthermal.inverse.multiregion_inputs import DIMENSIONS, make_support
from channelthermal.inverse.multiregion_operations import CELLS, NAMES, XY, Band, Request, evaluate
from channelthermal.inverse.transport_geometry import MEMBER_RANGE
from channelthermal.inverse.transport_reader import TransportObservation
from honf_inverse_core.assembly.multiregion_network import MultiregionModel


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def reader_observation(members, shift=0):
    members = np.asarray(members, np.float64)
    x, y = XY.T
    fields = np.stack((1 + x / 12, .01 * y, 12 - x, .15 * y, 2 + y + x / 12), -1) + shift
    fluid = (np.linalg.norm(XY[:, None] - members[:, :2], axis=-1) > .45).all(-1)
    valid = np.broadcast_to(fluid[:, None], fields.shape)
    shares = np.broadcast_to(np.arange(1, 1 + len(members)) / (len(members) * (len(members) + 1) / 2),
                             (len(CELLS), len(members)))
    return TransportObservation(
        fields=fields, valid=valid, fluid=fluid, native_support=fluid, members=members,
        member_ids=tuple(range(len(members))), query_ids=tuple(f"cell_{i}" for i in CELLS), cell_indices=CELLS,
        positions=XY, identity={"fixture": True}, timing_seconds={}, work={}, shares=shares,
        module_mass=np.full(len(CELLS), .7), environment_mass=np.full(len(CELLS), .3),
        organization_available=fluid,
    )


def service_model(configuration):
    normalization = {
        "field": [2., .1, 4., .5, 6.], "level": [1.5] * len(NAMES),
        "change": [1.] * len(NAMES), "fixed_change": [1.] * len(NAMES),
    }
    model = MultiregionModel(configuration, support=make_support(normalization), **DIMENSIONS)
    model.normalization = normalization
    return model.eval()


def service_inputs():
    obs = [
        reader_observation([[*XY[9], 1.2], [8., 4.2, 1.3]]),
        reader_observation([[3., 2., 1.2], [5., 4., 1.2], [8., 4.2, 1.3]]),
    ]
    requests = [
        Request("split_and_pressure", "one", 200, tuple(map(tuple, obs[0].members)),
                (Band("split", 20., 24.), Band("pressure_drop", 2., 14., guard=True)), fixed_total=True),
        Request("temperature", "two", 200, tuple(map(tuple, obs[1].members)), (Band("temperature_mean", 3., 4.),)),
    ]
    motion = [np.zeros((24, len(observation.members), 3)) for observation in obs]
    for menu in motion:
        menu[1:12, 0, 0] = np.linspace(0.001, .02, 11)
        menu[12:, 0, 0] = np.linspace(0.12, .20, 12)
        menu[2, 1, 0] = np.nan
    valid = np.ones((2, 24), bool)
    valid[:, 2] = False
    distances = np.full((2, 24), .01)
    wide = np.tile(np.arange(24) >= 12, (2, 1))
    return obs, requests, motion, valid, wide, distances


def test_batch_forecast_keeps_original_order_signed_votes_and_exact_current_reads():
    obs, requests, motions, valid, wide, distances = service_inputs()
    model = service_model("Adaptive_Field_Mass")
    forecast = prepare(model, obs, requests, [None, None], [4, 3], [14, 15], include_votes=True)
    for plan, raw, count_terms in zip(forecast.plans, obs, (2, 1), strict=True):
        members = len(raw.members)
        assert plan["jacobian"].shape == (count_terms, members, 3)
        assert plan["target"].shape == (count_terms,)
        assert plan["curvature"].shape == (members * 3, members * 3)
        assert plan["rhs"].shape == (3, members * 3)
        assert plan["votes"].shape == (3, 56, members, 3)
        np.testing.assert_allclose(plan["votes"].sum(1).reshape(3, -1), plan["rhs"], rtol=1e-5, atol=1e-6)
    assert forecast.plans[0]["target"][0] > 0
    assert not forecast.plans[0]["row_weight"][9].any()
    scored = forecast.score(motions, valid, wide, distances)
    for plan, raw, result in zip(forecast.plans, obs, scored, strict=True):
        np.testing.assert_array_equal(result["values"][0], evaluate(plan["corrected"], raw.valid))
        np.testing.assert_array_equal(result["teacher_values"][0], evaluate(raw.fields, raw.valid))
        assert np.isnan(result["values"][2]).all()
        assert result["teacher_rows"].shape == (24, 56, 6)
        assert result["physical_rows"].shape == (24, 56, 6)
        assert result["scale_valid"] is False
        assert not result["scale_menu"].any()

    swapped = replace(requests[0], terms=(Band("split", -12., -10.), requests[0].terms[1]))
    companion = prepare(model, obs, [swapped, requests[1]], [None, None], [4, 3], [14, 15])
    companion_scores = companion.score(motions, valid, wide, distances)
    np.testing.assert_array_equal(companion_scores[0]["values"], scored[0]["values"])
    assert companion.plans[0]["target"][0] < 0


def test_online_preparation_history_and_completion_require_matching_paid_reads():
    obs, requests, motions, valid, wide, distances = service_inputs()
    model = service_model("Safe_Relocation_Mass")
    known_history = np.full((56, 6), .3, np.float32)
    forecast = prepare(model, obs, requests, [known_history, None], [5, 5], [4, 5])
    pools = [candidate[12:17] for candidate in motions]
    ranked = forecast.rank_gaps(pools)
    for pool, returned in zip(pools, ranked, strict=True):
        assert {menu.tobytes() for menu in pool} == {menu.tobytes() for menu in returned}
    results = forecast.score(motions, valid, wide, distances, local=[1, None])
    assert results[0]["scale_valid"]
    assert results[1]["scale_valid"]
    for item, keep, remote in zip(results, valid, wide, strict=True):
        chosen = item["scale_menu"]
        assert chosen.shape == keep.shape
        assert not (chosen & ~keep).any()
        assert not chosen[0]
        assert (chosen & remote).sum() == (chosen & ~remote).sum() == 10
    assert results[0]["scale_menu"][1]
    np.testing.assert_allclose(results[0]["preference"].sum(), 1.0)
    assert not results[1]["risk"].any()
    prospective = forecast.preparation()
    assert prospective[0]["gain"].shape == prospective[0]["error"].shape == (24,)
    assert prospective[0]["available"] and not prospective[1]["available"]
    assert forecast.completion([None, None], [None, None]) == [None, None]
    moved = reader_observation(obs[0].members + motions[0][1] * MEMBER_RANGE, shift=.6)
    probabilities = forecast.completion([1, None], [moved, None])
    assert probabilities[0].shape == (3,) and probabilities[1] is None
    np.testing.assert_allclose(probabilities[0].sum(), 1.0, rtol=1e-6)
    histories = forecast.history_after([1, None], [moved, None])
    assert np.any(histories[0] != known_history)
    np.testing.assert_array_equal(histories[0][9], known_history[9])
    assert not histories[1].any()
    with pytest.raises(ValueError, match="executed"):
        forecast.completion([1, None], [obs[0], None])


def test_scale_matching_excludes_blocked_slots_and_hold_without_changing_forecasts():
    obs, requests, motions, valid, wide, distances = service_inputs()
    motions[0][8, 0, 0] = .08
    motions[0][12, 0, 0] = .06 + 1e-10
    model = service_model("Safe_Relocation_Mass")
    forecast = prepare(model, obs, requests, [None, None], [5, 5], [4, 5])
    full = forecast.score(motions, valid, wide, distances)
    moved = reader_observation(obs[0].members + motions[0][9] * MEMBER_RANGE, shift=.6)
    forced_completion = forecast.completion([9, None], [moved, None])[0]
    forced_history = forecast.history_after([9, None], [moved, None])[0]
    admissible = np.zeros_like(valid)
    admissible[0, [0, 8, 9, 10, 12, 13]] = True
    admissible[1, [0, 12]] = True
    selected = forecast.score(
        motions, valid, wide, distances, local=[9, None], scale_eligible=admissible,
    )
    for regular, restricted in zip(full, selected, strict=True):
        np.testing.assert_array_equal(regular["values"], restricted["values"])
        np.testing.assert_array_equal(regular["teacher_values"], restricted["teacher_values"])
    matched = selected[0]["scale_menu"]
    executed_wide = selected[0]["scale_wide"]
    assert selected[0]["scale_valid"] and matched[9]
    assert not (matched & ~admissible[0]).any() and not matched[0]
    assert executed_wide[8] and not wide[0, 8]
    assert not executed_wide[12] and wide[0, 12]
    assert not (executed_wide & ~admissible[0]).any()
    assert (matched & executed_wide).sum() == (matched & ~executed_wide).sum() == 2
    assert not selected[1]["scale_valid"] and not selected[1]["scale_menu"].any()
    np.testing.assert_array_equal(forecast.completion([9, None], [moved, None])[0], forced_completion)
    np.testing.assert_array_equal(forecast.history_after([9, None], [moved, None])[0], forced_history)


def test_direct_action_and_analytic_allocation_use_the_same_native_operation_scoring():
    obs, requests, motions, valid, wide, distances = service_inputs()
    model = service_model("Direct_Action_Mass")
    direct = prepare(model, obs, requests, [None, None], [2, 2], [4, 5], allocation="direct")
    learned = prepare(model, obs, requests, [None, None], [2, 2], [4, 5])
    diagonal = prepare(
        model, obs, requests, [None, None], [2, 2], [4, 5], allocation="diagonal", bins=4,
    )
    empirical = prepare(
        model, obs, requests, [None, None], [2, 2], [4, 5], allocation="covariance",
        covariance=np.eye(56 * 6),
    )
    assert direct.plans[0]["intent"] is None and direct.plans[0]["directions"] is None
    assert learned.plans[0]["directions"].shape == (3, 2, 3)
    assert diagonal.plans[0]["intent"].shape == (1, 44, 6)
    assert empirical.plans[0]["intent"].shape == (1, 56, 6)
    assert model.support.rows == 56
    expected = direct.score(motions, valid, wide, distances)[0]["values"]
    actual = diagonal.score(motions, valid, wide, distances)[0]["values"]
    np.testing.assert_allclose(expected, actual, rtol=1e-5, atol=1e-5)
    assert empirical.rank_gaps([[], []]) is None
