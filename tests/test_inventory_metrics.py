"""Source-clustered ensemble metrics keep terminal decisions and counterfactuals separate."""

import numpy as np
import pytest

from channelthermal.inverse.inventory_metrics import paired_summary, score_draws


def _draws():
    return [dict(index=i, legal=i < 7, raw_legal=i < 6, **{"pass": i < 2}, members=[[2., 2., 1.], [6., 4., 1.]],
                 member_ids=["first", "second"], survivors=["first", "second"], deleted=[], births=[],
                 active=[[True, False, False], [False] * 3], kind="motion_only", verification_status="passed")
            for i in range(8)]


def test_duplicates_do_not_establish_diversity():
    ensemble = _draws()
    metrics, _ = score_draws(ensemble)
    assert (metrics["P1"], metrics["H8"], metrics["D8"], metrics["two_pass"]) == (.25, 1, 0, 1)
    assert metrics["duplicate"] == .75 and metrics["repair"] == .125
    ensemble[1]["members"][0][0] += 1.
    metrics, pairs = score_draws(ensemble)
    assert metrics["D8"] and metrics["same_record"] and not metrics["M8"]
    assert pairs[0]["indices"] == (0, 1)
    ensemble[1].update(kind="net_increase", births=["new"])
    ensemble[1]["members"].append([9., 3., .8])
    ensemble[1]["member_ids"].append("new")
    metrics, _ = score_draws(ensemble)
    assert metrics["M8"] and not metrics["same_record"] and not metrics["same_count"]
    with pytest.raises(ValueError):
        score_draws(ensemble[:-1])


def test_unverified_draw_is_not_a_primary_success():
    ensemble = _draws()
    ensemble[1]["pass"] = False
    ensemble[1]["verification_status"] = "unverified_solver"
    ensemble[1]["members"][0][0] += 1.
    metrics, _ = score_draws(ensemble)
    assert metrics["P1"] == .125 and metrics["D8"] == 0 and metrics["optimistic_D8"] == 1


def test_equalization_and_paired_cluster_resampling():
    rows = []
    for panel, count in (("familiar_probe", 2), ("fresh_continuous", 5)):
        for family in range(count):
            for seed in range(3):
                for name in ("opposed_positive", "opposed_negative", "shared_multi_answer", "held_composition"):
                    rows.append(dict(panel=panel, family_id=family, model_seed=seed, stratum=name,
                                     D8=int(panel == "familiar_probe" and name == "opposed_positive")))
    control = [dict(row, D8=0) for row in rows]
    compared = paired_summary(rows, control, ["D8"])
    np.testing.assert_allclose(compared["interval"], 1 / 12)
    np.testing.assert_allclose(compared["effect"], 1 / 12)
    assert compared["strata"]["familiar_probe"]["gained"].item() == 2
    with pytest.raises(ValueError):
        paired_summary(rows, control[:-1], ["D8"])


def test_solve_caps_include_retries_and_censor_failures_without_refilling():
    from channelthermal.inverse.inventory_metrics import solver_budget
    draws = _draws()
    for i, draw in enumerate(draws):
        draw.update(legal=i in (1, 2, 4, 5), physical_id=str(i), solver=None)
        draw["pass"] = draw["legal"]
    for i in (1, 2):
        draws[i].update(physical_id="same", solver=dict(status="converged", attempts=[
            dict(event="submitted"), dict(event="completed"), dict(event="submitted")]))
    draws[4]["members"][0][0] += 1.
    draws[4]["solver"] = dict(status="converged", attempts=[dict(event="submitted")])
    draws[5].update(physical_hold=True, solver=dict(status="reused"))
    draws[5]["members"][0][0] += 3.
    metrics = solver_budget(draws)
    assert metrics["distinct_slot_1"] == metrics["distinct_at_1"] == 0
    assert metrics["distinct_at_2"] == metrics["distinct_slot_4"] == 1
    assert metrics["distinct_at_4"] == metrics["restricted_first"] == 2
    assert metrics["restricted_separated"] == metrics["attempts"] == 3
    assert metrics["hit_at_2"] and not metrics["separated_at_2"]
    for draw in draws:
        draw["pass"] = False
    miss = solver_budget(draws)
    assert miss["restricted_first"] == miss["restricted_separated"] == 8
    draws[1].update(solver=dict(status="reused"))
    draws[1]["pass"] = True
    assert solver_budget(draws)["restricted_first"] == 0
