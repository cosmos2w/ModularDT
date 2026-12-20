import numpy as np

from channelthermal.inverse.inventory_geometry import POWER_ATOL, static_failures
from channelthermal.inverse.joint_bank_labels import interval_outcomes, qualified_order
from channelthermal.inverse.joint_bank_teacher import teacher_attempts, teacher_edit
from channelthermal.inverse.joint_teacher_audit import condition_audit, score_orders, summarize
from channelthermal.inverse.spatial_conditions import FACTOR_MASK, XY, compile_condition, linear_row


def test_teacher_intervention_attempts_preserve_geometry_identity_and_resources():
    source = dict(source_id="joined_fixture_source", capture_id="joined_fixture_source", family_id="joined_fixture_source",
                  members=[[2., 2., 1.1], [4., 2., 1.3], [6., 2., 1.5], [8., 2., 1.4], [10., 2., 1.2]],
                  member_ids=[f"member:{index}" for index in range(5)], reynolds=70.,
                  locked_axes=[[True, False, False], [False, False, False], [False, False, True],
                               [False, False, False], [False, False, False]],
                  locked_survival=[True, False, False, False, False], allowed_counts=[4, 5, 6], power_mode="bounded",
                  power_bounds=[5, 7.5])
    sites = [4895, 4919]
    rows = teacher_attempts(source, 3, required_sites=sites)
    assert rows == teacher_attempts(source, 3, required_sites=sites)
    assert len(rows) == 16
    assert len({row["attempt_id"] for row in rows}) == 16
    legal = [row for row in rows if row["legal"]]
    assert len({row["physical_id"] for row in legal}) == len(legal)
    assert any(row["kind"] == "power_redistribution" for row in legal)
    assert any(row["kind"] == "conserved_mixed" for row in legal)
    previous = np.asarray(source["members"])
    for row in legal:
        policy, edit = teacher_edit(source, row)
        candidate = np.asarray(edit["members"])
        locked = np.asarray(policy["locked_axes"])
        assert (candidate[locked] == previous[locked]).all()
        assert edit["member_ids"] == source["member_ids"]
        fixed = policy["power_bounds"][0] if policy["power_mode"] == "fixed" else None
        assert not static_failures(candidate, allowed_counts=[5], fixed_total=fixed, required_xy=XY[sites])
        if fixed is not None:
            assert abs(candidate[:, 2].sum() - previous[:, 2].sum()) <= POWER_ATOL


def test_interval_support_conjunction_open_bounds_and_robust_order():
    intervals = [[.5, 1.5], [-np.inf, .5]]
    centers = [[1., .1], [1., .4], [1., np.nan], [.6, .1]]
    safe, optimistic, pessimistic = interval_outcomes(centers, .1, intervals, [[False, True], [False, True]])
    assert safe.tolist() == [True, True, False, False]
    assert optimistic[:2].tolist() == [0., 0.]
    assert np.isnan(pessimistic[2])
    low = np.asarray([[0., .7], [.7, 0.]])
    high = low + .1
    assert bool(qualified_order(low, high, [.5, .5], 0, 1))
    high[0, 0] = .5
    assert not bool(qualified_order(low, high, [.5, .5], 0, 1))


def test_teacher_audit_scores_each_reference_on_identical_sites():
    sites = [index for index in range(len(XY)) if FACTOR_MASK[index, 4]][:64]
    packet = compile_condition([linear_row(sites, 4, scale=2., low=1., high=3.)])
    zero = np.zeros_like(FACTOR_MASK, dtype=float)
    observed = zero.copy()
    physical = zero.copy()
    observed[sites, 4] = 2.8
    physical[sites, 4] = 3.2
    common = (zero, FACTOR_MASK)
    result = condition_audit(packet, common, (observed, FACTOR_MASK), common, (physical, FACTOR_MASK),
                             {"temperature": .15})
    assert result["nominal"] and not result["actual"] and not result["guarded"]
    np.testing.assert_allclose(result["signed_error"], [-.2])
    partial = FACTOR_MASK.copy()
    partial[sites[-1], 4] = False
    unknown = condition_audit(packet, common, (observed, FACTOR_MASK), common, (physical, partial), {"temperature": .15})
    assert not unknown["known"] and unknown["teacher_change"] == [None]
    assert not unknown["unknown_margin"]


def test_audit_retains_unknown_order_slots_and_counts_false_exclusion():
    records = []
    for ordinal in (0, 1):
        for sign in (-1, 1):
            questions = []
            for orientation in (0, 1):
                preferred = sign == (-1, 1)[orientation]
                nominal_violation = 0. if preferred else .6
                questions.append(dict(task="mixed_fields", orientation=orientation, known=True, unknown_margin=False,
                                      actual=preferred, nominal=preferred, guarded=False, guarded_1_5=False,
                                      physical_violation=nominal_violation, nominal_violation=nominal_violation,
                                      lower_violation=nominal_violation, upper_violation=nominal_violation + .4,
                                      radius_1_5_lower=nominal_violation, radius_1_5_upper=nominal_violation + .6,
                                      hold_violation=.5))
            records.append(dict(ordinal=ordinal, attempt_id=f"fixture-{ordinal}-{sign}", kind="conserved_mixed",
                                mode="fixed", amplitude=1, sign=sign, spatial_distance=.12,
                                distance_band="0.10_or_higher", legal=True, solver_reference=True,
                                activity=[[True]], rejections={}, joint_support=True, questions=questions))
    orders = list(score_orders(records))
    case = next(row for row in orders if row["task"] == "mixed_fields")
    assert case["nominal"] == case["physical"] == 0 and case["guarded"] == -1
    stats = summarize(records, orders, ["fixture-source-one", "fixture-source-two"])
    scored = stats["ordered_results"]["task/mixed_fields"]
    assert scored["guarded"]["false_excluded_nominal"]["numerator"] == 2
    assert scored["nominal"]["precision"]["interval_95"] == [1., 1.]
