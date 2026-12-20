"""Equal-effort panel scheduling and physical scorer invariants."""

import numpy as np

from channelthermal.inverse.spatial_assessment import draw_seed, worklist
from channelthermal.inverse.spatial_conditions import compile_condition, linear_row
from channelthermal.inverse.spatial_goals import Goal
from channelthermal.inverse.spatial_panels import INNER, EPISODES, place_supports
from channelthermal.inverse.spatial_population import population
from channelthermal.inverse.spatial_routes import (
    CONFIGURATIONS, FROZEN_MOMENTS, SPATIAL_MEMBER, SPATIAL_ROUTED,
)
from channelthermal.inverse.spatial_verification import Assessment
from channelthermal.inverse.inventory_solver import physical_identity


def test_matched_budget_and_common_noise():
    slots = 0
    for name in (*CONFIGURATIONS, FROZEN_MOMENTS):
        ages = (1000, 1500, 2000) if name in (SPATIAL_MEMBER, SPATIAL_ROUTED) else (1000,)
        for epoch in ages:
            for panel, strategy, fixed in worklist(name, epoch):
                counts = dict(fresh=90 if epoch > 1000 else 180, exposed=70, historical=120, episodes=60 if fixed else 120)
                slots += counts[panel] * 8 * 3
                assert bool(strategy) == (panel == "episodes")
    assert slots == 76320
    for pair in (INNER[:2], INNER[2:4]):
        assert draw_seed("fresh", 0, pair[0], 1) == draw_seed("fresh", 0, pair[1], 1)
    assert len({tuple(draw_seed("episodes", 0, task, 2)) for task in EPISODES}) == 4


def test_reserved_moving_pair_and_shape_rotation():
    _, sources = population([])
    for i, source in enumerate(sources):
        supports = place_supports(source, i)
        upstream, downstream = supports["moving"]["sites"]
        assert len(upstream) == len(downstream) == 64
        np.testing.assert_array_equal(np.subtract(downstream, upstream), 24)
        assert len(supports["new_support"]["sites"][0]) == (100, 192, 48)[i % 3]


def test_solver_failure_and_duplicate_call_accounting():
    start = np.array([[2., 2., 1.], [4., 3., 1.]])
    other = start.copy()
    other[0, 0] += .05
    source = dict(members=start, member_ids=["first", "last"], reynolds=90.)
    goal = Goal(compile_condition([linear_row([0], 4, low=.5, high=1.5)]))
    draws = [dict(index=0, legal=False)]
    for i, members in enumerate((start, other, other), 1):
        draws.append(dict(index=i, legal=True, members=members, member_ids=source["member_ids"],
                          physical_id=physical_identity(members, source["reynolds"])))
    record = dict(family_id="held_example", task="new_support", strategy=None, rounds=[dict(draws=draws)])
    scorer = Assessment.__new__(Assessment)
    fields = np.zeros((8192, 5))
    scorer._score_record(record, source, goal, (fields, np.ones_like(fields, bool)), {"cases": {}})
    assert [d["solver_call"] for d in draws] == [False, False, True, False]
    assert [d["status"] for d in draws] == ["illegal", "verified", "unverified", "unverified"]
    assert not any(d["passed"] for d in draws)
