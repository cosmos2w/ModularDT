from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.inventory_encoding import SourceSnapshot
from channelthermal.inverse.inventory_solver import physical_identity
from channelthermal.inverse.spatial_conditions import (
    compile_condition, condition_values, legacy_functional, linear_row, passes, row_levels,
)
from channelthermal.inverse.spatial_feedback import allocate, residual, step_band, tile_keys
from channelthermal.inverse.spatial_goals import Goal, assess, issue_step
from channelthermal.inverse.spatial_loop import Episode, REPEAT, REVISE, run_episodes
from channelthermal.inverse.spatial_service import next_source


def test_residual_preserves_slack_and_width():
    demand = linear_row([0], 4, low=1.8, high=2.2)
    row = step_band(demand, 1.1, .5)
    np.testing.assert_allclose([row.low, row.high], [.35, .75])
    guard = linear_row([0], 0, low=-.1, high=.1, role="guard")
    initial = np.zeros((8192, 5))
    step = residual(compile_condition([guard]), initial, initial + .08, .125)
    np.testing.assert_allclose([step.rows[0].low, step.rows[0].high], [-.18, .02])


def test_ratio_matches_physical_verdict_and_full_product_allocation():
    rng = np.random.default_rng(91)
    field = np.ones((8192, 5))
    row = replace(legacy_functional("flow"), low=-.8, high=.8, role="guard")
    goal = Goal(compile_condition([row]), .25, .6)
    current = field.copy()
    current[:, 4] += .05
    condition = issue_step(goal, field, current)
    assert len(condition.rows) == 3
    for _ in range(64):
        child = current + rng.normal(0, .1, 5)
        local = passes(condition, condition_values(condition, child, initial=current))
        assert local == assess(goal, field, child, None, None)["passed"]
    hinted, details = allocate(condition, current, np.ones(5))
    assert details["amplitude"] > 0
    proposal = current.copy()
    for (c, sites), z in zip(tile_keys(hinted), details["standardized"], strict=True):
        proposal[list(sites), c] += z
    predicted = [(row_levels(r, proposal) - row_levels(r, current)) / r.scale for r in condition.rows]
    np.testing.assert_allclose(details["nominal"], predicted, atol=1.e-12)
    current[:, 0] = -1
    assert not assess(goal, field, current, None, None)["available"]
    with pytest.raises(ValueError, match="nonpositive"):
        issue_step(goal, field, current)


def _source():
    return dict(members=[[2., 2., 1.1], [4., 2., 1.2], [6., 2., 1.3]], reynolds=70.,
                member_ids=["first", "middle", "last"], allowed_counts=[2, 3, 4], power_bounds=[3., 4.5],
                locked_survival=[True, False, False], locked_axes=[[True] * 3, [False] * 3, [False] * 3])


def test_insert_remove_preserves_original_constraints():
    source = _source()
    birth = dict(legal=True, members=source["members"] + [[8., 2., .6]],
                 member_ids=source["member_ids"] + ["new_disk_0"])
    child = next_source(source, birth, "insert")
    survivor = dict(legal=True, members=child["members"][:1] + child["members"][2:],
                    member_ids=["first", "last", "new_disk_0"])
    for state in (child, next_source(child, survivor, "remove")):
        assert state["power_bounds"] == source["power_bounds"]
        assert state["allowed_counts"] == source["allowed_counts"]
        assert state["locked_axes"][0] == [True] * 3
    with pytest.raises(ValueError, match="rejected"):
        next_source(source, {**birth, "legal": False}, "refused")
    with pytest.raises(ValueError, match="locked"):
        next_source(child, dict(legal=True, members=child["members"][1:], member_ids=child["member_ids"][1:]), "lost")


class _Read:
    def read(self, keys, members, reynolds, member_ids):
        result = []
        for x, ids in zip(members, member_ids, strict=True):
            fields = np.zeros((8192, 5))
            fields[:, 4] = (x[1][2] - 1.2) * 10
            result.append(SimpleNamespace(field=SimpleNamespace(fields=fields, valid=np.ones_like(fields, bool),
                                                                 members=np.array(x), member_ids=tuple(ids))))
        return result


class _Draw:
    def draw(self, snapshot, packet, *, slot_offset, **kwargs):
        draws = []
        for i in range(slot_offset, slot_offset + 2):
            x = snapshot.observation.field.members.copy()
            x[1, 2] = [1.24, 1.23, 1.28, 1.26, 1.25, 1.24, 1.21, 1.2][i]
            draws.append(dict(index=i, legal=i != 5, members=x.tolist(), member_ids=snapshot.source["member_ids"],
                              physical_id=physical_identity(x, 70.), kind="power_only"))
        return dict(draws=draws, request=packet.rows[0].low)


def test_two_accepts_excursion_rejection_restoration_and_repeat():
    source = _source()
    reader = _Read()
    start, = reader.read(["start"], [source["members"]], [70.], [source["member_ids"]])
    goal = Goal(compile_condition([linear_row([0], 4, low=1., high=2.)]))
    episodes = [Episode(SourceSnapshot(source, start), goal, strategy, np.ones(5), [.01], np.zeros(5))
                for strategy in (REVISE, REPEAT)]
    run_episodes(episodes, _Draw(), reader, [[1], [1]])
    current, repeated = episodes
    assert [r["action"] for r in current.rounds] == ["improvement", "improvement", "excursion", "restore"]
    assert current.parent.slot == current.best.slot == 2
    assert len(current.cache) == 7
    np.testing.assert_allclose([r["request"] for r in current.rounds], [1., .6, .2, .25])
    assert [r["request"] for r in repeated.rounds] == [1.] * 4
    assert all(r["parent"] == -1 for r in repeated.rounds)


def test_verified_inventory_rules_and_ordered_reference_slots():
    from channelthermal.inverse.spatial_population import population, policy_source, references
    from channelthermal.inverse.inventory_geometry import RANGE, static_failures

    population_rows, selected = population([])
    assert len(population_rows) == 300 and len(selected) == 30
    assert len({s["physical_id"] for s in population_rows}) == 300
    for value in (70., 90., 130.):
        assert sum(row["reynolds"] == value for row in selected) == 10
    for count in (5, 6, 7):
        sources = [s for s in selected if len(s["members"]) == count]
        assert len(sources) == 10
        for mode in ("fixed", "bounded"):
            source = policy_source(sources[0], mode)
            original = np.array(source["members"])
            changes = list(references(source, count))
            assert len(changes) == 32
            for i, item in enumerate(changes):
                assert item["slot"] == i
                if "members" not in item:
                    assert sum(item["refusals"].values()) == 64
                    continue
                x = np.array(item["members"])
                assert not static_failures(x, allowed_counts=source["allowed_counts"])
                low, high = source["power_bounds"]
                assert low - 1.e-8 <= x[:, 2].sum() <= high + 1.e-8
                if i < 20:
                    delta = (x - original) / RANGE
                    assert np.linalg.norm(delta[:, :2], axis=1).max() <= .03 + 1.e-10
                    assert abs(delta[:, 2]).max() <= .03 + 1.e-10
                elif i >= 28:
                    assert abs(len(x) - count) == 1


def test_step_roundtrip_from_live_packet():
    from channelthermal.inverse.spatial_verification import _local_step

    source = _source()
    reader = _Read()
    start, = reader.read(["start"], [source["members"]], [70.], [source["member_ids"]])
    goal = Goal(compile_condition([linear_row([0, 1, 2], 4, low=1., high=2.)], required_sites=(4, 5)))
    episode = Episode(SourceSnapshot(source, start), goal, REVISE, np.ones(5), [.01], np.zeros(5))

    class CheckedDraw(_Draw):
        def draw(self, snapshot, packet, **kwargs):
            from channelthermal.inverse.spatial_service import _Packet
            return dict(super().draw(snapshot, packet, **kwargs), rows=_Packet(packet).rows)

    episode.issue(CheckedDraw(), 1909)
    assert _local_step(episode.pending) == episode.step


def test_physical_and_structural_pass_are_independent():
    source = _source()
    x = np.asarray(source["members"])
    field = np.zeros((8192, 5))
    row = linear_row([100], 4, low=.5, high=1.5)
    goal = Goal(compile_condition([row]), minimum_distance=.10)
    result = assess(goal, field, field + 1., x, x)
    assert result["physical_pass"] and not result["passed"] and result["worst"] == 1.
    y = x.copy()
    y[:, 1] += 1.
    moved = assess(goal, field, field + 1., x, y)
    assert moved["passed"]


def test_fixed_preference_recomputes_full_product_on_current_field():
    from channelthermal.inverse.spatial_loop import _fixed_preference

    initial = np.ones((8192, 5))
    current = initial.copy()
    current[:, 4] += .3
    goal = Goal(compile_condition([replace(legacy_functional("transport"), low=.5, high=1.5)]))
    first, hint = allocate(goal.physical, initial, np.ones(5))
    step = issue_step(goal, initial, current)
    fixed, report = _fixed_preference(step, first, hint, .75, np.ones(5), current)
    proposed = current.copy()
    for (factor, sites), z in zip(tile_keys(first), hint["standardized"], strict=True):
        proposed[list(sites), factor] += .75 * z
    expected = condition_values(fixed, proposed, initial=current) / goal.scales
    np.testing.assert_allclose(report["nominal"], expected, atol=1.e-12)
    np.testing.assert_allclose(report["standardized"], .75 * np.array(hint["standardized"]))


def test_live_inventory_options_include_survivor_choices(monkeypatch):
    from channelthermal.inverse.inventory_service import InventoryGenerator
    from channelthermal.inverse.spatial_service import SpatialGenerator

    monkeypatch.setattr(InventoryGenerator, "draw", lambda *args, **kwargs: {})
    source = dict(_source(), power_mode="bounded")
    start, = _Read().read(["start"], [source["members"]], [70.], [source["member_ids"]])
    snapshot = SourceSnapshot(source, start)
    step = compile_condition([linear_row([0], 4, low=.5, high=1.)])
    generator = SpatialGenerator.__new__(SpatialGenerator)
    free = generator.draw(snapshot, step)
    fixed = generator.draw(snapshot, step, keep_inventory=True)
    assert free["inventory_options"] == [True, True, True, True] and free["inventory_choices"] == 6
    assert fixed["inventory_options"] == [True, False, False, False] and fixed["inventory_choices"] == 1
