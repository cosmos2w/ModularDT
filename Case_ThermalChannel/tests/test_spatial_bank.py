from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from honf_inverse_core.assembly.spatial_conditions import (
    SpatialRow, SpatialTerm, coefficient_audit, condition_values, passes, row_levels,
)
from channelthermal.inverse.inventory_packets import OPERATIONS, evaluate, request_row
from channelthermal.inverse import multiregion_operations as old_grid
from channelthermal.inverse.spatial_bank import (
    Group, mechanism_distribution, preference_distribution, replay_edit, replay_source,
)
from channelthermal.inverse.spatial_conditions import (
    FACTOR_MASK, XY, cell_rectangle, compile_condition, fitting_allowed, legacy_functional, legacy_row, linear_row,
    mask_sites, native_observations, point_site, polygon_sites, rectangle_sites,
)
from channelthermal.inverse.spatial_templates import rectangle_reservations
from channelthermal.inverse.spatial_visits import DRAW_STRATA, SpatialSampler


def _scaled(row, factor):
    intervals = row.low * factor, row.high * factor
    return replace(row, terms=tuple(replace(term, weight=term.weight * factor) for term in row.terms),
                   low=min(intervals), high=max(intervals), scale=row.scale * abs(factor),
                   low_closed=row.low_closed if factor > 0 else row.high_closed,
                   high_closed=row.high_closed if factor > 0 else row.low_closed)


def test_native_coordinates_and_permission_mask():
    sites = cell_rectangle(36, 31, 4, 6)
    dx = 6 / 64
    assert rectangle_sites(36 * dx, 31 * dx, 40 * dx, 37 * dx) == sites
    assert polygon_sites([(36 * dx, 31 * dx), (40 * dx, 31 * dx),
                          (40 * dx, 37 * dx), (36 * dx, 37 * dx)]) == sites
    region = np.zeros((64, 128), dtype=bool)
    region[31:37, 36:40] = True
    assert mask_sites(region) == sites
    assert point_site(coordinate=(dx, 0.5 * dx), tolerance=dx) == 0
    with pytest.raises(ValueError, match="tolerance"):
        point_site(coordinate=(dx, 0.5 * dx), tolerance=dx / 3)
    field = np.full((64, 128, 5), 7.0)
    field.reshape(-1, 5)[3015, 0] = 1e300
    members = np.array([[*XY[0], 1.2]])
    material = np.ones((64, 128), dtype=bool)
    material.ravel()[8191] = False
    values, mask = native_observations(field, material, members)
    assert not mask[0].any() and not mask[8191].any()
    assert not mask[:, 3].any()
    assert not FACTOR_MASK[[3015, 5063], 0].any()
    assert not FACTOR_MASK[[3047, 5095], 4].any()
    assert values[3015, 0] == 0 and values[3015, 4] == 7.0


def test_canonical_rows_intersection_preserves_roles_and_canceled_support():
    left = linear_row((17, 18), 4, scale=4, low=1, high=3, low_closed=False)
    right = linear_row((21, 22), 4, scale=3, low=-2, high=-1)
    duplicated = replace(left, terms=(*left.terms, SpatialTerm(41, (4,), 8), SpatialTerm(41, (4,), -8)))
    direct = compile_condition((duplicated, right))
    assert direct == compile_condition((_scaled(right, 2), _scaled(duplicated, -4)))
    assert 41 in direct.required_sites and (41, 4) in direct.required_factors
    conflict = compile_condition((left, replace(left, low=3, high=6, low_closed=False, role="guard")))
    assert conflict.impossible and len(conflict.rows) == 1
    assert conflict.rows[0].roles == ("demand", "guard")
    assert not passes(conflict, [3])
    values = np.ones((8192, 5))
    valid = FACTOR_MASK.copy()
    valid[41, 4] = False
    assert np.isnan(condition_values(direct, values, valid, initial=values)).all()


def test_products_use_full_levels_and_both_factor_permissions():
    row = SpatialRow((SpatialTerm(2, (0, 4), 0.5, 3, "velocity temperature length"),),
                     "velocity temperature length", 2, 5, 6)
    condition = compile_condition((row,))
    source = np.zeros_like(FACTOR_MASK, dtype=float)
    current = source.copy()
    source[2, [0, 4]] = [2, 5]
    current[2, [0, 4]] = [3, 8]
    assert row_levels(row, current, FACTOR_MASK) - row_levels(row, source, FACTOR_MASK) == 5.5
    values = condition_values(condition, current, FACTOR_MASK, initial=source, initial_valid=FACTOR_MASK)
    assert passes(condition, values)
    denied = FACTOR_MASK.copy()
    denied[2, 4] = False
    current[2, 4] = 1e300
    with np.errstate(over="raise"):
        unavailable = condition_values(condition, current, denied, initial=source, initial_valid=FACTOR_MASK)
    assert np.isnan(unavailable[0]) and not passes(condition, unavailable)
    with pytest.raises(ValueError, match="unavailable"):
        compile_condition((replace(row, terms=(replace(row.terms[0], site=3015),)),))
    with pytest.raises(ValueError, match="units"):
        compile_condition((replace(row, terms=(replace(row.terms[0], dimension="pressure"),)),))


def test_full_legacy_reference_levels_and_bounds():
    rng = np.random.default_rng(90)
    fields = rng.normal(size=(3, 8192, 5))
    valid = np.broadcast_to(FACTOR_MASK, fields.shape)
    old = evaluate(fields[:, old_grid.CELLS], valid[:, old_grid.CELLS])
    assert len(OPERATIONS) == old.shape[1] == 22
    for index, name in enumerate(OPERATIONS):
        legacy = legacy_row(request_row(name, 2.0, 0.25, 1.0, low_closed=False))
        assert np.allclose(row_levels(legacy, fields, valid), old[:, index], rtol=1e-14, atol=1e-14)
        compiled = compile_condition((legacy,)).rows[0]
        translated = row_levels(compiled, fields, valid) * compiled.physical_multiplier
        assert np.allclose(translated, old[:, index], rtol=1e-14, atol=1e-14)
    target = compile_condition((linear_row((30,), 4, low=0.5, high=1, low_closed=False),))
    assert passes(target, [0.5]) == False
    assert passes(target, [1.0]) == True


def test_heldout_composition_detects_changes_of_basis_and_ratio_mixtures():
    pressure = legacy_functional("pressure_drop")
    lower, upper = (legacy_functional(f"{name}_transport") for name in ("lower", "upper"))
    total, split, flow = (legacy_functional(name) for name in ("transport", "split", "flow"))
    assert not fitting_allowed(compile_condition((pressure, total, split)))
    assert fitting_allowed(compile_condition((pressure, total)))
    with pytest.raises(ValueError, match="held out"):
        compile_condition((pressure, lower, upper), fitting=True)

    def mixed(row, factor):
        return replace(row, terms=(*row.terms, *(replace(term, dimension=row.dimension, weight=factor * term.weight)
                                                 for term in flow.terms)))

    altered = compile_condition((pressure, mixed(lower, -2), mixed(upper, 3), flow))
    rank, recovered = coefficient_audit(altered.rows, (pressure, lower, upper))
    assert rank == 4 and recovered == (True, True, True)
    assert not fitting_allowed(altered)
    ratio_term = replace(total, terms=tuple(replace(term, reference=2.0) for term in total.terms))
    assert not fitting_allowed(compile_condition((ratio_term,)))
    assert all((x, y, 8, 8) in rectangle_reservations()[0] and (x2, y2, 8, 8) in rectangle_reservations()[0]
               for x, y, x2, y2 in rectangle_reservations()[1][8, 8])


def test_replay_envelope_preserves_survivors_and_does_not_rebirth_retired_ids():
    original = dict(source_id="first", member_ids=["m1", "m2", "m3"], allowed_counts=[2, 3, 4], power_bounds=[3.0, 4.0],
                    locked_survival=[True, False, False], locked_axes=[[False] * 3] * 3, required_public=["q07"])
    incoming = dict(edit_id="first->second", member_ids=["m1", "m2", "new_local"])
    current = dict(original, source_id="second", member_ids=["raw1", "raw2", "raw3"],
                   members=[[0.0, 0.0, 1.1]] * 3, power_bounds=[2.0, 5.0], required_public=[])
    updated = replay_source(original, incoming, current)
    assert updated["power_bounds"] == original["power_bounds"] and updated["required_public"] == ["q07"]
    outgoing = dict(edit_id="second->third", survivor_map=[0, -1, 1], active_axes=[[False] * 3] * 3,
                    members=[[0.0, 0.0, 1.2]] * 3, final_count=3)
    result = replay_edit(updated, outgoing)
    assert result["member_ids"][:2] == [updated["member_ids"][i] for i in (0, 2)]
    assert "m3" not in result["member_ids"] and "new_local" not in result["member_ids"]
    assert replay_edit(updated, dict(outgoing, members=[[0, 0, 1.5]] * 3)) is None
    assert replay_edit(updated, dict(outgoing, survivor_map=[-1, 0, 1])) is None


def test_witness_mixture_and_restart_keep_every_compatible_child_positive():
    edits = [dict(mechanism=mechanism, final_count=count) for mechanism, count in (
        ("hold", 5), ("motion_and_power", 5), ("motion_and_power", 5), ("net_increase", 6), ("net_decrease", 4),
    )]
    answers = (0, 1, 2, 3, 4)
    base = mechanism_distribution(answers, edits, 5)
    assert np.array_equal(base, [0.25, 0.125, 0.125, 0.25, 0.25])
    tilted = preference_distribution(base, [0.0, 0.1, 0.5, 0.9, 2.0])
    assert np.isclose(tilted.sum(), 1.0) and np.all(tilted >= 0.5 * base)
    assert tilted[0] > base[0] and tilted[-1] < base[-1]
    groups = [Group(0, stratum, stratum, (), answers) for stratum in dict.fromkeys(DRAW_STRATA)]
    fixture = SimpleNamespace(groups=groups, fit_group_count=len(groups), edits=edits,
                              sources=[{"source_id": "native-test", "members": [[0, 0, 1.0]] * 5}],
                              preferences={0: {"1": [1.0, [], [0.0, 0.1, 0.5, 0.9, 1.0]]}}, monitors={"familiar": [0]},
                              condition=lambda *_: None)
    continuous = SpatialSampler(fixture, 13)
    first = continuous.draw([0])
    assert len(first) == 8 and all(visit.edit_index in answers for visit in first)
    interrupted = SpatialSampler(fixture, 13)
    interrupted.load_state_dict(continuous.state_dict())
    assert interrupted.draw([0, 0]) == continuous.draw([0, 0])
    assert interrupted.monitor("familiar") == continuous.monitor("familiar")
    assert np.array_equal(interrupted.exposure, continuous.exposure)
    assert interrupted.audit == continuous.audit and isinstance(interrupted.audit, Counter)
