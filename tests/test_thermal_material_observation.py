from dataclasses import replace

import numpy as np
import pytest

from channelthermal.inverse.material_observation import bind_material_temperature
from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldRequest
from honf_inverse_core.assembly.field_feedback_goals import (
    FieldSupportUnavailable,
    evaluate_field_goal,
    remaining_field_request,
    validate_field_alignment,
)
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows


DOMAIN = dict(nx=16, ny=8, lx=8., ly=4., module_radius=.4)
MEMBERS = np.array([[2., 2., .8], [4., 2., 1.5]])
IDENTITIES = ("first_heater", "other_heater")
EXTERIOR = FieldObservation(np.ones((1, 5)), np.ones((1, 5), bool), [[7.25, 2.25]], [.25],
                            ("outlet_point",), frame="channel", scenario=40.)
DECODED = np.full((128, 5), 4., dtype=np.float32)


def bind(members=MEMBERS, labels=IDENTITIES, *, raw=DECODED, exterior=EXTERIOR, scenario=40.):
    return bind_material_temperature(raw, members, labels, domain=DOMAIN, scenario=scenario,
                                     local_size=8, requested_members=(IDENTITIES[0],), exterior=exterior)


def test_transported_material_and_fixed_exterior_score_on_same_support():
    initial = bind()
    moved = bind(MEMBERS + [[.3, -.2, 0.], [0., 0., 0.]])
    indices = np.arange(1, len(initial.field.values))
    np.testing.assert_allclose(moved.field.positions[1:] - initial.field.positions[1:],
                               np.broadcast_to([.3, -.2], (len(indices), 2)), atol=1e-14)
    np.testing.assert_array_equal(moved.field.positions[0], initial.field.positions[0])
    np.testing.assert_array_equal(moved.field.local_positions, initial.field.local_positions)
    assert moved.field.site_ids == initial.field.site_ids
    assert moved.field.valid[indices, 4].all()
    assert not moved.field.valid[indices, :4].any()
    assert not np.array_equal(moved.corner_weights, initial.corner_weights)
    np.testing.assert_allclose(moved.field.values[indices, 4], 4., atol=1e-6)
    np.testing.assert_array_equal(bind().corner_ids, initial.corner_ids)
    np.testing.assert_array_equal(bind().corner_weights, initial.corner_weights)

    area = initial.field.measure[indices]
    heat_row = SpatialRow(tuple(SpatialTerm(int(i), (4,), float(w)) for i, w in zip(indices, area, strict=True)),
                          "integrated temperature", 1., 1e-2, 3.)
    guard_row = SpatialRow((SpatialTerm(0, (0,), 1.),), "outlet velocity", 1., -.01, .01, role="guard")
    goal = FieldRequest(compile_rows((heat_row, guard_row)))
    increased = bind(MEMBERS + [[.3, -.2, 0.], [0., 0., 0.]], raw=DECODED + 1.)
    evaluated = evaluate_field_goal(goal, initial.field, increased.field)
    assert evaluated.available and evaluated.passed and evaluated.guards_preserved
    target = next(row for row in remaining_field_request(goal, initial.field, increased.field).hard.rows
                  if row.dimension == heat_row.dimension)
    evaluation = next(value * row.physical_multiplier
                      for value, row in zip(evaluated.values, goal.hard.rows, strict=True)
                      if row.dimension == heat_row.dimension)
    assert evaluation == pytest.approx(area.sum(), abs=1e-6)
    assert target.low * target.physical_multiplier == pytest.approx(.01 - area.sum(), abs=1e-6)


def test_alignment_checks_owner_local_frame_and_world_rows():
    start = bind().field
    reordered = bind(MEMBERS[::-1], IDENTITIES[::-1]).field
    validate_field_alignment(start, reordered)
    np.testing.assert_array_equal(start.positions, reordered.positions)
    with pytest.raises(FieldSupportUnavailable, match="requested Thermal member is absent"):
        bind(MEMBERS[:1], IDENTITIES[1:])
    with pytest.raises(FieldSupportUnavailable, match="physical site support"):
        validate_field_alignment(start, replace(start, attachment_ids=(None,) + (IDENTITIES[1],) * (len(start.values) - 1)))
    with pytest.raises(FieldSupportUnavailable, match="physical site support"):
        validate_field_alignment(start, replace(start, scenario=("different operating condition",)))
    changed = start.local_positions.copy()
    changed[1, 0] += .01
    with pytest.raises(FieldSupportUnavailable, match="local coordinates"):
        validate_field_alignment(start, replace(start, local_positions=changed))
    positions = start.positions.copy()
    positions[0, 0] += .01
    with pytest.raises(FieldSupportUnavailable, match="world positions"):
        validate_field_alignment(start, replace(start, positions=positions))


def test_missing_material_corner_is_not_a_fixed_fluid_read():
    original = bind()
    stencil_row = 0
    live = original.corner_weights[stencil_row] > 0
    corrupted = DECODED.copy()
    corrupted[original.corner_ids[stencil_row, live], 4] = np.nan
    invalid = bind(raw=corrupted)
    assert not invalid.field.valid[stencil_row + 1, 4]
    assert invalid.field.valid[0, 4]
    assert invalid.field.values[stencil_row + 1, 4] == 0.
