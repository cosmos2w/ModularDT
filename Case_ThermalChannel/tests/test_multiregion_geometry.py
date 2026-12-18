import json

import numpy as np

from channelthermal.inverse.local_assembly import ThermalLocalRequest
from channelthermal.inverse.multiregion_bank import local_proposals
from channelthermal.inverse.multiregion_geometry import POWER_ATOL, move, segment_clearance
from channelthermal.inverse.redesign_metrics import layout_distances
from channelthermal.inverse.transport_geometry import MEMBER_RANGE, TransportGeometry


def test_segment_can_admit_command_on_excluded_side_of_starting_plane():
    base = np.array([[4, 3, 1.2], [5.2, 3, 1.2]])
    desired = np.array([[0., 0., 0.], [-.2, .7, 0.]])
    geometry = TransportGeometry(ThermalLocalRequest(2, 60, ()), {})
    command = desired / MEMBER_RANGE
    exact = move(geometry, base, command, position_cap=.20, power_cap=0, mode="segment", preserve_subset=True)
    tangent = move(geometry, base, command, position_cap=.20, power_cap=0, mode="tangent", preserve_subset=True)
    np.testing.assert_allclose(exact.members, base + desired)
    assert exact.segment_clear and not exact.tangent_clear
    assert tangent.failure is None and tangent.repairs == 1
    assert np.abs(tangent.motion[1, 0]) < np.abs(command[1, 0])


def test_static_relocation_keeps_other_disks_fixed_when_required_point_blocks_passage():
    base = np.array([[3.2, 3, 1.2], [8, 4, 1.2]])
    direction = np.array([[1.6, 0, 0], [0, 0, 0]]) / MEMBER_RANGE
    request = ThermalLocalRequest(2, 60, ())
    geometry = TransportGeometry(request, {"required": [4, 3]})
    segment = move(geometry, base, direction, position_cap=.20, power_cap=0, mode="segment")
    jump = move(geometry, base, direction, position_cap=.20, power_cap=0, mode="relocation")
    assert segment.members is None and segment.failure == "segment_clearance"
    assert ("sensor", "module:0", "required") in segment.blockers
    assert jump.members is not None and jump.endpoint_clear and not jump.segment_clear
    np.testing.assert_array_equal(jump.members[1], base[1])
    assert min(segment_clearance(geometry, base, jump.members)) < 0
    neutral = TransportGeometry(request, {})
    neutral_path = move(neutral, base, direction, position_cap=.20, power_cap=0, mode="segment")
    np.testing.assert_allclose(neutral_path.members, jump.members)


def test_fixed_power_is_serialized_in_float64_with_every_frozen_coordinate_intact():
    base = np.array([[2, 2, .65], [5, 4, 1.55], [8, 2, 1.40]])
    free = np.ones_like(base, dtype=bool)
    free[2] = False
    free[0, 1] = False
    geometry = TransportGeometry(ThermalLocalRequest(3, 60, ()), {}, free=free)
    target = float(base[:, 2].sum())
    direction = np.array([[0, -.03, -.30], [0, 0, .12], [.1, 0, .28]])
    fixed = move(
        geometry, base, direction, position_cap=.06, power_cap=.30, power_rule="fixed_total", total_power=target,
    )
    decoded = np.asarray(json.loads(json.dumps(fixed.members.tolist())), dtype=np.float64)
    assert abs(decoded[:, 2].sum() - target) <= POWER_ATOL
    assert abs(decoded[0, 2] - base[0, 2]) > .10
    np.testing.assert_array_equal(decoded[~free], base[~free])
    assert geometry.check(decoded)[1] == []
    assert np.max(np.abs(fixed.motion[:, 2])) <= .30 + 1e-12
    assert np.isclose(fixed.power_residual, decoded[:, 2].sum() - target)
    ordinary = move(geometry, base, direction, position_cap=.06, power_cap=.30)
    assert not np.isclose(ordinary.members[:, 2].sum(), target)


def test_fixed_local_menu_uses_all_signed_axes_and_bounded_joint_directions():
    base = np.array([[2, 2, 1.1], [5, 4, 1.5], [8, 2, 1.4]])
    free = np.ones_like(base, dtype=bool)
    for rule in ("ordinary", "fixed_total"):
        commands = tuple(local_proposals(base, free, np.random.default_rng(1234), rule))
        assert len(commands) == 6 * len(base) + 8
        assert all(np.max(np.abs(row.command)) <= .03 + 1e-12 for row in commands)
        axes = [row.command for row in commands if row.kind in ("single_disk_x", "single_disk_y")]
        assert len(axes) == 4 * len(base)
        for command in axes:
            assert np.count_nonzero(command) == 1
            assert any(np.array_equal(-command, counterpart) for counterpart in axes)
        if rule == "fixed_total":
            for proposal in commands:
                assert abs(proposal.command[:, 2].sum()) < 1e-12


def test_pure_exchange_or_permutation_does_not_meet_a_spatial_floor():
    base = np.array([[2., 2., 1.2], [5., 4., 1.4]])
    exchange = base.copy()
    exchange[:, 2] = exchange[::-1, 2]
    distance = layout_distances(base, np.stack([exchange, base[::-1]]))
    np.testing.assert_array_equal(distance[:, 0], [0, 0])
    assert distance[0, 1] > 0 and distance[1, 1] == 0
