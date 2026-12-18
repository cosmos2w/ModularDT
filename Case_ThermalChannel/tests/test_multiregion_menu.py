from collections import Counter

import numpy as np

from channelthermal.inverse.multiregion_menu import _limit_step, build_menu, gap_pool, independent_draw
from channelthermal.inverse.multiregion_operations import Band, NAMES, Request, XY
from channelthermal.inverse.transport_geometry import MEMBER_RANGE


def _request(members, *, fixed_total=True, free=(), operation="temperature_mean"):
    return Request("target", "root", 60., tuple(map(tuple, members)), (Band(operation, -.10, .10),),
                   fixed_total=fixed_total, free=tuple(map(tuple, free)))


def _assert_legal(menu, request, base):
    values = np.zeros(len(NAMES))
    for slot in menu:
        if slot.eligible:
            assert request.verify(slot.move.members, values, np.ones(len(NAMES)))
            motion = (slot.move.members - base) / MEMBER_RANGE
            assert np.abs(motion[:, :2]).max() <= slot.position_cap + 1e-12
            assert np.abs(motion[:, 2]).max() <= slot.power_cap + 1e-12
            assert not slot.duplicate
        assert slot.solves <= 2 and slot.move.repairs <= 2


def test_menu_keeps_common_slots_and_exact_mode_counts_under_widening():
    base = np.array([[2., 2., 1.1], [4., 4., 1.4], [8., 2., 1.2]])
    request = _request(base)
    jacobian = np.random.default_rng(5).normal(size=(1, *base.shape))
    modes = np.random.default_rng(8).uniform(-.09, .09, size=(3, *base.shape))
    local = build_menu(request, base, jacobian, [.25], key=816, directions=modes, preferred_mode=1)
    wider = build_menu(request, base, jacobian, [.25], key=816, directions=modes,
                       widening="relocation", preferred_mode=1)
    direct = build_menu(request, base, jacobian, [.25], key=816)
    assert len(local) == len(wider) == len(direct) == 24
    assert local[0].kind == "hold" and local[0].eligible
    for left, right, control in zip(local[:12], wider[:12], direct[:12], strict=True):
        assert left.name == right.name == control.name
        np.testing.assert_array_equal(left.move.members, right.move.members)
        np.testing.assert_array_equal(left.move.members, control.move.members)
    assert Counter(slot.mode for slot in local[12:]) == {0: 4, 1: 4, 2: 4}
    assert Counter(slot.mode for slot in wider[12:18]) == {0: 2, 1: 2, 2: 2}
    assert not any(slot.wide for slot in wider[:18])
    assert [slot.kind for slot in wider[18:]] == [
        "coordinated", "coordinated", "rearrangement", "redistribution", "relocation", "relocation",
    ]
    assert all(slot.wide for slot in wider[18:])
    _assert_legal(local, request, base)
    _assert_legal(wider, request, base)


def test_matching_field_and_kpi_quadratics_yield_same_motion_with_equal_power():
    base = np.array([[3., 2., 1.1], [7., 4., 1.4]])
    request = _request(base)
    jacobian = np.array([[[1., 0, 0], [0, 0, 0]], [[0., 0, 1.], [0, 0, -1.]]])
    target = np.array([.01, .02])
    matrix = jacobian.reshape(2, -1)
    hessian = matrix.T @ matrix + .01 * np.eye(base.size)
    force = matrix.T @ target
    expected = np.linalg.solve(hessian, force).reshape(base.shape)
    menu = build_menu(request, base, jacobian, target, key=5, curvature=hessian, rhs=force[None])
    np.testing.assert_allclose(menu[8].move.motion, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(menu[12].move.motion, expected, atol=1e-12, rtol=0)
    assert menu[12].duplicate and not menu[12].eligible
    _assert_legal(menu, request, base)


def test_simple_wide_rungs_are_independent_of_contracted_local_radius():
    base = np.array([[3., 2., 1.1], [7., 4., 1.4]])
    request = _request(base)
    jacobian = np.ones((1, *base.shape))
    menu = build_menu(request, base, jacobian, [.25], key=816, radius=.015, widening="simple")
    assert len(menu) == 24 and all(slot.position_cap <= .015 for slot in menu[:18])
    assert [slot.position_cap for slot in menu[18:]] == [.12, .16, .20, .12, .16, .20]
    assert all(slot.geometry == "segment" for slot in menu[18:])
    assert any(slot.eligible for slot in menu[1:18])
    _assert_legal(menu, request, base)


def test_supplied_remote_gap_is_masked_when_required_sensor_blocks_segment():
    point = XY[13]
    base = np.array([[point[0] - .7, point[1], 1.2], [2.5, 4., 1.2]])
    supported = next(name for name in NAMES if name.endswith("q13_q21"))
    request = _request(base, operation=supported)
    requested = np.array([[[1.4 / MEMBER_RANGE[0], 0., 0.], [0., 0., 0.]]])
    jacobian = np.ones((1, *base.shape))
    endpoint = build_menu(request, base, jacobian, [.25], key=67, widening="relocation", gaps=requested)
    continuous = build_menu(request, base, jacobian, [.25], key=67, widening="relocation",
                            gaps=requested, segment_only=True)
    assert endpoint[22].eligible and endpoint[22].geometry == "relocation"
    assert endpoint[22].move.endpoint_clear and not endpoint[22].move.segment_clear
    assert continuous[22].move.failure == "segment_clearance" and not continuous[22].eligible
    np.testing.assert_array_equal(endpoint[22].move.members[1], base[1])
    assert endpoint[23].move.failure == continuous[23].move.failure == "unavailable_direction"
    _assert_legal(endpoint, request, base)
    _assert_legal(continuous, request, base)


def test_gap_and_independent_sources_honor_fixed_inventory_and_power():
    base = np.array([[2., 2., 1.1], [5., 4., 1.4], [8., 2., 1.2]])
    free = np.ones_like(base, dtype=bool)
    free[0] = False
    request = _request(base, free=free)
    gaps = gap_pool(request, base, key=12, wide_radius=.16)
    assert 0 < len(gaps) <= 8
    for gap in gaps:
        assert not gap[0].any()
        assert not gap[:, 2].any()
        assert request.verify(base + MEMBER_RANGE * gap, np.zeros(len(NAMES)), np.ones(len(NAMES)))
    sampled = independent_draw(request, key=109)
    assert sampled.shape == base.shape and not np.array_equal(sampled, base)
    np.testing.assert_array_equal(sampled, independent_draw(request, key=109))
    np.testing.assert_array_equal(sampled[0], base[0])
    assert request.verify(sampled, np.zeros(len(NAMES)), np.ones(len(NAMES)))


def test_tangent_correction_at_a_binding_face_does_not_mask_another_limit():
    slack = np.array([-np.finfo(float).eps, .25])
    with np.errstate(divide="raise", invalid="raise"):
        assert _limit_step(slack, np.array([0., -.50])) == .5
        assert _limit_step(slack, np.array([.01, -.10])) == 1.
        assert _limit_step(slack, np.array([-.01, -.10])) == 0.
