"""Thermal observations, fixed controls and permission changes for cumulative editing."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.editing import make_observer, thermal_limits, thermal_scene
from honf_inverse_core.assembly.field_examples import request_library


def test_provider_replay_accepts_only_actions_and_captures_fresh_fields():
    spec = spec_from_file_location("collector", Path(__file__).parents[1] / "scripts/collect_field_menus.py")
    collector = module_from_spec(spec)
    spec.loader.exec_module(collector)
    observer = SimpleNamespace()
    observer.capture = lambda: observer.base.copy()
    observer.read = lambda moves: (observer.base + moves).sum((1, 2))
    data = [dict(depth=i, priority="lower", base=[[i * .1, 0]], moves=[[[.1, 0]]],
                 common=1, adjustments=[]) for i in range(4)]
    rows = list(collector.replay(observer, data))
    np.testing.assert_allclose([r["values"][0] for r in rows], [.1, .2, .3, .4])
    np.testing.assert_allclose(rows[-1]["scene"], [[.3, 0]])
    data[0]["values"] = [50.]
    with pytest.raises(ValueError, match="Only input actions"):
        list(collector.replay(observer, data))


def test_held_spatial_rows_never_appear_in_training():
    values = np.r_[np.arange(8.) + 13, np.ones(8), 17., 20., 4.]
    limits = [thermal_limits(priority) for priority in ("lower", "upper")]
    held = thermal_limits("lower", held=True)
    np.testing.assert_allclose(held.matrix[:4] @ values, [14, 15, 18, 19])
    np.testing.assert_allclose(limits[0].matrix[:4] @ values, [13.5, 15.5, 17.5, 19.5])
    np.testing.assert_array_equal(limits[0].protection[:6], ~limits[1].protection[:6])
    np.testing.assert_array_equal(limits[0].protection[6:], [True, True, True])
    requests, _ = request_library(limits, values, np.ones(19), np.zeros((5, 19)), np.random.default_rng(0))
    assert np.all(np.count_nonzero(requests["benefit"][..., :4, :], axis=-1) == 2)
    assert np.array_equal(requests["benefit"][0, 0], -limits[0].matrix / limits[0].scale[:, None])


def test_accumulated_scene_and_locked_member_preserve_identity_and_load():
    case = {"members": [[2., 2., 1.1], [4., 2., 1.2], [6., 2., 1.3], [8., 2., 1.4]],
            "available": [0, 1, 2], "member_ids": [10, 20, 30, 40], "receivers": [1, 2],
            "id": "four_heaters", "reynolds": 100.}
    reader = SimpleNamespace(mode="dense", query=SimpleNamespace(batch_size=64))
    observer = make_observer(reader, case)
    delta = np.array([[0., .15], [0., 1.05], [0., -.25], [0., 0.]])
    assert observer.chart.relocate(delta) is None and observer.legal(delta)
    layout = observer.layout(delta)
    np.testing.assert_array_equal(layout[:, 2], np.asarray(case["members"])[:, 2])
    obs = dict(values=np.ones(19), measurement_xy=np.ones((19, 2)), receiver_xy=np.ones((4, 2)),
               receiver_mass=np.zeros((19, 4, 4)))
    scene = thermal_scene(case, obs, delta)
    np.testing.assert_allclose(scene.xy, layout[:, :2] / .9)
    assert scene.allowed.tolist() == [True, True, True, False]
    assert scene.named.tolist() == [False, True, True, False]
    delta[3, 0] = .1
    assert not observer.legal(delta)


def test_reserved_neutral_variants_preserve_owner_boundaries():
    import pytest
    from channelthermal.inverse.editing import ThermalReservations

    root = {"id": "fresh", "members": [[2., 2., 1.], [4., 2., 1.2], [6., 2., 1.4]]}
    motion = np.array([[.5, 0], [0., 0.], [0., 0.]])
    audit = {"id": "fresh", "layouts": {"minus": -motion, "plus": motion, "double": 2 * motion}}
    excluded = ThermalReservations([root], [audit])
    owner = {"id": "familiar", "members": [[2., 2., 1.3], [4., 2., 1.2], [8., 3., 1.4]]}
    conflict = excluded.for_owner(owner)
    for candidate in (np.zeros_like(motion), motion, -motion, 2 * motion):
        assert conflict(candidate)
    assert not conflict(1.5 * motion)
    # Each individual layout, not the union, must match at least two centers.
    assert not excluded.for_owner({"id": "other", "members": [[2.45, 2., 1.3], [1.55, 2., 1.2]]})(
        np.zeros((2, 2)))
    with pytest.raises(ValueError, match="Reserved"):
        excluded.for_owner(dict(root, id="shared_inventory"))
    with pytest.raises(ValueError, match="Reserved"):
        excluded.for_owner(dict(owner, id="fresh"))
    with pytest.raises(ValueError, match="neutral family"):
        ThermalReservations([root], [])
