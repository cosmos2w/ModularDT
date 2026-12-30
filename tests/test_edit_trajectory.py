from types import SimpleNamespace

import numpy as np
import pytest

from honf_inverse_core.assembly.edit_trajectory import ForecastLayouts, edit_trajectory
from honf_inverse_core.assembly.field_control import FieldLimits
from windfarm.inverse.site_request import inflow_limits


class Observer:
    xy = np.zeros((4, 2))

    def legal(self, delta):
        return not delta[3].any() and np.all(np.abs(delta) <= 2.)

    def physical_id(self, delta):
        assert self.legal(delta)
        return tuple(delta.flat)

    def read(self, layouts, paths):
        return [dict(values=np.array([10. - x.sum()])) for x in layouts]


class Editor:
    def propose(self, scene, limits, *, count, **kwargs):
        vectors = np.zeros((count, 4, 2))
        vectors[:, np.argmin(scene.layout[:3, 0]), 0] = [2., 1., -.5, 0.][:count]
        return vectors, {}

    def correction(self, scene, limits, raw, legal, angle):
        return raw / (4 if angle else 8)


def scene_at(obs, layout):
    return SimpleNamespace(layout=layout, allowed=np.array([True, True, True, False]))


def limits(bound):
    return FieldLimits([[1]], [bound], [1], [False])


def test_fixed_allowance_cumulative_movers_reuse_and_hold():
    bank = ForecastLayouts(Observer())
    path = edit_trajectory(bank, Editor(), scene_at, limits(1))
    assert path["charged"] == 25
    assert [s["capture"] for s in path["steps"]] == [False] + [True]*5
    assert len(path["alternatives"]) == 2
    assert len(set([path["primary"], *path["alternatives"]])) == 3
    assert path["steps"][0]["cache_hits"] == 2
    assert np.array_equal(bank.records[path["primary"]]["layout"][:, 0], [2., 2., 2., 0.])
    again = edit_trajectory(bank, Editor(), scene_at, limits(1))
    assert again["charged"] == 25 and again["actual_reads"] == 0
    held = edit_trajectory(bank, Editor(), scene_at, limits(10))
    assert held["charged"] == 1 and held["primary"] == 0 and held["steps"] == []
    corrected = edit_trajectory(bank, Editor(), scene_at, limits(9), correction="corrected")
    assert corrected["charged"] == 9 and corrected["stop"] == "forecast compliance"


def test_no_acceptance_on_tie_and_no_unpaid_retry():
    observer = Observer()
    observer.read = lambda layouts, paths: [dict(values=np.ones(1)) for _ in layouts]
    bank = ForecastLayouts(observer)
    path = edit_trajectory(bank, Editor(), scene_at, limits(0))
    assert path["primary"] == 0 and path["charged"] == 25
    assert not any(s["capture"] or s["accepted"] for s in path["steps"])


def test_wind_priority_exchange_reverses_strips_and_keeps_all_winds():
    values = np.arange(48).reshape(3, 2, 8) / 100 + 7.
    lower, upper = inflow_limits("lower"), inflow_limits("upper")
    direct = lower.measure(values.ravel())
    exchanged = upper.measure(values[:, ::-1, ::-1].ravel())
    assert direct["distance"] == pytest.approx(exchanged["distance"])
    assert direct["protection"] == pytest.approx(exchanged["protection"])
    np.testing.assert_allclose(direct["signed"][-6:], (7.25-values.mean(-1).ravel())/.25)
    with pytest.raises(ValueError):
        lower.measure(values[:2].ravel())
