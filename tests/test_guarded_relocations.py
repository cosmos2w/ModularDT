"""Guarded physical proposals retain their identities through feedback."""
import numpy as np
import pytest

from honf_inverse_core.assembly.finite_probes import relocation_masses
from honf_inverse_core.assembly.relocation import (
    RelocationRequest, delivery, matched_separation, search_relocations,
)


class Reader:
    def __init__(self, order, blocked=False):
        self.order = order
        self.blocked = blocked
        self.calls = []

    def legal(self, delta):
        return not self.blocked or not delta.any()

    def read(self, deltas, paths=False):
        self.calls.extend(deltas)
        results = []
        for delta in deltas:
            physical = delta[np.argsort(self.order)]
            row = dict(values=[physical[1, 1] + physical[0, 0], physical[2, 1]])
            if paths:
                row.update(mass=np.array([[.1, .7, .1, .1], [0., 0., .8, .2]])[:, self.order],
                           distance=np.array([[1., 3., 2., 4.], [1., 2., 3., 4.]])[:, self.order])
            results.append(row)
        return results


def run(policy="honf", reverse=False, order=(0, 1, 2, 3), lock=None, blocked=False):
    reader = Reader(order, blocked)
    request = RelocationRequest(np.eye(2)[::-1 if reverse else 1], (False,), 1.)
    xy = np.column_stack((order, order))
    available = [order.index(i) for i in range(4) if i != lock]
    result = search_relocations(reader, request, xy, available, policy=policy, ordinal=2)
    assert len(result["bank"]) == 29
    assert sum(r["status"] == "observed" for r in result["bank"]) == len(reader.calls)
    assert len({tuple(x.ravel()) for x in reader.calls}) == len(reader.calls)
    for delta in reader.calls:
        assert np.count_nonzero(delta.any(axis=1)) <= 2
        assert np.linalg.norm(delta, axis=1).max() <= 1 + 1.e-12
    return reader, result


def test_common_positions_permutation_lock_and_replay():
    reader, base = run()
    for policy in ("honf", "distance"):
        other, _ = run(policy, reverse=True)
        np.testing.assert_array_equal(reader.calls[:9], other.calls[:9])
    perm = (2, 0, 3, 1)
    relabeled, result = run(order=perm)
    np.testing.assert_allclose(np.array(relabeled.calls)[:, np.argsort(perm)], reader.calls, atol=1.e-9)
    assert result["rank"] == base["rank"] == 4
    restricted, _ = run(lock=1)
    np.testing.assert_array_equal(restricted.calls[0], reader.calls[0])
    assert not np.array(restricted.calls)[:, 1].any()
    np.testing.assert_array_equal(run()[0].calls, reader.calls)


def test_preserve_receiver_mass_then_fallback():
    mass = np.array([[[.1, .5, .2], [0., 0., .2]], [[0., 0., 0.], [0., 0., 0.]]])
    for policy in ("distance", "honf"):
        p, fallback = relocation_masses(mass, np.ones_like(mass), [0, 2], policy)
        np.testing.assert_allclose(p[0], [.3, 0., .7] if policy == "distance" else [.2, 0., .8])
        np.testing.assert_allclose(p[1], [.5, 0., .5])
        assert fallback.tolist() == [False, True]


def test_exhaustion_and_guard_priority():
    _, result = run(blocked=True)
    assert result["rank"] == 0
    assert all(s["primary"] == 0 and s["alternative"] is None for s in result["snapshots"])
    rows = [dict(utility=u, margin=m, layout=np.array([x]))
            for u, m, x in [(0., 1., 0.), (1., .1, .5), (1., .2, .6), (.79, .5, -1.)]]
    assert delivery(rows[:1], np.subtract) == (0, None)
    assert delivery(rows, lambda a, b: np.linalg.norm(a-b)) == (2, 1)
    request = RelocationRequest(np.eye(2), (True,), 1.)
    assert request.assess([0., 0.], [1., -1.]).metrics()["passed"]
    assert not request.assess([0., 0.], [1., 1.01]).metrics()["passed"]
    np.testing.assert_allclose(request.urgency(request.assess([0., 0.], [1.1, -.7])), [1., .7])


def test_match_only_permitted_identities():
    xy = np.array([[0., 0.], [1., 0.]])
    swap = xy[::-1]-xy
    assert matched_separation(xy, swap, 0*xy)[0] == 1.
    assert matched_separation(xy, swap, 0*xy, [[0, 1]])[0] == 0.
    with pytest.raises(ValueError):
        run(policy="invalid")


def test_deadline_is_inclusive_and_never_uses_late_feedback():
    from honf_inverse_core.assembly.relocation import timed_delivery

    snapshots = run()[1]["snapshots"]
    assert timed_delivery(snapshots, 0.)["primary"] == 0
    assert timed_delivery(snapshots, snapshots[1]["seconds"]) == snapshots[1]
    assert timed_delivery(snapshots, np.inf) == snapshots[-1]


def test_graded_residuals_keep_guard_limits_and_exact_compliance():
    request = RelocationRequest(np.diag([-1., 2., 4.]), (False, True), 1.)
    harder = request.with_target(2.)
    changes = np.array([[0., 0., 0.], [-2., 1., .25], [-1.9, -.55, -.3], [-3., 0., .3]])
    gaps = harder.residuals(changes)
    np.testing.assert_allclose(gaps, [[1, 0, 0], [0, 0, 0], [.05, .1, .2], [0, 0, .2]])
    for row, deficits in zip(changes, gaps):
        exact = harder.assess(np.zeros(3), row).metrics()
        assert exact["passed"] == (not deficits.any())
    np.testing.assert_array_equal(request.residuals(changes[2])[1:], gaps[2, 1:])
    assert request.operator[0, 0] == -1.
    with pytest.raises(ValueError):
        request.with_target(0.)
    with pytest.raises(ValueError):
        request.residuals([0., np.nan, 1.])
