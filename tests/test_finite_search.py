"""Behavior of the shared two-anchor search independent of any trained asset."""
from types import SimpleNamespace

import numpy as np
import pytest

from honf_inverse_core.assembly.field_interval import fit_response, free_basis
from honf_inverse_core.assembly.finite_probes import allocation_mass, directions
from honf_inverse_core.assembly.finite_search import Assessment, fit_local, search


def chart(count=5):
    root = np.zeros((count, 2))
    return SimpleNamespace(
        root=root, projector=np.eye(root.size), lower=-np.ones(root.size), upper=np.ones(root.size),
        linear=None, motion=np.ravel, realize=lambda x: x.reshape(root.shape),
        distance=lambda x, y: np.linalg.norm(x-y))


def test_slope_equivalence_at_root_and_anchor():
    rng = np.random.default_rng(8)
    motion = rng.normal(size=(16, 10))
    fields = rng.normal(size=(16, 4))
    for anchor in (None, 3):
        x, y = motion, fields
        if anchor is not None:
            x = np.vstack((x, np.zeros(10))) - x[anchor]
            y = np.vstack((y, np.zeros(4))) - y[anchor]
        _, model, _ = fit_local(x, y, np.eye(10), floor=.25)
        np.testing.assert_allclose(model, fit_response(motion, fields, anchor=anchor), atol=1.e-12)


def test_donor_support_and_search_permissions():
    mass = np.array([[.1, .3, .6, 0., 0.], [0., .3, .3, .3, .1]])
    distances = np.arange(10).reshape(2, 5)
    current = chart()
    permitted = free_basis([True] + [False]*9, np.tile([0., 1.], 5))
    current.projector = permitted @ permitted.T
    for policy in ("organized", "permuted", "geometry", "coordinate"):
        actual = allocation_mass(mass, distances, 17, policy)
        np.testing.assert_array_equal(actual > 0, mass > 0)
        np.testing.assert_allclose(actual.sum(1), mass.sum(1))
        vectors = np.stack([d["vector"] for d in directions(current, 17, mass, distances, policy)])
        assert np.linalg.matrix_rank(vectors) == len(vectors) == 8
        np.testing.assert_allclose(vectors[:, 0], 0., atol=1.e-12)
        np.testing.assert_allclose(vectors[:, 1::2].sum(1), 0., atol=1.e-12)


@pytest.mark.parametrize("policy", ["organized", "direct", "fixed", "coordinate", "permuted", "geometry"])
def test_even_response_and_paid_alternatives(policy):
    calls = []

    def observe(layouts):
        calls.append(len(layouts))
        return [np.sum(x*x) for x in layouts]

    def score(first, last):
        return Assessment([last-first, 0.], [[.01, .02], [-.5, .5]], [False, True])

    result = search(chart(), observe, score, ordinal=2, mass=np.eye(5), distances=np.eye(5), policy=policy)
    assert calls[:2] == [1, 16] and sum(calls) <= 29
    assert result["attempts"] == 6 and len(result["bank"]) == 29
    paid = set()
    for batch in result["rounds"]:
        for index in batch["nominations"]:
            assert index not in paid
            paid.add(index)
        assert batch["incumbent"] in paid and batch["alternative"] in paid
        assert result["bank"][batch["incumbent"]]["utility"] == 1.
    assert result["rounds"][0]["incumbent"] == result["rounds"][-1]["incumbent"]


def test_all_missing_children_preserve_hold_and_positions():
    result = search(chart(2), lambda layouts: [x if not x.any() else None for x in layouts],
                    lambda *_: Assessment([0.], [[1., 2.]], [False]), ordinal=0, policy="coordinate")
    assert all(batch["incumbent"] == 0 and batch["nominations"] == [None, None]
               for batch in result["rounds"])
    assert result["attempts"] == 6


def test_locked_coordinates_are_exactly_zero_after_decomposition():
    rng = np.random.default_rng(293)
    projector = np.diag([0., 0., 1., 1., 1., 1.])
    basis, slope, _ = fit_local(rng.normal(size=(17, 6)), rng.normal(size=(17, 4)), projector)
    assert basis.shape == (6, 4)
    np.testing.assert_array_equal(basis[:2], 0.)
    np.testing.assert_array_equal(slope[:2], 0.)
