"""Coordinated finite probes preserve binding, resource constraints and slot count."""

from types import SimpleNamespace

import numpy as np
import pytest

from honf_inverse_core.assembly.field_coordinated import coordinated_probes, shared_receiver_affinity
from honf_inverse_core.assembly.field_finite_motion import prescribed_joint_directions


def scene():
    # The last axis of each member shares a fixed sum.
    fixed = np.tile([0., 1.], 3)
    return SimpleNamespace(
        free=np.ones((3, 2), bool), member_ids=('first', 'second', 'third'),
        projector=np.eye(6) - np.outer(fixed, fixed) / 3., position=np.zeros((2, 2)),
        effect_incidence=np.asarray([[.5, .5, 0], [0, .4, .6]]),
        effect_paths=lambda sites: (np.arange(len(sites)), sites, sites, np.ones(len(sites))),
    )


def test_receiver_mass_selects_pair_and_both_singles_obey_conservation():
    source = scene()
    affinity = shared_receiver_affinity(source, [0, 1], [1., 2.])
    np.testing.assert_allclose(affinity, [[0, .25, 0], [.25, 0, .48], [0, .48, 0]])
    joint = coordinated_probes(source, affinity, [[1, 2], [2, 7], [-1, 3]])
    assert joint.pair == (1, 2)
    np.testing.assert_allclose(np.linalg.norm(joint.motions, axis=(1, 2)), [.25, .25, 1., 1.] * 2)
    assert np.all(joint.motions[..., 1] == 0.)
    assert joint.motions[3, 2, 0] == -joint.motions[7, 2, 0]
    for slot in range(8):
        left, right, both = joint.triplet(slot)
        np.testing.assert_array_equal(left + right, both)
        assert np.count_nonzero(left) == np.count_nonzero(right) == 1


def test_missing_pair_falls_back_without_exposing_controlled_triplets():
    source = scene()
    fallback = coordinated_probes(source, np.zeros((3, 3)), np.ones((3, 2)))
    assert fallback.fallback
    np.testing.assert_array_equal(fallback.motions[[3, 7]].reshape(2, -1), prescribed_joint_directions(source))
    with pytest.raises(ValueError):
        fallback.triplet(0)
    with pytest.raises(ValueError):
        shared_receiver_affinity(source, [0], [-1.])


def test_pair_and_directions_permute_with_the_physical_members():
    source = scene()
    affinity = np.ones((3, 3)) - np.eye(3)
    effect = np.arange(1, 7).reshape(3, 2)
    before = coordinated_probes(source, affinity, effect)
    permutation = [1, 2, 0]
    source.member_ids = tuple(source.member_ids[i] for i in permutation)
    after = coordinated_probes(source, affinity, effect[permutation])
    np.testing.assert_array_equal(before.motions[:, permutation], after.motions)
