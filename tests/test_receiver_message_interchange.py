"""The reassignment control must use active, equal-measure receivers in their actual scene."""

from types import SimpleNamespace

import torch

from honf_runtime.receiver_message_interchange import common_receiver_permutations


def _side(ids, positions, measures, indices, weights):
    scene = SimpleNamespace(
        environment_ids=torch.tensor([ids]),
        environment_coordinates=torch.tensor([positions]),
        environment_measure=torch.tensor([measures]),
        environment_mask=torch.ones(1, len(ids), dtype=torch.bool),
        num_environment_tokens=len(ids),
    )
    return (
        SimpleNamespace(scene=scene),
        SimpleNamespace(anchor_indices=torch.tensor([indices]), anchor_weights=torch.tensor([weights])),
        None,
    )


def test_distinct_lattices_exchange_active_equal_measure_receivers_at_the_same_probe():
    a = _side([0, 1, 2], [[0.0], [1.0], [2.0]], [1.0, 1.0, 9.0], [[0, 1, 2]], [[0.6, 0.4, 0.0]])
    b = _side([0, 1, 2], [[0.25], [1.25], [2.25]], [4.0, 4.0, 4.0], [[1, 2, 0]], [[0.7, 0.3, 0.0]])
    record, perms = common_receiver_permutations((a, b))
    assert record["probe_index"] == 0
    assert [[r["original_id"] for r in rows] for rows in record["receivers_by_scene"]] == [[0, 1], [1, 2]]
    assert [p.tolist() for p in perms] == [[[1, 0, 2]], [[0, 2, 1]]]
    unequal = _side([0, 1, 2], [[0.25], [1.25], [2.25]], [1.0, 2.0, 3.0], [[1, 2, 0]], [[0.7, 0.3, 0.0]])
    assert common_receiver_permutations((a, unequal)) == ({}, [])
