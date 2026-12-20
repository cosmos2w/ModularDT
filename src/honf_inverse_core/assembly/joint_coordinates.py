"""Standardized tangent spaces with arbitrary linear physical constraints."""

import numpy as np


def tangent(active, scales, equalities=()):
    """Keep free coordinates in their original slots and annihilate A D z."""
    free = np.asarray(active, bool)
    scale = np.broadcast_to(np.asarray(scales, float), free.shape)
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Expected finite positive physical axis scales")
    projection = np.diag(free.ravel().astype(float))
    if len(equalities):
        linear = np.asarray(equalities, float).reshape(-1, free.size) * (free * scale).ravel()
        projection -= np.linalg.pinv(linear) @ linear
    return projection
