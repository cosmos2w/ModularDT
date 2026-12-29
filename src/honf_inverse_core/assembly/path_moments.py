"""Resolve applied donor weights by the receivers used in a query."""

import numpy as np


def receiver_moments(mass, receivers, readings):
    """Return mass and centered moments for each reading and physical donor.

    mass[j, r, i] is the applied coefficient from member i through receiver r
    to observation j, summed with the observation's quadrature weights.
    Reading and receiver positions must be in a common frame, in diameters.
    The centered channels vanish under conditional independence of member
    and receiver, even when both marginal distributions are very nonuniform.
    """
    weights = np.asarray(mass, dtype=float)
    sites = np.asarray(readings, dtype=float)
    if (weights.ndim != 3 or sites.shape != (len(weights), 2)
            or not np.isfinite(weights).all() or np.any(weights < 0.)):
        raise ValueError("Expected nonnegative reading by receiver by member weights")
    xy = np.broadcast_to(np.asarray(receivers, dtype=float), (*weights.shape[:2], 2))
    if not np.isfinite(xy).all() or not np.isfinite(sites).all():
        raise ValueError("Expected finite physical coordinates")
    relative = np.tanh((xy - sites[:, None]) / 3)
    moments = np.concatenate([relative, relative ** 2, relative.prod(-1, keepdims=True)], axis=-1)
    total = weights.sum(axis=(1, 2), keepdims=True)
    share = np.divide(weights.sum(-1, keepdims=True), total, out=np.zeros((*weights.shape[:2], 1)),
                      where=total > 0)
    centered = moments - (share * moments).sum(axis=1, keepdims=True)
    by_member = weights.transpose(0, 2, 1) @ centered
    return weights.sum(axis=1), by_member


def independent_paths(mass):
    """Preserve both observed marginals while removing their association."""
    mass = np.asarray(mass, dtype=float)
    if mass.ndim != 3 or not np.isfinite(mass).all() or np.any(mass < 0.):
        raise ValueError("Expected nonnegative reading by receiver by member weights")
    total = mass.sum(axis=(1, 2), keepdims=True)
    product = mass.sum(1, keepdims=True) * mass.sum(2, keepdims=True)
    return np.divide(product, total, out=np.zeros_like(product), where=total > 0)
