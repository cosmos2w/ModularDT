"""Generate continuous edits from an action prior and measured or predicted finite differences."""

import numpy as np


def conditional_offsets(actions, effects, bounds, anchors, priors, *, radius=.5):
    """Move each prior toward the requested bands using the shared finite response.

    Actions and offsets are in the free chart's normalized coordinates. Rows
    in effects and bounds share the same sign and units. Fit a regularized
    secant map about the parent, but evaluate the starting residual at the
    actual anchor forecast. Unsupported actions must be removed by the caller.
    """
    x, y, limits, noise = (np.asarray(a, dtype=float) for a in (actions, effects, bounds, priors))
    indices = np.asarray(anchors, dtype=int)
    if (x.ndim != 2 or y.ndim != 2 or y.shape[0] != len(x) or limits.shape != (y.shape[1], 2)
            or indices.ndim != 1 or noise.shape != (len(indices), x.shape[1])
            or (indices < 0).any() or (indices >= len(x)).any() or not 0 < radius < np.inf
            or not all(np.isfinite(v).all() for v in (x, y, noise))
            or np.isnan(limits).any() or (limits[:, 0] > limits[:, 1]).any()
            or np.isposinf(limits[:, 0]).any() or np.isneginf(limits[:, 1]).any()):
        raise ValueError("Inconsistent finite actions, row intervals or continuous priors")
    if not len(indices) or not y.shape[1]:
        return np.zeros_like(noise)
    # Give short and large probes comparable leverage. The ridge keeps
    # prohibited and unobserved directions out of the inferred response.
    weight = 1. / np.maximum(np.square(x).sum(1), .25 ** 2)
    cross = x.T * weight
    response = np.linalg.solve(cross @ x + .01 * np.eye(x.shape[1]), cross @ y)
    low, high = limits.T
    target = np.clip(y[indices], low, high)
    both = np.isfinite(low) & np.isfinite(high)
    target[:, both] = (low[both] + high[both]) / 2
    residual = target - y[indices] - noise @ response
    # Penalize departures from the prior in directions that have little
    # predicted influence. This solve has one coordinate per physical row.
    system = response.T @ response + .01 * np.eye(y.shape[1])
    offsets = noise + np.linalg.solve(system, residual.T).T @ response.T
    return offsets * (radius / np.maximum(radius, np.linalg.norm(offsets, axis=1, keepdims=True)))
