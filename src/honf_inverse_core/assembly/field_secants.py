"""Generate continuous edits from an action prior and measured or predicted finite differences."""

import numpy as np

from .field_interval import fit_response, midpoint_offsets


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
    response = fit_response(x, y)
    offsets = midpoint_offsets(response, y[indices], limits, noise)
    return offsets * (radius / np.maximum(radius, np.linalg.norm(offsets, axis=1, keepdims=True)))
