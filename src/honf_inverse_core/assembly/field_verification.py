"""Score public field changes and order a pool before spending corrections."""

import numpy as np


def blend_change(observer_delta, potential_delta, weights):
    """Apply one bounded potential weight per physical factor before evaluating rows."""
    observed, potential, weights = map(np.asarray, (observer_delta, potential_delta, weights))
    if (observed.shape != potential.shape or weights.shape != observed.shape[-1:]
            or not np.isfinite(weights).all() or np.any((weights < 0.) | (weights > 1.))):
        raise ValueError("Expected matching predictions and bounded factor weights")
    return observed + weights * (potential - observed)


def protected_progress(initial, candidate):
    if not candidate.available or not candidate.guards_preserved:
        return 0.
    baseline = max(initial.deficits, default=0.)
    if baseline <= 0:
        return float(candidate.passed)
    return max(0., 1. - max(candidate.deficits, default=0.) / baseline)


def screen_features(worst, guard_deficits, prior, scale, legal, novelty):
    """Retain two largest signed guard deficits and total positive damage across guards."""
    guards = sorted(guard_deficits, reverse=True)
    first, second = (guards + [0., 0.])[:2]
    features = np.array([worst, sum(max(0., value) for value in guards), first, second,
                         prior, scale, legal, novelty], dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("Expected finite pre-correction features")
    return features


def screen_order(features, ridge=None, *, guard_first=False):
    """Preserve input order on ties. Empty proposal positions are excluded by the caller."""
    if not len(features):
        return np.empty(0, dtype=int)
    values = np.asarray(features, dtype=float)
    if guard_first:
        if ridge is not None:
            raise ValueError("Guard priority and learned ordering are separate screening rules")
        return np.lexsort((values[:, 0], values[:, 1]))
    if ridge is None:
        return np.lexsort((values[:, 1], values[:, 0]))
    standardized = (values - ridge["center"]) / ridge["scale"]
    return np.argsort(-(standardized @ ridge["coefficients"]), kind="stable")


def fit_screen(features, progress, parents):
    """Minimize mean squared error averaged first within parent, plus .01 ridge."""
    values = np.asarray(features, dtype=float)
    _, inverse, counts = np.unique(parents, return_inverse=True, return_counts=True)
    weights = 1. / (len(counts) * counts[inverse])
    center = weights @ values
    scale = np.sqrt(weights @ np.square(values - center))
    scale[scale < 1.e-12] = 1.
    design = (values - center) / scale
    intercept = weights @ progress
    cross = design.T * weights
    matrix = cross @ design + .01 * np.eye(values.shape[1])
    coefficients = np.linalg.solve(matrix, cross @ (np.asarray(progress) - intercept))
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=float(intercept),
                coefficients=coefficients.tolist())
