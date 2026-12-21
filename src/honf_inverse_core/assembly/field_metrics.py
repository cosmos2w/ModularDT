"""Matched physical steering and solution coverage from independently evaluated edits."""

from itertools import combinations

import numpy as np


def physical_progress(verdict, initial_gap, *, variation=None, target=None, measure=None):
    """Give no useful credit to unsupported attempts, without inventing physical values."""
    result = dict(progress=0., protected=0., utility=0., passed=False, available=False)
    if not verdict.get("available"):
        return result
    if initial_gap <= 0:
        raise ValueError("A satisfied initial condition requires a preservation assessment")
    gap = float(verdict["worst"])
    guards = np.asarray(verdict["guards"], bool)
    guarded = bool(np.all(np.asarray(verdict["margins"])[guards] >= 0))
    progress = max(0., 1. - gap / initial_gap)
    protected = progress if guarded else 0.
    result.update(available=True, passed=bool(verdict["passed"]), gap=gap, signed=initial_gap - gap,
                  guards_preserved=guarded, progress=progress, protected=protected, utility=protected,
                  margins=verdict["margins"], values=verdict["values"])
    if target is None:
        return result
    result["utility"] = 0.
    if variation is None:
        return result
    z, v, weight = (np.asarray(a, dtype=float) for a in (variation, target, measure))
    if (not z.shape == v.shape == weight.shape or not np.isfinite([z, v, weight]).all()
            or (weight < 0).any() or weight.sum() <= 0):
        raise ValueError("Expected matched, finite physical changes and nonnegative measures")
    weight = weight / weight.sum()
    z, v = z - weight @ z, v - weight @ v
    cross = weight @ (z * v)
    norm, desired = weight @ z**2, weight @ v**2
    if desired <= 0:
        raise ValueError("A profile contrast requires a nonzero demeaned preference")
    error = np.sqrt(weight @ (z - v)**2)
    result.update(utility=protected * 2 * cross / (norm + desired), projection=cross / np.sqrt(desired),
                  perpendicular_energy=max(0., norm - cross**2 / desired), rmse=error,
                  relative_rmse=error / np.sqrt(desired))
    return result


def separated_subset(distances, threshold):
    """Find an exact largest pairwise-separated subset of the successful slots."""
    distances = np.asarray(distances)
    n = len(distances)
    if n > 8 or (n and distances.shape != (n, n)):
        raise ValueError("Expected a square matrix for up to eight successful layouts")
    for size in range(n, 0, -1):
        for group in combinations(range(n), size):
            if all(distances[i, j] > threshold for i, j in combinations(group, 2)):
                return group
    return ()


def paired_interval(per_start, *, confidence=.975, seed=20261221, resamples=5000):
    """Resample whole starts, sharing resampled indices over trailing comparison axes."""
    values = np.asarray(per_start, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Include every scheduled start with explicit zero credit for unavailable slots")
    indices = np.random.default_rng(seed).integers(len(values), size=(resamples, len(values)))
    means = values[indices].mean(1)
    alpha = (1. - confidence) / 2
    return values.mean(0), np.quantile(means, (alpha, 1 - alpha), axis=0)
