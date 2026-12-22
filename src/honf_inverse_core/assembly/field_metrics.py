"""Matched physical steering and solution coverage from independently evaluated edits."""

from itertools import combinations

import numpy as np


def physical_progress(verdict, initial_gap, *, variation=None, target=None, measure=None):
    """Give no useful credit to unsupported attempts, without inventing physical values."""
    result = dict(progress=0., protected=0., utility=0., passed=False, available=False)
    if not verdict.get("available"):
        return result
    if not np.isfinite(initial_gap) or initial_gap < 0:
        raise ValueError("Initial gap must be finite and nonnegative")
    gap = float(verdict["worst"])
    guards = np.asarray(verdict["guards"], bool)
    guarded = bool(np.all(np.asarray(verdict["margins"])[guards] >= 0))
    progress = max(0., 1. - gap / initial_gap) if initial_gap else float(verdict["passed"])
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


def field_projection(change, direction, measure, *, center=False):
    """Resolve a measured field increment along half the difference of the two requests.

    The caller supplies aligned, scaled values. Missing measurements stay
    absent, and physical weights are normalized over the declared support.
    """
    target = np.asarray(direction, dtype=float)
    weights = np.asarray(measure, dtype=float)
    if (target.ndim != 1 or weights.shape != target.shape or not np.isfinite([target, weights]).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("Expected finite field coefficients and nonnegative physical weights")
    weights = weights / weights.sum()
    if center:
        target = target - weights @ target
    norm = float(weights @ target**2)
    if norm <= 0:
        raise ValueError("The two physical requests must differ on the measured support")
    if change is None:
        return None
    values = np.asarray(change, dtype=float)
    if values.shape != target.shape or not np.isfinite(values).all():
        raise ValueError("Use a complete physical increment or mark the observation unavailable")
    if center:
        values = values - weights @ values
    projection = float(weights @ (values * target)) / norm
    return dict(projection=projection, perpendicular_energy=float(weights @ (values - projection * target)**2),
                rmse_positive=float(np.sqrt(weights @ (values - target)**2)),
                rmse_negative=float(np.sqrt(weights @ (values + target)**2)))


def steering_scores(positive, negative):
    """Compare one start and seed, retaining scheduled slots and separating different noises.

    Pass projections in a single orientation for both streams, with None for
    failed measurements. A tied comparison has half a win and zero advantage.
    """
    if len(positive) != len(negative) or len(positive) < 2:
        raise ValueError("Use matching streams with at least two scheduled draws")
    for stream in (positive, negative):
        if any(value is not None and not np.isfinite(value) for value in stream):
            raise ValueError("Use None to mark an unmeasured projection")
    first, second = np.asarray([positive, negative], dtype=float)
    difference = first[:, None] - second[None, :]
    available = np.isfinite(difference)
    both = available.diagonal()
    direction = difference.diagonal() / 2
    matched = np.eye(len(first), dtype=bool)

    def comparison(mask):
        opportunity = mask & available
        observed = difference[opportunity]
        advantage = float(np.sign(observed).sum()) / 2
        return dict(observed=len(observed), scheduled=int(mask.sum()),
                    probability=.5 + advantage / len(observed) if len(observed) else None,
                    scheduled_advantage=advantage / int(mask.sum()) if mask.any() else None)

    return dict(paired_score=float(np.where(both, direction.clip(-1., 1.), 0.).mean()),
                observed_direction=float(direction[both].mean()) if both.any() else None,
                paired_values=[float(value) if ok else None for ok, value in zip(both, direction, strict=True)],
                positive_only=int((np.isfinite(first) & ~both).sum()),
                negative_only=int((np.isfinite(second) & ~both).sum()),
                same_noise=comparison(matched), different_noise=comparison(~matched),
                jointly_observed_different_noise=comparison(~matched & both[:, None] & both[None, :]))


def target_advantage(utilities):
    """Compare matched and exchanged proposals holding each row's evaluation target fixed.

    Rows are positive and negative targets. Columns are the two proposal
    orientations. Optional trailing axes preserve individual scheduled draws.
    """
    values = np.asarray(utilities, dtype=float)
    if values.shape[:2] != (2, 2) or not np.isfinite(values).all():
        raise ValueError("Expected a complete two-by-two table with explicit failure credit")
    return ((values[0, 0] - values[0, 1]) + (values[1, 1] - values[1, 0])) / 2
