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


def completed_prefixes(cumulative_costs, limits):
    """Count whole batches available at each budget, including ties at its boundary."""
    costs, budgets = (np.asarray(values, dtype=float) for values in (cumulative_costs, limits))
    if any(values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0)
           for values in (costs, budgets)) or np.any(np.diff(costs) < 0):
        raise ValueError("Require finite nonnegative budgets and nondecreasing cumulative costs")
    return np.searchsorted(costs, budgets, side="right")


def search_outcomes(initial, offers, returns, scores, *, elapsed, reads, deadlines, read_limits):
    """Assess an issued search without substituting a hindsight choice.

    Offers are batches of realized identities with None for an empty slot.
    Returns and cumulative costs come from the online policy, including its
    initial observation. Scores use independent physical measurements. Each
    unavailable measurement must be explicit and receives zero credit.
    """
    count = len(offers)
    if not count or any(len(items) != count for items in (returns, elapsed, reads)):
        raise ValueError("Expected one return and both resource totals for each batch")
    time_indices = completed_prefixes(elapsed, deadlines)
    read_indices = completed_prefixes(reads, read_limits)
    if any(int(n) != n or n < 1 for n in reads):
        raise ValueError("Standalone observation totals must include the initial observation")

    def result(identity):
        record = scores[identity]
        if not record["available"]:
            return 0., False
        value = float(record["protected"])
        if not 0 <= value <= 1:
            raise ValueError("Protected progress must be in [0, 1]")
        return value, bool(record["passed"])

    offered = {initial}
    progress, initial_hit = result(initial)
    curve = [progress]
    best = progress
    any_hit = initial_hit
    first_return = first_offer = 0 if initial_hit else None
    rows = []
    attempts = 0
    for batch, returned in zip(offers, returns, strict=True):
        if not len(batch):
            raise ValueError("Keep charged failed attempts as explicit empty slots")
        for identity in batch:
            attempts += 1
            if identity is None or identity in offered:
                continue
            offered.add(identity)
            value, hit = result(identity)
            best = max(best, value)
            any_hit |= hit
            if hit and first_offer is None:
                first_offer = attempts
        if returned not in offered:
            raise ValueError("A return must be the start or an already offered physical identity")
        value, hit = result(returned)
        if hit and first_return is None:
            first_return = attempts
        curve.append(value)
        rows.append(dict(attempts=attempts, returned=value, opportunity=best, regret=best - value,
                         returned_hit=hit, any_hit=any_hit, unique_edits=len(offered) - 1))
    return dict(prefix=rows, first_offered_hit=first_offer, first_returned_hit=first_return,
                time_batches=time_indices.tolist(), read_batches=read_indices.tolist(),
                timed=np.asarray(curve)[time_indices].tolist(), read_matched=np.asarray(curve)[read_indices].tolist(),
                mean_return=float(np.mean(curve[1:])), mean_opportunity=float(np.mean([r["opportunity"] for r in rows])))


def paired_field_energies(prediction, reference, valid, measure):
    """Decompose two edit errors on identical sites, separately for every field.

    Arrays have axes (edit, site, field). Return weighted sums and the
    corresponding support mass so unavailable fields remain distinguishable.
    """
    import torch

    from .field_effect_scoring import paired_effect_components

    prediction, reference = np.asarray(prediction, float), np.asarray(reference, float)
    valid, measure = np.asarray(valid, bool), np.asarray(measure, float)
    if (prediction.ndim != 3 or len(prediction) != 2 or prediction.shape != reference.shape
            or valid.shape != prediction.shape or measure.shape != prediction.shape[1:2]
            or not np.isfinite(measure).all() or (measure < 0).any()):
        raise ValueError("Expected two aligned fields and one nonnegative measure per site")
    common = valid.all(axis=0) & (measure[:, None] > 0)
    if not np.isfinite(prediction[:, common]).all() or not np.isfinite(reference[:, common]).all():
        raise ValueError("Nonfinite field on the declared common support")
    tensors = (torch.tensor(v[None]) for v in (prediction, reference, np.stack([common, common]), measure))
    labels, errors, mass = paired_effect_components(*tensors)
    mean, difference, single = errors[0, 0].numpy().T
    return dict(mass=mass[0, 0].numpy(), sites=common.sum(0), single_error=single,
                mean_error=mean, difference_error=difference,
                mean_energy=labels[0, 0, :, 0].numpy(), difference_energy=labels[0, 0, :, 1].numpy())


def spatial_response_matrix(projections, directions):
    """Measure both axes of steering at one parent using complete matched draws.

    Coordinates have axes (draw, request, spatial component). A missing triple
    contributes zero to the scheduled response. Its available individual
    coordinates remain in the cross-scores, with NaN for missing observations.
    """
    points = np.asarray(projections, float)
    unit = np.asarray(directions, float)
    if (points.ndim != 3 or points.shape[1:] != (3, 2) or not len(points) or np.isinf(points).any()
            or unit.shape != (3, 2) or not np.allclose(unit.sum(0), 0., atol=1.e-7)
            or not np.allclose(unit.T @ unit, 1.5 * np.eye(2), atol=1.e-7)):
        raise ValueError("Expected matched projections and three balanced unit directions in two dimensions")
    complete = np.isfinite(points).all((1, 2))
    matrices = (2 / 3) * points[complete].transpose(0, 2, 1) @ unit
    scheduled = matrices.sum(0) / len(points)
    return dict(cross_scores=unit @ points.transpose(0, 2, 1), complete=complete,
                scheduled=scheduled, observed=matrices.mean(0) if complete.any() else None,
                eigenvalues=np.linalg.eigvalsh((scheduled + scheduled.T) / 2))
