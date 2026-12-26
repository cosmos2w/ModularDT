"""Prospective group sizes on physical edits in a permitted tangent space."""

import numpy as np


def group_radii(displacement, ranges, groups):
    """Range-normalized RMS over members, including zeros on locked axes."""
    displacement = np.asarray(displacement, dtype=float)
    ranges = np.broadcast_to(np.asarray(ranges, dtype=float), displacement.shape)
    if (displacement.ndim != 2 or not len(displacement) or not np.isfinite(displacement).all()
            or not np.isfinite(ranges).all() or (ranges <= 0).any()
            or sorted(i for group in groups for i in group) != list(range(displacement.shape[1]))):
        raise ValueError("Expected finite member motions partitioned into disjoint coordinate groups")
    delta = displacement / ranges
    return np.array([np.linalg.norm(delta[:, group]) for group in groups]) / np.sqrt(len(delta))


def prescribe_radii(direction, ranges, groups, targets):
    """Scale each independent projected direction once. Never resample absent directions."""
    actual = group_radii(direction, ranges, groups)
    targets = np.asarray(targets, dtype=float)
    if targets.shape != actual.shape or not np.isfinite(targets).all() or (targets < 0).any():
        raise ValueError("One finite nonnegative radius per coordinate group required")
    if ((actual == 0) & (targets > 0)).any():
        return None
    result = np.zeros_like(direction, dtype=float)
    for group, radius, target in zip(groups, actual, targets, strict=True):
        if target:
            result[:, group] = direction[:, group] * (target / radius)
    return result


def radii_match(actual, assigned, *, relative=.01, zero=1.e-8):
    actual, assigned = map(lambda x: np.asarray(x, float), (actual, assigned))
    if actual.shape != assigned.shape or (assigned < 0.).any() or (actual < 0.).any():
        return False
    return bool((np.abs(actual - assigned) <= np.where(assigned > 0., relative * assigned, zero)).all())
