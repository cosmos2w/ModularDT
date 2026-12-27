"""Temperature preference over the original redistribution patches at unchanged guards."""

from dataclasses import replace

import numpy as np

from honf_inverse_core.assembly.field_feedback_goals import FieldGoalScore, evaluate_field_goal
from honf_inverse_core.assembly.field_pattern import pattern_similarity, project_preference

from .field_feedback import ThermalFeedbackGoal
from .field_redistribution import CONTRASTS, redistribution_request
from .field_transport import rotated_directions
from .spatial_conditions import AREA, XY

PATTERN = 'temperature_pattern'


def pattern_modes(support, ordinal):
    """Return site IDs and two area-orthonormal columns in ascending site order."""
    groups = np.asarray(support['sites'], dtype=int)
    if groups.shape != (3, 64) or np.unique(groups).size != groups.size:
        raise ValueError("Expected three disjoint groups of 64 cell centers")
    xy = XY[groups]
    angle = np.random.default_rng([2026122711, ordinal]).uniform(0., 2 * np.pi)
    local = (xy - xy.mean(axis=1, keepdims=True)) / np.ptp(xy, axis=1, keepdims=True)
    slope = local @ np.array([np.cos(angle), np.sin(angle)])
    slope -= slope.mean(axis=1, keepdims=True)
    modes = np.column_stack((np.repeat(CONTRASTS[0], groups.shape[1]), slope.ravel()))
    # Every native cell has the same area. Preserve the physical ordering of the patches.
    modes /= np.sqrt(np.mean(modes**2, axis=0))
    order = np.argsort(groups.ravel())
    return groups.ravel()[order], modes[order]


def pattern_request(support, scales, orientation, ordinal):
    """Change only the full temperature target, with the same flow and mean-temperature bands."""
    request = redistribution_request(support, scales, orientation, soft=True)
    if request is None:
        return None
    preference, = request.preferences
    sites, basis = pattern_modes(support, ordinal)
    if (tuple(sites) != preference.sites or not set(sites) <= set(request.hard.required_sites)
            or not {(s, preference.factor) for s in sites} <= set(request.hard.required_factors)):
        raise ValueError("Temperature preference must be covered by the original observation support")
    desired = preference.scale * (basis @ rotated_directions(ordinal)[orientation])
    return replace(request, preferences=(replace(preference, desired=desired),))


def project_pattern(request, increments):
    """Project the common predicted temperatures in the local preference's site order."""
    preference, = request.preferences
    return project_preference(preference, increments, np.full(len(preference.sites), AREA))


def pattern_score(request, initial, candidate):
    """Compare actual total change against the original temperature preference on all sites."""
    if request is None:
        return FieldGoalScore(False, False, False)
    score = evaluate_field_goal(request, initial, candidate)
    if not score.available:
        return score
    preference, = request.preferences
    sites = list(preference.sites)
    delta = (candidate.values[sites, preference.factor].astype(float)
             - initial.values[sites, preference.factor].astype(float))
    similarity = float(pattern_similarity(delta, preference.desired, initial.measure[sites] * preference.importance))
    # Initial deficit is one. This makes the existing protected-progress reduction
    # exactly max(0, similarity) when both guards pass. The .5 flag is illustrative.
    return replace(score, passed=score.guards_preserved and similarity >= .5,
                   deficits=score.deficits + (1. - max(0., similarity),))


class PatternGoal(ThermalFeedbackGoal):
    """Retain the original field reference through every parent update."""

    def evaluate(self, initial, candidate):
        return pattern_score(self.original, initial, candidate)


def pattern_goal(support, scales, orientation, ordinal):
    return PatternGoal(PATTERN, orientation, scales, pattern_request(support, scales, orientation, ordinal))
