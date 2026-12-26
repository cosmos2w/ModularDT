"""Compile and score a fixed physical goal in the current observation frame."""

from dataclasses import dataclass, replace

import numpy as np

from .spatial_conditions import compile_rows, condition_values, interval_contains


class FieldSupportUnavailable(ValueError):
    """The initial and current read cannot support the requested comparison."""


def validate_field_alignment(initial, current):
    """Align stationary rows in world space and attached rows on their owners."""
    if (initial.frame != current.frame or initial.scenario != current.scenario
            or initial.site_ids != current.site_ids
            or initial.attachment_ids != current.attachment_ids
            or not np.array_equal(initial.measure, current.measure)
            or initial.positions.shape != current.positions.shape
            or np.shape(initial.values) != np.shape(current.values)):
        raise FieldSupportUnavailable("Field reads do not share a scenario, frame and physical site support")
    if initial.attachment_ids is None:
        stationary = slice(None)
    else:
        attached = np.array([owner is not None for owner in initial.attachment_ids], dtype=bool)
        if not np.array_equal(initial.local_positions[attached], current.local_positions[attached]):
            raise FieldSupportUnavailable("Attached field reads do not share the same local coordinates")
        stationary = ~attached
    if not np.array_equal(initial.positions[stationary], current.positions[stationary]):
        raise FieldSupportUnavailable("Stationary field reads do not share the same world positions")


def _levels(goal, initial, current):
    validate_field_alignment(initial, current)
    return condition_values(goal.hard, current.values, current.valid,
                            initial=initial.values, initial_valid=initial.valid)


def _preference_residual(preference, initial, current):
    sites = np.asarray(preference.sites, dtype=np.int64)
    factor = preference.factor
    mass = np.asarray(initial.measure, dtype=np.float64)[sites] * np.asarray(preference.importance)
    active = mass > 0
    old = np.asarray(initial.values, dtype=np.float64)[sites, factor]
    new = np.asarray(current.values, dtype=np.float64)[sites, factor]
    valid = (np.asarray(initial.valid)[sites, factor] & np.asarray(current.valid)[sites, factor]
             & np.isfinite(old) & np.isfinite(new))
    if not active.any() or not valid[active].all():
        return None
    delta = np.zeros(old.shape, dtype=np.float64)
    delta[active] = np.asarray(preference.desired)[active] - (new[active] - old[active])
    if preference.projection == 'demeaned' and not preference.specified_mean:
        delta[active] -= np.average(delta[active], weights=mass[active])
    return delta, mass


def remaining_field_request(goal, initial, current):
    """Subtract cumulative physical change, including the exact change of products."""
    levels = _levels(goal, initial, current)
    if not np.isfinite(levels).all():
        raise FieldSupportUnavailable("A mandatory row is unavailable in the original or current read")
    rows = [replace(row, low=None if row.low is None else row.low - value,
                    high=None if row.high is None else row.high - value, mode='relative')
            for row, value in zip(goal.hard.rows, levels, strict=True)]
    hard = compile_rows(rows, goal.hard.required_sites)
    hard = replace(hard, impossible=hard.impossible or goal.hard.impossible,
                   required_factors=tuple(sorted(set(hard.required_factors) | set(goal.hard.required_factors))))
    preferences = []
    for preference in goal.preferences:
        remaining = _preference_residual(preference, initial, current)
        if remaining is None and preference.mandatory:
            raise FieldSupportUnavailable("A required preference site is unavailable")
        if remaining is not None:
            preferences.append(replace(preference, desired=remaining[0]))
    return replace(goal, hard=hard, preferences=tuple(preferences))


@dataclass(frozen=True)
class FieldGoalScore:
    available: bool
    passed: bool
    guards_preserved: bool
    values: tuple[float, ...] = ()
    deficits: tuple[float, ...] = ()
    preference_error: float = 0.0
    missing_preferences: int = 0

    @property
    def rank(self):
        return (not self.available, not self.guards_preserved, not self.passed,
                max(self.deficits, default=0.), sum(self.deficits),
                self.missing_preferences, self.preference_error)


def evaluate_field_goal(goal, initial, current):
    """Rank against the immutable original goal using its physical scale per row."""
    values = _levels(goal, initial, current)
    if not np.isfinite(values).all():
        return FieldGoalScore(False, False, False)
    within = [bool(interval_contains(value, row))
              for value, row in zip(values, goal.hard.rows, strict=True)]
    deficits = []
    for value, row, satisfied in zip(values, goal.hard.rows, within, strict=True):
        low = 0. if row.low is None else row.low - value
        high = 0. if row.high is None else value - row.high
        deficit = max(0., low, high) / row.scale
        # A value on an open boundary must rank below a successful value.
        deficits.append(float(max(deficit, np.finfo(np.float64).eps) if not satisfied else 0.))
    errors = []
    for preference in goal.preferences:
        residual = _preference_residual(preference, initial, current)
        if residual is None and preference.mandatory:
            return FieldGoalScore(False, False, False)
        if residual is not None:
            delta, mass = residual
            scaled = delta / preference.scale
            error = (np.average(scaled, weights=mass) ** 2 if preference.projection == 'scalar'
                     else np.average(scaled ** 2, weights=mass))
            errors.append(error)
    guards = all(satisfied for row, satisfied in zip(goal.hard.rows, within, strict=True) if row.role == 'guard')
    return FieldGoalScore(True, all(within) and not goal.hard.impossible, guards, tuple(map(float, values)),
                          tuple(deficits), float(sum(errors)), len(goal.preferences) - len(errors))
