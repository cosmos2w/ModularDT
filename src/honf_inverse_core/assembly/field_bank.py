"""Join same-source measured and frozen alternatives to field requests."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .field_feedback_goals import validate_field_alignment
from .spatial_conditions import _support_valid, interval_contains, row_levels


@dataclass(frozen=True, slots=True)
class FieldAlternative:
    identity: str
    values: np.ndarray
    valid: np.ndarray
    class_key: object
    hold: bool = False
    observation: object = None


@dataclass(frozen=True, slots=True)
class AnswerDistribution:
    indices: np.ndarray
    probabilities: np.ndarray
    weight: float
    class_balanced: np.ndarray
    uniform: np.ndarray
    confidence: np.ndarray
    discrepancy: np.ndarray
    progress: bool
    tilt_available: bool

    @property
    def effective_sample_size(self):
        norm = float(np.square(self.probabilities).sum())
        return 1. / norm if norm else 0.

    def sample(self, uniform):
        if not 0 <= uniform < 1 or not len(self.indices):
            raise ValueError("A supported question and a uniform in [0, 1) are required")
        position = np.searchsorted(np.cumsum(self.probabilities), uniform, side="right")
        return int(self.indices[min(position, len(self.indices) - 1)])


@dataclass(frozen=True, slots=True)
class PreferenceReversal:
    """Two preference laws on the same hard support and their private evidence."""

    base: AnswerDistribution
    answers: tuple[AnswerDistribution, AnswerDistribution]
    votes: np.ndarray
    gaps: np.ndarray
    strong_gaps: np.ndarray
    unavailable_components: int
    total_variation: float


class FieldChangeMargins:
    """Empirical familiar-TRAIN change error on exactly the requested operators."""

    def __init__(self, measured, measured_valid, frozen, frozen_valid, begin, end, owners, *, min_owners=10):
        self.measured, self.frozen = np.asarray(measured, float), np.asarray(frozen, float)
        self.measured_valid, self.frozen_valid = np.asarray(measured_valid, bool), np.asarray(frozen_valid, bool)
        if not self.measured.shape == self.frozen.shape == self.measured_valid.shape == self.frozen_valid.shape:
            raise ValueError("Use measured and frozen fields from the same native reference positions")
        self.begin, self.end = np.asarray(begin, int), np.asarray(end, int)
        self.owners = tuple(owners)
        self.min_owners = min_owners
        if (self.begin.shape != self.end.shape or self.begin.ndim != 1 or len(self.owners) != len(self.measured)
                or np.any(self.begin == self.end) or np.any(self.begin < 0) or np.any(self.end < 0)
                or self.begin.max(initial=-1) >= len(self.owners) or self.end.max(initial=-1) >= len(self.owners)):
            raise ValueError("Expected directed same-count comparisons within the admitted calibration sources")
        self._start = tuple(self.owners[index] for index in self.begin)
        self._end = tuple(self.owners[index] for index in self.end)
        self._row_error = lru_cache(maxsize=2048)(self._compute_row_error)
        self._component_error = lru_cache(maxsize=2048)(self._compute_component_error)

    def _edge_error(self, measured, frozen):
        error = frozen - measured
        return np.abs(error[self.end] - error[self.begin])

    def _compute_row_error(self, row):
        return self._edge_error(row_levels(row, self.measured, self.measured_valid),
                                row_levels(row, self.frozen, self.frozen_valid))

    def _compute_component_error(self, sites, factor, weights):
        sites = list(sites)
        masked = self.measured_valid[:, sites, factor].all(1) & self.frozen_valid[:, sites, factor].all(1)
        difference = self.frozen[:, sites, factor] - self.measured[:, sites, factor]
        projection = np.where(masked, difference @ weights, np.nan)
        return np.abs(projection[self.end] - projection[self.begin])

    def _estimate(self, errors, excluded_owners):
        excluded_owners = set(excluded_owners)
        seen = set()
        eligible = []
        groups = set()
        for index, (owner, other) in enumerate(zip(self._start, self._end, strict=True)):
            if owner in excluded_owners or other in excluded_owners or not np.isfinite(errors[index]):
                continue
            identity = tuple(sorted((int(self.begin[index]), int(self.end[index]))))
            if identity in seen:
                continue
            seen.add(identity)
            groups.add(owner)
            eligible.append(errors[index])
        return (float(np.quantile(eligible, .9)) if len(groups) >= self.min_owners else np.nan,
                len(groups), len(eligible))

    def row_details(self, row, excluded_owners=()):
        return self._estimate(self._row_error(row), excluded_owners)

    def row(self, row, excluded_owners=()):
        return self.row_details(row, excluded_owners)[0]

    def component_details(self, sites, factor, weights, excluded_owners=()):
        return self._estimate(self._component_error(tuple(sites), factor, tuple(weights)), excluded_owners)

    def component(self, sites, factor, weights, excluded_owners=()):
        return self.component_details(sites, factor, weights, excluded_owners)[0]


def class_balanced(classes):
    result = np.zeros(len(classes), float)
    groups = defaultdict(list)
    for index, key in enumerate(classes):
        groups[key].append(index)
    for indices in groups.values():
        result[indices] = 1. / (len(indices) * len(groups))
    return result


def preference_weights(base, discrepancies):
    if len(base) <= 1:
        return base.copy()
    tilts = base * np.exp(-4. * discrepancies)
    return .25 * base + .75 * tilts / tilts.sum()


def _worst_shortfall(rows, lower, upper):
    scores = []
    for row, lo, hi in zip(rows, lower.T, upper.T, strict=True):
        below = row.low - lo if row.low is not None else np.zeros(len(lo))
        above = hi - row.high if row.high is not None else np.zeros(len(hi))
        scores.append(np.maximum(0., np.maximum(below, above)) / row.scale)
    return np.max(scores, axis=0)


def _interval_pass(rows, lower, upper, *, only_guards=False):
    result = np.ones(len(lower), bool)
    for row, lo, hi in zip(rows, lower.T, upper.T, strict=True):
        if not only_guards or row.role == "guard":
            result &= interval_contains(lo, row) & interval_contains(hi, row)
    return result


def _preference_basis(pref, observation):
    sites = np.asarray(pref.sites)
    weights = pref.importance * observation.measure[sites]
    if not np.any(weights):
        return ()
    weights /= weights.sum()
    mean = float(weights @ pref.desired)
    residual = pref.desired - mean
    rms = float(np.sqrt(weights @ np.square(residual)))
    components = []
    if pref.projection in {"full", "scalar"} or pref.specified_mean:
        components.append((weights, mean))
    if pref.projection != "scalar" and rms > 1e-12:
        # These labels supervise the requested low-order pattern projection.
        components.append((weights * residual / rms, rms))
    elif pref.projection == "demeaned" and rms <= 1e-12:
        # An explicit flat preference has no signed target. Measure available centered coordinate projections.
        coords = observation.positions[sites] - weights @ observation.positions[sites]
        for axis in coords.T:
            magnitude = float(np.sqrt(weights @ np.square(axis)))
            if magnitude > 1e-12:
                components.append((weights * axis / magnitude, 0.))
    return tuple(components)


def _preference_mismatches(field_delta, observed, indices, request, observation, margin, excluded_owners):
    for pref in request.preferences:
        sites, factor = list(pref.sites), pref.factor
        for weights, target in _preference_basis(pref, observation):
            active = np.abs(weights) > 1e-14
            available = observed[indices[:, None], sites, factor][:, active].all(axis=1)
            if not available.all():
                yield None
                continue
            error = 0. if margin is None else margin.component(sites, factor, weights, excluded_owners)
            if not np.isfinite(error):
                yield None
                continue
            change = field_delta[indices[:, None], sites, factor] @ weights
            yield np.abs(change - target) / pref.scale, error / pref.scale


def _bound_mismatches(components):
    lows, middles, highs, strong_lows, strong_highs = [], [], [], [], []
    for mismatch, uncertainty in components:
        lows.append(np.square(np.maximum(0., mismatch - uncertainty)))
        middles.append(np.square(mismatch))
        highs.append(np.square(mismatch + uncertainty))
        strong_lows.append(np.square(np.maximum(0., mismatch - 1.5 * uncertainty)))
        strong_highs.append(np.square(mismatch + 1.5 * uncertainty))
    if not middles:
        return None
    return tuple(np.minimum(1., np.mean(array, axis=0) / 4.)
                 for array in (lows, middles, highs, strong_lows, strong_highs))


def _discrepancy_bounds(field_delta, observed, indices, request, observation, margin, excluded_owners):
    components = _preference_mismatches(field_delta, observed, indices, request, observation, margin, excluded_owners)
    return _bound_mismatches(component for component in components if component is not None)


def _distribution(indices, classes, confidence, discrepancy, progress, tilt_available):
    base = class_balanced(classes)
    uniform = np.full(len(base), 1. / len(base) if len(base) else 0.)
    probability = preference_weights(base, discrepancy) if tilt_available else base
    effective = probability * confidence
    weight = float(effective.sum())
    if weight:
        effective /= weight
    return AnswerDistribution(indices, effective, weight, base, uniform, confidence, discrepancy,
                              progress, tilt_available)


class FieldExampleJoin:
    """One private source field and a variable-length, identity-deduplicated candidate set."""

    def __init__(self, observation, alternatives, *, margin=None, excluded_owners=()):
        self.observation, self.alternatives = observation, tuple(alternatives)
        self.margin, self.excluded_owners = margin, tuple(excluded_owners)
        for alternative in self.alternatives:
            if alternative.observation is not None:
                validate_field_alignment(observation, alternative.observation)
        self.fields = (np.stack([item.values for item in self.alternatives]).astype(float, copy=False)
                       if self.alternatives else np.empty((0, *observation.values.shape)))
        self.valid = (np.stack([item.valid for item in self.alternatives]).astype(bool, copy=False)
                      if self.alternatives else np.empty_like(self.fields, dtype=bool))
        if self.fields.shape[1:] != observation.values.shape or self.fields.shape != self.valid.shape:
            raise ValueError("Candidates must have the same physical observation site and factor shape")
        ids = tuple(item.identity for item in self.alternatives)
        if len(set(ids)) != len(ids):
            raise ValueError("Each physical candidate must occur only once per source and fidelity")
        if not np.isfinite(self.fields[self.valid]).all():
            raise ValueError("Valid candidate observations must be finite")
        self.fields = np.where(self.valid, self.fields, 0.)
        self._delta = self.fields - observation.values
        self._common = self.valid & observation.valid
        self._hold = np.array([item.hold for item in self.alternatives], bool)
        self._scores = lru_cache(maxsize=1024)(self._row_scores)
        self._errors = lru_cache(maxsize=1024)(self._row_margin)

    def _row_scores(self, functional):
        observation = self.observation
        values = row_levels(functional, self.fields, self.valid)
        origin = float(row_levels(functional, observation.values, observation.valid))
        if functional.mode == "relative":
            values = values - origin
            origin = 0. if np.isfinite(origin) else np.nan
        return values, origin

    def _row_margin(self, functional):
        if self.margin is None:
            return 0.
        if functional.mode != "relative":
            return np.nan
        return self.margin.row(functional, self.excluded_owners)

    def row_scores(self, request):
        """Expose aligned private exact hard measurement changes for coverage accounting."""
        hard = request.hard
        public = _support_valid(self.observation.values, self.observation.valid, hard.required_sites, hard.required_factors)
        supported = _support_valid(self.fields, self.valid, hard.required_sites, hard.required_factors) & public
        functionals = [replace(row, low=0., high=0., roles=(), role="demand") for row in hard.rows]
        values, hold = zip(*(self._scores(row) for row in functionals), strict=True)
        scores = np.where(supported[:, None], np.column_stack(values), np.nan)
        errors = np.broadcast_to([self._errors(row) for row in functionals], scores.shape).copy()
        errors[self._hold] = 0.
        return scores, np.asarray(hold), errors

    def join(self, request, *, eligible=None, progress=False):
        rows = request.hard.rows
        levels, hold, margin = self.row_scores(request)
        finite = np.isfinite(levels).all(1) & np.isfinite(margin).all(1)
        if eligible is not None:
            finite &= np.asarray(eligible, bool)
        finite &= not request.hard.impossible

        def event(multiplier):
            lower, upper = levels - multiplier * margin, levels + multiplier * margin
            fits = _interval_pass(rows, lower, upper)
            if not progress:
                return finite & fits
            improvement = _worst_shortfall(rows, hold[None, :], hold[None, :]) - _worst_shortfall(rows, lower, upper)
            return finite & ~fits & _interval_pass(rows, lower, upper, only_guards=True) & (improvement >= .1)

        indices = np.flatnonzero(event(1.))
        confidence = np.where(event(1.5)[indices], 1., .5)
        discrepancy, tilt_available, strong_tilt = self.preference(request, indices)
        if tilt_available and not strong_tilt:
            confidence = np.minimum(confidence, .5)
        classes = [self.alternatives[index].class_key for index in indices]
        return _distribution(indices, classes, confidence, discrepancy, progress, tilt_available)

    def preference(self, request, indices):
        discrepancy = np.zeros(len(indices))
        if len(indices) <= 1 or not request.preferences:
            return discrepancy, False, False
        bounds = _discrepancy_bounds(self._delta, self._common, indices, request, self.observation,
                                     self.margin, self.excluded_owners)
        if bounds is None:
            return discrepancy, False, False
        lower, discrepancy, upper, strong_lower, strong_upper = bounds
        if self.margin is not None:
            nominal = discrepancy[:, None] < discrepancy[None, :] - 1e-12
            robust = upper[:, None] < lower[None, :] - 1e-12
            # Leave the entire question unhinted when an advertised order is unresolved.
            if not nominal.any() or np.any(nominal & ~robust):
                return np.zeros(len(indices)), False, False
            strong = strong_upper[:, None] < strong_lower[None, :] - 1e-12
            return discrepancy, True, not np.any(nominal & ~strong)
        return discrepancy, True, True

    def pair(self, left, right, *, eligible=None, preference_only=False):
        first, second = self.join(left, eligible=eligible), self.join(right, eligible=eligible)
        if not len(first.indices) or not len(second.indices):
            if preference_only:
                return None
            first = self.join(left, eligible=eligible, progress=True)
            second = self.join(right, eligible=eligible, progress=True)
        if not len(first.indices) or not len(second.indices):
            return None
        if preference_only:
            if left.hard != right.hard or not np.array_equal(first.indices, second.indices):
                raise ValueError("Preference-only pairs must share their complete hard-compatible action set")
            confidence = np.minimum(first.confidence, second.confidence)
            classes = [self.alternatives[index].class_key for index in first.indices]
            if not (first.tilt_available and second.tilt_available):
                return None
            first = _distribution(first.indices, classes, confidence, first.discrepancy, False, True)
            second = _distribution(second.indices, classes, confidence, second.discrepancy, False, True)
        return first, second

    def preference_reversal(self, left, right, *, eligible=None):
        """Reweight the hard law using only orderings that reverse for opposite preferences."""
        def details(pref):
            return pref.sites, pref.factor, pref.scale, pref.projection, pref.specified_mean

        if (left.hard != right.hard or not left.preferences or len(left.preferences) != len(right.preferences)
                or any(details(a) != details(b) or not np.array_equal(a.importance, b.importance)
                       or not np.array_equal(a.desired, -b.desired)
                       for a, b in zip(left.preferences, right.preferences, strict=True))):
            raise ValueError("Preference reversals require identical hard rows and opposite matching preferences")
        base = self.join(replace(left, preferences=()), eligible=eligible)
        size = len(base.indices)
        if size < 2:
            return None

        def components(request):
            return _preference_mismatches(self._delta, self._common, base.indices, request, self.observation,
                                          self.margin, self.excluded_owners)

        pairs = tuple(zip(components(left), components(right), strict=True))
        common = [(a, b) for a, b in pairs if a is not None and b is not None]
        unavailable = len(pairs) - len(common)
        if not common:
            gaps = np.full((2, size, size), np.nan)
            return PreferenceReversal(base, (base, base), np.zeros((size, size)), gaps, gaps, unavailable, 0.)

        bounds = tuple(_bound_mismatches(projections) for projections in zip(*common, strict=True))
        low, middle, high, strong_low, strong_high = map(np.stack, zip(*bounds, strict=True))
        gaps = low[:, None, :] - high[:, :, None]
        strong_gaps = strong_low[:, None, :] - strong_high[:, :, None]
        robust = high[:, :, None] < low[:, None, :] - 1e-12
        strong = strong_high[:, :, None] < strong_low[:, None, :] - 1e-12
        votes = .5 * ((robust[0] & robust[1].T).astype(float) + (strong[0] & strong[1].T))
        weights = base.probabilities
        shift = .75 * weights * ((votes - votes.T) @ weights)
        first = replace(base, probabilities=weights + shift, discrepancy=middle[0], tilt_available=bool(votes.any()))
        second = replace(first, probabilities=weights - shift, discrepancy=middle[1])
        return PreferenceReversal(base, (first, second), votes, gaps, strong_gaps, unavailable,
                                  float(np.abs(shift).sum()))


def join_examples(observation, request, alternatives, *, margin=None, eligible=None, progress=False, excluded_owners=()):
    return FieldExampleJoin(observation, alternatives, margin=margin, excluded_owners=excluded_owners).join(
        request, eligible=eligible, progress=progress,
    )


def total_variation(first, second):
    keys = np.union1d(first.indices, second.indices)
    left, right = np.zeros(len(keys)), np.zeros(len(keys))
    left[np.searchsorted(keys, first.indices)] = first.probabilities
    right[np.searchsorted(keys, second.indices)] = second.probabilities
    return float(.5 * np.abs(left - right).sum())
