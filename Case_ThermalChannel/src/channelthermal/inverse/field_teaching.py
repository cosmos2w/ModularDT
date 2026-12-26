"""FIT-only spatial questions and answer laws for fixed Thermal motion sets."""

from itertools import combinations

import numpy as np

from honf_inverse_core.assembly.field_bank import class_balanced, preference_weights
from honf_inverse_core.assembly.field_encoding import FieldPreference, FieldRequest
from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows

from .field_questions import OUTLET, _supports, thermal_training_allowed
from .field_response_measurements import NATIVE_NUMERICAL_FLOOR
from .spatial_conditions import DIMENSIONS, FACTOR_MASK, NX, NY, XY, cell_rectangle


PAIR_CATEGORIES = ("conflicting_preferences", "shared_good_solutions",
                   "unresolved_ties", "no_satisfying_action")
FACTORS = (4, 0, 2)


def _footprints(valid, rng, two_regions):
    """Draw one or two complete connected rectangles on common fluid sites."""
    forbidden = _supports()[1]
    first = None
    for _ in range(90):
        width, height = (int(value) for value in rng.integers(4, 8, size=2))
        x, y = int(rng.integers(5, NX - width - 5)), int(rng.integers(5, NY - height - 5))
        sites = cell_rectangle(x, y, width, height)
        if not valid[list(sites)].all() or OUTLET.intersection(sites) or frozenset(sites) in forbidden:
            continue
        if first is None:
            first = (x, y, width, height, sites)
            if not two_regions:
                return (sites,)
        else:
            fx, fy, fw, fh, earlier = first
            if max(x - (fx + fw), fx - (x + width), y - (fy + fh), fy - (y + height)) >= 3:
                return earlier, sites
    return ()


def spatial_basis(positions, weights, axis):
    """Give a weighted mean-free slope and orthogonal broad curvature."""
    coordinate = positions @ axis
    linear = coordinate - weights @ coordinate
    linear /= np.sqrt(weights @ (linear * linear))
    curved = linear * linear
    curved -= weights @ curved
    curved -= linear * (weights @ (linear * curved))
    curved /= np.sqrt(weights @ (curved * curved))
    return np.stack((linear, curved))


def _row(sites, weights, factor, scale, low, high=None, *, role="demand"):
    return SpatialRow(tuple(SpatialTerm(int(site), (factor,), float(weight))
                            for site, weight in zip(sites, weights, strict=True)),
                      DIMENSIONS[factor], float(scale), float(low),
                      None if high is None else float(high), role=role)


def _law(scores, guard, threshold, guard_width, target_uncertainty, guard_uncertainty, classes):
    """Protect the hold and score all supported alternatives without choosing a single teacher."""
    guarded = np.abs(guard) + guard_uncertainty <= guard_width
    satisfied = guarded & (scores - target_uncertainty >= threshold)
    known = np.flatnonzero(guarded)
    # Use the historical class-balanced prior and 25/75 inverse-temperature-four mixture.
    # Indistinguishable scores share one discrepancy, including exact and uncertain ties.
    discrepancy = np.abs(scores - threshold)
    lower = np.maximum(0., discrepancy - target_uncertainty)
    upper = discrepancy + target_uncertainty
    best_upper = float(upper[known].min())
    near = guarded & (lower <= best_upper)
    loss = np.minimum(1., np.square(np.maximum(0., lower - best_upper)) / 4.)
    probability = np.zeros(len(classes))
    probability[known] = preference_weights(class_balanced([classes[index] for index in known]), loss[known])
    return probability, satisfied, near, (lower, upper)


def _category(first, second):
    _, satisfied_first, best_first, (lower_first, upper_first) = first
    _, satisfied_second, best_second, (lower_second, upper_second) = second
    if not satisfied_first.any() or not satisfied_second.any():
        return "no_satisfying_action"
    # Require opposed, resolved order on the same two actual actions.
    conflict = (upper_first[:, None] < lower_first[None, :]) & (lower_second[:, None] > upper_second[None, :])
    conflict &= (satisfied_first & best_first)[:, None] & (satisfied_second & best_second)[None, :]
    if conflict.any():
        return "conflicting_preferences"
    if np.any(satisfied_first & satisfied_second & best_first & best_second):
        return "shared_good_solutions"
    return "unresolved_ties"


def teaching_family(observation, deltas, valid, classes, field_scale, rng, *,
                    two_regions, factor, strength, uncertainty=None):
    """Return two strengths of three rotated operator requests and comparison targets using identical physical answers.

    Observed changes and class labels stay private. Optional uncertainty supplies
    comparable, leave-owner-out estimates for the requested projections and guard.
    """
    if len(deltas) < 2:
        raise ValueError("Replays require a hold and at least one realized alternative")
    guard_factor = 0 if factor != 0 else 4
    permitted = FACTOR_MASK[:, factor] & FACTOR_MASK[:, guard_factor]
    common = valid[:, :, [factor, guard_factor]].all(axis=(0, 2)) & permitted
    support = _footprints(common, rng, two_regions)
    if not support:
        return None, "no_complete_footprint"
    sites = np.array(sorted(site for footprint in support for site in footprint))
    guard_sites = np.array(support[int(rng.integers(len(support)))])
    weights = observation.measure[sites] * rng.uniform(.65, 1.35, size=len(sites))
    weights /= weights.sum()
    guard_weights = observation.measure[guard_sites]
    guard_weights = guard_weights / guard_weights.sum()
    angle = rng.uniform(0., 2. * np.pi)
    basis = spatial_basis(XY[sites], weights, [np.cos(angle), np.sin(angle)])
    angles = rng.uniform(0., 2. * np.pi) + np.arange(3) * 2. * np.pi / 3.
    patterns = np.column_stack((np.cos(angles), np.sin(angles))) @ basis
    operators = patterns * weights
    normalized_fields = deltas[:, sites, factor] / field_scale[factor]
    projections = normalized_fields @ operators.T
    guard = deltas[:, guard_sites, guard_factor] @ guard_weights / field_scale[guard_factor]
    # Derive request strength from the whole contemplated action set, without a child identity.
    magnitude = max(2. * NATIVE_NUMERICAL_FLOOR, float(np.quantile(np.abs(projections[1:]), .80)))
    thresholds = np.array([.65, 1.35]) * strength * magnitude
    guard_width = float(rng.choice((.15, .25, .40)))
    guard_scale = field_scale[guard_factor]
    guard_row = _row(guard_sites, guard_weights, guard_factor, guard_scale,
                     -guard_width * guard_scale, guard_width * guard_scale, role="guard")
    if uncertainty is None:
        target_width = np.full(3, NATIVE_NUMERICAL_FLOOR)
        guard_error = NATIVE_NUMERICAL_FLOOR
        owners = None
    else:
        calibrated = uncertainty(sites, factor, operators, guard_sites, guard_factor, guard_weights)
        if calibrated is None:
            return None, "insufficient_calibration_owners"
        target_width, guard_error, owners = calibrated
    records, requests = [], []
    for threshold in thresholds:
        for index, (operator, pattern) in enumerate(zip(operators, patterns, strict=True)):
            target_scale = field_scale[factor]
            demand = _row(sites, operator, factor, target_scale, threshold * target_scale)
            importance = weights / observation.measure[sites]
            request = FieldRequest(compile_rows((guard_row, demand)),
                                   (FieldPreference(tuple(sites), factor, pattern * threshold * target_scale,
                                                    importance, scale=target_scale, mandatory=True),))
            if not thermal_training_allowed(request):
                return None, "withheld_operator"
            requests.append(request)
            # The unchanged source has an exact zero physical difference.
            target_errors = np.full(len(deltas), target_width[index])
            guard_errors = np.full(len(deltas), guard_error)
            target_errors[0] = guard_errors[0] = 0.
            records.append(_law(projections[:, index], guard, threshold, guard_width,
                                target_errors, guard_errors, classes))
    pairs = []
    directional = [(*pair, "direction") for triplet in (range(3), range(3, 6))
                   for pair in combinations(triplet, 2)]
    strength_only = [(index, index + 3, "strength") for index in range(3)]
    for left, right, change in (*directional, *strength_only):
        label = _category(records[left], records[right])
        confidence = (1. if uncertainty is None else .5) if label in PAIR_CATEGORIES[:2] else (
            .5 if uncertainty is None else .25
        )
        pairs.append(dict(indices=[left, right], probabilities=[records[left][0], records[right][0]],
                          weight=confidence, category=label, change=change))
    spectrum = np.linalg.svd((projections - projections.mean(axis=0)) / np.sqrt(len(projections)),
                             compute_uv=False)
    return dict(requests=requests, pairs=pairs, factor=factor, region_count=len(support),
                strength=float(strength), threshold=float(thresholds.mean()), thresholds=thresholds, guard_width=guard_width,
                request_second_rms=float(np.linalg.svd(patterns * np.sqrt(weights) * thresholds.mean(),
                                                      compute_uv=False)[1]),
                physical_second_rms=float(spectrum[1]), uncertainty=np.r_[target_width, guard_error],
                calibration_owner_count=owners), None
