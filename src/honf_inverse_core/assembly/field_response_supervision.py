"""Schedules and linear physical measurements for finite-edit supervision."""

from dataclasses import dataclass
from itertools import zip_longest
from math import gcd
from zlib import crc32

import numpy as np


def interleave_effect_ranges(actions, count):
    """Distribute a distance-ordered list among the available action positions."""
    bands = np.array_split(np.asarray(actions, dtype=int), count)
    return tuple(int(index) for group in zip_longest(*bands) for index in group if index is not None)


def rotating_effect_actions(ordered, count, visit, *, horizon, seed, parent_identity, fidelity, rotate=True):
    """Permute each complete selection cycle and preserve the historical partial cycle."""
    if count < 1 or not 1 <= visit <= horizon:
        raise ValueError("Finite-effect selection requires a positive count and a visit within the schedule")
    size = len(ordered)
    if size <= count:
        return tuple(ordered)
    cycle_length = size // gcd(size, count)
    cycle, offset = divmod(visit - 1, cycle_length)
    if rotate and (cycle + 1) * cycle_length <= horizon:
        key = crc32(str(parent_identity).encode()), crc32(fidelity.encode())
        rng = np.random.default_rng([seed, *key, cycle])
        ordered = tuple(rng.permutation(ordered).tolist())
    start = (offset * count) % size
    return (ordered + ordered)[start:start + count]


def effect_quadrature(observation, count, rng, restricted=None):
    """Draw physical sites and retain their sampling-adjusted measures."""
    measure = observation.measure
    support = (measure > 0.) & observation.valid.any(1)
    if restricted is not None:
        nominated = np.zeros_like(support)
        nominated[np.asarray(restricted, dtype=int)] = True
        support &= nominated
    sites = np.flatnonzero(support)
    if len(sites) <= count:
        return sites, measure[sites]
    candidates = rng.permutation(sites)
    cumulative = np.cumsum(measure[candidates])
    step = cumulative[-1] / count
    draws = np.searchsorted(cumulative, step * (rng.random() + np.arange(count)), side="right")
    selected, multiples = np.unique(candidates[draws], return_counts=True)
    return selected, step * multiples


OPERATOR_TYPES = ("local_mean", "centered_projection", "local_mean", "centered_projection", "lobe_difference")


@dataclass(frozen=True, slots=True)
class ResponseSites:
    indices: np.ndarray
    quadrature: np.ndarray
    operators: np.ndarray


def response_sites(observation, count, rng, *, compact=None, forbidden_supports=()):
    """Combine ordinary quadrature and two adapter-nominated physical neighborhoods.

    Compact supports and their weights depend only on the current observation.
    Operator coefficients have units of a weighted field average. Zero rows
    indicate that an operator could not be constructed on its actual support.
    """
    ordinary, measure = effect_quadrature(observation, count, rng)
    if compact is None:
        return ResponseSites(ordinary, measure, np.zeros((0, len(ordinary))))
    supports, weights = zip(*(effect_quadrature(observation, 32, rng, region[0])
                              for region in compact), strict=True)
    indices = np.unique(np.concatenate((ordinary, *supports)))
    quadrature = np.zeros(len(indices))
    quadrature[np.searchsorted(indices, ordinary)] = measure
    operators = np.zeros((len(OPERATOR_TYPES), len(indices)))
    for region, (sites, area, (_, center, radius)) in enumerate(zip(supports, weights, compact, strict=True)):
        if not len(sites) or frozenset(sites) in forbidden_supports:
            continue
        selected = np.searchsorted(indices, sites)
        normalized = area / area.sum()
        operators[2 * region, selected] = normalized
        offsets = (observation.positions[sites] - center) / radius
        direction = rng.standard_normal(offsets.shape[-1])
        direction /= np.linalg.norm(direction).clip(min=1e-12)
        argument = offsets @ direction
        pattern = np.cos(np.pi * argument + .4) * np.exp(-np.sum(offsets ** 2, axis=-1) / 2.)
        pattern -= normalized @ pattern
        energy = np.sqrt(normalized @ pattern ** 2)
        if energy > 1.e-8:
            operators[2 * region + 1, selected] = normalized * pattern / energy
        if region == 1 and len(sites) > 1:
            # Split at the weighted median and give both lobes unit nominal mass.
            axis = int(np.argmax(np.ptp(offsets, axis=0)))
            order = np.lexsort((sites, offsets[:, axis]))
            boundaries = np.flatnonzero(np.diff(offsets[order, axis]) > 0.) + 1
            if len(boundaries):
                balance = np.abs(np.cumsum(normalized[order])[boundaries - 1] - .5)
                cut = int(boundaries[np.argmin(balance)])
                left, right = order[:cut], order[cut:]
                operators[4, selected[left]] = normalized[left] / normalized[left].sum()
                operators[4, selected[right]] = -normalized[right] / normalized[right].sum()
    return ResponseSites(indices, quadrature, operators)
