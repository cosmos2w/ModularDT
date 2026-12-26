"""Schedules and linear physical measurements for finite-edit supervision."""

from dataclasses import dataclass
from itertools import zip_longest
from math import gcd
from typing import NamedTuple
from zlib import crc32

import numpy as np
import torch
from torch.nn import functional as F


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


DECISION_OPERATOR_TYPES = ("local_mean", "local_slope", "centered_projection", "second_mean", "second_slope",
                           "second_centered_projection", "region_difference", "protected_integral")
DECISION_SUPPORT_TYPES = ("compact", "separated", "boundary", "protected")


@dataclass(frozen=True, slots=True)
class DecisionResponseSites(ResponseSites):
    stratum: str
    draw_sites: tuple[np.ndarray, ...]
    region_centers: tuple[np.ndarray, ...]
    center_probabilities: tuple[float, float]
    inclusion: tuple[np.ndarray, ...]


def _decision_region_rows(position, measure, center, radius, direction):
    """A mean and two orthonormal mean-removed shapes on one measured footprint."""
    area = measure / measure.sum()
    argument = (position - center) @ direction / radius
    rows = [area]
    slope = argument - area @ argument
    smooth = np.cos(np.pi * argument + .4)
    smooth -= area @ smooth
    for values in (slope, smooth):
        if len(rows) == 2:
            values -= (rows[1] @ values) * np.divide(rows[1], area)
        rms = np.sqrt(area @ values ** 2)
        rows.append(area * values / rms if rms > 1.e-8 else np.zeros_like(area))
    return rows


def decision_response_sites(observation, rng, regions, stratum, *, forbidden_supports=(), guard_measure_factor=0.,
                            center_probabilities=(1., 1.), full_operators=False):
    """Use fixed global quadrature and two local draws shared by all edits on a parent.

    Each local region gives original candidate sites, center, radius and a normalized
    direction. Conditional on the regions, first-order inclusion probabilities are
    min(1, draws * site measure / total measure) for systematic quadrature.
    """
    ordinary, global_measure = effect_quadrature(observation, 64, rng)
    count = len(observation.measure) if full_operators else 32
    pools = (None, *(region[0] for region in regions))
    quadratures = ((ordinary, global_measure), *(effect_quadrature(observation, count, rng, pool)
                                                for pool in pools[1:]))
    indices = np.unique(np.concatenate(tuple(sites for sites, _ in quadratures)))
    quadrature = np.zeros(len(indices))
    quadrature[np.searchsorted(indices, ordinary)] = global_measure
    operators = np.zeros((len(DECISION_OPERATOR_TYPES), len(indices)))
    inclusion = []
    mass = observation.measure * observation.valid.any(1)
    for index, (pool, (sites, measure)) in enumerate(zip(pools, quadratures, strict=True)):
        pool_mass = mass if pool is None else mass[pool]
        total = pool_mass.sum()
        draws = 64 if pool is None else count
        probability = (np.ones(len(sites)) if np.count_nonzero(pool_mass) <= draws
                       else np.minimum(1., mass[sites] * draws / total))
        inclusion.append(probability)
        if not index:
            continue
        permitted = pool[mass[pool] > 0.]
        if (not len(sites) or frozenset(permitted) in forbidden_supports or frozenset(sites) in forbidden_supports):
            continue
        _, center, radius, direction = regions[index - 1]
        columns = np.searchsorted(indices, sites)
        begin = (index - 1) * 3
        rows = _decision_region_rows(observation.positions[sites], measure, center, radius, direction)
        operators[begin:begin + 3, columns] = rows
        if index == 2 and guard_measure_factor > 0.:
            operators[-1, columns] = guard_measure_factor * measure
    if len(regions) == 2 and operators[0].any() and operators[3].any():
        operators[-2] = operators[0] - operators[3]
    return DecisionResponseSites(indices, quadrature, operators, stratum, tuple(sites for sites, _ in quadratures),
                                 tuple(region[1] for region in regions), center_probabilities, tuple(inclusion))


class DecisionResponseLoss(NamedTuple):
    single: torch.Tensor
    paired: torch.Tensor
    demand: torch.Tensor
    guard: torch.Tensor
    available: torch.Tensor
    paired_available: torch.Tensor
    paired_weight: torch.Tensor
    edge_available: torch.Tensor


def response_projections(values, valid, operators, requested):
    """Reduce signed field changes only when every nonzero coefficient is supported."""
    parents, actions, _, fields = values.shape
    count = operators.shape[1]
    nonzero = operators != 0.
    invalid = (~valid).transpose(1, 2).flatten(2).to(values)
    missing = torch.bmm(nonzero.to(values), invalid).reshape(parents, count, actions, fields).transpose(1, 2)
    available = requested[:, None] & (missing == 0.)
    finite = torch.where(valid, values, 0.).transpose(1, 2).flatten(2)
    projections = torch.bmm(operators, finite).reshape(parents, count, actions, fields).transpose(1, 2)
    return torch.where(available, projections, 0.), available


def decision_response_loss(prediction, changes, valid, operators, requested, scales, edges, widths, *,
                           weak=False, uncertainty=None):
    """Score single and paired measurement errors and both sides of physical bands."""
    if prediction.shape != changes.shape or prediction.shape != valid.shape or prediction.ndim != 4:
        raise ValueError("Expected matched finite changes and masks [parent, action, site, field]")
    p, available = response_projections(prediction, valid, operators, requested)
    y, _ = response_projections(changes, valid, operators, requested)
    first, second = torch.triu_indices(p.shape[1], p.shape[1], offset=1, device=p.device)
    pair_available = available[:, first] & available[:, second]
    pairs = y[:, first] - y[:, second]
    error = (p - y) / scales[:, None]
    pair_error = error[:, first] - error[:, second]
    weight = pair_available.to(p)
    if weak:
        pair_allowance = 2. * uncertainty[:, None]
        calibrated = torch.isfinite(pair_allowance) & (pair_allowance > 0.)
        confidence = pairs.abs() / torch.where(calibrated, pair_allowance, 1.)
        weight = torch.where(pair_available & calibrated, confidence.clamp(max=1.), 0.)

    def huber(values, contribution, count):
        cost = F.huber_loss(values, torch.zeros_like(values), reduction="none") * contribution
        return cost.sum((1, 2, 3)) / (requested.sum((1, 2)) * count).clamp_min(1)

    single = huber(error, available, p.shape[1])
    paired = huber(pair_error, weight, len(first))
    # Distance is positive on the allowed side of each edge, including upper edges.
    directions = p.new_tensor((1., -1.))
    defined = torch.isfinite(widths) & (widths > 0.)
    width = torch.where(defined, widths, 1.)[:, None, :, :, None]
    edge_available = available & defined[:, None]
    predicted_edges = torch.sigmoid((p[..., None] - edges[:, None]) * directions / width)
    observed_edges = torch.sigmoid((y[..., None] - edges[:, None]) * directions / width)
    squared = (predicted_edges - observed_edges).square().mean(-1)
    squared = torch.where(edge_available, squared, 0.)
    # The adapter supplies one protected group in the final row.
    demand = squared[:, :, :-1].sum((1, 2, 3)) / (p.shape[1] * requested[:, :-1].sum((1, 2))).clamp_min(1)
    guard = squared[:, :, -1].sum((1, 2)) / (p.shape[1] * requested[:, -1].sum(1)).clamp_min(1)
    return DecisionResponseLoss(single, paired, demand, guard, available, pair_available, weight, edge_available)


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
