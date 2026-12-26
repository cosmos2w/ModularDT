"""Measure signed finite effects in the same physical rows as the request."""

from typing import NamedTuple

import numpy as np
import torch


FEATURE_COUNT = 11
SIGNED_FEATURE_PERMUTATION = (2, 0, 1, 4, 3, 6, 5, 7, 8, 9, 10)


class Compatibility(NamedTuple):
    rows: torch.Tensor
    utility: torch.Tensor
    available: torch.Tensor


def packet_sites(packet):
    return np.union1d(packet.atom_sites, packet.request.hard.required_sites).astype(np.int64)


def _distance(change, bounds):
    low, high, has_low, has_high = bounds
    below = (low - change) if has_low else torch.zeros_like(change)
    above = (change - high) if has_high else torch.zeros_like(change)
    return torch.maximum(below, above).clamp_min(0.)


def _polynomial(first, second, parent_first, parent_second, product):
    return torch.where(product, first * parent_second + second * parent_first + first * second, first)


def score_request(packet, sites, change, support, *, coupled=None):
    """Use normalized request bounds and restore units in nonlinear row factors."""
    if packet.request is None:
        raise ValueError('Finite scoring requires the original physical field request')
    source, request = packet.source, packet.request
    physical = source.physical
    used = np.searchsorted(sites, packet.atom_sites)
    if len(used) and (np.any(used >= len(sites)) or np.any(sites[used] != packet.atom_sites)):
        raise ValueError('Finite field sites must cover the request atoms')
    if change.shape != (len(support), len(sites), physical.shape[-1]) or support.shape != change.shape[:2]:
        raise ValueError('Expected action-by-site changes and a matching support mask')
    hard_count = len(request.hard.rows)
    zero = change.new_zeros(len(change))
    support = torch.as_tensor(support, dtype=torch.bool, device=change.device)
    index = torch.as_tensor(used, device=change.device)
    factors = torch.as_tensor(packet.atom_factors, device=change.device)
    first, second = factors.unbind(-1)
    mass = change.new_tensor(packet.atom_mass)
    parent = change.new_tensor(physical[packet.atom_sites] / source.field_scale)
    arange = torch.arange(len(index), device=change.device)
    parent_first, parent_second = parent[arange, first], parent[arange, second]
    product = torch.as_tensor(packet.atoms[:, -1] != 0., device=change.device)
    a, b = change[:, index, first], change[:, index, second]
    polynomial = _polynomial(a, b, parent_first, parent_second, product)
    interaction = torch.zeros_like(polynomial)
    if coupled is not None:
        direct = _polynomial(a - coupled[:, index, first], b - coupled[:, index, second],
                             parent_first, parent_second, product)
        interaction = polynomial - direct
    supported = support[:, index]
    required = np.searchsorted(sites, request.hard.required_sites)
    all_required = support[:, required].all(-1)
    features, validity, hard, guard, spatial = [], [], [], [], []
    for row, row_data in enumerate(packet.rows):
        atoms = np.flatnonzero(packet.atom_rows == row)
        weights = mass[atoms]
        live = supported[:, atoms] & (weights > 0.)
        available = all_required & bool(row_data[10])
        if row < hard_count:
            available = available & supported[:, atoms].all(-1)
            sign = change.new_tensor(np.sign(packet.atoms[atoms, -9]))
            values = polynomial[:, atoms] * (sign * weights)
            positive = values[:, sign > 0.].sum(-1)
            negative = values[:, sign < 0.].sum(-1)
            predicted = positive + negative
            bounds = row_data[[0, 1, 6, 7]]
            deficit = _distance(predicted, bounds)
            progress = _distance(zero, bounds) - deficit
            low, high, has_low, has_high = bounds
            far_bound = torch.where(predicted >= 0., (predicted - high).clamp_min(0.) * has_high,
                                    (low - predicted).clamp_min(0.) * has_low)
            slack = (torch.minimum(predicted - low, high - predicted) if has_low and has_high else
                     predicted - low if has_low else high - predicted)
            related = (interaction[:, atoms] * (sign * weights)).sum(-1)
            row_values = (predicted, positive, negative, progress.clamp_min(0.), (-progress).clamp_min(0.),
                          far_bound, slack, zero, zero, related)
            hard.append(deficit)
            if row_data[12]:
                guard.append((-progress).clamp_min(0.))
        else:
            preference = request.preferences[row - hard_count]
            available = available & live.any(-1)
            if preference.mandatory:
                available = available & (supported[:, atoms] | (weights <= 0.)).all(-1)
            weights = weights * live
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.e-12)
            scale = float(source.field_scale[preference.factor] / preference.scale)
            predicted = a[:, atoms] * scale
            related = interaction[:, atoms] * scale
            desired = change.new_tensor(packet.atoms[atoms, -6]).expand_as(predicted)
            if preference.projection == 'demeaned' and not preference.specified_mean:
                predicted = predicted - (weights * predicted).sum(-1, keepdim=True)
                related = related - (weights * related).sum(-1, keepdim=True)
                desired = desired - (weights * desired).sum(-1, keepdim=True)
            mean = (weights * predicted).sum(-1)
            if preference.projection == 'scalar':
                desired_mean = (weights * desired).sum(-1)
                residual = (mean - desired_mean).abs()
                baseline = desired_mean.abs()
                projection = mean * desired_mean.sign()
                orthogonal = zero
                related = (weights * related).sum(-1) * desired_mean.sign()
            else:
                desired_norm = torch.linalg.vector_norm(weights.sqrt() * desired, dim=-1)
                residual = torch.linalg.vector_norm(weights.sqrt() * (predicted - desired), dim=-1)
                baseline = desired_norm
                projection = (weights * predicted * desired).sum(-1) / desired_norm.clamp_min(1.e-12)
                orthogonal = ((weights * predicted.square()).sum(-1) - projection.square()).clamp_min(0.)
                related = (weights * related * desired).sum(-1) / desired_norm.clamp_min(1.e-12)
            progress = baseline - residual
            row_values = (projection, mean, zero, progress.clamp_min(0.), (-progress).clamp_min(0.),
                          zero, zero, residual, orthogonal, related)
            spatial.append(residual)
        validity.append(available)
        values = torch.stack(row_values, -1) * available[:, None]
        features.append(torch.cat((values, available[:, None]), -1))

    valid = torch.stack(validity, dim=-1)
    hard_cost = torch.stack(hard).amax(0) if hard else zero
    guard_cost = torch.stack(guard).mean(0) if guard else zero
    spatial_cost = torch.stack(spatial).mean(0) if spatial else zero
    utility = -(hard_cost.clamp_max(2.) + guard_cost.clamp_max(2.) + spatial_cost.clamp_max(2.))
    return Compatibility(torch.stack(features, dim=1), utility, valid.all(-1))
