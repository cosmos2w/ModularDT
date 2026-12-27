"""Private field-change supervision. No measured response enters the public scorer."""

import numpy as np
import torch

from .field_bank import class_balanced
from .field_finite_score import score_request


def measured_quality(packet, sites, change, support):
    """Use field-scale normalized increments at sorted sites. Return utility and safety."""
    change = torch.as_tensor(change)
    scores = score_request(packet, sites, change, support)
    eligible = scores.available.clone()
    hard, soft = [], []
    count = len(packet.request.hard.rows)
    for index, row in enumerate(packet.rows[:count]):
        effect = scores.rows[:, index]
        if row[12]:
            eligible &= effect[:, 6] >= 0
        if row[11]:
            gain = effect[:, 3] - effect[:, 4]
            hard.append((gain / (abs(float(row[2])) or 1.)).clamp(0., 1.))
    for index, pref in enumerate(packet.request.preferences, count):
        atoms = np.flatnonzero(packet.atom_rows == index)
        addresses = np.searchsorted(sites, packet.atom_sites[atoms])
        weights = change.new_tensor(packet.atom_mass[atoms]) * torch.as_tensor(
            np.asarray(support)[:, addresses], device=change.device)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1.e-12)
        actual = change[:, addresses, pref.factor] * float(packet.source.field_scale[pref.factor] / pref.scale)
        desired = change.new_tensor(packet.atoms[atoms, -6]).expand_as(actual)
        if pref.projection == 'demeaned' and not pref.specified_mean:
            actual = actual - (weights * actual).sum(-1, keepdim=True)
            desired = desired - (weights * desired).sum(-1, keepdim=True)
        if pref.projection == 'scalar':
            actual, desired = ((weights * value).sum(-1, keepdim=True) for value in (actual, desired))
            weights = torch.ones_like(actual)
        target = (weights * desired.square()).sum(-1)
        norm = (weights * actual.square()).sum(-1)
        similarity = 2 * (weights * actual * desired).sum(-1) / (norm + target).clamp_min(1.e-12)
        # The scale defines one retention band in normalized coordinates.
        eligible &= (target > 0) | (norm <= 1.)
        if bool((target > 0).any()):
            soft.append(torch.where(target > 0, similarity, 0.))
    parts = [torch.stack(hard).amin(0)] if hard else []
    if soft:
        parts.append(torch.stack(soft).mean(0))
    value = torch.stack(parts).mean(0) if parts else change.new_zeros(len(change))
    return value.cpu().numpy(), eligible.cpu().numpy()


def target_law(quality, eligible, allowance, classes):
    """Pool unresolved best actions and preserve ten percent of the eligible prior."""
    value = np.asarray(quality, float).copy()
    live = np.flatnonzero(eligible)
    probability = np.zeros_like(value)
    if not len(live):
        return probability
    uncertainty = np.asarray(allowance, float)[live]
    if not np.isfinite(uncertainty).all() or (uncertainty < 0).any() or not np.isfinite(value[live]).all():
        raise ValueError('Eligible alternatives require finite utilities and nonnegative allowances')
    prior = class_balanced([classes[i] for i in live])
    top = value[live].max()
    value[live[value[live] + uncertainty >= (value[live] - uncertainty).max()]] = top
    tilt = prior * np.exp((value[live] - top) / max(.1, uncertainty.max()))
    probability[live] = .9 * tilt / tilt.sum() + .1 * prior
    return probability


def threshold_law(closeness, eligible, allowance, classes):
    """Apply the historical 25/75 class prior and tilt to protected threshold distances."""
    from .field_bank import preference_weights

    distance = np.asarray(closeness, float)
    uncertainty = np.asarray(allowance, float)
    live = np.flatnonzero(eligible)
    result = np.zeros_like(distance)
    if len(live):
        upper = (distance[live] + uncertainty[live]).min()
        discrepancy = np.minimum(1., np.maximum(0., distance[live] - uncertainty[live] - upper) ** 2 / 4.)
        result[live] = preference_weights(class_balanced([classes[i] for i in live]), discrepancy)
    return result


def without_measured_transitions(row, measured):
    """Exclude weak aliases of measured unordered transitions in all action-indexed views."""
    if not row['weak'] or not measured:
        return row
    ids = row['answer_ids']
    hold = np.flatnonzero(~np.asarray(row['actions']).any(axis=(1, 2)))
    if len(hold) != 1:
        raise ValueError('Filtering weak aliases requires one physical hold in each group')
    parent = ids[hold[0]]
    keep = [i for i, child in enumerate(ids)
            if child == parent or tuple(sorted((parent, child))) not in measured]
    if len(keep) == 1:
        return None
    if len(keep) == len(ids):
        return row

    def selected(values):
        return [values[i] for i in keep]

    retained = dict(row)
    for key in ('answer_ids', 'classes', 'actions'):
        if key in row:
            retained[key] = selected(row[key])
    for key in ('quality', 'allowance', 'eligible', 'corrected', 'closeness'):
        if key in row:
            retained[key] = [selected(values) for values in row[key]]
    if 'pairs' in row:
        # The paired law is normalized after intersection with eligibility in ChoiceReplay.
        retained['pairs'] = [dict(pair, probabilities=[selected(values) for values in pair['probabilities']])
                             if 'probabilities' in pair else pair for pair in row['pairs']]
    return retained
