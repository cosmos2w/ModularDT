"""Finite observed and estimated changes on arbitrary physical observations.

The binding supplies values, units, TRAIN scales and physical integration
coefficients.  This module has no knowledge of a dataset, channel order,
geometry, prescribed process law or model architecture.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping

import torch


COMPONENTS = ('absolute', 'observed_difference', 'estimated_difference', 'direction', 'magnitude')
METHOD_COMPONENTS = {
    'Matched_Absolute_Observations': (),
    'Observed_Action_Differences': ('observed_difference',),
    'Cross_Fitted_Action_Contrasts': ('estimated_difference',),
    'Response_Direction_and_Magnitude': ('observed_difference', 'direction', 'magnitude'),
    'Combined_Supported_Response': ('observed_difference', 'estimated_difference', 'direction', 'magnitude'),
}


def _number(value, name, *, positive=False):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}.')
    return value


def _fields(example):
    """Accept ragged named observations or an adapter's compact channel array."""
    if 'observations' in example:
        return tuple(example['observations'])
    predictions = example['predictions']
    if not torch.is_tensor(predictions) or predictions.ndim != 4 or predictions.shape[1] != 2:
        raise ValueError('Predictions require [view, two states, position, field] axes.')
    fields = tuple(example['fields'])
    if len(fields) != predictions.shape[-1]:
        raise ValueError('The named physical fields must match the prediction field axis.')
    result = []
    for index, definition in enumerate(fields):
        row = dict(definition)
        row['predictions'] = predictions[..., index]
        for name in ('references', 'absolute_masks', 'absolute_masses', 'common_mask', 'masses', 'target_difference'):
            if example.get(name) is not None:
                value = example[name]
                row[name] = value[..., index] if hasattr(value, 'shape') else torch.as_tensor(value)[..., index]
        result.append(row)
    return tuple(result)


def _field_values(field, *, source_kind, reliability):
    pred = field['predictions']
    if (not torch.is_tensor(pred) or not pred.is_floating_point() or pred.ndim != 3
            or pred.shape[0] < 1 or pred.shape[1] != 2 or pred.shape[2] < 1):
        raise ValueError('A field requires floating predictions [view, two states, observation].')
    dtype = pred.dtype
    for name in ('references', 'masses', 'absolute_masses', 'target_difference'):
        if field.get(name) is not None:
            source = torch.as_tensor(field[name])
            if source.is_floating_point():
                dtype = torch.promote_types(dtype, source.dtype)
    # Preserve source/reference and physical-coefficient precision while the
    # neural prediction retains its ordinary autograd path to FP32 tensors.
    pred = pred.to(dtype=dtype)
    if not isinstance(field.get('name'), str) or not field['name'] or not isinstance(field.get('unit'), str):
        raise ValueError('Each observation requires its stable field name and physical unit.')
    scale = _number(field['scale'], 'TRAIN field scale', positive=True)
    floor = _number(field['resolution_floor'], 'TRAIN resolution floor', positive=True) / scale
    smooth = _number(field.get('smoothness', floor * scale), 'Magnitude smoothness', positive=True) / scale
    epsilon = max(torch.finfo(pred.dtype).eps, min(floor, smooth))
    floor = max(floor, epsilon)
    zero = torch.where(torch.isfinite(pred), pred, torch.zeros_like(pred)).sum() * 0.
    values = {name: zero for name in COMPONENTS}
    available = {name: False for name in COMPONENTS}

    def tensor(value, *, boolean=False):
        return torch.as_tensor(value, device=pred.device, dtype=torch.bool if boolean else pred.dtype)

    def measure(mask, mass, shape):
        mask, mass = tensor(mask, boolean=True), tensor(mass)
        if mask.shape != shape or mass.shape != shape:
            raise ValueError('Physical masks and integration coefficients must match their observations.')
        if not bool(torch.isfinite(mass).all()) or bool((mass < 0).any()) or bool((mass[~mask] != 0).any()):
            raise ValueError('Physical integration coefficients must be finite, nonnegative and zero outside support.')
        return mask & (mass > 0), mass

    common, mass = measure(field['common_mask'], field['masses'], pred.shape[2:])
    ref = None if field.get('references') is None else tensor(field['references']).detach()
    if ref is not None:
        if ref.shape != pred.shape[1:]:
            raise ValueError('Factual observations must align with their two predicted states.')
        absolute_mask = field.get('absolute_masks', torch.stack((common, common)))
        absolute_mass = field.get('absolute_masses', torch.stack((mass, mass)))
        abs_mask, abs_mass = measure(absolute_mask, absolute_mass, pred.shape[1:])
        if not bool(torch.isfinite(ref[abs_mask]).all()) or not bool(torch.isfinite(pred[:, abs_mask]).all()):
            raise ValueError('Factual references and predictions must be finite on absolute support.')
        side_losses = []
        for side in range(2):
            valid = abs_mask[side]
            if bool(valid.any()):
                residual = (pred[:, side, valid] - ref[side, valid]) / scale
                side_losses.append((residual.square() * abs_mass[side, valid]).sum(-1).mean())
        if side_losses:
            values['absolute'] = sum(side_losses) / len(side_losses)
            available['absolute'] = True
    elif 'absolute_masks' in field and bool(tensor(field['absolute_masks'], boolean=True).any()):
        raise ValueError('An unsolved state cannot supply an observed absolute label.')

    if not bool(common.any()) or reliability == 0:
        return values, available, {'resolved_fields': 0, 'near_zero_fields': 0, 'positions': int(common.sum())}
    if not bool(torch.isfinite(pred[:, :, common]).all()):
        raise ValueError('Predictions must be finite on response support.')
    predicted = (pred[:, 1, common] - pred[:, 0, common]) / scale
    if source_kind == 'estimated':
        if field.get('target_difference') is None:
            raise ValueError('An estimated contrast requires its detached donor difference.')
        target = tensor(field['target_difference']).detach()
        if target.shape != common.shape:
            raise ValueError('An estimated target must align with common physical observations.')
        target = target[common] / scale
    else:
        if ref is None or not bool(torch.isfinite(ref[:, common]).all()):
            raise ValueError('An observed contrast requires both factual fields on common support.')
        target = (ref[1, common] - ref[0, common]) / scale
    if not bool(torch.isfinite(target).all()):
        raise ValueError('Response labels must be finite on common physical support.')
    weights = mass[common]
    difference_name = 'estimated_difference' if source_kind == 'estimated' else 'observed_difference'
    values[difference_name] = ((predicted - target).square() * weights).sum(-1).mean() * reliability
    available[difference_name] = True
    target_squared_norm = (target.square() * weights).sum()
    resolved = bool(target_squared_norm > floor ** 2)
    if source_kind == 'observed':
        # Smooth both norms equally, so exact agreement has zero amplitude
        # error and the all-zero prediction has a finite gradient.
        predicted_norm = ((predicted.square() * weights).sum(-1) + epsilon ** 2).sqrt()
        target_norm = (target_squared_norm + epsilon ** 2).sqrt()
        error = predicted_norm - target_norm
        values['magnitude'] = (error.square() / ((error.square() + smooth ** 2).sqrt() + smooth)).mean() * reliability
        available['magnitude'] = True
        # A scalar is already supervised by its signed finite difference.
        if resolved and int(common.sum()) > 1 and field.get('kind', 'field') != 'scalar':
            raw_norm = (predicted.square() * weights).sum(-1).clamp_min(epsilon ** 2).sqrt()
            cosine = (predicted * target * weights).sum(-1) / (raw_norm * target_squared_norm.sqrt())
            values['direction'] = (1. - cosine.clamp(-1., 1.)).clamp_min(0.).mean() * reliability
            available['direction'] = True
    return values, available, {'resolved_fields': int(resolved), 'near_zero_fields': int(not resolved),
                              'positions': int(common.sum())}


def supported_response_losses(examples):
    """Integrate fields, average applicable fields, then independent groups.

    Integration coefficients are final physical coefficients, including any
    finite-population sampling correction.  They are never renormalized by a
    realized sample's mass.  Estimated labels enter only the estimated-change
    term; they cannot create absolute targets or factual direction labels.
    """
    examples = tuple(examples)
    if not examples:
        raise ValueError('At least one declared response example is required.')
    groups = {name: defaultdict(list) for name in COMPONENTS}
    first = None
    counts = {'examples': 0, 'fields': 0, 'resolved_fields': 0, 'near_zero_fields': 0, 'positions': 0,
              'observed_examples': 0, 'estimated_examples': 0}
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise TypeError('Response observations must be mappings.')
        source_kind = example.get('source_kind', 'observed')
        if source_kind not in ('observed', 'estimated'):
            raise ValueError('Response source_kind must distinguish observed and estimated labels.')
        reliability = _number(example.get('reliability', 1.), 'Out-of-group reliability')
        if reliability > 1:
            raise ValueError('Out-of-group reliability must be bounded by one.')
        fields = _fields(example)
        if not fields or len({field['name'] for field in fields}) != len(fields):
            raise ValueError('An example requires distinct named physical observations.')
        row = {name: [] for name in COMPONENTS}
        for field in fields:
            values, available, work = _field_values(field, source_kind=source_kind, reliability=reliability)
            first = values['absolute'] if first is None else first
            weight = _number(field.get('weight', 1.), 'Physical field weight')
            for name in COMPONENTS:
                if available[name] and weight:
                    row[name].append((weight, values[name]))
            counts['fields'] += 1
            for name, value in work.items():
                counts[name] += value
        group = str(example.get('group_id', index))
        for name, pieces in row.items():
            if pieces:
                groups[name][group].append(sum(weight * value for weight, value in pieces) / sum(weight for weight, _ in pieces))
        counts['examples'] += 1
        counts[source_kind + '_examples'] += 1
    result = {}
    for name in COMPONENTS:
        rows = [sum(values) / len(values) for values in groups[name].values()]
        result[name] = sum(rows) / len(rows) if rows else first * 0.
        counts['eligible_' + name + '_groups'] = len(rows)
    return result, counts
