"""Fit a shared operating component from measured TRAIN changes.

A layout-specific neural prediction can supply the value at one real control
tuple. A common, spatially affine component can transport it to another tuple
only when independent groups reproduce the changes down to recording precision.
This module does not assume any field, unit, control name, or case.
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class _Samples:
    coordinates: np.ndarray
    delta: np.ndarray
    mass: np.ndarray
    resolution: float
    scale: float
    unit: str


def _observations(snapshot):
    """Preserve common support, physical masses and separate member positions."""
    def observation(meta, coordinates, values, mask, masses):
        name = meta['name']
        mass = np.asarray(masses, dtype=np.float64)
        common = np.asarray(mask, dtype=bool)
        xy = np.asarray(coordinates, dtype=np.float64)
        y = np.asarray(values, dtype=np.float64)
        if (mass.ndim != 1 or mass.shape != common.shape or y.shape != (2, len(mass))
                or xy.ndim != 2 or len(xy) != len(mass) or not np.isfinite(mass).all()
                or (mass < 0).any() or (mass[~common] > 0).any()):
            raise ValueError(f'Invalid aligned support for {name}.')
        active = common & (mass > 0)
        scale, floor = float(meta['scale']), float(meta['resolution_floor'])
        if (not np.isfinite(xy[active]).all() or not np.isfinite(y[:, active]).all()
                or not np.isfinite([scale, floor]).all() or scale <= 0 or floor < 0):
            raise ValueError(f'Invalid supported measurements for {name}.')
        return name, _Samples(xy[active], y[1, active] - y[0, active], mass[active],
                              floor, scale, meta['unit'])

    items = [observation(meta, snapshot['coordinates'], snapshot['references'][..., j],
                         snapshot['common_mask'][..., j], snapshot['masses'][..., j])
             for j, meta in enumerate(snapshot['fields'])]
    for field in snapshot.get('member_observations', ()):
        items.append(observation(field, field['coordinates'], field['references'],
                                 field['common_mask'], field['masses']))
    if len(dict(items)) != len(items) or not items:
        raise ValueError('The measured fields must be nonempty and distinct.')
    return dict(items)


def _design(contrast, samples):
    spatial = np.column_stack((np.ones(len(samples.mass)), samples.coordinates))
    return (contrast[:, None] * spatial[:, None, :]).reshape(len(samples.mass), -1)


def _fit_field(groups, control, field, counts):
    """Use the supplied integration masses without per-draw renormalization."""
    blocks, values = [], []
    for group, delta, measurements in groups:
        obs = measurements[field]
        weight = np.sqrt(obs.mass / counts[group])
        blocks.append(_design(delta[control], obs) * weight[:, None])
        values.append(obs.delta * weight)
    target = np.concatenate(values)
    if not target.any():
        return np.zeros(1)
    matrix = np.vstack(blocks)
    coef, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
    return coef if rank == matrix.shape[1] else None


def _errors(groups, control, coefficients):
    counts = Counter(group for group, _, _ in groups)
    metrics = {}
    for field, coef in coefficients.items():
        residuals, changes = [], []
        mass = 0.
        positions = 0
        for group, delta, measurements in groups:
            obs = measurements[field]
            predicted = _design(delta[control], obs) @ coef if coef.any() else 0.
            weight = obs.mass / counts[group]
            residuals.append(float(weight @ (obs.delta - predicted)**2))
            changes.append(float(weight @ obs.delta**2))
            mass += weight.sum()
            positions += len(weight)
        # The resolution threshold uses the same supplied measure as training.
        floor = obs.resolution
        rmse = float(np.sqrt(sum(residuals) / len(counts)))
        metrics[field] = dict(rmse=rmse, change_rms=float(np.sqrt(sum(changes) / len(counts))),
                              worst_pair_rmse=float(np.sqrt(max(
                                  err * counts[group] for err, (group, _, _) in zip(residuals, groups)))),
                              unit=obs.unit, positions=positions, mean_mass=float(mass / len(counts)),
                              resolution=floor, scaled_mse=(rmse / obs.scale)**2)
    return metrics


def fit_operating_component(binding, *, check_groups=None, seed=19):
    """Fit a compact deployment candidate and its evidence from the TRAIN binding.

    A case adapter must additionally support replacing the controls without
    changing geometry or any coupled native targets. Categorical contrasts are
    estimated against a common reference category, never as numeric distances.
    """
    pairs = binding.deck['factual_examples']
    inputs = binding.inputs
    # Some readers declare one partition for the entire TRAIN deck, while
    # others retain the original partition on each scene. Never infer it
    # from a missing declaration or override a conflicting scene label.
    partitions = binding.deck.get('source_partitions')
    if partitions is not None and list(partitions) != ['train']:
        raise ValueError('Operating components need a TRAIN-only binding.')
    default_partition = 'train' if partitions else None
    if any(inputs[row[key]].get('source_partition', default_partition) != 'train'
           for row in pairs for key in ('left', 'right')):
        raise ValueError('Require explicit TRAIN membership for all source scenes.')
    groups = sorted({row['group_id'] for row in pairs})
    info = dict(schema='measured_operating_component_v1', mode='native',
                pairs=len(pairs), groups=len(groups), sampling_seed=binding.seed)

    def native(reason):
        return dict(info, reason=reason)

    if len(groups) < 3:
        return native('Insufficient independent TRAIN groups.')
    if check_groups is None:
        order = np.random.default_rng(seed).permutation(len(groups))
        check_groups = {groups[i] for i in order[:max(1, round(.1 * len(groups)))]}
    check_groups = set(check_groups)
    if not check_groups or not check_groups <= set(groups) or len(groups) - len(check_groups) < 2:
        raise ValueError('Use disjoint TRAIN fitting and check groups.')
    info['check_groups'] = sorted(check_groups)
    spec = inputs[pairs[0]['left']]
    names = spec['numeric_control_names']
    kind = spec['action_kind']
    if kind not in ('continuous', 'categorical'):
        return native('Unknown control representation.')
    categorical = kind == 'categorical'
    fit_ids = sorted({row[key] for row in pairs if row['group_id'] not in check_groups
                      for key in ('left', 'right')})
    levels = sorted({inputs[i]['action_value'] for i in fit_ids})
    if len(levels) < 2 or (not categorical and not names):
        return native('No control variation in fitting groups.')
    category = {level: value for level, value in zip(levels, np.eye(len(levels))[:, 1:])}
    choices = ['category_contrasts'] if categorical else names
    info.update(control_names=names, control_units=spec['numeric_control_units'],
                action_kind=kind, levels=levels, candidates={})
    fit, check = [], []
    fixed_records = True
    signature = None
    for row in pairs:
        left, right = [inputs[row[key]] for key in ('left', 'right')]
        if (row['source_kind'] != 'observed' or any(x['group_id'] != row['group_id'] for x in (left, right))
                or any(left[k] != right[k] for k in ('assembly_id', 'compatibility'))):
            raise ValueError('Require factual comparisons within compatible TRAIN assemblies.')
        keys = ('numeric_control_names', 'numeric_control_units', 'action_name', 'action_kind', 'action_unit')
        if any(x[k] != spec[k] for x in (left, right) for k in keys):
            return native('Inconsistent control definitions.')
        if left['compatibility'] != spec['compatibility']:
            return native('A single operating component requires a common physical setting.')
        fixed_records &= np.array_equal(left['records'], right['records'])
        if categorical:
            if any(x['action_value'] not in category for x in (left, right)):
                return native('Check group contains an unseen control category.')
            delta = [category[right['action_value']] - category[left['action_value']]]
        else:
            delta = np.subtract(right['numeric_controls'], left['numeric_controls'], dtype=np.float64)[:, None]
            if len(delta) != len(names) or not np.isfinite(delta).all():
                raise ValueError('Invalid control vector.')
        measured = _observations(binding.reference_snapshot(row, epoch=0))
        if not all(len(obs.mass) for obs in measured.values()):
            return native('Missing common support for a measured field.')
        definitions = {name: (x.scale, x.unit, x.resolution, x.coordinates.shape[1])
                       for name, x in measured.items()}
        if signature is None:
            signature = definitions
        if definitions != signature:
            return native('Inconsistent physical field definitions.')
        target = check if row['group_id'] in check_groups else fit
        target.append((row['group_id'], delta, measured))

    info.update(fitting_pairs=len(fit), check_pairs=len(check), fixed_records=bool(fixed_records))
    counts = Counter(group for group, _, _ in fit)
    candidates = []
    for index, name in enumerate(choices):
        coefs = {key: _fit_field(fit, index, key, counts) for key in signature}
        if any(c is None for c in coefs.values()):
            info['candidates'][name] = dict(reason='Insufficient independent spatial or control variation.')
            continue
        errors = _errors(fit, index, coefs)
        info['candidates'][name] = errors
        candidates.append((sum(v['scaled_mse'] for v in errors.values()), index, coefs))
    if not candidates:
        return native('No identifiable spatial response.')
    _, best, coefficients = min(candidates, key=lambda item: item[:2])
    info['selected_basis'] = choices[best]
    info['check'] = _errors(check, best, coefficients)
    for measurements in (info['candidates'][choices[best]], info['check']):
        if any(v['worst_pair_rmse'] > v['resolution'] for v in measurements.values()):
            return native('Measured changes differ from the common component beyond recording resolution.')
    if not fixed_records:
        return native('Changing controls changes the physical records.')
    if categorical:
        return native('Category contrasts require a compatible scene transformation for deployment.')

    controls = np.asarray([inputs[i]['numeric_controls'] for i in fit_ids], dtype=np.float64)
    scale = controls.std(axis=0)
    distance = ((controls - controls.mean(axis=0)) / np.where(scale > 0, scale, 1.))**2
    reference = controls[np.argmin(distance.sum(axis=1))]
    return dict(info, mode='affine_operating', control_index=best,
                binding=copy.deepcopy(binding.identity_payload()),
                reference_controls=reference.tolist(), observed_controls=np.unique(controls, axis=0).tolist(),
                coefficients={key: value.tolist() for key, value in coefficients.items()})


def reference_and_delta(controls, fit):
    """Match the complete tuple in the reader's dtype, then subtract in source precision.

    Unsupported operating settings retain the ordinary neural path. Do not
    infer support by taking a Cartesian product of individual control ranges.
    """
    index = fit['control_index']
    width = len(fit['control_names'])
    if (type(index) is not int or not 0 <= index < width or controls.ndim != 2
            or controls.shape[1] != width or not controls.is_floating_point()):
        raise ValueError('Expected a numeric control matrix in the fitted order.')
    observed = torch.as_tensor(fit['observed_controls'], device=controls.device, dtype=torch.float64)
    reference = torch.as_tensor(fit['reference_controls'], device=controls.device, dtype=torch.float64)
    if (observed.ndim != 2 or observed.shape[1] != width or reference.shape != (width,)
            or not torch.isfinite(observed).all() or not (observed == reference).all(1).any()):
        raise ValueError('The reference must be an observed finite TRAIN control tuple.')
    matches = (controls[:, None] == observed.to(controls)).all(-1)
    if (matches.sum(1) > 1).any():
        raise ValueError('Reader precision cannot distinguish observed control tuples.')
    supported = matches.any(1)
    if not supported.all():
        if supported.any():
            raise ValueError('Mixed operating support. Split the batch into single scenes.')
        return None, None
    delta = observed[matches.long().argmax(1), index] - reference[index]
    return reference, delta


def physical_increment(coordinates, delta, coefficients):
    """Evaluate a fitted field change in original units at [scene, point, axis]."""
    if coordinates.ndim != 3 or delta.shape != (len(coordinates),):
        raise ValueError('Expected coordinates and one control difference per scene.')
    if len(coefficients) == 1 and coefficients[0] == 0:
        return delta.new_zeros(coordinates.shape[:-1])
    if len(coefficients) != coordinates.shape[-1] + 1:
        raise ValueError('Use aligned scene controls and physical coordinates in the fitted frame.')
    offset, *slopes = coefficients
    value = offset
    for coordinate, slope in zip(coordinates.double().unbind(-1), slopes):
        value = value + slope * coordinate
    return delta[:, None] * value


def _check_observation_binding(provider, fit):
    saved = fit.get('binding')
    if not isinstance(saved, dict) or not saved:
        raise ValueError('A fitted correction requires its saved physical observation binding.')
    active = getattr(provider, 'factual_observations', None)
    if active is None:
        # Inference-only readers have no sampler. Build their input-only
        # binding once, independently of the supplied fit or checkpoint age.
        factory = getattr(provider, 'factual_binding', None)
        settings = getattr(provider, 'recipe', {}).get('factual_response')
        if not callable(factory) or not isinstance(settings, dict):
            raise ValueError('The active reader has no physical observation binding.')
        from .factual_response import FactualResponsePolicy

        if "reconstruction_epochs" in settings:
            from .protected_response import ProtectedResponsePolicy

            policy = ProtectedResponsePolicy(**settings)
        else:
            policy = FactualResponsePolicy(**settings)
        active = factory(sample_count=policy.sample_count, seed=policy.seed)
        provider.factual_observations = active
    identity = getattr(active, 'identity_payload', None)
    current = identity() if callable(identity) else None
    if not isinstance(current, dict) or not current:
        raise ValueError('The active reader has no physical observation binding.')
    if current != saved:
        changed = sorted(k for k in set(current) | set(saved)
                         if k not in current or k not in saved or current[k] != saved[k])
        raise ValueError(f'Physical observation binding differs from the active reader: {changed}.')


def predict_with_component(provider, model, scene, receivers, execution_mode, phase, *, epoch, fit):
    """Use the same single-scene call for ordinary and decomposed predictions."""
    if model.training:
        raise ValueError('A fitted operating component is for evaluation only.')
    if fit['mode'] == 'native':
        return provider.predict_native(model, scene, receivers, execution_mode, phase, epoch=epoch)
    if fit['mode'] != 'affine_operating':
        raise ValueError('Unknown operating component.')
    if 'recipe' in fit and provider.recipe['name'] != fit['recipe']:
        raise ValueError('Use a component fitted to this prediction run.')
    _check_observation_binding(provider, fit)
    return provider.predict_operating_fields(model, scene, receivers, execution_mode, phase,
                                             epoch=epoch, fit=fit)
