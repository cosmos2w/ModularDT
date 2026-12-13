"""Apply a TRAIN-fitted operating response to one native Thermal prediction."""
from collections.abc import Mapping
from dataclasses import replace

import h5py
import numpy as np
import torch

from honf_runtime.operating_component import physical_increment, reference_and_delta

from ..data.datasets import GLOBAL_INTERFACE_CONDITION_FEATURE_NAMES


_FLOW = ('flow/u', 'flow/v', 'flow/p')
_COUPLED = ('flow/omega', 'temperature/fluid', 'temperature/material', 'temperature/surface', 'q_proxy')


def _field_terms(coefficients):
    if set(coefficients) != set(_FLOW + _COUPLED):
        raise ValueError('Expected all eight native factual fields.')
    terms = {}
    for name, values in coefficients.items():
        beta = np.asarray(values, dtype=np.float64)
        if beta.ndim != 1 or not beta.size or not np.isfinite(beta).all():
            raise ValueError(f'Invalid operating coefficients for {name}.')
        if not beta.any():
            continue
        if name in _COUPLED or name in ('flow/u', 'flow/v'):
            raise ValueError(f'Changing {name} requires coupled curl or thermal extraction.')
        if beta.size != 3:
            raise ValueError(f'Expected intercept and physical x,y coefficients for {name}.')
        terms[_FLOW.index(name)] = beta.tolist()
    return terms


def qualify_thermal_component(data_path, fit, pairs):
    """Check exact constraints of this reader, including its native-only target."""
    try:
        _field_terms(fit['coefficients'])
    except ValueError as error:
        fit.update(mode='native', reason=str(error))
        return
    groups = set(fit['check_groups'])
    matched = [row for row in pairs if row['group_id'] in groups]
    audit = check_outside_temperature_invariance(data_path, matched)
    fit['outside_temperature'] = audit
    if not audit['invariant']:
        fit.update(mode='native', reason='The outside temperature cannot be held fixed.')


def _canonical_scene(scene, fit):
    index = fit['control_index']
    if (fit['control_names'] != ['flow.re', 'material_parameters.nu']
            or type(index) is not int or index not in (0, 1)):
        raise ValueError('Unknown Thermal operating controls.')
    structure = dict(scene.structure)
    re = structure['re']
    material = structure['material_params'].clone()
    actual = torch.stack((re.reshape(-1), material[..., 0].reshape(-1)), dim=1)
    reference, delta = reference_and_delta(actual, fit)
    if delta is None:
        return scene, None
    material[..., 0] = reference[1]
    structure.update(re=reference[0].to(re).expand_as(re), material_params=material)
    return replace(scene, structure=structure), delta


@torch.no_grad()
def predict_operating_fields(provider, model, scene, receivers, execution_mode, phase, *, epoch, fit):
    """Evaluate at one observed TRAIN setting and add centred physical field changes.

    Native Thermal extraction derives vorticity from neighbouring velocities
    and all temperature and flux outputs from the same scalar field. This
    adapter accepts only fits that keep those coupled observations invariant.
    Scenes outside the matched control tuples retain the native prediction.
    """
    if model.training:
        raise ValueError('Operating field prediction requires evaluation mode.')
    if fit['mode'] == 'native':
        return provider.predict_native(model, scene, receivers, execution_mode, phase, epoch=epoch)
    if fit['mode'] != 'affine_operating':
        raise ValueError('Unsupported operating response mode.')
    terms = _field_terms(fit['coefficients'])
    canonical, delta = _canonical_scene(scene, fit)
    prediction, auxiliary = provider.predict_native(
        model, canonical, receivers, execution_mode, phase, epoch=epoch)
    if delta is not None and terms:
        prepared = prediction.native_prepared
        fluid = prepared.stencils['fluid'].valid & ~prepared.curl_stencil.solid_nodes[..., 0]
        fields = prediction.native_main['pred_field'].clone()
        for column, coefficients in terms.items():
            change = physical_increment(receivers.fluid_xy, delta, coefficients)
            fields[..., column] = fields[..., column] + change.masked_fill(~fluid, 0.)
        prediction = replace(prediction, native_main={**prediction.native_main, 'pred_field': fields})
    return prediction, {**auxiliary, 'operating_component_used': delta is not None}


def check_outside_temperature_invariance(data_path, pairs):
    """Compare every raw outside temperature at aligned TRAIN member/angle positions.

    Counts include each supplied pair separately. Padded slots are excluded.
    This audit precedes any geometric validity masks or training subsampling.
    """
    count = members = positions = compared = changed = 0
    maximum = 0.
    with h5py.File(data_path, 'r') as data:
        names = (data['interface_condition_feature_names'].asstr()[:].tolist()
                 if 'interface_condition_feature_names' in data else GLOBAL_INTERFACE_CONDITION_FEATURE_NAMES)
        angles = [names.index(key) for key in ('theta', 'normal_x', 'normal_y')]
        outside = names.index('T_outside')
        for pair in pairs:
            if isinstance(pair, Mapping):
                if pair.get('source_kind', 'observed') != 'observed':
                    raise ValueError('Expected factual TRAIN pairs.')
                pair = pair['left'], pair['right']
            left, right = (data['cases'][str(key)] for key in pair)
            if left.name == right.name or any(g.attrs['split'] != 'train' for g in (left, right)):
                raise ValueError('Expected two distinct TRAIN cases.')
            slots = np.flatnonzero(left['module_present'][:] > .5)
            if (not len(slots) or not np.array_equal(slots, np.flatnonzero(right['module_present'][:] > .5))
                    or any(not np.array_equal(left[key][:][slots], right[key][:][slots])
                           for key in ('module_centers', 'heat_powers'))):
                raise ValueError('Outside temperatures require matching member slots, positions and loads.')
            first, second = (g['interface_condition'][:][slots] for g in (left, right))
            if not np.array_equal(first[..., angles], second[..., angles]):
                raise ValueError('Outside temperature angles differ between TRAIN cases.')
            a, b = first[..., outside], second[..., outside]
            common = np.isfinite(a) & np.isfinite(b)
            difference = np.abs(a[common].astype(np.float64) - b[common])
            count += 1
            members += len(slots)
            positions += a.size
            compared += difference.size
            changed += int(np.count_nonzero(difference))
            maximum = max(maximum, float(difference.max(initial=0.)))
    return dict(pairs=count, members=members, positions=positions, compared=compared,
                nonfinite=positions - compared, changed=changed, max_abs_change=maximum,
                invariant=positions > 0 and positions == compared and changed == 0)
