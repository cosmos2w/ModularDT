"""Convert actual three-dimensional Wind organization into a declared XY slice.

The full capture remains the source of truth.  A plotter slice never pools or
renormalizes omitted vertical layers, and its omission is recorded per row.
"""
from __future__ import annotations

import numpy as np


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _single(value, name):
    result = _array(value)
    if result.ndim < 1 or result.shape[0] != 1:
        raise ValueError(f'{name} must describe exactly one original scene.')
    return result[0]


def _directory(access, mode, module_ids, environment_ids):
    """Expand saved packed rows without changing any coefficients or IDs."""
    nm, ne = len(module_ids), len(environment_ids)
    rows = access[mode]
    offsets = _single(rows['offsets'], mode + ' offsets')
    slots = _array(rows['member_index'])
    ids = _array(rows['original_id'])
    roles = _array(rows['is_module']).astype(bool)
    values = _array(rows['access_weight'])
    if (offsets.shape != (ne + 1,) or offsets[0] != 0 or offsets[-1] != len(slots)
            or np.any(np.diff(offsets) < 0) or any(len(a) != len(slots) for a in (ids, roles, values))):
        raise ValueError('Packed access rows do not align with the original E addresses.')
    all_ids = np.concatenate((module_ids, environment_ids))
    if (np.any(slots < 0) or np.any(slots >= nm + ne)
            or not np.array_equal(ids, all_ids[slots]) or not np.array_equal(roles, slots < nm)
            or not np.isfinite(values).all() or np.any(values < 0)):
        raise ValueError('Packed access entries must preserve finite original-member IDs, roles and weights.')
    dense = np.zeros((ne, nm + ne), dtype=values.dtype)
    for row in range(ne):
        start, end = map(int, offsets[row:row + 2])
        if len(np.unique(slots[start:end])) != end - start:
            raise ValueError('A prepared E-address row contains a duplicate member slot.')
        dense[row, slots[start:end]] = values[start:end]
    return dense


def make_plotter_slice(scene, relationships, *, z_layer):
    """Create an unpooled XY slab view for the existing 2D organization plotter.

    All original M members remain. E receivers and E donors are restricted to
    one original height layer; dropped positive weights are recorded exactly.
    The caller must retain the complete 3D capture alongside this display view.
    """
    module_xyz = _single(scene.module_coordinates, 'module coordinates')
    environment_xyz = _single(scene.environment_coordinates, 'environment coordinates')
    module_ids = _single(scene.module_ids, 'module IDs')
    environment_ids = _single(scene.environment_ids, 'environment IDs')
    module_mask = _single(scene.module_mask, 'module mask').astype(bool)
    environment_mask = _single(scene.environment_mask, 'environment mask').astype(bool)
    module_measure = _single(scene.module_measure, 'module measure')
    environment_measure = _single(scene.environment_measure, 'environment measure')
    e_lengths = _single(scene.environment_characteristic_lengths, 'environment characteristic lengths')
    nm, ne = len(module_ids), len(environment_ids)
    if (module_xyz.shape != (nm, 3) or environment_xyz.shape != (ne, 3)
            or module_mask.shape != (nm,) or environment_mask.shape != (ne,)
            or e_lengths.shape != (ne, 3) or not environment_mask.all()
            or not np.isfinite(module_xyz).all() or not np.isfinite(environment_xyz).all()
            or not np.isfinite(e_lengths).all() or np.any(e_lengths <= 0)
            or len(np.unique(module_ids)) != nm or len(np.unique(environment_ids)) != ne):
        raise ValueError('Wind slice requires a single complete 3D original-member scene.')
    levels = np.unique(environment_xyz[:, 2])
    if type(z_layer) is not int or not 0 <= z_layer < len(levels):
        raise ValueError('z_layer must identify an existing zero-based E-centre height layer.')
    selected = np.flatnonzero(environment_xyz[:, 2] == levels[z_layer])
    outside = np.flatnonzero(environment_xyz[:, 2] != levels[z_layer])
    if len(np.unique(environment_xyz[selected, :2], axis=0)) != len(selected):
        raise ValueError('The chosen height layer contains overlapping XY environment centres.')
    own = _single(relationships['prepared_e_access']['own_e_member_index'], 'own E slots')
    if not np.array_equal(own, np.arange(ne)):
        raise ValueError('Prepared E-address rows do not preserve the original E-slot order.')
    origins = _single(scene.coordinate_origin, 'coordinate origin')
    extents = _single(scene.coordinate_scale, 'coordinate extent')
    if origins.shape != (3,) or extents.shape != (3,) or np.any(extents <= 0):
        raise ValueError('Wind scene support bounds must be three-dimensional and positive.')
    xy, half = environment_xyz[selected, :2], e_lengths[selected, :2] / 2
    polygons = np.stack((xy + half * [-1, -1], xy + half * [1, -1],
                         xy + half * [1, 1], xy + half * [-1, 1]), axis=1)
    arrays = {'module_xy': module_xyz[:, :2].copy(), 'module_xyz': module_xyz.copy(),
              'module_ids': module_ids.copy(), 'module_mask': module_mask.copy(),
              'module_physical_measure': module_measure.copy(),
              'environment_xy': xy.copy(), 'environment_xyz': environment_xyz[selected].copy(),
              'environment_ids': environment_ids[selected].copy(),
              'environment_physical_measure': environment_measure[selected].copy(),
              'environment_polygons': polygons,
              'domain_bounds': np.asarray([origins[0], origins[0] + extents[0],
                                           origins[1], origins[1] + extents[1]])}
    columns = np.r_[np.arange(nm), nm + selected]
    omission = {}
    for mode in ('full', 'restricted'):
        dense = _directory(relationships['prepared_e_access'], mode, module_ids, environment_ids)
        view = dense[np.ix_(selected, columns)]
        omitted = dense[np.ix_(selected, nm + outside)].sum(axis=1, dtype=np.float64)
        retained = view.sum(axis=1, dtype=np.float64)
        total = dense[selected].sum(axis=1, dtype=np.float64)
        arrays['C_' + mode] = view
        arrays['support_' + mode] = view > 0
        arrays['omitted_environment_access_mass_' + mode] = omitted
        arrays['retained_directory_mass_' + mode] = retained
        omission[mode] = {'displayed_address_ids': environment_ids[selected].tolist(),
                          'omitted_environment_ids': environment_ids[outside].tolist(),
                          'omitted_mass_by_address': omitted.tolist(),
                          'retained_mass_by_address': retained.tolist(),
                          'full_mass_by_address': total.tolist(),
                          'omitted_positive_entries_by_address':
                              (dense[np.ix_(selected, nm + outside)] > 0).sum(axis=1).tolist(),
                          'omitted_mass_total': float(omitted.sum()),
                          'retained_mass_fraction': (float(retained.sum() / total.sum())
                                                     if float(total.sum()) > 0 else None)}
    stages = []
    for stage in relationships['contextual_stages']:
        identity, route = stage['stage'], stage['route']
        cycle, separator, actual = identity.partition('/')
        if (route not in ('mm', 'em', 'ee', 'me') or not separator or actual != route
                or not cycle.startswith('cycle') or not cycle[5:].isdigit()
                or stage['receiver_role'].lower() != route[0] or stage['donor_role'].lower() != route[1]):
            raise ValueError('A captured contextual stage has inconsistent directed provenance.')
        receivers = module_ids if route[0] == 'm' else environment_ids
        donors = module_ids if route[1] == 'm' else environment_ids
        if (not np.array_equal(_single(stage['receiver_ids'], identity + ' receivers'), receivers)
                or not np.array_equal(_single(stage['donor_ids'], identity + ' donors'), donors)):
            raise ValueError('Contextual stage IDs do not match the actual scene slots.')
        gate = _single(stage['gate'], identity + ' gate')
        allowed = _single(stage['allowed'], identity + ' support').astype(bool)
        if (gate.shape != (len(receivers), len(donors)) or allowed.shape != gate.shape
                or not np.isfinite(gate).all() or np.any(gate < 0) or np.any(gate[~allowed] != 0)):
            raise ValueError('Contextual gate must preserve actual receiver and donor axes and support.')
        receiver_slots = np.arange(nm) if route[0] == 'm' else selected
        donor_slots = np.arange(nm) if route[1] == 'm' else selected
        omitted_donors = np.empty(0, dtype=int) if route[1] == 'm' else outside
        key = f'context_{cycle}_{route}'
        if key in arrays:
            raise ValueError('A directed contextual stage appeared more than once.')
        arrays[key] = gate[np.ix_(receiver_slots, donor_slots)]
        arrays[key + '_allowed'] = allowed[np.ix_(receiver_slots, donor_slots)]
        arrays[key + '_receiver_ids'] = receivers[receiver_slots]
        arrays[key + '_donor_ids'] = donors[donor_slots]
        stages.append({'stage': identity, 'receiver_role': stage['receiver_role'],
                       'donor_role': stage['donor_role'], 'direction': 'receiver <- donor',
                       'source_state_version': stage['source_state_version'], 'application': stage['application'],
                       'gate': key, 'omitted_receiver_ids': (environment_ids[outside].tolist()
                                                                if route[0] == 'e' else []),
                       'omitted_donor_gate_sum_by_displayed_receiver':
                           gate[np.ix_(receiver_slots, omitted_donors)].sum(axis=1, dtype=np.float64).tolist()})
    lower = environment_xyz[selected, 2] - e_lengths[selected, 2] / 2
    upper = environment_xyz[selected, 2] + e_lengths[selected, 2] / 2
    metadata = {'projection': 'wind-relative XY slice; all original turbines projected to XY',
                'z_layer_index': z_layer, 'environment_centre_z_D': float(levels[z_layer]),
                'environment_layer_z_bounds_D': [float(lower.min()), float(upper.max())],
                'all_environment_centre_z_D': levels.astype(float).tolist(),
                'directory_omissions': omission, 'context_stages': stages,
                'interpretation': 'A single physical E layer with all turbine records projected to XY. '
                                  'Other E layers and their access weights are omitted, not pooled or renormalized. '
                                  'This partial slice is not the complete 3D organization.',
                'full_3d_capture_required': True}
    return arrays, metadata
