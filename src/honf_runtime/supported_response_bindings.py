"""Thin native TRAIN bindings for supported finite responses.

Only this binding knows storage, units, input meanings and physical extraction.
The donor solver and objective remain independent of cases and field counts.
Arrays are read through native sources; decks contain IDs and numerical input
descriptions, never a second physical-field dataset.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .supported_response_estimator import apply_donor_weights, discover_operating_pairs


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def thermal_input_records(data_path, case_ids):
    """Read complete original input declarations without opening output fields.

    The global generator's unrelated local disk-solver options are retained as
    provenance, not made into fictitious global physical differences. Actual
    material parameters, boundary controls and observation resolutions agree.
    """
    records, assemblies = {}, {}
    with h5py.File(data_path, 'r') as h5:
        for case_id in map(str, case_ids):
            group = h5['cases'][case_id]
            config = json.loads(group['case_config_json'][()])
            layout, domain = config['layout'], config['domain']
            material = {str(k): float(v) for k, v in group['material_parameters'].attrs.items()}
            centres = np.asarray(layout['centers'], dtype=np.float64)
            heat = np.asarray(layout['heat_powers'], dtype=np.float64)
            count = int(layout['num_modules'])
            if centres.shape != (count, 2) or heat.shape != (count,):
                raise ValueError('Original Thermal member records are malformed.')
            prescribed = np.column_stack((centres, heat))
            family = f"thermal_original_layout_seed_{layout['seed']}"
            identity = _json(dict(records=prescribed.tolist(), domain=domain))
            assembly = assemblies.setdefault(identity, f'thermal_geometry_heat_from_{case_id}')
            fixed_flow = {k: v for k, v in config['flow'].items() if k != 're'}
            fixed_material = {k: v for k, v in material.items() if k not in ('re', 'nu')}
            compatibility = _json(dict(domain=domain, flow=fixed_flow, thermal=config['thermal'],
                material=fixed_material, observation_resolution={k: config['local_module'][k]
                    for k in ('local_grid_size', 'n_interface_points')}))
            records[case_id] = dict(id=case_id, native_key=case_id, group_id=family, assembly_id=assembly,
                source_partition=str(group.attrs['split']), compatibility=compatibility,
                record_columns=['member_x', 'member_y', 'member_heat_power'],
                record_units=['native length units', 'native length units', 'native heat-power units'],
                records=prescribed.tolist(), member_ids=list(range(count)),
                numeric_control_names=['flow.re', 'material_parameters.nu'],
                numeric_control_units=['dimensionless', 'native kinematic-viscosity units'],
                numeric_controls=[material['re'], material['nu']],
                action_name='Reynolds_operating_control', action_kind='continuous', action_unit='dimensionless',
                action_value=material['re'], changed_input_names=['flow.re', 'material_parameters.nu'],
                held_input_names=['original module positions and heat powers', 'domain', 'inlet velocity',
                    'thermal/material/boundary inputs', 'native physical observation definition'],
                input_provenance={k: config[k] for k in ('domain', 'flow', 'thermal', 'layout', 'local_module')},
                material_parameters=material)
    return records


def wind_input_records(view, row_indices, *, source_partition=None):
    """Expose native original members and direction categories in their saved frame."""
    records = {}
    for native_key in map(int, row_indices):
        metadata = view.metadata
        count = int(metadata['n_turbines'][native_key])
        xy = np.asarray(metadata['turbine_xy_D'][native_key, :count], dtype=np.float64)
        diameter, height, speed = float(view.diameter_m), float(view.hub_height_m), float(view.reference_speed_mps)
        # The source order identifies a turbine within the same layout. It
        # never equates the turbine at this index in unrelated layouts.
        member = np.column_stack((xy, np.full(count, height / diameter),
                                  np.full(count, .5), np.full(count, height / diameter)))
        run = view.volume.run(native_key)
        bounds = [float(np.asarray(getattr(run, f'{axis}_m'))[edge]) / diameter
                  for edge in (0, -1) for axis in 'xyz']
        layout = int(metadata['layout_index'][native_key])
        direction = float(metadata['wd_deg'][native_key])
        key = str(native_key)
        records[key] = dict(id=key, native_key=native_key, group_id=f'wind_original_layout_{layout}',
            assembly_id=f'wind_original_layout_{layout}',
            compatibility=_json(dict(diameter_m=diameter, hub_height_m=height, reference_speed_mps=speed,
                frame='saved downstream/crosswind/vertical', observation='native-centre velocity interpolation')),
            record_columns=['member_x_D', 'member_y_D', 'member_z_D', 'rotor_radius_D', 'hub_height_D'],
            record_units=['D', 'D', 'D', 'D', 'D'], records=member.tolist(), member_ids=list(range(count)),
            numeric_control_names=['reference_speed_mps', 'diameter_m', 'hub_height_m',
                'support_lower_x_D', 'support_lower_y_D', 'support_lower_z_D',
                'support_upper_x_D', 'support_upper_y_D', 'support_upper_z_D'],
            numeric_control_units=['m/s', 'm', 'm', 'D', 'D', 'D', 'D', 'D', 'D'],
            numeric_controls=[speed, diameter, height, *bounds],
            action_name='Saved_direction_operating_category', action_kind='categorical', action_unit='degree category',
            action_value=direction,
            changed_input_names=['wind direction category', 'original turbine coordinates in saved relative frame',
                                 'native support bounds in saved relative frame'],
            held_input_names=['original layout and turbine identities', 'rotor/hub parameters', 'reference wind speed',
                             'saved downstream/crosswind/vertical observation definition'],
            input_provenance=dict(case=str(metadata['case'][native_key]), layout_index=layout,
                wind_direction_deg=direction, original_turbine_xy_D=xy.tolist(),
                interpretation='direction control and its recorded input representation; no Earth-fixed transform'))
        if source_partition is not None:
            records[key]['source_partition'] = str(source_partition)
    return records


_WIND_WHOLE_LAYOUT_FAMILY = 'measured_whole_layout'
_WIND_SUPPORT_CONTROLS = tuple(f'support_{edge}_{axis}_D' for edge in ('lower', 'upper') for axis in 'xyz')


def _wind_whole_layout_support(left, right):
    """Check prescribed inputs and return their common saved centre box in m.

    A shared direction category gives the two saved position and vector frames
    the same declared meaning. Independent layouts may have different turbine
    counts and represented domains; neither turbine slots nor full domains are
    equated. No physical output values enter this check.
    """
    if (left['assembly_id'] == right['assembly_id'] or left['group_id'] == right['group_id']
            or left['action_value'] != right['action_value']
            or left['compatibility'] != right['compatibility']
            or left['record_columns'] != right['record_columns']
            or left['record_units'] != right['record_units']
            or left['numeric_control_names'] != right['numeric_control_names']
            or left['numeric_control_units'] != right['numeric_control_units']):
        return None
    members = [np.asarray(row['records'], dtype=np.float64) for row in (left, right)]
    columns = ('member_x_D', 'member_y_D', 'member_z_D', 'rotor_radius_D', 'hub_height_D')
    if (tuple(left['record_columns']) != columns or tuple(left['record_units']) != ('D',) * 5
            or any(values.ndim != 2 or values.shape[1] != 5 or not len(values)
                   or not np.isfinite(values).all() for values in members)
            or sorted(map(tuple, members[0])) == sorted(map(tuple, members[1]))):
        return None
    if any(not np.all(values[:, 2:] == members[0][0, 2:]) for values in members):
        return None
    controls = [dict(zip(row['numeric_control_names'], row['numeric_controls'])) for row in (left, right)]
    if (any(not set(_WIND_SUPPORT_CONTROLS) <= set(row) for row in controls)
            or any(not np.isfinite(list(row.values())).all() for row in controls)):
        return None
    fixed = set(controls[0]) - set(_WIND_SUPPORT_CONTROLS)
    if any(controls[0][name] != controls[1][name] for name in fixed):
        return None
    diameter = float(controls[0]['diameter_m'])
    if diameter <= 0:
        return None
    bounds = [np.asarray([[row[f'support_{edge}_{axis}_D'] for axis in 'xyz']
                         for edge in ('lower', 'upper')], dtype=np.float64) * diameter for row in controls]
    lower, upper = np.maximum(bounds[0][0], bounds[1][0]), np.minimum(bounds[0][1], bounds[1][1])
    if any(np.any(value[1] <= value[0]) for value in bounds) or np.any(upper <= lower):
        return None
    return dict(lower=lower.tolist(), upper=upper.tolist())


def wind_whole_layout_pairs(inputs, *, source_partition='train'):
    """Select measured different-layout pairs from prescribed inputs only.

    Numeric source-row ordering and disjoint adjacency within each exact wind
    direction preserve the historical 210 TRAIN420 candidates. The same rule
    can freeze a smaller TRAIN or validation panel without reading fields.
    Each pair is a separate sampling group, not an independent physical unit.
    """
    by_direction = {}
    for key in sorted(inputs, key=lambda key: int(inputs[key]['native_key'])):
        row = inputs[key]
        if row.get('source_partition', source_partition) != source_partition:
            raise ValueError('Whole-layout alternatives must stay within their declared source partition.')
        direction = float(row['action_value'])
        if not np.isfinite(direction):
            raise ValueError('Whole-layout alternatives need finite saved direction categories.')
        by_direction.setdefault(direction, []).append(key)
    pairs = []
    for direction, keys in sorted(by_direction.items()):
        for first, second in zip(keys[::2], keys[1::2]):
            left, right = inputs[first], inputs[second]
            support = _wind_whole_layout_support(left, right)
            if support is None:
                continue
            changed = ['original turbine coordinates in saved relative frame']
            if len(left['records']) != len(right['records']):
                changed.append('turbine count')
            if any(left['numeric_controls'][left['numeric_control_names'].index(name)] !=
                   right['numeric_controls'][right['numeric_control_names'].index(name)]
                   for name in _WIND_SUPPORT_CONTROLS):
                changed.append('native support bounds in saved relative frame')
            pairs.append(dict(id=f'measured_whole_layout_{first}_to_{second}', left=first, right=second,
                source_kind='observed', source_partition=source_partition,
                group_id=f'wind_whole_layout_pair_{first}_to_{second}',
                endpoint_groups=[left['group_id'], right['group_id']], action_family=_WIND_WHOLE_LAYOUT_FAMILY,
                direction_category_deg=direction, turbine_counts=[len(left['records']), len(right['records'])],
                changed_inputs=changed, held_inputs=['wind direction category', 'rotor/hub parameters',
                    'reference wind speed', 'saved downstream/crosswind/vertical coordinate and velocity-component frame',
                    'native velocity units and interpolation definition'],
                common_centre_bounds_m=support, reliability=1.,
                interpretation='measured independently generated whole layouts; no individual turbine correspondence or isolated edit'))
    return pairs


def _fields(names, units, scales, weights):
    return [dict(name=name, unit=unit, scale=float(scale), weight=float(weight),
                 resolution_floor=float(float(scale) * np.finfo(np.float32).eps),
                 precision='original FP32 saved physical fields; FP64 extraction/reduction')
            for name, unit, scale, weight in zip(names, units, scales, weights)]


class _SupportedBinding:
    """Case-free runtime surface consumed by the shared training wrapper."""
    def __init__(self, provider, deck):
        self.provider, self.deck = provider, copy.deepcopy(deck)
        self.inputs = self.deck['inputs']
        self.factual = {row['id']: row for row in self.deck['factual_examples']}
        self.seed = int(self.deck.get('seed', 19))
        self.sample_count = int(self.deck.get('sample_count', 128))
        if not 1 <= self.sample_count <= 128:
            raise ValueError('Supported observation draws retain at most 128 receivers per source list.')
        if any(row.get('source_partition', 'train') != 'train' for row in self.inputs.values()):
            raise ValueError('A supported training deck may contain only actual original TRAIN inputs.')

    def native_case_ids(self, records):
        result = []
        for record in records:
            ids = [record['left'], record.get('right_source', record['right'])]
            # Donor references are read at the target positions, not passed
            # through the predictor. They do not expand native-gradient
            # calibration or absolute-observation prediction exposures.
            for key in ids:
                native = self.inputs[key]['native_key']
                if native not in result:
                    result.append(native)
        return tuple(result)

    def identity_payload(self):
        return dict(schema='supported_response_binding_v1', binding=self.deck['binding'],
                    deck_reference=self.deck.get('artifact_path', 'caller-owned in-memory deck'),
                    deck_schema=self.deck['schema'], seed=self.seed,
                    source_rows=len(self.inputs), factual_examples=len(self.deck['factual_examples']),
                    estimated_examples=len(self.deck.get('estimated_examples', ())),
                    fields=self.fields, observation=self.observation_identity())

    def work_count_names(self):
        return ('examples', 'factual_states', 'virtual_states', 'absolute_positions', 'common_positions',
                'scene_preparations', 'neural_queries', 'interpolation_terms', 'donor_field_reads')

    def example(self, model, record, epoch):
        values = self.reference_example(record, epoch=epoch)
        predictions, counts = self.predict(model, record, values)
        return dict(values, predictions=predictions, fields=self.fields,
                    source_kind=record.get('source_kind', 'observed'),
                    reliability=float(record.get('reliability', 1.)), work_counts=counts)

    def reference_snapshot(self, record, *, epoch):
        """Expose actual deterministic observation draws without predictions."""
        return dict(self.reference_example(record, epoch=epoch), fields=copy.deepcopy(self.fields))

    def make_virtual_input(self, base, control_source, virtual_id):
        """A binding must explicitly supply a complete legal unsolved input."""
        raise ValueError('This native binding has no qualified missing-input proposal.')

    def estimated_unsupported_fields(self):
        return {}

    def _estimate_reference(self, record, values):
        if record.get('source_kind', 'observed') != 'estimated':
            return values
        differences, masks, coefficients = [], [], []
        for donor in record['donors']:
            refs, valid = self.observe_at((donor['left'], donor['right']), values['coordinates'])
            differences.append(refs[1] - refs[0]); masks.append(valid[0] & valid[1])
            coefficients.append(float(donor['coefficient']))
        delta, supported = apply_donor_weights(differences, masks, coefficients)
        values['common_mask'] &= supported
        values['masses'] = np.where(values['common_mask'], values['masses'], 0.)
        values['target_difference'] = delta
        values['absolute_masks'][1] = False
        values['absolute_masses'][1] = 0.
        values['references'][1] = 0.  # No virtual absolute target is supplied.
        return values


class ThermalSupportedResponseBinding(_SupportedBinding):
    def __init__(self, provider, deck):
        super().__init__(provider, deck)
        scales = provider.model.field_std.detach().cpu().reshape(-1)[:5].double().numpy()
        names = ('flow/u', 'flow/v', 'flow/p', 'flow/omega', 'temperature/fluid')
        weights = [provider.native_weights[name] for name in names]
        units = ('native velocity units', 'native velocity units', 'native pressure units',
                 'native vorticity units', 'native temperature units')
        self.fields = _fields(names, units, scales, weights)
        self.additional_factual_fields = _fields(
            ('temperature/material', 'temperature/surface', 'q_proxy'),
            ('native temperature units', 'native temperature units', 'native flux-proxy units'),
            (float(provider.model.internal_temperature_std[0]), float(provider.model.interface_target_std[0]),
             float(provider.model.interface_target_std[1])),
            (provider.native_weights['temperature/material'], provider.native_weights['temperature/surface'],
             provider.native_weights['q_proxy']))

    def identity_payload(self):
        return dict(super().identity_payload(), additional_factual_fields=self.additional_factual_fields,
                    member_correspondence='same original modules and local points/angles within a factual assembly',
                    estimated_member_fields='unavailable: no original member correspondence between independent donor layouts')

    def estimated_unsupported_fields(self):
        return {field['name']: 'Independent donor layouts have no original member/local-point or member/angle correspondence.'
                for field in self.additional_factual_fields}

    def example(self, model, record, epoch):
        result = super().example(model, record, epoch)
        if record.get('source_kind', 'observed') == 'estimated':
            return result
        observations = []
        for column, field in enumerate(self.fields):
            observations.append(dict(field, predictions=result['predictions'][..., column],
                **{key: result[key][..., column] for key in
                   ('references', 'absolute_masks', 'absolute_masses', 'common_mask', 'masses')}))
        members, counts = self._member_observations(model, record, epoch=epoch)
        observations.extend(members)
        for key, value in counts.items():
            result['work_counts'][key] += value
        result['observations'] = observations
        return result

    def reference_snapshot(self, record, *, epoch):
        result = super().reference_snapshot(record, epoch=epoch)
        if record.get('source_kind', 'observed') == 'observed':
            members, _ = self._member_observations(self.provider.model, record, epoch=epoch, reference_only=True)
            result['member_observations'] = members
        return result

    def _member_observations(self, model, record, *, epoch, reference_only=False):
        """Reuse native material/port source arrays and their linear extraction.

        Membership is verified before source rows are joined. Assignment
        between different layouts never supplies this correspondence.
        """
        from channelthermal.training.observation_response import (
            _individual_blocks, _coordinates, ThermalObservationBinding)
        from .observation_blocks import (LinearExtraction, ObservationBlock,
            union_observation_dependencies, extract_observations)
        from .observation_response_task import execute_observation_dependencies
        pair = (str(record['left']), str(record['right']))
        relocation = record.get('action_family') == 'fixed_load_relocation'
        if relocation:
            from channelthermal.training.thermal_field_response import translated_member_rows
            if record != self.factual.get(record.get('id')):
                raise ValueError('Use only registered fixed-load relocation pairs.')
        elif self.inputs[pair[0]]['assembly_id'] != self.inputs[pair[1]]['assembly_id']:
            return [], {}
        selected_blocks = []
        with h5py.File(self.provider.data_path, 'r') as h5:
            groups = [h5['cases'][key] for key in pair]
            configs = [json.loads(group['case_config_json'][()]) for group in groups]
            shared = ('module_present', 'module_internal_mask')
            for name in (shared if relocation else ('module_centers', *shared)):
                if not np.array_equal(np.asarray(groups[0][name]), np.asarray(groups[1][name])):
                    raise ValueError('Factual member observations require exact original geometry and local-row correspondence.')
            blocks = _individual_blocks(groups, configs, pair, _coordinates(groups[0]), model,
                                         self.provider.native_weights, self.provider.outside_temperature_weight)
        for block in blocks[:2]:  # Material, then the two native surface components.
            size = len(block.receiver_ids) // 2
            if size * 2 != len(block.receiver_ids):
                raise ValueError('Native same-layout member populations have unequal lengths.')
            coordinates = np.asarray(block.coordinates)
            if relocation:
                right = translated_member_rows(block, record)
            elif (not np.array_equal(coordinates[:size], coordinates[size:]) or
                    [item[1] for item in block.member_ids[:size]] != [item[1] for item in block.member_ids[size:]]):
                raise ValueError('Original member IDs and physical observation positions do not align.')
            else:
                right = np.arange(size, 2 * size)
            refs = np.stack((np.asarray(block.references)[0, :size], np.asarray(block.references)[1, right]))
            valid = np.stack((np.asarray(block.absolute_mask)[0, :size], np.asarray(block.absolute_mask)[1, right]))
            measures = np.stack((np.asarray(block.absolute_measures)[0, :size],
                                 np.asarray(block.absolute_measures)[1, right])).astype(np.float64)
            common = valid[0] & valid[1]
            full_common = measures.mean(0) * common
            own_total = (measures * valid).sum(1)
            common_total = full_common.sum(0)
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), *map(int, pair),
                                                                 101 if block.name == 'material_temperatures' else 102]))
            count = min(size, self.sample_count)
            chosen = rng.choice(size, count, replace=False)
            factor = size / count
            own_mass = np.divide(factor * measures[:, chosen] * valid[:, chosen], own_total[:, None],
                out=np.zeros_like(measures[:, chosen]), where=own_total[:, None] > 0)
            pair_mass = np.divide(factor * full_common[chosen], common_total[None],
                out=np.zeros_like(full_common[chosen]), where=common_total[None] > 0)
            extractions = []
            for side, extraction in enumerate(block.extractions):
                indices = np.asarray(extraction.observation_indices)
                lookup = np.full(size * 2, -1, dtype=np.int64)
                lookup[right[chosen] if side else chosen] = np.arange(count)
                keep = (lookup[indices] >= 0) & (np.asarray(extraction.coefficients) != 0)
                dependencies, inverse = np.unique(np.asarray(extraction.dependency_indices)[keep], return_inverse=True)
                extractions.append(LinearExtraction(tuple(extraction.dependencies[int(index)] for index in dependencies),
                    inverse, lookup[indices[keep]], np.asarray(extraction.component_indices)[keep],
                    np.asarray(extraction.output_indices)[keep], np.asarray(extraction.coefficients)[keep]))
            selected_blocks.append(ObservationBlock(name=block.name, components=block.components, scene_ids=pair,
                partition='train', frame=block.frame, time=block.time,
                receiver_ids=tuple(block.receiver_ids[int(index)].split(':', 1)[1] for index in chosen),
                coordinates=coordinates[chosen], references=refs[:, chosen], absolute_mask=valid[:, chosen],
                pair_mask=common[chosen], edge_mask=common[chosen].copy(), absolute_measures=own_mass,
                pair_measures=pair_mass, extractions=tuple(extractions), correspondence='member_attached',
                coordinate_transport=('parent frame via persistent heater displacement' if relocation else
                                      'identity: same original module centres, radius and local points/angles'),
                member_ids=tuple(record['left_member_ids'][block.member_ids[i][1]] if relocation
                                 else block.member_ids[i][1] for i in chosen)))
        if not reference_only:
            union = union_observation_dependencies(selected_blocks)
            physical, work = execute_observation_dependencies(ThermalObservationBinding(self.provider, self.provider.recipe),
                                                              model, pair, union)
        observations = []
        for index, block in enumerate(selected_blocks):
            if not reference_only:
                predicted = torch.stack([extract_observations(block, side, physical, union.mappings[index][side])
                                         for side in range(2)], dim=1)
            for column, component in enumerate(block.components):
                field = next(row for row in self.additional_factual_fields if row['name'] == component.name or
                    (row['name'], component.name) in (('temperature/material', 'material_temperature'),
                        ('temperature/surface', 'surface_temperature'), ('q_proxy', 'normal_flux_proxy')))
                observation = dict(field,
                    references=np.asarray(block.references)[..., column],
                    absolute_masks=np.asarray(block.absolute_mask)[..., column],
                    absolute_masses=np.asarray(block.absolute_measures)[..., column],
                    common_mask=np.asarray(block.pair_mask)[..., column], masses=np.asarray(block.pair_measures)[..., column])
                if reference_only:
                    observation.update(coordinates=np.asarray(block.coordinates), member_ids=block.member_ids,
                                       receiver_ids=block.receiver_ids)
                else:
                    observation['predictions'] = predicted[..., column]
                observations.append(observation)
        if reference_only:
            return observations, {}
        counts = dict(scene_preparations=int(work['scene_preparations']), neural_queries=int(work['neural_queries']),
            interpolation_terms=int(union.requested_terms),
            absolute_positions=sum(int(np.asarray(block.absolute_mask).any(-1).sum()) for block in selected_blocks),
            common_positions=sum(int(np.asarray(block.pair_mask).any(-1).sum()) for block in selected_blocks))
        return observations, counts

    def make_virtual_input(self, base, control_source, virtual_id):
        virtual = copy.deepcopy(base)
        values = list(control_source['numeric_controls'])
        virtual.update(id=virtual_id, native_key=None, source_partition='unobserved_virtual_input',
                       numeric_controls=values, action_value=control_source['action_value'])
        virtual['input_provenance']['flow']['re'] = control_source['action_value']
        virtual['material_parameters']['re'] = control_source['action_value']
        virtual['material_parameters']['nu'] = values[1]
        return virtual

    def observation_identity(self):
        return dict(frame='original physical channel coordinates', units='native length units',
            query='symmetric original saved receiver lists; uniform without replacement per list',
            absolute_support='each endpoint own fluid-corner and finite-field validity at supplied positions',
            change_support='common valid physical positions; all nonzero interpolation corners fluid',
            measure='original physical receiver weights; fixed full valid-population denominator per source list',
            sample_per_source_list=self.sample_count,
            factual_member_support='original member/local-point and member/angle observations with exact IDs and coordinates',
            estimator_support='intersection with every positively weighted donor at identical physical coordinates')

    def observe_at(self, case_ids, coordinates):
        from channelthermal.native_observations import native_cell_center_stencil
        references, masks = [], []
        with h5py.File(self.provider.data_path, 'r') as h5:
            for key in map(str, case_ids):
                group = h5['cases'][key]
                config = self.inputs[key]['input_provenance']
                field = torch.as_tensor(np.asarray(group['steady_field']))
                ny, nx, _ = field.shape
                lengths = torch.tensor([[config['domain']['lx'], config['domain']['ly']]], dtype=torch.float64)
                stencil = native_cell_center_stencil(torch.as_tensor(coordinates, dtype=torch.float64)[None], lengths,
                                                     nx=nx, ny=ny)
                indices, weights = stencil.indices[0], stencil.weights[0]
                required = weights != 0
                fluid = ~torch.as_tensor(np.asarray(group['module_mask']), dtype=torch.bool).reshape(-1)
                corner = field[..., :5].reshape(-1, 5)[indices]
                geometry = stencil.valid[0] & (fluid[indices] | ~required).all(-1)
                valid = geometry[:, None] & (torch.isfinite(corner) | ~required[..., None]).all(1)
                values = (torch.where(torch.isfinite(corner), corner, torch.zeros_like(corner)).double() * weights[..., None]).sum(1)
                references.append(values.numpy()); masks.append(valid.numpy())
        return np.stack(references), np.stack(masks)

    def reference_example(self, record, *, epoch):
        first = str(record['left'])
        second = str(record.get('right_source', record['right']))
        ids = (first, second)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), int(first), int(second)]))
        selected = []
        with h5py.File(self.provider.data_path, 'r') as h5:
            if any(not np.array_equal(np.asarray(h5['cases'][first][axis]), np.asarray(h5['cases'][second][axis]))
                   for axis in ('x_grid', 'y_grid')):
                raise ValueError('Thermal common-position observations require the same original physical coordinates.')
            for key in ids:
                group = h5['cases'][key]
                points = np.asarray(group['sampled_points'])[:, :2].astype(np.float64)
                weights = (np.asarray(group['sampled_point_weights']).astype(np.float64) if 'sampled_point_weights' in group
                           else np.ones(len(points), dtype=np.float64))
                if np.any(weights < 0) or not np.isfinite(weights).all():
                    raise ValueError('Original Thermal receiver weights must be nonnegative and finite.')
                refs, valid = self.observe_at(ids, points)
                # Draw from every native receiver row, preserving duplicated
                # physical positions and own/common denominators separately.
                own_total = np.sum(weights[None, :, None] * valid, axis=1)
                common = valid[0] & valid[1]
                common_total = np.sum(weights[:, None] * common, axis=0)
                count = min(self.sample_count, len(points))
                indices = rng.choice(len(points), size=count, replace=False)
                factor = .5 * len(points) / count
                absolute_mass = np.divide(factor * weights[indices][None, :, None] * valid[:, indices],
                    own_total[:, None], out=np.zeros((2, count, 5)), where=own_total[:, None] > 0)
                mass = np.divide(factor * weights[indices, None] * common[indices], common_total[None],
                    out=np.zeros((count, 5)), where=common_total[None] > 0)
                selected.append((points[indices], refs[:, indices], valid[:, indices], absolute_mass,
                                 common[indices], mass))
        values = dict(coordinates=np.concatenate([x[0] for x in selected]),
            references=np.concatenate([x[1] for x in selected], axis=1),
            absolute_masks=np.concatenate([x[2] for x in selected], axis=1),
            absolute_masses=np.concatenate([x[3] for x in selected], axis=1),
            common_mask=np.concatenate([x[4] for x in selected]),
            masses=np.concatenate([x[5] for x in selected]))
        return self._estimate_reference(record, values)

    def predict(self, model, record, values):
        from channelthermal.training.thermal_family_objective import _stack_family_batches
        ids = (str(record['left']), str(record.get('right_source', record['right'])))
        unique_ids = tuple(dict.fromkeys(ids))
        cases = self.provider._load_native_cases(unique_ids)
        batches = [self.provider._native_case_batch(cases, [unique_ids.index(key)], split='train') for key in ids]
        xy = torch.as_tensor(values['coordinates'], device=batches[0].receivers.fluid_xy.device,
                             dtype=batches[0].receivers.fluid_xy.dtype)[None]
        batches = [replace(batch, receivers=replace(batch.receivers, fluid_xy=xy, local_query_points=None))
                   for batch in batches]
        if record.get('source_kind') == 'estimated':
            structure = dict(batches[1].scene_inputs.structure)
            override = record['prescribed_override']
            # Copy declared control values from real TRAIN input metadata.
            # No source law or analytical field correction enters a label.
            structure['re'] = torch.full_like(structure['re'], float(override['flow.re']))
            material = structure['material_params'].clone()
            material[..., 0] = float(override['material_parameters.nu'])
            structure['material_params'] = material
            batches[1] = replace(batches[1], scene_inputs=replace(batches[1].scene_inputs, structure=structure))
        batch = _stack_family_batches(batches)
        prepared = model.prepare_native(batch.scene_inputs.structure, batch.receivers.fluid_xy,
            physical_heat=batch.receivers.heat, local_query_points=None, ntheta=batch.receivers.ntheta,
            scene_key=(record['id'], 'supported_response'), field_only=True)
        full, restricted, _ = model.core.decode_paired(prepared.organization, prepared.query_batch)
        predictions = torch.stack([model._extract_native_roles(prepared, view.joint_fields[..., 3:4],
            view.joint_fields[..., :3])['pred_field'] for view in (full, restricted)])
        estimated = record.get('source_kind') == 'estimated'
        counts = dict(examples=1, factual_states=1 if estimated else 2, virtual_states=int(estimated),
            absolute_positions=int(values['absolute_masks'].any(-1).sum()),
            common_positions=int(values['common_mask'].any(-1).sum()), scene_preparations=2,
            neural_queries=int(prepared.union.unique_counts.sum()),
            interpolation_terms=int((prepared.stencils['fluid'].weights != 0).sum()),
            donor_field_reads=2 * len(record.get('donors', ())))
        return predictions, counts


class WindSupportedResponseBinding(_SupportedBinding):
    def __init__(self, provider, deck):
        super().__init__(provider, deck)
        normalizer = provider.adapter.normalizer
        scales = np.asarray(normalizer.safe_std, dtype=np.float64) * float(normalizer.u_ref_mps)
        self.fields = _fields(('Ux', 'Uy', 'Uz'), ('m/s',) * 3, scales, (1 / 3,) * 3)
        if self.deck.get('factual_pair_support') == _WIND_WHOLE_LAYOUT_FAMILY:
            self.structural_families = (_WIND_WHOLE_LAYOUT_FAMILY,)

    def observation_identity(self):
        identity = dict(frame='saved wind-relative downstream/crosswind/vertical', units='m',
            query='symmetric native-centre populations inside both represented centre boxes',
            absolute_support='own finite fields on this declared common centre-box observation domain',
            change_support='same supplied relative-frame positions, separately interpolated in each source',
            measure='physical cell-centre quadrature divided by fixed valid population total, separately per channel',
            sample_per_source_list=self.sample_count,
            interpretation='direction-category response; no Earth-fixed transformation or isolated turbine displacement')
        if self.deck.get('factual_pair_support') == _WIND_WHOLE_LAYOUT_FAMILY:
            identity.update(whole_layout_support='same direction category, different original layouts, common centre-box positions',
                whole_layout_changed_inputs='original turbine positions, turbine count when different, saved support bounds when different',
                interpretation='measured operating-category and whole-layout changes; no Earth-fixed transformation or isolated turbine displacement')
        return identity

    def observe_at(self, case_ids, coordinates):
        from windfarm.training.field_response import _native_stencils
        references = []
        for key in case_ids:
            run = self.provider.view.volume.run(int(key))
            positions = np.asarray(coordinates, dtype=np.float64)
            within = np.ones(len(positions), dtype=bool)
            for dimension, axis in enumerate('xyz'):
                values = np.asarray(getattr(run, f'{axis}_m'))
                within &= (positions[:, dimension] >= values[0]) & (positions[:, dimension] <= values[-1])
            reference = np.full((len(positions), 3), np.nan, dtype=np.float64)
            if within.any():
                reference[within] = _native_stencils(run, positions[within])[2]
            references.append(reference)
        refs = np.stack(references)
        return refs, np.isfinite(refs)

    def reference_example(self, record, *, epoch):
        from windfarm.training.observation_response import _common_positions
        ids = (str(record['left']), str(record['right']))
        runs = [self.provider.view.volume.run(int(key)) for key in ids]
        left, right = [self.inputs[key] for key in ids]
        if record.get('action_family') == _WIND_WHOLE_LAYOUT_FAMILY:
            if (self.deck.get('factual_pair_support') != _WIND_WHOLE_LAYOUT_FAMILY
                    or _wind_whole_layout_support(left, right) is None):
                raise ValueError('Measured Wind whole-layout examples require opt-in, compatible different layouts and one direction category.')
        elif left['assembly_id'] != right['assembly_id'] or left['action_value'] == right['action_value']:
            raise ValueError('New Wind operating examples require one real layout and two original direction categories.')
        selected = []
        population_size = int(self.deck.get('population_size', 1024))
        for side in range(2):
            seed = np.random.SeedSequence([self.seed, *map(int, ids), side])
            coordinates, weights = _common_positions(runs[side], runs[1 - side], population_size, seed)
            refs, valid = self.observe_at(ids, coordinates)
            common = valid[0] & valid[1]
            totals = np.sum(weights[:, None] * common, axis=0)
            own_totals = np.sum(weights[None, :, None] * valid, axis=1)
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(epoch), *map(int, ids), side]))
            count = min(self.sample_count, len(coordinates))
            indices = rng.choice(len(coordinates), count, replace=False)
            factor = .5 * len(coordinates) / count
            mass = np.divide(factor * weights[indices, None] * common[indices], totals[None],
                             out=np.zeros((count, 3)), where=totals[None] > 0)
            absolute_mass = np.divide(factor * weights[indices][None, :, None] * valid[:, indices],
                own_totals[:, None], out=np.zeros((2, count, 3)), where=own_totals[:, None] > 0)
            selected.append((coordinates[indices], refs[:, indices], valid[:, indices], absolute_mass,
                             common[indices], mass))
        return dict(coordinates=np.concatenate([x[0] for x in selected]),
            references=np.concatenate([x[1] for x in selected], axis=1),
            absolute_masks=np.concatenate([x[2] for x in selected], axis=1),
            absolute_masses=np.concatenate([x[3] for x in selected], axis=1),
            common_mask=np.concatenate([x[4] for x in selected]), masses=np.concatenate([x[5] for x in selected]))

    def predict(self, model, record, values, *, paired=False):
        """Materialize only the requested native view on the full-only factual path.

        A paired replay uses the original execution with the same physical
        observations. Historical objectives always consume both views.
        """
        from windfarm.training.field_response import _native_stencil_map, _native_stencils
        from windfarm.training.observation_response import WindObservationBinding, _FRAME, _TIME
        from .observation_blocks import QueryDependency
        binding = WindObservationBinding(self.provider)
        full_only = not paired and getattr(self, 'native_views', None) == (0,)
        rows, terms, queries = [], 0, 0
        for key in (record['left'], record['right']):
            run = self.provider.view.volume.run(int(key))
            if full_only:
                # reference_example has already interpolated both targets.
                indices, coefficients = _native_stencil_map(run, values['coordinates'])
            else:
                indices, coefficients, _ = _native_stencils(run, values['coordinates'])
            active = coefficients != 0.
            unique, inverse = np.unique(indices[active], return_inverse=True)
            nx, ny, _ = run.shape_nxyz
            iz, remainder = np.divmod(unique, nx * ny); iy, ix = np.divmod(remainder, nx)
            diameter = float(self.provider.view.diameter_m)
            coordinates = np.stack((run.x_m[ix], run.y_m[iy], run.z_m[iz]), axis=1).astype(np.float64) / diameter
            dependencies = tuple(QueryDependency(str(key), _FRAME, _TIME, int(native), tuple(map(float, xyz)))
                                 for native, xyz in zip(unique, coordinates))
            scene, query, _, _ = binding.field_request(model, key, dependencies)
            organization = model.core.prepare(scene)
            if full_only:
                outputs = (model.core.decode(organization, query, intervention={'read_mode': 'full'}),)
            else:
                outputs = model.core.decode_paired(organization, query)[:2]
            views = []
            for output in outputs:
                physical, _, _ = model.transforms.physical_velocity(output.joint_fields, query.coordinates)
                weights = torch.as_tensor(coefficients[active], dtype=torch.float64, device=physical.device)
                gather = torch.as_tensor(inverse, dtype=torch.long, device=physical.device)
                destination = torch.as_tensor(np.nonzero(active)[0], dtype=torch.long, device=physical.device)
                extracted = torch.zeros((len(values['coordinates']), 3), dtype=torch.float64, device=physical.device)
                views.append(extracted.index_add(0, destination, physical[0, gather].double() * weights[:, None]))
            rows.append(torch.stack(views)); terms += int(active.sum()); queries += len(unique)
        predictions = torch.stack(rows, dim=1)
        counts = dict(examples=1, factual_states=2, virtual_states=0,
            absolute_positions=int(values['absolute_masks'].any(-1).sum()),
            common_positions=int(values['common_mask'].any(-1).sum()), scene_preparations=2,
            neural_queries=queries, interpolation_terms=terms, donor_field_reads=0)
        return predictions, counts


def build_supported_response_binding(provider, deck):
    """Bind a saved ID deck to its unchanged public native provider."""
    if isinstance(deck, (str, Path)):
        deck = json.loads(Path(deck).read_text())
    if deck.get('schema') != 'supported_response_deck_v1':
        raise ValueError('Unsupported response exposure deck schema.')
    kind = deck.get('binding')
    if kind == 'thermal_native_physical_fields':
        binding = ThermalSupportedResponseBinding(provider, deck)
        actual = set(map(str, provider.training_case_ids))
    elif kind == 'wind_native_saved_relative_velocity':
        binding = WindSupportedResponseBinding(provider, deck)
        actual = set(map(str, provider.train_rows))
    else:
        raise ValueError('No existing native observation binding was declared.')
    if not set(binding.inputs) <= actual:
        raise ValueError('Exposure deck contains sources outside actual native TRAIN membership.')
    return binding


def build_train_deck(provider, *, sample_count=128, seed=19, factual_pair_support='operating',
                     eligible_case_ids=None):
    """Discover real alternatives using inputs only, before reading labels."""
    if hasattr(provider, 'training_case_ids'):
        inputs = thermal_input_records(provider.data_path, provider.training_case_ids)
        kind = 'thermal_native_physical_fields'
    elif hasattr(provider, 'train_rows'):
        if factual_pair_support in ('measured_whole_layout', 'auto'):
            inputs = wind_input_records(provider.view, provider.train_rows, source_partition='train')
        else:
            inputs = wind_input_records(provider.view, provider.train_rows)
        kind = 'wind_native_saved_relative_velocity'
    else:
        raise ValueError('Provider has no existing native TRAIN input binding.')
    if factual_pair_support not in ('operating', 'measured_whole_layout', 'auto'):
        raise ValueError('Unknown factual pair support for the native TRAIN deck.')
    if kind != 'wind_native_saved_relative_velocity' and factual_pair_support != 'operating':
        raise ValueError('Whole-layout support requires its declared native Wind input binding.')
    eligible = inputs
    if eligible_case_ids is not None:
        ids = tuple(map(str, eligible_case_ids))
        if not ids or len(set(ids)) != len(ids) or not set(ids).issubset(inputs):
            raise ValueError('Pair eligibility must identify unique native TRAIN inputs.')
        eligible = {key: inputs[key] for key in ids}
    pairs, repeats = discover_operating_pairs(eligible)
    deck = dict(schema='supported_response_deck_v1', binding=kind, seed=int(seed), sample_count=int(sample_count),
                population_size=1024, inputs=inputs, factual_examples=pairs, repeated_input_examples=repeats,
                estimated_examples=[], source_partitions=['train'],
                limitations=['No member-attached comparison across independent layouts.',
                             'Finite operating changes do not supply a local Jacobian or a structural intervention.'])
    if factual_pair_support in ('measured_whole_layout', 'auto'):
        deck['factual_examples'].extend(wind_whole_layout_pairs(eligible))
        deck['factual_pair_support'] = _WIND_WHOLE_LAYOUT_FAMILY
        deck['requested_factual_pair_support'] = factual_pair_support
        deck['limitations'].append('Whole-layout differences can also change turbine count and saved support; they do not isolate individual turbine edits.')
    return deck
