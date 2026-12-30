"""Sparse common-position Thermal observations from the existing native H5.

Each side contributes half the measure. Denominators are computed over its
entire eligible receiver list before sampling, including duplicate rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import hashlib
import json
from types import MethodType

import h5py
import numpy as np
import torch

from ..native_observations import native_cell_center_stencil


@dataclass(frozen=True)
class ThermalFieldObservation:
    coordinates: torch.Tensor
    references: torch.Tensor
    mask: torch.Tensor
    masses: torch.Tensor
    eligible_counts: tuple[int, int]
    total_masses: torch.Tensor
    retained_weight_fractions: tuple[float, float]


def sample_thermal_field_observations(groups, lengths, *, seed, sample_per_side=128):
    """Sample the symmetric fixed-denominator measure without copying fields.

    ``groups`` are two H5-like scene groups on the same native grid. Validity
    requires all nonzero interpolation corners to be fluid in both scenes;
    reference finiteness is assessed separately for each channel.
    """
    if len(groups) != 2 or type(sample_per_side) is not int or sample_per_side < 1:
        raise ValueError('A pair and a positive per-side sample count are required.')
    fields = [torch.as_tensor(np.asarray(g['steady_field'])) for g in groups]
    if fields[0].shape != fields[1].shape or fields[0].ndim != 3 or fields[0].shape[-1] < 5:
        raise ValueError('Pair fields must share one [ny,nx,channel] physical grid.')
    ny, nx = fields[0].shape[:2]
    lengths = torch.as_tensor(lengths, dtype=torch.float64).reshape(1, 2)
    fluid = [~torch.as_tensor(np.asarray(g['module_mask']), dtype=torch.bool).reshape(-1) for g in groups]
    if any(mask.numel() != nx * ny for mask in fluid):
        raise ValueError('Native geometry masks must match the physical field grid.')
    flat = [field[..., :5].reshape(-1, 5) for field in fields]
    rng = np.random.default_rng(seed)
    selected = []
    counts = []
    totals = []
    retained = []
    for group in groups:
        rows = np.asarray(group['sampled_points'])
        if rows.ndim != 2 or rows.shape[1] < 2 or not len(rows):
            raise ValueError('Native sampled receiver rows are missing or malformed.')
        xy = torch.from_numpy(np.array(rows[:, :2], copy=True)).to(torch.float64)
        weights = torch.as_tensor(np.asarray(group['sampled_point_weights']) if 'sampled_point_weights' in group
                                  else np.ones(len(rows)), dtype=torch.float64)
        if weights.shape != (len(rows),) or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError('Native observation weights must be finite and nonnegative.')
        stencil = native_cell_center_stencil(xy[None], lengths, nx=nx, ny=ny)
        indices, coefficients = stencil.indices[0], stencil.weights[0]
        required = coefficients != 0
        geometry = stencil.valid[0]
        for mask in fluid:
            geometry = geometry & (mask[indices] | ~required).all(-1)
        eligible = torch.where(geometry)[0]
        count = len(eligible)
        if not count:
            raise ValueError('A source receiver list has no common physical fluid support.')
        if not bool(weights.sum() > 0):
            raise ValueError('A source receiver list must have positive total physical weight.')
        retained.append(float(weights[eligible].sum() / weights.sum()))
        valid = torch.ones((len(rows), 5), dtype=torch.bool)
        references = []
        for field in flat:
            corner = field[indices]
            valid &= (torch.isfinite(corner) | ~required[..., None]).all(1)
            safe = torch.where(torch.isfinite(corner), corner, torch.zeros_like(corner))
            references.append((safe * coefficients.to(safe)[..., None]).sum(1))
        valid &= geometry[:, None]
        total = (weights[:, None] * valid).sum(0)
        draw_count = min(sample_per_side, count)
        draw = eligible[torch.from_numpy(rng.choice(count, draw_count, replace=False))]
        selected.append((xy[draw], torch.stack([ref[draw] for ref in references]), valid[draw], weights[draw]))
        counts.append(count)
        totals.append(total)
    total_masses = torch.stack(totals)
    channel_available = (total_masses > 0).all(0)
    coordinates = torch.cat([part[0] for part in selected])
    references = torch.cat([part[1] for part in selected], dim=1)
    masks, masses = [], []
    for (xy, _, valid, weights), count, total in zip(selected, counts, totals):
        mask = valid & channel_available
        mass = .5 * (count / len(xy)) * weights[:, None] / total.clamp_min(torch.finfo(total.dtype).tiny)
        masks.append(mask)
        masses.append(torch.where(mask, mass, torch.zeros_like(mass)))
    return ThermalFieldObservation(coordinates, references, torch.cat(masks), torch.cat(masses),
                                   tuple(counts), total_masses, tuple(retained))


class ThermalFieldResponseObjective:
    """Prepare two scenes and decode both access views at shared positions."""
    def __init__(self, provider, *, seed):
        self.provider, self.seed = provider, int(seed)
        self.scales = provider.model.field_std.detach().reshape(-1)[:5].cpu().double()
        names = ('flow/u', 'flow/v', 'flow/p', 'flow/omega', 'temperature/fluid')
        self.weights = torch.tensor([provider.native_weights[name] for name in names], dtype=torch.float64)

    def components(self, model, pair, *, epoch):
        from honf_runtime.state_response import FieldResponsePair, field_response_losses
        from .thermal_family_objective import _stack_family_batches
        from .thermal_native_pair_task import describe_native_scene

        pair = tuple(map(str, pair))
        provider = self.provider
        if (len(pair) != 2 or len(set(pair)) != 2 or
                len({provider.case_split_by_id[x] for x in pair}) != 1 or
                not set(pair) <= (set(provider.training_case_ids) | set(provider.validation_case_ids))):
            raise ValueError('Field-response pair must lie within one selected TRAIN or validation panel.')
        split = provider.case_split_by_id[pair[0]]
        digest = hashlib.blake2b(f'{self.seed}:{epoch}:{pair[0]}:{pair[1]}'.encode(), digest_size=8).digest()
        with h5py.File(provider.data_path, 'r') as h5:
            groups = [h5['cases'][case_id] for case_id in pair]
            configs = [json.loads(group['case_config_json'][()]) for group in groups]
            descriptions = [describe_native_scene(case_id, split, config)
                            for case_id, config in zip(pair, configs)]
            if descriptions[0].compatibility_key != descriptions[1].compatibility_key:
                raise ValueError('Thermal field pair has incompatible prescribed physics or module count.')
            for axis in ('x_grid', 'y_grid'):
                if not np.array_equal(np.asarray(groups[0][axis]), np.asarray(groups[1][axis])):
                    raise ValueError('Thermal pair coordinates do not share a physical frame.')
            lengths = (configs[0]['domain']['lx'], configs[0]['domain']['ly'])
            if any((c['domain']['lx'], c['domain']['ly']) != lengths for c in configs):
                raise ValueError('Thermal pair domain lengths differ.')
            observation = sample_thermal_field_observations(groups, lengths,
                seed=int.from_bytes(digest, 'little'))
        cases = provider._load_native_cases(pair)
        batches = [provider._native_case_batch(cases, [i], split=split) for i in range(2)]
        xy = observation.coordinates.to(device=batches[0].receivers.fluid_xy.device,
                                        dtype=batches[0].receivers.fluid_xy.dtype)[None]
        batches = [replace(batch, receivers=replace(batch.receivers, fluid_xy=xy,
                                                     local_query_points=None)) for batch in batches]
        batch = _stack_family_batches(batches)
        prepared = model.prepare_native(batch.scene_inputs.structure, batch.receivers.fluid_xy,
            physical_heat=batch.receivers.heat, local_query_points=None, ntheta=batch.receivers.ntheta,
            scene_key=batch.scene_inputs.case_ids, field_only=True)
        full, restricted, work = model.core.decode_paired(prepared.organization, prepared.query_batch)
        predictions = torch.stack([model._extract_native_roles(prepared, view.joint_fields[..., 3:4],
                                     view.joint_fields[..., :3])['pred_field'] for view in (full, restricted)])
        response = FieldResponsePair(predictions, observation.references.to(predictions.device),
            observation.mask.to(predictions.device), observation.masses.to(predictions.device))
        losses = field_response_losses([response], self.scales, self.weights)
        counts = {f'field_response_shared_{k}': int(v) for k, v in work.items()}
        for view_name, view in (('full', full), ('restricted', restricted)):
            counts.update({f'field_response_{view_name}_{key}': int(value)
                           for key, value in view.work_counts.items()})
        counts.update(field_response_pairs=1, field_response_positions=int(len(xy[0]) * 2))
        counts.update(field_response_unique_core_cells=int(prepared.union.unique_counts.sum()),
                      field_response_curl_unique_cells=int(prepared.curl_stencil.unique_counts.sum()),
                      field_response_curl_stencil_entries=int(prepared.curl_stencil.gather_indices.numel()),
                      field_response_interpolation_corners=int((prepared.stencils['fluid'].weights != 0).sum()))
        counts.update(field_response_retained_weight_left=observation.retained_weight_fractions[0],
                      field_response_retained_weight_right=observation.retained_weight_fractions[1])
        for i, name in enumerate(('u', 'v', 'p', 'omega', 'temperature')):
            available = bool((observation.total_masses[:, i] > 0).all())
            counts[f'field_response_eligible_{name}'] = int(available)
            counts[f'field_response_effective_weight_{name}'] = float(self.weights[i]) if available else 0.
        beta = 1.0
        fitted = getattr(provider, 'field_response_weighting', None)
        if fitted is not None:
            from honf_runtime.state_response import input_pair_weight
            from .thermal_native_pair_task import describe_structure_control_pair
            description = describe_structure_control_pair(*pair, *configs)
            beta = input_pair_weight(description, fitted)
            counts['field_response_difference_unweighted'] = float(losses['difference'].detach())
            counts['field_response_difference_pair_weight'] = beta
        difference = losses['difference'] if beta == 1.0 else losses['difference'] * beta
        return {'absolute': losses['absolute'], 'difference': difference}, counts


def select_thermal_field_pairs(data_path, case_ids, *, case_split_by_id):
    """Choose input-local compatible edges from the actual declared membership."""
    from honf_runtime.state_response import select_degree_two_native_pairs
    from .thermal_native_pair_task import describe_native_scene, native_input_distance

    ids = tuple(map(str, case_ids))
    if len(set(ids)) != len(ids) or any(case_split_by_id.get(case_id) not in ('train', 'validation', 'val') for case_id in ids):
        raise ValueError('Pair graph requires unique actual TRAIN or validation IDs.')
    with h5py.File(data_path, 'r') as h5:
        groups = h5['cases']
        configs = {case_id: json.loads(groups[case_id]['case_config_json'][()]) for case_id in ids}
        scenes = [describe_native_scene(case_id, case_split_by_id[case_id], configs[case_id]) for case_id in ids]
        def eligible(left, right):
            first, second = groups[left.case_id], groups[right.case_id]
            if any(not np.array_equal(np.asarray(first[axis]), np.asarray(second[axis]))
                   for axis in ('x_grid', 'y_grid')):
                return False
            domain = configs[left.case_id]['domain']
            try:
                result = sample_thermal_field_observations((first, second), (domain['lx'], domain['ly']),
                                                            seed=0, sample_per_side=1)
            except ValueError:
                return False
            return bool(((result.total_masses > 0).all(0)).any())
        return select_degree_two_native_pairs(scenes, native_input_distance, eligible)


def build_thermal_field_response_task(recipe, *, device='cpu', resume_payload=None):
    """Bind field supervision without changing the ordinary native case order."""
    import copy
    from honf_runtime.state_response import (ResponseObjectiveConfig, attach_field_response,
                                             field_response_difference_multiplier,
                                             scheduled_native_pairs, fit_input_pair_weights)
    from honf_runtime.unified_training import LossTerm, SamplingKey
    from .thermal_native_pair_task import build_thermal_native_pair_task
    from honf_runtime.gradient_diagnostics import gradient_diagnostics, preserved_state

    spec = recipe.get('thermal_field_response', {})
    variant = spec.get('variant')
    if variant not in ('field_only', 'field_anchors', 'field_response'):
        raise ValueError('Unknown Thermal field-response variant.')
    explicit_multiplier = 'difference_contribution_multiplier' in spec
    if explicit_multiplier and variant != 'field_response':
        raise ValueError('A difference contribution multiplier requires the field_response variant.')
    multiplier = field_response_difference_multiplier(spec.get('difference_contribution_multiplier', 1.))
    base = copy.deepcopy(recipe)
    base['training_profile'] = 'native_pair'
    base['thermal_native_pair'] = {'variant': 'field_only', 'prediction_batching': 'paired'}
    model, provider = build_thermal_native_pair_task(base, device=device, resume_payload=resume_payload,
                                                     _field_response_base=True)
    pairs = tuple(tuple(map(str, pair)) for pair in spec.get('pairs', ()))
    if not pairs:
        _, pairs, _ = select_thermal_field_pairs(provider.data_path, provider.training_case_ids,
                                                  case_split_by_id=provider.case_split_by_id)
    population = len(provider.training_case_ids)
    count = {150: 3, 600: 12}.get(population)
    allowed = set(map(str, provider.training_case_ids))
    if count is None or len(pairs) < count or any(len(p) != 2 or p[0] >= p[1] or not set(p) <= allowed for p in pairs):
        raise ValueError('Declare enough distinct ordered pairs from the actual TRAIN membership.')
    if len(set(pairs)) != len(pairs):
        raise ValueError('Field-response pairs must be unique.')
    provider.field_response_pairs = pairs
    amplitude = spec.get('difference_weight_amplitude')
    if amplitude is not None:
        if variant != 'field_response':
            raise ValueError('Difference weighting requires the field_response variant.')
        from .thermal_native_pair_task import describe_structure_control_pair
        with h5py.File(provider.data_path, 'r') as h5:
            configs = {case_id: json.loads(h5['cases'][case_id]['case_config_json'][()])
                       for pair in pairs for case_id in pair}
            cells = {}
            for pair in pairs:
                group = h5['cases'][pair[0]]
                spacing = [np.min(np.diff(np.unique(np.asarray(group[axis], dtype=np.float64))))
                           for axis in ('x_grid', 'y_grid')]
                cells[pair] = float(max(spacing))
        descriptions = [describe_structure_control_pair(*pair, *(configs[case_id] for case_id in pair),
                                                        source_cell_size=cells[pair])
                        for pair in pairs]
        provider.field_response_weighting = fit_input_pair_weights(descriptions, amplitude)
    else:
        provider.field_response_weighting = None
    seed = int(spec.get('pair_seed', 0))
    objective = ThermalFieldResponseObjective(provider, seed=seed)
    names = (() if variant == 'field_only' else ('absolute',) if variant == 'field_anchors'
             else ('absolute', 'difference'))
    provider.auxiliary_loss_names = tuple('field_response/' + name for name in names)
    old_columns = provider.training_history_columns
    def history_columns(self):
        native_columns = tuple(column for column in old_columns()
                               if not column.startswith('work_counts.native_pair_'))
        work = tuple('work_counts.field_response_' + name for name in (
            'pairs', 'positions', 'unique_core_cells', 'curl_unique_cells', 'curl_stencil_entries',
            'interpolation_corners', 'retained_weight_left', 'retained_weight_right',
            *('eligible_' + channel for channel in ('u', 'v', 'p', 'omega', 'temperature')),
            *('effective_weight_' + channel for channel in ('u', 'v', 'p', 'omega', 'temperature'))))
        if provider.field_response_weighting is not None:
            work += ('work_counts.field_response_difference_unweighted',
                     'work_counts.field_response_difference_pair_weight')
        if explicit_multiplier:
            work += ('work_counts.field_response_difference_raw',)
        core = tuple(f'work_counts.field_response_{view}_{key}'
                     for view in ('shared', 'full', 'restricted') for key in model.core._ANCHOR_COUNT_KEYS)
        return (*native_columns, *work, *core)
    provider.training_history_columns = MethodType(history_columns, provider)
    old_column_definitions = getattr(provider, 'training_column_definitions', lambda: {})
    def training_column_definitions(self):
        columns = self.training_history_columns()
        result = {name: definition for name, definition in old_column_definitions().items() if name in columns}
        for column in columns:
            if not column.startswith('work_counts.field_response_'):
                continue
            name = column.removeprefix('work_counts.field_response_')
            fractional = name.startswith(('retained_weight_', 'effective_weight_', 'difference_'))
            if name.startswith('retained_weight_'):
                meaning = 'Sum across executed pairs of the fraction of the source receiver-list weight on common fluid support'
            elif name.startswith('effective_weight_'):
                meaning = 'Sum across executed pairs of the native channel weight when both receiver lists have valid channel mass'
            elif name.startswith('eligible_'):
                meaning = 'Number of executed pairs with valid channel mass on both source receiver lists'
            elif name == 'difference_unweighted':
                meaning = 'Sum of unweighted field difference losses across executed pairs'
            elif name == 'difference_pair_weight':
                meaning = 'Sum of TRAIN-fitted difference-only pair weights across executed pairs'
            elif name == 'difference_raw':
                meaning = ('Sum across executed pairs of field-difference losses after any pair weighting, '
                           'before calibration, ramp and difference contribution multiplier')
            else:
                meaning = 'Sum across executed field-response pairs of ' + name.replace('_', ' ')
            result[column] = {'dtype': 'float' if fractional else 'int',
                              'unit': ('scaled squared error' if name == 'difference_raw'
                                       else '1' if fractional else 'count'), 'meaning': meaning}
        return result
    provider.training_column_definitions = MethodType(training_column_definitions, provider)
    validation_pairs = tuple(tuple(map(str, pair)) for pair in spec.get('validation_pairs', ()))
    state = {'calibration': copy.deepcopy(spec.get('calibration'))}
    old_identity = provider.identity_payload
    def identity_payload(self):
        response_identity = {'variant': variant, 'pairs': pairs, 'pair_seed': seed,
                'validation_pairs': validation_pairs, 'sample_per_side': 128,
                'scales': objective.scales.tolist(), 'weights': objective.weights.tolist()}
        if self.field_response_weighting is not None:
            response_identity['difference_weighting'] = self.field_response_weighting
        if explicit_multiplier:
            response_identity['difference_contribution_multiplier'] = multiplier
        return {**old_identity(), 'field_response': response_identity}
    provider.identity_payload = MethodType(identity_payload, provider)
    old_state = getattr(provider, 'training_state_dict', lambda: {})
    old_load = getattr(provider, 'load_training_state_dict', lambda saved: None)
    def training_state_dict(self):
        return {'native': old_state(), 'field_response': copy.deepcopy(state)}
    def load_training_state_dict(self, saved):
        old_load(saved['native'])
        state.update(copy.deepcopy(saved['field_response']))
    provider.training_state_dict = MethodType(training_state_dict, provider)
    provider.load_training_state_dict = MethodType(load_training_state_dict, provider)
    def calibrate_common_prefix(self, current_model, *, epoch=10):
        if epoch != 10:
            raise ValueError('Field-response calibration requires the completed epoch-10 common state.')
        chosen = scheduled_native_pairs(pairs, epoch, count, seed)
        # A scene can occur in two scheduled edges. Its native-gradient
        # contribution is counted once, as in the declared calibration panel.
        case_ids = tuple(dict.fromkeys(case_id for pair in chosen for case_id in pair))
        key = SamplingKey(seed=self.seed, epoch=epoch, update_index=0, microbatch_index=0,
            stage='joint', arm=self.recipe.get('training', {}).get('sampling_arm', 'R13-3-Relative'),
            sampling_version=self.sampling_version, dataset_id=self.sampling_dataset_id)
        def native():
            for case_id in case_ids:
                batch = self.make_batch((case_id,), key)
                prediction, extra = self.predict_native(current_model, batch.scene_inputs, batch.receivers,
                    current_model.architecture, 'joint', epoch=epoch)
                terms = self.loss_terms(prediction, batch.targets, 'joint', extra)
                denominators = self.loss_denominators([batch], phase='joint', arm=current_model.architecture)
                yield sum(term.numerator * float(term.weight) / float(denominators[name])
                          for name, term in terms.items()) / len(case_ids)
        def auxiliary(name):
            def pieces():
                for pair in chosen:
                    values, _ = objective.components(current_model, pair, epoch=epoch)
                    yield values[name] / len(chosen)
            return pieces
        training_samples = self.training_samples
        try:
            with preserved_state(current_model, device=self.device):
                current_model.train()
                diagnostic = gradient_diagnostics(current_model,
                    {'native': native, 'absolute': auxiliary('absolute'), 'difference': auxiliary('difference')},
                    require_nonzero=True, rng_device=self.device)
        finally:
            self.training_samples = training_samples
        norms = diagnostic['groups']['global']['norms']
        state['calibration'] = {'epoch': epoch, 'pairs': chosen, 'native_case_ids': case_ids, 'norms': norms,
            'coefficients': {'absolute': .25 * norms['native'] / norms['absolute'],
                             'difference': .10 * norms['native'] / norms['difference']}}
        return copy.deepcopy(state['calibration'])
    provider.calibrate_common_prefix = MethodType(calibrate_common_prefix, provider)
    old_metadata = provider.loss_metadata
    def loss_metadata(self):
        result = dict(old_metadata())
        for name in names:
            result['field_response/' + name] = {'panel': 'physics', 'label': 'field response ' + name,
                'unit': 'scaled squared error', 'formula': 'symmetric weighted common positions, equal views',
                'weight': 'epoch-10 TRAIN gradient calibration and linear ramp'}
            if name == 'difference' and self.field_response_weighting is not None:
                result['field_response/' + name]['formula'] += '; TRAIN-fitted pair-weighted difference'
            if name == 'difference' and explicit_multiplier:
                result['field_response/' + name]['weight'] += f'; difference contribution multiplier {multiplier}'
        return result
    provider.loss_metadata = MethodType(loss_metadata, provider)
    if names:
        config = ResponseObjectiveConfig()
        attach_field_response(provider, pairs=pairs, count=count, seed=seed, component_names=names,
            components=objective.components,
            calibration=lambda: (state['calibration']['coefficients'] if state['calibration'] else None),
            ramp=config.ramp, difference_contribution_multiplier=multiplier,
            difference_diagnostic_name=('field_response_difference_raw' if explicit_multiplier else None))
        if not validation_pairs or any(len(pair) != 2 or pair[0] >= pair[1] or
                                       not set(pair) <= set(map(str, provider.validation_case_ids))
                                       for pair in validation_pairs):
            raise ValueError('Declare fixed pairs within the selected validation panel.')
        def validation_auxiliary_terms(self, current_model, *, epoch, arm):
            if arm != current_model.architecture:
                raise ValueError('Field-response validation model differs from the selected arm.')
            ramp = config.ramp(epoch)
            calibration = state['calibration']
            if ramp and not calibration:
                raise ValueError('Field-response validation requires shared TRAIN calibration.')
            rows = [objective.components(current_model, pair, epoch=10)[0] for pair in validation_pairs]
            coefficients = calibration['coefficients'] if calibration else {}
            terms = {}
            for name in names:
                weight = ramp * float(coefficients.get(name, 0.))
                if name == 'difference' and multiplier != 1.:
                    weight *= multiplier
                terms['field_response/' + name] = LossTerm(sum(row[name] for row in rows), len(rows), weight)
            return terms
        provider.validation_auxiliary_terms = MethodType(validation_auxiliary_terms, provider)
        if explicit_multiplier:
            def validation_auxiliary_diagnostic_values(self, terms):
                difference = terms['field_response/difference']
                return {'field_response_difference_raw': float(difference.numerator.detach()) / difference.denominator}
            provider.validation_auxiliary_diagnostic_values = MethodType(validation_auxiliary_diagnostic_values, provider)
    return model, provider


def fixed_load_relocations(inputs, design):
    """Join explicitly measured parent-child relocations by persistent heater ID.

    A design contains every candidate family. Only pairs whose two scenes
    belong to this native TRAIN view can supply observations.
    """
    settings = design['settings']
    rows = {str(row['case_id']): row for row in design['cases']}
    if len(rows) != len(design['cases']):
        raise ValueError('Relocation case identities must be unique.')
    pairs = []
    for child_id, child in rows.items():
        parent_id = str(child['parent_id'])
        if parent_id == child_id or child_id not in inputs:
            continue
        if parent_id not in rows or parent_id not in inputs or str(rows[parent_id]['parent_id']) != parent_id:
            raise ValueError('Each local child needs its declared TRAIN parent in the same view.')
        parent = rows[parent_id]
        left, right = inputs[parent_id], inputs[child_id]
        for scene, declared in ((left, parent), (right, child)):
            source = scene['input_provenance']
            if (declared['split'] != 'train' or scene['source_partition'] != 'train'
                    or scene['assembly_id'] != declared['assembly_id']
                    or source['layout']['seed'] != declared['seed']
                    or not np.array_equal(scene['records'], declared['members'])):
                raise ValueError('A relocation scene differs from its declared TRAIN prescription.')
            for section in ('domain', 'thermal', 'flow', 'local_module'):
                expected = dict(settings[section])
                if section == 'flow':
                    expected['re'] = declared['reynolds']
                if (any(source[section].get(k) != value for k, value in expected.items())
                        or source[section] != left['input_provenance'][section]):
                    raise ValueError('Relocations must preserve the prescribed solver and physical settings.')
        if (parent['settings_id'] != child['settings_id'] or parent['seed'] != child['seed']
                or left['material_parameters'] != right['material_parameters']
                or left['numeric_controls'] != right['numeric_controls']
                or left['assembly_id'] == right['assembly_id']):
            raise ValueError('Relocations need distinct geometries with fixed settings and material.')
        original, moved = tuple(parent['member_ids']), tuple(child['member_ids'])
        if (len(set(original)) != len(original) or len(set(moved)) != len(moved)
                or len(original) != len(left['records']) or len(moved) != len(right['records'])
                or set(original) != set(moved)):
            raise ValueError('Relocations require one-to-one persistent member IDs.')
        order = [moved.index(key) for key in original]
        before, after = np.asarray(left['records']), np.asarray(right['records'])[order]
        delta = np.asarray(child['displacement'], dtype=np.float64)
        if (delta.shape != before[:, :2].shape or not np.isfinite(delta).all()
                or not np.any(delta) or not np.array_equal(before[:, 2], after[:, 2])
                or not np.allclose(after[:, :2] - before[:, :2], delta[order], rtol=0, atol=1.e-9)):
            raise ValueError('Fixed-load relocation displacement or heat power mismatch.')
        pairs.append(dict(id=f'relocation_{parent_id}_to_{child_id}', left=parent_id, right=child_id,
            source_kind='observed', group_id=f'relocation_parent_{parent_id}',
            action_family='fixed_load_relocation', left_member_ids=list(original), right_member_ids=list(moved),
            displacement=delta[order].tolist(), changed_inputs=['member_x', 'member_y'],
            held_inputs=['persistent member IDs', 'heat powers', 'flow', 'material', 'solver settings']))
    return pairs


def translated_member_rows(block, record):
    """Map child observations to the same persistent heater and local point or angle."""
    half = len(block.receiver_ids) // 2
    def identities(indices, members):
        return [(members[block.member_ids[i][1]], block.receiver_ids[i].rsplit('_', 1)[1])
                for i in indices]
    parent_keys = identities(range(half), record['left_member_ids'])
    child_keys = identities(range(half, 2 * half), record['right_member_ids'])
    lookup = {key: index for index, key in enumerate(child_keys, half)}
    if len(lookup) != half or set(parent_keys) != set(lookup):
        raise ValueError('Different persistent heater or local observation identities.')
    rows = np.array([lookup[key] for key in parent_keys], dtype=np.int64)
    shift = np.asarray(record['displacement'])[[item[1] for item in block.member_ids[:half]]]
    xy = np.asarray(block.coordinates, dtype=np.float64)
    # Local positions are built from FP32 centre and radius inputs in each scene.
    tolerance = 2 * np.finfo(np.float32).eps * max(1., np.abs(xy).max())
    if (not np.allclose(xy[rows] - shift, xy[:half], rtol=0., atol=tolerance)
            or not np.array_equal(block.absolute_measures[0, :half], block.absolute_measures[1, rows])):
        raise ValueError('Translated member positions or physical quadrature differ.')
    return rows


def factual_binding(self, *, sample_count, seed):
    from honf_runtime.supported_response_bindings import build_train_deck, ThermalSupportedResponseBinding
    from honf_runtime.supported_response_task import semantic_json_digest
    from pathlib import Path

    pinned_path = self.recipe.get('factual_pair_catalog')
    pinned = json.loads(Path(pinned_path).read_text()) if pinned_path else None
    eligible = pinned['train_case_ids'] if pinned else None
    deck = build_train_deck(self, sample_count=sample_count, seed=seed, eligible_case_ids=eligible)
    support = self.recipe.get('factual_pair_support', 'operating')
    extension = {}
    if support in ('measured_joint_layout_and_heat', 'auto'):
        from honf_runtime.supported_response_estimator import discover_joint_pairs

        inputs = {key: deck['inputs'][key] for key in eligible} if eligible else deck['inputs']
        joint = discover_joint_pairs(inputs, position_columns=('member_x', 'member_y'),
                                     load_columns=('member_heat_power',))
        if not joint and support != 'auto':
            raise ValueError('No compatible measured TRAIN layout-and-heat changes.')
        deck['factual_examples'].extend(joint)
        extension = dict(pair_support=support, joint_pairs=len(joint),
                         joint_support='common fluid only, fixed controls and member count',
                         pair_digest=semantic_json_digest(deck['factual_examples']))
    elif support != 'operating':
        raise ValueError(f'Unknown Thermal factual pair support: {support}')
    if pinned:
        if (pinned['pairs'] != deck['factual_examples']
                or pinned['excluded_repeats'] != deck['repeated_input_examples']):
            raise ValueError('The eligible TRAIN pair list changed from the declared factual observations.')
        deck['artifact_path'] = str(pinned_path)
        extension['pair_eligible_count'] = len(eligible)
    relocation = self.recipe.get('factual_relocation_catalog')
    if relocation:
        if not pinned:
            raise ValueError('Local acquisition requires a separate original TRAIN pair inventory.')
        pairs = fixed_load_relocations(deck['inputs'], json.loads(Path(relocation).read_text()))
        if any(pair[side] in eligible for pair in pairs for side in ('left', 'right')):
            raise ValueError('A local family cannot reuse an original TRAIN case.')
        deck['factual_examples'].extend(pairs)
        extension.update(relocation_catalog=str(relocation), local_pairs=len(pairs),
                         local_support='common world fluid and translated material and surface observations',
                         pair_digest=semantic_json_digest(deck['factual_examples']))
    binding = ThermalSupportedResponseBinding(self, deck)
    binding.structural_families = ('measured_joint_layout_and_load',)
    binding.local_families = ('fixed_load_relocation',)
    binding.native_views = (0, 1)
    binding.native_view_names = ('full', 'restricted')
    previous = binding.identity_payload

    def binding_identity(current):
        return {**previous(), **extension, 'prediction_view_order': ['full', 'restricted'],
            'native_view_indices': list(current.native_views),
            'native_prediction_views': list(current.native_view_names),
            'native_view_reduction': 'equal full/restricted mean, matching the native Thermal loss'}

    binding.identity_payload = MethodType(binding_identity, binding)
    return binding


def build_thermal_factual_task(recipe, *, device='cpu', resume_payload=None):
    """Build the native Thermal task and expose input-discovered factual pairs.

    This opt-in path does not construct the historical pair graph, calibration
    callbacks or response loss columns.  The shared factual trainer owns its
    objective; the case retains its original native sampling and physical
    observation extraction.
    """
    import copy
    from .r13_6_member_routing_task import _build_thermal_member_routing_task
    from .r13_8_anchored_task import (
        _VARIANTS, ARM_DETAIL, DETAIL_CORE_SCHEMA, DETAIL_CONFIG_SCHEMA, DETAIL_SOURCE_KIND,
    )
    from .thermal_joint_response_task import ThermalPairedFormalNativeTask
    from .thermal_native_pair_task import NATIVE_LOSS_ORDER

    if recipe.get('training_profile') != 'field_response' or not isinstance(recipe.get('factual_response'), dict):
        raise ValueError('The factual Thermal task requires field_response and factual_response settings.')
    legacy = [name for name in ('supported_response', 'thermal_field_response', 'wind_field_response')
              if name in recipe]
    if legacy:
        raise ValueError(f'Remove historical response settings from the factual recipe: {legacy}')
    clean = copy.deepcopy(recipe)
    # The maintained native constructor uses this profile only while binding
    # its original TRAIN normalization, membership and native port targets.
    clean['training_profile'] = 'state_response'
    clean['state_response'] = {'enabled': False}
    clean['thermal_joint_response'] = {'schema': 'thermal_joint_response_v1',
        'native_ports': {'angle_count': 64, 'outside_temperature_weight': .05}}
    arm = clean['member_routing'].get('arm', ARM_DETAIL)
    identity = (resume_payload or {}).get('experiment_identity', {}).get('provider_identity', {})
    model, provider = _build_thermal_member_routing_task(clean, arm=arm, device=device,
        task_type=ThermalPairedFormalNativeTask,
        variants={DETAIL_CORE_SCHEMA: {**_VARIANTS[DETAIL_CORE_SCHEMA], 'arm': arm}},
        section_schema=DETAIL_CONFIG_SCHEMA, source_kind=DETAIL_SOURCE_KIND,
        lineage='Thermal native factual response', required_address_mode=None,
        saved_adapter_state=identity.get('adapter_state'),
        saved_normalization_source=identity.get('source_binding', {}).get('normalization_source'))
    provider.configure_native()
    provider.recipe = copy.deepcopy(recipe)
    provider.native_weights = {name: provider.native_weights[name] for name in NATIVE_LOSS_ORDER}
    provider.training_output_policy = 'csv_v3'
    provider.auxiliary_loss_names = ()
    provider.sampling_audit = False
    evaluation = recipe.get('evaluation', {})
    provider.count_validation_visits = True
    # Preserve the canonical position used to seed each validation case's
    # receiver draws even when only nine of the 89 cases are materialized.
    if evaluation.get('validation_population') == 'canonical_VAL89':
        population = tuple(case_id for case_id, split in provider.case_split_by_id.items()
                           if split == 'test' and case_id != '0273')
        provider.validation_sampling_indices = {case_id: index for index, case_id in enumerate(population)}
    provider.validation_scope = ('complete_declared_validation_membership'
        if evaluation.get('validation_coverage') == 'full' else 'explicit_input_selected_validation'
        if evaluation.get('validation_case_ids') is not None else 'input_only_sample_of_declared_validation')

    def training_history_columns(self):
        names = (*NATIVE_LOSS_ORDER, 'port/outside_temperature')
        return (*(f'train_losses.{name}' for name in names), 'work_counts.gradient_norm')

    def training_column_definitions(self):
        return {'work_counts.gradient_norm': {'dtype': 'float', 'unit': '1',
            'meaning': 'Epoch sum of the native optimizer gradient norm before clipping'}}

    def validation_objective_predictions(self, current_model, batch, *, arm, epoch):
        mode = current_model.training
        try:
            current_model.train(True)
            return self.predict_native(current_model, batch.scene_inputs, batch.receivers,
                                       arm, 'joint', epoch=epoch)
        finally:
            current_model.train(mode)

    for method in (training_history_columns, training_column_definitions,
                   validation_objective_predictions, factual_binding):
        setattr(provider, method.__name__, MethodType(method, provider))
    return model, provider
