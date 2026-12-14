"""Wind common-position absolute and finite-change supervision.

The two scenes are existing same-direction TRAIN rows.  Native predictions are
not reused: each auxiliary scene executes the ordinary full member reader.
Only finite-population metadata is cached; no field arrays are copied to disk.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass
from itertools import product
import math
import sys
from types import MethodType

import numpy as np
import torch

from honf_runtime.gradient_diagnostics import gradient_diagnostics, preserved_state
from honf_runtime.observation_blocks import QueryDependency
from honf_runtime.state_response import (
    FieldResponsePair, ResponseObjectiveConfig, attach_field_response,
    field_response_difference_multiplier, field_response_losses, scheduled_native_pairs,
)
from honf_runtime.unified_training import LossTerm, SamplingKey

from .observation_response import WindObservationBinding, _FRAME, _TIME, _common_positions
from .relation_anchored_task import build_wind_relation_anchored_task


@dataclass(frozen=True)
class WindFieldPopulation:
    """Finite common positions and native interpolation stencils in FP64."""
    coordinates_m: np.ndarray
    mass: np.ndarray
    references: np.ndarray
    source_valid: np.ndarray
    indices: tuple[np.ndarray, np.ndarray]
    coefficients: tuple[np.ndarray, np.ndarray]

    @property
    def size(self):
        return len(self.coordinates_m)

    @property
    def nbytes(self):
        # getsizeof includes owned NumPy buffers and a conservative object overhead.
        arrays = (self.coordinates_m, self.mass, self.references, self.source_valid,
                  *self.indices, *self.coefficients)
        return sys.getsizeof(self) + sum(sys.getsizeof(value) for value in arrays)


def _native_stencil_map(run, positions_m):
    """Compute native indices and trilinear weights independently of field values."""
    axes = tuple(np.asarray(getattr(run, f'{axis}_m'), dtype=np.float64) for axis in 'xyz')
    low, high, fractions = [], [], []
    for dim, axis in enumerate(axes):
        q = np.asarray(positions_m[:, dim], dtype=np.float64)
        if len(axis) < 2 or np.any(np.diff(axis) <= 0) or np.any(q < axis[0]) or np.any(q > axis[-1]):
            raise ValueError('Wind interpolation must stay inside increasing native centre coordinates.')
        upper = np.searchsorted(axis, q, side='right').clip(1, len(axis) - 1)
        lower = upper - 1
        low.append(lower)
        high.append(upper)
        fractions.append((q - axis[lower]) / (axis[upper] - axis[lower]))
    nx, ny, _ = run.shape_nxyz
    indices, weights = [], []
    for corner in product((0, 1), repeat=3):
        ix, iy, iz = [np.where(corner[dim], high[dim], low[dim]) for dim in range(3)]
        indices.append((iz * ny + iy) * nx + ix)
        weights.append(np.prod(np.stack([fractions[dim] if corner[dim] else 1. - fractions[dim]
                                        for dim in range(3)]), axis=0))
    indices = np.stack(indices, axis=1).astype(np.int64, copy=False)
    weights = np.stack(weights, axis=1).astype(np.float64, copy=False)
    return indices, weights


def _native_stencils(run, positions_m):
    """Read the physical references on the same native interpolation map."""
    indices, weights = _native_stencil_map(run, positions_m)
    references = np.zeros((len(positions_m), 3), dtype=np.float64)
    for corner in range(8):
        active = weights[:, corner] != 0.
        references[active] += weights[active, corner, None] * np.asarray(
            run.U[indices[active, corner]], dtype=np.float64)
    return indices, weights, references


def _finite_coefficients(population, selected):
    """Horvitz--Thompson mass against the full finite population, per channel."""
    selected = np.asarray(selected, dtype=np.int64)
    if (selected.ndim != 1 or not len(selected) or len(np.unique(selected)) != len(selected)
            or np.any(selected < 0) or np.any(selected >= population.size)):
        raise ValueError('Selected Wind positions must be distinct valid finite-population indices.')
    mask = population.source_valid[0] & population.source_valid[1]
    full_mass = population.mass[:, None] * mask
    denominator = full_mass.sum(axis=0, dtype=np.float64)
    sampled = full_mass[selected]
    coefficients = np.divide(sampled, denominator, out=np.zeros_like(sampled), where=denominator > 0)
    coefficients *= population.size / len(selected)
    return mask[selected], coefficients


class WindFieldResponseObjective:
    """Bounded in-memory population metadata with fresh independent queries."""
    def __init__(self, provider, *, seed=0, population_size=4096, sample_count=128,
                 cache_bytes=2 * 1024**3):
        if type(population_size) is not int or not 1 <= population_size <= 4096:
            raise ValueError('Wind finite population must contain at most 4096 positions.')
        if type(sample_count) is not int or not 1 <= sample_count <= 128:
            raise ValueError('Wind finite objective samples at most 128 positions.')
        if type(cache_bytes) is not int or not 0 <= cache_bytes <= 2 * 1024**3:
            raise ValueError('Wind auxiliary RAM cache cannot exceed 2 GiB.')
        self.provider = provider
        self.binding = WindObservationBinding(provider, population_size=population_size)
        self.seed, self.sample_count, self.cache_bytes = int(seed), sample_count, cache_bytes
        self.scales = self.binding.scales
        self._cache = OrderedDict()
        self.cached_bytes = 0

    def population(self, pair):
        pair = tuple(map(str, pair))
        if pair in self._cache:
            self._cache.move_to_end(pair)
            return self._cache[pair]
        self.binding.validate_pair(pair)
        runs = tuple(self.provider.view.volume.run(int(row)) for row in pair)
        seed = np.random.SeedSequence([int(pair[0]), int(pair[1]), int(self.provider.seed)])
        coordinates, mass = _common_positions(*runs, self.binding.population_size, seed)
        coordinates = np.asarray(coordinates, dtype=np.float64)
        stencils = tuple(_native_stencils(run, coordinates) for run in runs)
        references = np.stack([item[2] for item in stencils])
        diameter = float(self.provider.view.diameter_m)
        value = WindFieldPopulation(coordinates, mass / diameter ** 3, references,
                                    np.isfinite(references), tuple(item[0] for item in stencils),
                                    tuple(item[1] for item in stencils))
        if value.nbytes <= self.cache_bytes:
            while self._cache and self.cached_bytes + value.nbytes > self.cache_bytes:
                _, evicted = self._cache.popitem(last=False)
                self.cached_bytes -= evicted.nbytes
            self._cache[pair] = value
            self.cached_bytes += value.nbytes
        return value

    def selected_indices(self, pair, epoch, population):
        if type(epoch) is not int or epoch < 1:
            raise ValueError('Wind field observations require a positive completed-epoch index.')
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, *map(int, pair)]))
        return rng.choice(population.size, size=min(self.sample_count, population.size), replace=False)

    def _predict_scene(self, model, row, population, selected, scene_index, *, prepared=None):
        indices = population.indices[scene_index][selected]
        coefficients = population.coefficients[scene_index][selected]
        active = coefficients != 0.
        unique, inverse = np.unique(indices[active], return_inverse=True)
        if not len(unique):
            raise ValueError('Wind interpolation has no active neural dependencies.')
        run = self.provider.view.volume.run(int(row))
        nx, ny, _ = run.shape_nxyz
        iz, remainder = np.divmod(unique, nx * ny)
        iy, ix = np.divmod(remainder, nx)
        diameter = float(self.provider.view.diameter_m)
        coordinates = np.stack((run.x_m[ix], run.y_m[iy], run.z_m[iz]), axis=1).astype(np.float64) / diameter
        dependencies = tuple(QueryDependency(str(row), _FRAME, _TIME, int(index), tuple(map(float, xyz)))
                             for index, xyz in zip(unique, coordinates))
        scene, query, _, _ = self.binding.field_request(
            model, row, dependencies, scene=prepared.scene if prepared is not None else None)
        organization = model.core.prepare(scene) if prepared is None else prepared
        output = model.core.decode(organization, query)
        physical, _, _ = model.transforms.physical_velocity(output.joint_fields, query.coordinates)
        # Promote before applying the saved FP64 coefficients; the gradient still
        # flows back to the FP32 neural predictions.
        weights = torch.as_tensor(coefficients[active], dtype=torch.float64, device=physical.device)
        gather = torch.as_tensor(inverse, dtype=torch.long, device=physical.device)
        destination = torch.as_tensor(np.nonzero(active)[0], dtype=torch.long, device=physical.device)
        terms = physical[0, gather].to(torch.float64) * weights[:, None]
        extracted = torch.zeros((len(selected), 3), dtype=torch.float64, device=physical.device)
        extracted = extracted.index_add(0, destination, terms)
        return extracted, len(unique), int(active.sum())

    def components(self, model, pair, *, epoch):
        pair = tuple(map(str, pair))
        population = self.population(pair)
        selected = self.selected_indices(pair, epoch, population)
        mask, mass = _finite_coefficients(population, selected)
        rows = [self._predict_scene(model, pair[scene], population, selected, scene)
                for scene in range(2)]
        predictions = torch.stack([row[0] for row in rows], dim=0).unsqueeze(0)
        observation = FieldResponsePair(predictions, population.references[:, selected], mask, mass)
        result = field_response_losses([observation], self.scales, np.full(3, 1. / 3.))
        counts = {'field_response_pairs': 1, 'field_response_positions': len(selected),
                  'field_response_scene_preparations': 2,
                  'field_response_neural_queries': sum(row[1] for row in rows),
                  'field_response_interpolation_terms': sum(row[2] for row in rows)}
        return {'absolute': result['absolute'], 'difference': result['difference']}, counts

    def evaluate_pair(self, model, pair):
        """Measure all finite common positions in bounded query chunks.

        Returned arrays are small, in-memory physical m/s evidence with the
        original per-scene validity retained. No training draws are changed.
        """
        pair = tuple(map(str, pair))
        population = self.population(pair)
        predictions = [[], []]
        query_count = term_count = 0
        with torch.no_grad():
            # A frozen native scene is independent of the observation chunk.
            # Reuse exactly the same preparation for all chunks of this pair.
            prepared = [model.core.prepare(model.make_scene(self.provider.view.run(int(row)))) for row in pair]
            for start in range(0, population.size, self.sample_count):
                selected = np.arange(start, min(start + self.sample_count, population.size))
                for scene in range(2):
                    extracted, queries, terms = self._predict_scene(
                        model, pair[scene], population, selected, scene, prepared=prepared[scene])
                    predictions[scene].append(extracted.detach().cpu().numpy())
                    query_count += queries
                    term_count += terms
        predicted = np.stack([np.concatenate(row, axis=0) for row in predictions])
        mask, mass = _finite_coefficients(population, np.arange(population.size))
        reference = population.references
        errors = np.where(mask[None], predicted - np.where(mask[None], reference, 0.), 0.)
        state_rmse = np.sqrt(np.sum(errors ** 2 * mass[None], axis=1))
        change_rmse = np.sqrt(np.sum((errors[1] - errors[0]) ** 2 * mass, axis=0))
        result = field_response_losses([FieldResponsePair(torch.as_tensor(predicted[None]), reference, mask, mass)],
                                       self.scales, np.full(3, 1. / 3.))
        return {'pair': pair, 'coordinates_m': population.coordinates_m.copy(),
                'predictions_mps': predicted, 'references_mps': reference.copy(),
                'source_valid': population.source_valid.copy(), 'shared_valid': mask,
                'normalized_mass': mass, 'state_rmse_mps': state_rmse,
                'change_rmse_mps': change_rmse, 'absolute_normalized': float(result['absolute']),
                'difference_normalized': float(result['difference']), 'positions': population.size,
                'neural_queries': query_count, 'interpolation_terms': term_count, 'scene_preparations': len(prepared),
                'inactive_channels': np.flatnonzero(~mask.any(axis=0)).tolist(),
                'frame': _FRAME, 'physical_reference': 'saved same-direction Wind velocity fields'}


def build_wind_field_response_task(recipe, *, device='cpu', resume_payload=None):
    """Attach the finite pair objective to the public Wind native provider."""
    del resume_payload  # TrainingEngine restores the checkpoint-bound state.
    spec = dict(recipe.get('wind_field_response', {}))
    variant = spec.get('variant')
    if variant not in ('field_only', 'field_response'):
        raise ValueError('Wind field-response variant must be field_only or field_response.')
    multiplier = field_response_difference_multiplier(spec.get('difference_contribution_multiplier', 1.))
    if variant == 'field_only' and 'difference_contribution_multiplier' in spec:
        raise ValueError('The native prefix has no difference contribution multiplier.')
    model, provider = build_wind_relation_anchored_task(recipe, device)
    if not hasattr(provider, 'evaluation_validation_rows'):
        raise ValueError('Wind field-response profiles require explicit TRAIN and validation evaluation panels.')
    seed = int(spec.get('pair_seed', 0))
    objective = WindFieldResponseObjective(provider, seed=seed)
    pairs = objective.binding.training_pairs()
    count = {72: 2, 420: 8}.get(len(provider.train_rows))
    if count is None or len(pairs) < count:
        raise ValueError('Wind field response requires the declared TRAIN72 or TRAIN420 pair schedule.')
    validation_pairs = tuple(tuple(map(str, pair)) for pair in spec.get('validation_pairs', ()))
    if not validation_pairs or any(not set(map(int, pair)) <= set(provider.evaluation_validation_rows)
                                   for pair in validation_pairs):
        raise ValueError('Declare compatible response pairs within the explicit validation panel.')
    for pair in validation_pairs:
        objective.binding.validate_pair(pair)
    if len(set(validation_pairs)) != len(validation_pairs):
        raise ValueError('Wind validation response pairs must be unique.')
    names = () if variant == 'field_only' else ('absolute', 'difference')
    provider.field_response_pairs = pairs
    provider.auxiliary_loss_names = tuple('field_response/' + name for name in names)
    provider.wind_field_response_objective = objective
    state = {'calibration': copy.deepcopy(spec.get('calibration'))}
    old_identity, old_state, old_load = provider.identity_payload, provider.training_state_dict, provider.load_training_state_dict
    old_columns, old_definitions, old_metadata = (provider.training_history_columns,
        provider.training_column_definitions, provider.loss_metadata)

    def identity_payload(self):
        return {**old_identity(), 'field_response': {'variant': variant, 'pairs': pairs, 'pair_seed': seed,
            'pairs_per_epoch': count, 'validation_pairs': validation_pairs,
            'difference_contribution_multiplier': multiplier if names else None,
            'population_size': 4096, 'sample_count': 128, 'auxiliary_cache_max_bytes': objective.cache_bytes,
            'scales_mps': objective.scales.tolist(), 'channel_weights': [1. / 3.] * 3,
            'observations': objective.binding.identity_payload(),
            'coefficient': '(N/k) * cell_volume * shared_valid / full_population_valid_mass',
            'reader': 'independent full organization-controlled reader for each scene'}}

    def training_state_dict(self):
        return {'native': old_state(), 'field_response': copy.deepcopy(state)}

    def load_training_state_dict(self, saved):
        old_load(saved['native'])
        state.clear()
        state.update(copy.deepcopy(saved['field_response']))

    def set_field_response_calibration(self, record):
        if not isinstance(record, dict) or record.get('epoch') != 10:
            raise ValueError('Wind response calibration requires a genuine completed epoch-10 record.')
        chosen = scheduled_native_pairs(pairs, 10, count, seed)
        if tuple(tuple(map(str, pair)) for pair in record.get('pairs', ())) != chosen:
            raise ValueError('Wind response calibration pair schedule differs from the common prefix.')
        if tuple(map(int, record.get('native_rows', ()))) != self.evaluation_train_rows:
            raise ValueError('Wind response calibration must use the declared TRAIN panel.')
        norms, coefficients = record.get('norms', {}), record.get('coefficients', {})
        for name, ratio in (('absolute', .25), ('difference', .10)):
            native, term = float(norms.get('native', 0)), float(norms.get(name, 0))
            actual = float(coefficients.get(name, 0))
            if not all(math.isfinite(x) and x > 0 for x in (native, term, actual)) or not math.isclose(
                    actual, ratio * native / term, rel_tol=1.e-10):
                raise ValueError(f'Wind {name} coefficient does not match its gradient calibration.')
        state['calibration'] = copy.deepcopy(record)

    def calibrate_common_prefix(self, current_model, *, epoch=10):
        if epoch != 10:
            raise ValueError('Wind field-response calibration requires the completed epoch-10 common state.')
        chosen = scheduled_native_pairs(pairs, epoch, count, seed)
        rows = tuple(self.evaluation_train_rows)
        key = SamplingKey(seed=self.seed, epoch=epoch, update_index=0, microbatch_index=0,
            stage='joint', arm='relation_anchored', sampling_version=self.sampling_version,
            dataset_id=self.sampling_dataset_id)
        def native():
            for row in rows:
                batch = self.make_batch((row,), key)
                prediction, extra = self.predict_native(current_model, batch.scene_inputs, batch.receivers,
                    current_model.architecture, 'joint', epoch=epoch)
                terms = self.loss_terms(prediction, batch.targets, 'joint', extra)
                denominators = self.loss_denominators([batch], phase='joint', arm=current_model.architecture)
                yield sum(term.numerator * float(term.weight) / float(denominators[name])
                          for name, term in terms.items()) / len(rows)
        def auxiliary(name):
            def pieces():
                for pair in chosen:
                    values, _ = objective.components(current_model, pair, epoch=epoch)
                    yield values[name] / len(chosen)
            return pieces
        old_samples = self.training_samples
        try:
            with preserved_state(current_model, device=self.device):
                current_model.train()
                diagnostic = gradient_diagnostics(current_model,
                    {'native': native, 'absolute': auxiliary('absolute'), 'difference': auxiliary('difference')},
                    require_nonzero=True, rng_device=self.device)
        finally:
            self.training_samples = old_samples
        norms = diagnostic['groups']['global']['norms']
        record = {'epoch': epoch, 'native_rows': list(rows), 'pairs': chosen, 'norms': norms,
                  'coefficients': {'absolute': .25 * norms['native'] / norms['absolute'],
                                   'difference': .10 * norms['native'] / norms['difference']}}
        self.set_field_response_calibration(record)
        return copy.deepcopy(record)

    def training_history_columns(self):
        columns = old_columns()
        if not names:
            return columns
        work = ('pairs', 'positions', 'scene_preparations', 'neural_queries', 'interpolation_terms', 'difference_raw')
        return (*columns, *(f'work_counts.field_response_{name}' for name in work))

    def training_column_definitions(self):
        result = dict(old_definitions())
        if names:
            for name in ('pairs', 'positions', 'scene_preparations', 'neural_queries', 'interpolation_terms', 'difference_raw'):
                result['work_counts.field_response_' + name] = {'dtype': 'float',
                    'unit': 'scaled squared error' if name == 'difference_raw' else 'count',
                    'meaning': ('Sum of raw field difference losses before calibration, ramp and multiplier'
                                if name == 'difference_raw' else 'Epoch sum of field response ' + name.replace('_', ' '))}
        return result

    def loss_metadata(self):
        result = dict(old_metadata())
        for name in names:
            result['field_response/' + name] = {'panel': 'physics', 'label': 'field response ' + name,
                'unit': 'scaled squared error', 'formula': 'shared-valid common positions with finite-population sampling correction',
                'weight': 'epoch-10 TRAIN gradient calibration and ramp' +
                          (f'; difference contribution multiplier {multiplier}' if name == 'difference' else '')}
        return result

    for method in (identity_payload, training_state_dict, load_training_state_dict, set_field_response_calibration,
                   calibrate_common_prefix, training_history_columns, training_column_definitions, loss_metadata):
        setattr(provider, method.__name__, MethodType(method, provider))
    if names:
        config = ResponseObjectiveConfig()
        attach_field_response(provider, pairs=pairs, count=count, seed=seed, component_names=names,
            components=objective.components,
            calibration=lambda: state['calibration']['coefficients'] if state['calibration'] else None,
            ramp=config.ramp, difference_contribution_multiplier=multiplier,
            difference_diagnostic_name='field_response_difference_raw')
        def validation_auxiliary_terms(self, current_model, *, epoch, arm):
            if arm != current_model.architecture:
                raise ValueError('Wind field-response validation requires its selected model.')
            factor = config.ramp(epoch)
            calibration = state['calibration']
            if factor and not calibration:
                raise ValueError('Wind field-response validation requires the shared TRAIN calibration.')
            values = [objective.components(current_model, pair, epoch=10)[0] for pair in validation_pairs]
            coefficients = calibration['coefficients'] if calibration else {}
            return {'field_response/' + name: LossTerm(sum(row[name] for row in values), len(values),
                    factor * float(coefficients.get(name, 0.)) * (multiplier if name == 'difference' else 1.))
                    for name in names}
        def validation_auxiliary_diagnostic_values(self, terms):
            term = terms['field_response/difference']
            return {'field_response_difference_raw': float(term.numerator.detach()) / term.denominator}
        provider.validation_auxiliary_terms = MethodType(validation_auxiliary_terms, provider)
        provider.validation_auxiliary_diagnostic_values = MethodType(validation_auxiliary_diagnostic_values, provider)
    return model, provider


def build_wind_factual_task(recipe, *, device='cpu', resume_payload=None):
    """Build the native Wind task without the historical response wrappers."""
    del resume_payload  # The training engine restores native provider state.
    if recipe.get('training_profile') != 'field_response' or not isinstance(recipe.get('factual_response'), dict):
        raise ValueError('The factual Wind task requires field_response and factual_response settings.')
    legacy = [name for name in ('supported_response', 'thermal_field_response', 'wind_field_response')
              if name in recipe]
    if legacy:
        raise ValueError(f'Remove historical response settings from the factual recipe: {legacy}')
    support = recipe.get('factual_pair_support', 'operating')
    if support not in ('operating', 'measured_whole_layout', 'auto'):
        raise ValueError('Unknown factual Wind pair support.')
    model, provider = build_wind_relation_anchored_task(copy.deepcopy(recipe), device)
    if not hasattr(provider, 'evaluation_validation_rows'):
        raise ValueError('The factual Wind task requires explicit TRAIN and validation evaluation panels.')

    def factual_binding(self, *, sample_count, seed):
        from honf_runtime.supported_response_bindings import (
            build_train_deck, WindSupportedResponseBinding, _fields,
        )

        binding = WindSupportedResponseBinding(self,
            build_train_deck(self, sample_count=sample_count, seed=seed, factual_pair_support=support))
        # A native volume role contributes .2 times its equal-channel mean.
        # Normalizer statistics define model coordinates, not this loss scale.
        binding.fields = _fields(('Ux', 'Uy', 'Uz'), ('m/s',) * 3,
                                 self.role_component_scales['volume'], (.2 / 3,) * 3)
        binding.native_views = (0,)
        binding.native_view_names = ('full',)
        previous = binding.identity_payload

        def binding_identity(current):
            # The canonical view indices stay fixed even when the executor
            # materializes only index zero for the native factual objective.
            return {**previous(), 'prediction_view_order': ['full', 'restricted'],
                'native_view_indices': list(current.native_views),
                'native_prediction_views': list(current.native_view_names),
                'native_view_reduction': 'full only, matching the native Wind loss',
                'field_scale_source': 'native role_component_scales.volume in m/s',
                'field_weight_source': 'native volume role weight .2 divided equally over three velocity channels'}

        binding.identity_payload = MethodType(binding_identity, binding)
        return binding

    provider.factual_binding = MethodType(factual_binding, provider)
    return model, provider
