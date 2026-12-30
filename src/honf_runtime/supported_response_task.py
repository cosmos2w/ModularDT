"""Optional supported-response supervision on an unchanged native provider."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from types import MethodType

import numpy as np

from .supported_response_objective import COMPONENTS, METHOD_COMPONENTS, supported_response_losses


SCHEMA = 'supported_response_training_v1'
CALIBRATION_SCHEMA = 'supported_response_calibration_v1'
PREFIX = 'supported_response/'


def semantic_json_digest(value):
    """Hash scientific JSON content, retaining all explicitly ordered lists."""
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def _json_record(path, expected_hash=None):
    path = Path(path).expanduser().resolve(strict=True)
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError('A supported-response artifact must contain a JSON object.')
    digest = semantic_json_digest(value)
    if expected_hash is not None and expected_hash != digest:
        raise ValueError(f'Supported-response scientific content digest differs: {path}')
    return value, digest


class SupportedResponseSampler:
    """Shuffle independent groups; draw one alternative uniformly within a group.

    Its private generator and complete shuffle/cursor state are checkpointed.
    Constructing or advancing it never consumes a native or global RNG draw.
    """
    def __init__(self, examples, *, seed, state=None):
        self.groups = defaultdict(list)
        for example in examples:
            self.groups[str(example['group_id'])].append(str(example['id']))
        self.groups = {key: tuple(sorted(values)) for key, values in sorted(self.groups.items())}
        if not self.groups or any(len(values) != len(set(values)) for values in self.groups.values()):
            raise ValueError('The exposure deck requires unique examples and independent source groups.')
        self.rng = np.random.default_rng(seed)
        self.groups_digest = semantic_json_digest(self.groups)
        self.order, self.cursor, self.draws = [], 0, 0
        if state is not None:
            if (state.get('schema') != 'supported_response_group_sampler_v2'
                    or state.get('groups_digest') != self.groups_digest):
                raise ValueError('The saved auxiliary source groups differ from the exposure deck.')
            self.rng.bit_generator.state = copy.deepcopy(state['rng'])
            self.order, self.cursor, self.draws = list(state['order']), int(state['cursor']), int(state['draws'])
            if (set(self.order) not in (set(), set(self.groups)) or len(self.order) != len(set(self.order))
                    or not 0 <= self.cursor <= len(self.order) or self.draws < 0):
                raise ValueError('Saved auxiliary shuffle/cursor state is malformed.')

    def draw(self, count):
        result = []
        for _ in range(count):
            if self.cursor == len(self.order):
                self.order = [str(value) for value in self.rng.permutation(tuple(self.groups))]
                self.cursor = 0
            group = self.order[self.cursor]
            self.cursor += 1
            result.append(self._draw_alternative(group))
            self.draws += 1
        return tuple(result)

    def _draw_alternative(self, group):
        examples = self.groups[group]
        return examples[int(self.rng.integers(len(examples)))]

    def state_dict(self):
        return {'schema': 'supported_response_group_sampler_v2', 'groups_digest': self.groups_digest,
                'rng': copy.deepcopy(self.rng.bit_generator.state), 'order': list(self.order),
                'cursor': self.cursor, 'draws': self.draws}


class CyclingAlternativeSampler(SupportedResponseSampler):
    """Exhaust a shuffled set of children per parent before repeating any child."""

    def __init__(self, examples, *, seed, state=None):
        super().__init__(examples, seed=seed, state=state)
        self.remaining = {group: [] for group in self.groups}
        if state is not None:
            remaining = state.get('remaining_children', {})
            if set(remaining) != set(self.groups):
                raise ValueError('Missing saved child permutations.')
            for group, children in remaining.items():
                if len(children) != len(set(children)) or not set(children) <= set(self.groups[group]):
                    raise ValueError('Invalid saved child permutation.')
            self.remaining = copy.deepcopy(remaining)

    def _draw_alternative(self, group):
        if not self.remaining[group]:
            self.remaining[group] = self.rng.permutation(self.groups[group]).tolist()
        return self.remaining[group].pop()

    def state_dict(self):
        return {**super().state_dict(), 'remaining_children': copy.deepcopy(self.remaining)}


def _validate_calibration(record, *, digest, epoch):
    if (not isinstance(record, Mapping) or record.get('schema') != CALIBRATION_SCHEMA
            or record.get('deck_sha256') != digest or record.get('epoch') != epoch):
        raise ValueError('Shared TRAIN calibration must match the exact exposure deck and calibration age.')
    coefficients = record.get('coefficients_by_method', {})
    if set(coefficients) != set(METHOD_COMPONENTS):
        raise ValueError('Shared calibration must declare every supported-response method.')
    for method, values in coefficients.items():
        if set(values) != set(COMPONENTS) or any(not math.isfinite(float(x)) or float(x) < 0 for x in values.values()):
            raise ValueError(f'Malformed supported-response coefficients for {method}.')
        if float(values['absolute']) <= 0:
            raise ValueError('Every exposure-matched method needs its positive absolute-observation coefficient.')
    return copy.deepcopy(dict(record))


def attach_supported_response(model, provider, recipe, *, binding=None):
    """Add named losses while preserving native state, draws and loss order."""
    import torch
    from .unified_training import LossTerm, SamplingKey
    from .gradient_diagnostics import gradient_diagnostics

    spec = copy.deepcopy(recipe['supported_response'])
    if spec.get('schema', SCHEMA) != SCHEMA or spec.get('method') not in METHOD_COMPONENTS:
        raise ValueError('Unknown supported-response training schema or method.')
    method = spec['method']
    if 'deck' in spec:
        deck = copy.deepcopy(spec['deck'])
        digest = semantic_json_digest(deck)
        if spec.get('deck_sha256', digest) != digest:
            raise ValueError('Inline supported-response deck hash differs.')
    else:
        deck, digest = _json_record(spec['deck_path'], spec.get('deck_sha256'))
    examples = tuple(deck.get('exposure_examples', deck.get('examples', ())))
    if not examples:
        examples = (*deck.get('factual_examples', ()), *deck.get('estimated_examples', ()))
    examples = tuple(copy.deepcopy(dict(row)) for row in examples)
    if (not examples or any(not row.get('id') or not row.get('group_id') for row in examples)
            or len({str(row['id']) for row in examples}) != len(examples)):
        raise ValueError('The shared TRAIN exposure deck needs unique IDs and declared independent groups.')
    by_id = {str(row['id']): row for row in examples}
    if method == 'Cross_Fitted_Action_Contrasts' and not any(row.get('source_kind') == 'estimated' for row in examples):
        raise ValueError('Estimated-only fitting has no qualified estimated contrasts; close it as redundant.')
    seed = spec.get('auxiliary_seed', 19019)
    count = spec.get('draws_per_epoch', 12)
    start = spec.get('warm_start_epoch', 0)
    calibration_epoch = spec.get('calibration_epoch', start if start else 10)
    ramp_epochs = spec.get('ramp_epochs', 40)
    if (type(seed) is not int or seed < 0 or type(count) is not int or count < 1
            or type(start) is not int or start < 0 or type(calibration_epoch) is not int
            or calibration_epoch < start or type(ramp_epochs) is not int or ramp_epochs < 1):
        raise ValueError('Auxiliary seed, epochs, ramp and exposure count must be valid explicit integers.')
    if binding is None:
        from .supported_response_bindings import build_supported_response_binding
        binding = build_supported_response_binding(provider, deck)
    binding_identity = copy.deepcopy(binding.identity_payload())
    binding_work = tuple(binding.work_count_names())
    if len(set(binding_work)) != len(binding_work) or any(not isinstance(key, str) or not key for key in binding_work):
        raise ValueError('The observation binding must declare distinct scalar accounting names.')
    native_ids = tuple(binding.native_case_ids(examples))
    if not native_ids:
        raise ValueError('TRAIN gradient calibration needs at least one factual native state.')

    old_identity = provider.identity_payload
    old_state = getattr(provider, 'training_state_dict', lambda: {})
    old_load = getattr(provider, 'load_training_state_dict', lambda saved: None)
    old_begin = getattr(provider, 'begin_training_epoch', None)
    old_auxiliary = getattr(provider, 'auxiliary_update_terms', None)
    old_auxiliary_names = tuple(getattr(provider, 'auxiliary_loss_names', ()))
    old_columns = tuple(provider.training_history_columns())
    old_definitions = copy.deepcopy(getattr(provider, 'training_column_definitions', lambda: {})())
    old_metadata = provider.loss_metadata
    initial_sampler = SupportedResponseSampler(examples, seed=seed).state_dict()
    calibration = copy.deepcopy(spec.get('calibration'))
    calibration_digest = None if calibration is None else semantic_json_digest(calibration)
    if spec.get('calibration_path'):
        calibration, calibration_digest = _json_record(spec['calibration_path'], spec.get('calibration_sha256'))
    elif calibration is not None and spec.get('calibration_sha256', calibration_digest) != calibration_digest:
        raise ValueError('Inline supported-response calibration scientific content digest differs.')
    if calibration is not None:
        calibration = _validate_calibration(calibration, digest=digest, epoch=calibration_epoch)
    initial = {'schema': SCHEMA, 'deck_sha256': digest, 'calibration': calibration,
               'sampler': initial_sampler, 'pending_epoch': None, 'pending_examples': [],
               'presentations': 0, 'completed_examples_this_epoch': 0,
               'completed_source_groups': [],
               'inherited_prefix_calibration_completed': False}
    state = copy.deepcopy(initial)
    reducer_work = ('examples', 'fields', 'resolved_fields', 'near_zero_fields', 'positions',
                    'observed_examples', 'estimated_examples', *('eligible_' + name + '_groups' for name in COMPONENTS))
    work_names = ('draws', 'source_groups', 'ramp_sum', 'reliability_sum', 'presentation_seconds',
                  *('observation_' + name for name in reducer_work),
                  *('raw_' + name for name in COMPONENTS), *('coefficient_' + name for name in COMPONENTS),
                  *('binding_' + key for key in binding_work))
    new_names = tuple(PREFIX + name for name in COMPONENTS)
    if set(old_auxiliary_names) & set(new_names):
        raise ValueError('Supported-response supervision is already attached.')
    provider.auxiliary_loss_names = (*old_auxiliary_names, *new_names)
    provider.supported_response_binding = binding
    provider.supported_response_deck = deck

    def identity_payload(self):
        return {**old_identity(), 'supported_response': {
            'schema': SCHEMA, 'method': method, 'deck_sha256': digest,
            'auxiliary_seed': seed, 'draws_per_epoch': count, 'warm_start_epoch': start,
            'calibration_epoch': calibration_epoch, 'ramp_epochs': ramp_epochs,
            'calibration_sha256': calibration_digest,
            'absolute_gradient_ratio': float(spec.get('absolute_gradient_ratio', .25)),
            'response_gradient_ratio': float(spec.get('response_gradient_ratio', .10)),
            'recalibrate_inherited_at_prefix': bool(spec.get('recalibrate_inherited_at_prefix', False)),
            'binding': binding_identity, 'loss_order': list(new_names),
            'group_reduction': 'private shuffled independent groups, uniform alternative within each group',
            'native_draws': 'unchanged; auxiliary generator is separate'}}

    def training_state_dict(self):
        return {'native': old_state(), 'supported_response': copy.deepcopy(state)}

    def load_training_state_dict(self, saved):
        if not isinstance(saved, Mapping):
            raise ValueError('The provider training state must be a mapping.')
        if 'supported_response' not in saved:
            # Only an explicit scientific fork supplies a parent state here;
            # ordinary child resume is rejected by the engine identity checks
            # before it can use a parent without the new scientific identity.
            old_load(copy.deepcopy(saved))
            state.clear()
            state.update(copy.deepcopy(initial))
            return
        restored = copy.deepcopy(saved['supported_response'])
        if restored.get('schema') != SCHEMA or restored.get('deck_sha256') != digest:
            raise ValueError('Saved supported-response state has a different exposure deck.')
        SupportedResponseSampler(examples, seed=seed, state=restored['sampler'])
        if any(key not in by_id for key in restored.get('pending_examples', ())):
            raise ValueError('Saved auxiliary selection contains an unknown example.')
        if restored.get('calibration') is not None:
            restored['calibration'] = _validate_calibration(restored['calibration'], digest=digest, epoch=calibration_epoch)
        old_load(copy.deepcopy(saved['native']))
        state.clear()
        state.update(restored)

    def initialize_supported_response_state(self, native_state):
        return {'native': copy.deepcopy(native_state), 'supported_response': copy.deepcopy(initial)}

    def supported_response_draws(self, epoch, *, advance=False):
        if epoch <= calibration_epoch:
            return ()
        if state['pending_epoch'] == epoch:
            return tuple(state['pending_examples'])
        sampler = SupportedResponseSampler(examples, seed=seed, state=state['sampler'])
        chosen = sampler.draw(count)
        if advance:
            state.update(sampler=sampler.state_dict(), pending_epoch=epoch,
                         pending_examples=list(chosen), completed_examples_this_epoch=0, completed_source_groups=[])
        return chosen

    def observe(current_model, record, *, epoch, unweighted_reliability=False):
        if torch.device(provider.device).type == 'cuda':
            torch.cuda.synchronize(provider.device)
        started = time.perf_counter()
        result = dict(binding.example(current_model, record, epoch=epoch))
        result.setdefault('source_kind', record.get('source_kind', 'observed'))
        result.setdefault('group_id', record['group_id'])
        result.setdefault('reliability', record.get('reliability', 1.))
        if unweighted_reliability:
            result['reliability'] = 1.
        values, counts = supported_response_losses((result,))
        work = dict(result.get('work_counts', {}))
        extra = set(work) - set(binding_work)
        if extra:
            raise ValueError(f'Observation binding emitted undeclared accounting columns: {sorted(extra)}')
        if torch.device(provider.device).type == 'cuda':
            torch.cuda.synchronize(provider.device)
        output = {'presentation_seconds': time.perf_counter() - started,
                  **{'observation_' + key: value for key, value in counts.items()},
                  **{'binding_' + key: work.get(key, 0.) for key in binding_work}}
        return values, output

    def calibrate_supported_response(self, current_model):
        if state['calibration'] is not None:
            return copy.deepcopy(state['calibration'])
        selected_ids = deck.get('calibration_example_ids')
        if selected_ids is None:
            groups = sorted({str(row['group_id']) for row in examples})
            kinds = tuple(kind for kind in ('observed', 'estimated') if any(
                row.get('source_kind', 'observed') == kind for row in examples))
            amount = max(len(kinds), math.ceil(.1 * len(groups)))
            if amount > len(groups):
                raise ValueError('Observed and estimated calibration strata need distinct source groups.')
            rng = np.random.default_rng(seed + 1)
            selected_ids, chosen_groups = [], set()
            # Reserve one input-selected independent group for every available
            # information source, then fill the approximately ten-percent panel.
            for kind in reversed(kinds):
                eligible = [row for row in examples if row.get('source_kind', 'observed') == kind
                            and str(row['group_id']) not in chosen_groups]
                if not eligible:
                    raise ValueError('Both calibration strata require independent source groups.')
                row = eligible[int(rng.integers(len(eligible)))]
                selected_ids.append(str(row['id']))
                chosen_groups.add(str(row['group_id']))
            remaining = [group for group in groups if group not in chosen_groups]
            for group in rng.choice(remaining, amount - len(selected_ids), replace=False).tolist():
                candidates = [row for row in examples if str(row['group_id']) == group]
                selected_ids.append(str(candidates[int(rng.integers(len(candidates)))]['id']))
        if not selected_ids or any(str(key) not in by_id for key in selected_ids):
            raise ValueError('The TRAIN calibration panel contains unknown or no exposure examples.')
        selected = tuple(by_id[str(key)] for key in selected_ids)
        # Panels have one example per source group so correlations do not
        # increase a physical family's weight in coefficient calibration.
        if len({str(row['group_id']) for row in selected}) != len(selected):
            raise ValueError('The calibration panel must contain one example per independent source group.')
        available_kinds = {row.get('source_kind', 'observed') for row in examples}
        if {row.get('source_kind', 'observed') for row in selected} != available_kinds:
            raise ValueError('The shared calibration panel must cover observed and estimated strata when present.')
        keys = tuple(binding.native_case_ids(selected))
        base_snapshot = copy.deepcopy(old_state())
        training_samples = getattr(self, 'training_samples', None)
        native_arm = getattr(self, 'recipe', {}).get('training', {}).get('sampling_arm', current_model.architecture)
        key = SamplingKey(seed=self.seed, epoch=max(1, calibration_epoch), update_index=0,
            microbatch_index=0, stage='joint', arm=native_arm,
            sampling_version=self.sampling_version, dataset_id=self.sampling_dataset_id)

        def native():
            for case_id in keys:
                batch = self.make_batch((case_id,), key)
                prediction, extra = self.predict_native(current_model, batch.scene_inputs, batch.receivers,
                    current_model.architecture, 'joint', epoch=max(1, calibration_epoch))
                terms = self.loss_terms(prediction, batch.targets, 'joint', extra)
                denominators = self.loss_denominators([batch], phase='joint', arm=current_model.architecture)
                yield sum(term.numerator * float(term.weight) / float(denominators[name])
                          for name, term in terms.items()) / len(keys)

        def auxiliary(coefficients, *, unweighted=False):
            def pieces():
                for record in selected:
                    values, _ = observe(current_model, record, epoch=max(1, calibration_epoch),
                                        unweighted_reliability=unweighted)
                    yield sum(values[name] * weight for name, weight in coefficients.items()) / len(selected)
            return pieces

        started = time.perf_counter()
        try:
            diagnostic = gradient_diagnostics(current_model, {'native': native,
                **{name: auxiliary({name: 1.}, unweighted=True) for name in COMPONENTS}}, rng_device=self.device)
            norms = diagnostic['groups']['global']['norms']
            if not norms['native'] > 0 or not norms['absolute'] > 0:
                raise ValueError('TRAIN calibration needs nonzero native and observed absolute gradients.')
            absolute_ratio = float(spec.get('absolute_gradient_ratio', .25))
            response_ratio = float(spec.get('response_gradient_ratio', .10))
            if not all(math.isfinite(value) and value > 0 for value in (absolute_ratio, response_ratio)):
                raise ValueError('Prospective auxiliary gradient budgets must be positive and finite.')
            estimated_rows = [row for row in selected if row.get('source_kind') == 'estimated']
            mean_reliability = (sum(float(row.get('reliability', 1.)) for row in estimated_rows) / len(estimated_rows)
                                if estimated_rows else 0.)
            weighted_estimated_norm = 0.
            if estimated_rows:
                weighted = gradient_diagnostics(current_model,
                    {'estimated_difference': auxiliary({'estimated_difference': 1.})}, rng_device=self.device)
                weighted_estimated_norm = weighted['groups']['global']['norms']['estimated_difference']
            precision = max(torch.finfo(parameter.dtype).eps for parameter in current_model.parameters()
                            if parameter.requires_grad)
            gradient_floor = precision * norms['native']
            coefficients_by_method, composites = {}, {}
            for candidate, components in METHOD_COMPONENTS.items():
                coefficients = {name: 0. for name in COMPONENTS}
                coefficients['absolute'] = absolute_ratio * norms['native'] / norms['absolute']
                active = tuple(name for name in components if norms[name] > gradient_floor)
                if active:
                    quota = response_ratio / len(active)
                    for name in active:
                        coefficients[name] = quota * norms['native'] / norms[name]
                    if 'estimated_difference' in active:
                        # Reliability attenuates its allocation; it must never
                        # be canceled by division by a reliability-shrunken norm.
                        if weighted_estimated_norm <= gradient_floor or mean_reliability <= 0:
                            coefficients['estimated_difference'] = 0.
                        else:
                            maximum = quota * norms['native'] * mean_reliability
                            actual = coefficients['estimated_difference'] * weighted_estimated_norm
                            if actual > maximum:
                                coefficients['estimated_difference'] *= maximum / actual
                    response_coefficients = {name: coefficients[name] for name in active}
                    composite = gradient_diagnostics(current_model, {'response': auxiliary(response_coefficients)},
                                                     rng_device=self.device)
                    combined_norm = composite['groups']['global']['norms']['response']
                    allocated = quota * sum(mean_reliability if name == 'estimated_difference' else 1.
                                            for name in active if coefficients[name] > 0)
                    composites[candidate] = {**composite, 'component_gradient_quota': quota,
                        'allocated_response_gradient_ratio': allocated,
                        'unused_response_gradient_ratio': response_ratio - allocated,
                        'realized_response_to_native_gradient_ratio': combined_norm / norms['native']}
                coefficients_by_method[candidate] = coefficients
            record = {'schema': CALIBRATION_SCHEMA, 'epoch': calibration_epoch, 'deck_sha256': digest,
                'example_ids': list(map(str, selected_ids)), 'native_case_ids': list(keys),
                'gradient_diagnostics': diagnostic, 'composite_diagnostics': composites,
                'absolute_gradient_ratio': absolute_ratio, 'response_gradient_ratio': response_ratio,
                'estimated_group_mean_reliability': mean_reliability,
                'estimated_weighted_gradient_norm': weighted_estimated_norm,
                'gradient_precision_floor': gradient_floor,
                'precision_zero_components': [name for name in COMPONENTS if norms[name] <= gradient_floor],
                'coefficients_by_method': coefficients_by_method,
                'elapsed_seconds': time.perf_counter() - started,
                'scope': 'TRAIN only; no optimizer update; preserved native/provider/RNG/model state'}
            state['calibration'] = _validate_calibration(record, digest=digest, epoch=calibration_epoch)
        finally:
            old_load(base_snapshot)
            if training_samples is not None:
                self.training_samples = training_samples
        if spec.get('calibration_output_path'):
            from .unified_training import _atomic_json
            path = Path(spec['calibration_output_path']).expanduser()
            if path.exists() and json.loads(path.read_text()) != state['calibration']:
                raise ValueError('An existing shared TRAIN calibration record differs; preserve it.')
            _atomic_json(path, state['calibration'])
        return copy.deepcopy(state['calibration'])

    def begin_training_epoch(self, current_model, epoch):
        original = old_begin(current_model, epoch) if callable(old_begin) else None
        if epoch > calibration_epoch:
            if spec.get('recalibrate_inherited_at_prefix', False) and not state['inherited_prefix_calibration_completed']:
                calibrate_inherited = getattr(self, 'calibrate_common_prefix', None)
                if start or calibration_epoch != 10 or not callable(calibrate_inherited):
                    raise ValueError('Fresh inherited calibration needs the unchanged provider completed epoch-10 prefix.')
                calibrate_inherited(current_model, epoch=10)
                state['inherited_prefix_calibration_completed'] = True
            self.calibrate_supported_response(current_model)
            coefficients = state['calibration']['coefficients_by_method'][method]
            if METHOD_COMPONENTS[method] and not any(coefficients[name] > 0 for name in METHOD_COMPONENTS[method]):
                raise ValueError(f'{method} has no realized nonzero response contribution; close its fit as redundant.')
            self.supported_response_draws(epoch, advance=True)
        return original

    def auxiliary_update_terms(self, current_model, *, epoch, update_index, update_count):
        if callable(old_auxiliary):
            yield from old_auxiliary(current_model, epoch=epoch, update_index=update_index, update_count=update_count)
        if epoch <= calibration_epoch:
            return
        if state['pending_epoch'] != epoch or state['calibration'] is None:
            raise ValueError('Begin the auxiliary epoch and shared TRAIN calibration before fitting.')
        chosen = tuple(state['pending_examples'])
        ramp = min(1., (epoch - calibration_epoch) / ramp_epochs)
        coefficients = state['calibration']['coefficients_by_method'][method]
        for example_id, slot in zip(chosen, np.linspace(0, update_count - 1, len(chosen), dtype=int)):
            if int(slot) != update_index:
                continue
            record = by_id[example_id]
            values, work = observe(current_model, record, epoch=epoch)
            factor = ramp * update_count / len(chosen)
            terms = {PREFIX + name: LossTerm(values[name], 1., factor * float(coefficients[name])) for name in COMPONENTS}
            group = str(record['group_id'])
            new_group = group not in state['completed_source_groups']
            if new_group:
                state['completed_source_groups'].append(group)
            work.update(draws=1, source_groups=int(new_group), ramp_sum=ramp,
                        reliability_sum=float(record.get('reliability', 1.)),
                        **{'raw_' + name: float(values[name].detach()) for name in COMPONENTS},
                        **{'coefficient_' + name: float(coefficients[name]) for name in COMPONENTS})
            state['presentations'] += 1
            state['completed_examples_this_epoch'] += 1
            yield terms, {'supported_response_' + key: work.get(key, 0.) for key in work_names}

    def training_history_columns(self):
        return (*old_columns, *('train_losses.' + name for name in new_names),
                *('work_counts.supported_response_' + key for key in work_names))

    def training_column_definitions(self):
        result = copy.deepcopy(old_definitions)
        for key in work_names:
            if key.endswith('_seconds'):
                dtype, unit = 'float', 's'
            elif key.startswith(('raw_', 'coefficient_')) or key in ('ramp_sum', 'reliability_sum'):
                dtype, unit = 'float', '1'
            else:
                dtype, unit = 'float', 'count'
            result['work_counts.supported_response_' + key] = {
                'dtype': dtype, 'unit': unit,
                'meaning': 'Epoch sum across executed supported-response presentations of ' + key.replace('_', ' ')}
        result['work_counts.supported_response_source_groups']['meaning'] = 'Distinct independent source groups with an executed auxiliary presentation in this epoch'
        result['work_counts.supported_response_presentation_seconds']['meaning'] = 'Sum of synchronized auxiliary reference loading, scene preparation, prediction and loss-reduction seconds; backward is included in total training time'
        return result

    def loss_metadata(self):
        result = dict(old_metadata())
        for name in COMPONENTS:
            result[PREFIX + name] = {'panel': 'physics', 'label': 'supported response ' + name.replace('_', ' '),
                'unit': 'dimensionless angular error' if name == 'direction' else 'TRAIN-scaled observation error',
                'formula': 'declared physical integration, applicable-field weighted mean, equal independent groups',
                'weight': 'shared TRAIN gradient calibration; one auxiliary response budget; one linear ramp after calibration',
                'reduction': 'mean over all native optimizer updates; scheduled presentations normalized per epoch'}
        return result

    for function in (identity_payload, training_state_dict, load_training_state_dict,
                     initialize_supported_response_state, supported_response_draws,
                     calibrate_supported_response, begin_training_epoch, auxiliary_update_terms,
                     training_history_columns, training_column_definitions, loss_metadata):
        setattr(provider, function.__name__, MethodType(function, provider))
    return model, provider
