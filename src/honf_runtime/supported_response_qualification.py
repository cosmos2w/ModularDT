"""Bounded TRAIN-only grouped qualification of detached donor labels."""
from __future__ import annotations

from collections import defaultdict
import json
import time

import numpy as np

from .supported_response_estimator import (apply_donor_weights, fit_prescribed_scales,
    grouped_folds, physical_error_summary, solve_donor_estimate)


def _stratum(record):
    return json.dumps([record['action_family'], record.get('categorical_transition')], separators=(',', ':'))


def _score(rows, fields, key):
    by_group = defaultdict(list)
    scales = {field['name']: float(field['scale']) for field in fields}
    weights = {field['name']: float(field['weight']) for field in fields}
    for row in rows:
        available = [field for field in row.get(key, ()) if field['available']]
        if not available:
            continue
        denominator = sum(weights[field['name']] for field in available)
        value = sum(weights[field['name']] * (field['rmse'] / scales[field['name']]) ** 2
                    for field in available) / denominator
        by_group[row['group_id']].append(value)
    values = {key: float(np.mean(value)) for key, value in by_group.items()}
    return dict(mean=float(np.mean(list(values.values()))) if values else None,
                independent_groups=len(values), per_group=values)


def _request_evidence(binding, target, pairs, inputs, scales, exclusions, *, epoch=1):
    estimate = solve_donor_estimate(target, pairs, inputs, scales, excluded_groups=exclusions)
    record = dict(id=target['id'], group_id=target['group_id'], stratum=_stratum(target),
                  left=target['left'], right=target['right'], solver=estimate.as_dict(),
                  action_value_before=target['action_value_before'], action_value_after=target['action_value_after'])
    if not estimate.supported:
        return record
    observations = binding.reference_example(target, epoch=epoch)
    differences, valid = [], []
    for index in estimate.donor_indices:
        pair = pairs[index]
        references, masks = binding.observe_at((pair['left'], pair['right']), observations['coordinates'])
        differences.append(references[1] - references[0]); valid.append(masks[0] & masks[1])
    prediction, common = apply_donor_weights(differences, valid, estimate.coefficients)
    common &= observations['common_mask']
    truth = observations['references'][1] - observations['references'][0]
    nearest = np.asarray(differences)[0]
    for key, values in (('donor_error', prediction), ('zero_error', np.zeros_like(prediction)),
                        ('nearest_error', nearest)):
        record[key] = physical_error_summary(values, truth, common, observations['masses'], binding.fields)
    record['common_positions'] = int(common.any(-1).sum())
    record['all_target_positions'] = int(observations['common_mask'].any(-1).sum())
    record['retained_measure_by_field'] = np.where(common, observations['masses'], 0.).sum(0).tolist()
    record['donors'] = [dict(left=pairs[index]['left'], right=pairs[index]['right'],
                            group_id=pairs[index]['group_id'], coefficient=float(weight))
                       for index, weight in zip(estimate.donor_indices, estimate.coefficients)]
    return record


def _sample_groups(inputs, fraction, seed):
    groups = defaultdict(list)
    for key, value in inputs.items():
        groups[value['group_id']].append(key)
    ordered = sorted(groups)
    order = np.random.default_rng(seed).permutation(len(ordered))
    budget = max(1, round(len(inputs) * fraction))
    selected, count = [], 0
    for index in order:
        group = ordered[int(index)]
        if count and count + len(groups[group]) > budget:
            continue
        selected.append(group); count += len(groups[group])
        if count >= budget:
            break
    return selected, [key for group in selected for key in groups[group]]


def qualify_deck(binding, deck, *, fraction=.1, seed=19, progress=None):
    """Measure outer errors; reliability uses other held groups in the same panel.

    A single approximately 10% TRAIN panel owns every pseudo-target truth.
    Nested reliability never sees the outer fold or its relatives. Donors
    exclude both the outer fold and the inner target's whole fold. Defaults
    for locality, concentration and donor count are fixed before field reads.
    """
    if not 0 < fraction <= .11:
        raise ValueError('This diagnostic uses an approximately 10% TRAIN source panel.')
    started = time.perf_counter()
    inputs, pairs = deck['inputs'], deck['factual_examples']
    folds = grouped_folds(inputs, seed=seed)
    scales = fit_prescribed_scales(inputs)
    selected_groups, panel_ids = _sample_groups(inputs, fraction, seed)
    selected_set = set(selected_groups)
    targets = [pair for pair in pairs if pair['group_id'] in selected_set]
    fold_groups = {fold: {group for group, value in folds.items() if value == fold} for fold in range(5)}
    evidence, reliability = [], {}
    for outer in range(5):
        inner = []
        for target in targets:
            inner_fold = folds[target['group_id']]
            if inner_fold != outer:
                inner.append(_request_evidence(binding, target, pairs, inputs, scales,
                    fold_groups[outer] | fold_groups[inner_fold]))
        mapping = {}
        for stratum in sorted({_stratum(pair) for pair in pairs}):
            rows = [row for row in inner if row['stratum'] == stratum]
            estimated, zero, nearest = [_score(rows, binding.fields, key)
                                        for key in ('donor_error', 'zero_error', 'nearest_error')]
            good = estimated['independent_groups'] >= 2 and estimated['mean'] is not None and zero['mean'] is not None
            gain = (max(0., 1. - estimated['mean'] / zero['mean'])
                    if good and zero['mean'] > 0 else 0.)
            mapping[stratum] = dict(reliability=float(min(1., gain)), donor=estimated, zero=zero, nearest=nearest,
                calibration_target_groups=sorted({row['group_id'] for row in rows}),
                excluded_outer_groups=sorted(fold_groups[outer]),
                interpretation='bounded out-of-group improvement over zero; closest-donor comparison is reported separately')
        reliability[str(outer)] = mapping
        for target in targets:
            if folds[target['group_id']] != outer:
                continue
            row = _request_evidence(binding, target, pairs, inputs, scales, fold_groups[outer])
            row['fold'] = outer
            row['out_of_group_reliability'] = mapping[_stratum(target)]['reliability']
            evidence.append(row)
        if progress:
            progress(dict(completed_outer_fold=outer, completed_targets=len(evidence), seconds=time.perf_counter() - started))
    repeats = []
    for record in deck['repeated_input_examples']:
        if record['group_id'] not in selected_set:
            continue
        observations = binding.reference_example(record, epoch=1)
        truth = observations['references'][1] - observations['references'][0]
        repeats.append(dict(id=record['id'], group_id=record['group_id'],
            measured_repeat_change=physical_error_summary(np.zeros_like(truth), truth,
                observations['common_mask'], observations['masses'], binding.fields)))
    result = dict(schema='supported_response_qualification_v1', source_partition='train',
        source_rows=len(inputs), diagnostic_source_ids=panel_ids, diagnostic_group_ids=selected_groups,
        diagnostic_fraction=len(panel_ids) / len(inputs), eligible_factual_examples=len(pairs),
        scored_pseudo_requests=len(evidence), folds=folds, input_scales=scales,
        fixed_solver=dict(max_donors=8, locality_radius=2., action_radius=.75, concentration=.05,
                          continuous_control_guard='both endpoint controls and signed amplitude inside local donor ranges; exact weighted amplitude'),
        fields=binding.fields, observation=binding.observation_identity(), outer_evidence=evidence,
        reliability_by_outer_fold=reliability, repeated_input_diagnostics=repeats,
        summaries={key: _score(evidence, binding.fields, key)
                   for key in ('donor_error', 'zero_error', 'nearest_error')},
        supported_pseudo_requests=sum(any(field['available'] for field in row.get('donor_error', ())) for row in evidence),
        elapsed_seconds=time.perf_counter() - started,
        limitations=['Every pseudo-target belongs to one fixed approximately 10% TRAIN panel.',
                    'Both target fields and all source relatives are excluded from its donor and reliability pools.',
                    'Natural operating-category reconstruction does not certify structural edits or true derivatives.'])
    deck['fields'] = binding.fields
    deck['factual_fields'] = [*binding.fields, *getattr(binding, 'additional_factual_fields', ())]
    deck['estimative_fields'] = binding.fields
    deck['estimated_unsupported_fields'] = binding.estimated_unsupported_fields()
    deck['input_scales'] = scales
    deck['group_folds'] = folds
    # The common objective wrapper chooses a balanced factual/estimated
    # calibration after the final exposure deck has been constructed.
    return result


def add_supported_virtual_inputs(binding, deck, qualification):
    """Propose absent operating tuples from real TRAIN controls, input-only.

    Categorical controls are only proposed at observed categories. A complete
    categorical design has no missing counterpart and earns zero new coverage.
    Numerical control tuples are copied together; no generator law is used.
    """
    inputs, pairs = deck['inputs'], deck['factual_examples']
    scales, folds = qualification['input_scales'], qualification['folds']
    virtual_inputs, proposals, retained = {}, [], []
    by_assembly = defaultdict(list)
    for key, row in inputs.items():
        by_assembly[row['assembly_id']].append(key)
    source_bank = defaultdict(list)
    for key, row in inputs.items():
        if row['action_kind'] == 'continuous':
            source_bank[row['compatibility']].append(key)
    for assembly in sorted(by_assembly):
        source_ids = by_assembly[assembly]
        present = {inputs[key]['action_value'] for key in source_ids}
        accepted = False
        # Either observed endpoint can anchor a new missing counterpart. For
        # example, when controls 20 and 30 are factual, proposing 30 -> 40 can
        # preserve an observed amplitude of 10 without inventing 20 -> 40.
        for first in sorted(source_ids, key=lambda key: (inputs[key]['action_value'], key)):
            base = inputs[first]
            if base['action_kind'] != 'continuous':
                continue
            candidates = {}
            for key in source_bank[base['compatibility']]:
                other = inputs[key]
                value = other['action_value']
                if value not in present and value > base['action_value']:
                    candidates.setdefault(value, key)
            # A fixed input-only nearest missing category/amplitude rule. An
            # available physical counterpart is never relabelled as virtual.
            for value, donor_source in sorted(candidates.items()):
                virtual_id = f"unobserved_controls_for_{first}_from_{donor_source}"
                virtual = binding.make_virtual_input(base, inputs[donor_source], virtual_id)
                merged = dict(inputs); merged[virtual_id] = virtual
                target = dict(id=f'estimated_{first}_to_{virtual_id}', left=first, right=virtual_id, right_source=first,
                    source_kind='estimated', group_id=base['group_id'], endpoint_groups=[base['group_id']],
                    action_family=base['action_name'], categorical_transition=None, action_value_before=base['action_value'],
                    action_value_after=value, action_unit=base['action_unit'],
                    changed_inputs=base['changed_input_names'], held_inputs=base['held_input_names'],
                    prescribed_override=dict(zip(base['numeric_control_names'], inputs[donor_source]['numeric_controls'])),
                    proposed_control_tuple_source=donor_source, missing_counterpart_verified=True)
                outer = folds[base['group_id']]
                excluded = {group for group, fold in folds.items() if fold == outer}
                estimate = solve_donor_estimate(target, pairs, merged, scales, excluded_groups=excluded)
                reliability = qualification['reliability_by_outer_fold'][str(outer)][_stratum(target)]['reliability']
                proposals.append(dict(id=target['id'], group_id=base['group_id'], solver=estimate.as_dict(),
                                      reliability=reliability, absent_control_value=value))
                if not estimate.supported or reliability <= 0:
                    continue
                target['donors'] = [dict(left=pairs[index]['left'], right=pairs[index]['right'],
                    group_id=pairs[index]['group_id'], coefficient=float(weight))
                    for index, weight in zip(estimate.donor_indices, estimate.coefficients)]
                target.update(reliability=float(reliability), solver=estimate.as_dict(), fold=outer)
                # Establish physical overlap using original donor fields,
                # without an invented target or model-improvement selection.
                observation = binding.reference_example(target, epoch=1)
                if not observation['common_mask'].any():
                    proposals[-1]['physical_support'] = 'empty'
                    continue
                virtual_inputs[virtual_id] = virtual; retained.append(target)
                accepted = True
                break
            if accepted:
                break  # At most one missing counterpart per original assembly.
    deck['virtual_inputs'] = virtual_inputs
    deck['estimated_examples'] = retained
    qualification['virtual_input_proposals'] = proposals
    qualification['retained_estimated_examples'] = len(retained)
    qualification['retained_estimated_groups'] = len({row['group_id'] for row in retained})
    qualification['missing_categorical_counterparts'] = sum(
        len({row['action_value'] for row in inputs.values() if row['action_name'] == inputs[key]['action_name']}
            - {inputs[item]['action_value'] for item in ids})
        for key, ids in ((values[0], values) for values in by_assembly.values())
        if inputs[key]['action_kind'] == 'categorical')
    return deck
