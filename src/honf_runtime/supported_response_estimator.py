"""Input-only donor weighting and grouped response qualification.

The solver uses complete prescribed records, not field names or case physics.
Original identities establish correspondence *within* an assembly. A geometry
assignment between assemblies only compares input sets; it never aligns a
member-attached target. Field labels must be extracted at common physical
positions by a binding before :func:`apply_donor_weights` is called.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize


@dataclass(frozen=True)
class DonorEstimate:
    donor_indices: tuple[int, ...]
    coefficients: np.ndarray
    supported: bool
    reason: str
    effective_sample_size: float = 0.0
    independent_groups: int = 0
    start_mismatch: float = 0.0
    final_mismatch: float = 0.0
    action_mismatch: float = 0.0
    maximum_nuisance_discrepancy: float = 0.0
    mean_nuisance_discrepancy: float = 0.0
    objective: float = 0.0

    def as_dict(self):
        return {name: (value.tolist() if isinstance(value, np.ndarray) else value)
                for name, value in vars(self).items()}


def grouped_folds(inputs: Mapping[str, Mapping[str, Any]], *, count=5, seed=19):
    """Assign whole input families before any pair construction."""
    groups = sorted({str(row['group_id']) for row in inputs.values()})
    if count < 2 or len(groups) < count:
        raise ValueError('Grouped cross-fitting needs at least one family per fold.')
    order = np.random.default_rng(seed).permutation(len(groups))
    return {groups[int(index)]: position % count for position, index in enumerate(order)}


def discover_operating_pairs(inputs: Mapping[str, Mapping[str, Any]]):
    """Find factual alternatives using declared assembly and action identities.

    Both endpoints stay in one original family. Equal-input repeats are
    returned separately; they are not informative operating actions.
    """
    assemblies: dict[tuple[str, str], list[str]] = {}
    for key, row in inputs.items():
        assemblies.setdefault((str(row['assembly_id']), str(row['compatibility'])), []).append(str(key))
    pairs, repeats = [], []
    for keys in assemblies.values():
        for first, second in combinations(sorted(keys), 2):
            left, right = inputs[first], inputs[second]
            if left['group_id'] != right['group_id']:
                raise ValueError('An assembly must belong to one original source family.')
            # Categorical controls have a reproducible declared ordering, not
            # an assumed metric, angle subtraction or synthetic transform.
            if left['action_value'] > right['action_value']:
                first, second, left, right = second, first, right, left
            same = (left['action_value'] == right['action_value'] and
                    np.array_equal(left['records'], right['records']) and
                    np.array_equal(left['numeric_controls'], right['numeric_controls']))
            transition = (None if left['action_kind'] == 'continuous' else
                          [left['action_value'], right['action_value']])
            record = dict(id=f"observed_{first}_to_{second}", left=first, right=second,
                          source_kind='observed', group_id=left['group_id'],
                          endpoint_groups=[left['group_id']],
                          action_family=left['action_name'], categorical_transition=transition,
                          action_value_before=left['action_value'], action_value_after=right['action_value'],
                          action_unit=left['action_unit'],
                          changed_inputs=([] if same else list(left['changed_input_names'])),
                          held_inputs=list(left['held_input_names']), reliability=1.0)
            (repeats if same else pairs).append(record)
    return pairs, repeats


def discover_joint_pairs(inputs, *, position_columns, load_columns):
    """Group observed joint changes by fixed controls, compatibility and record count.

    Compare multisets only to detect a change. No matching of members between
    scenes is implied. Only the binding's common physical fields can be used.
    """
    positions, loads = tuple(position_columns), tuple(load_columns)
    declared = positions + loads
    if not positions or not loads or len(set(declared)) != len(declared):
        raise ValueError('Declare distinct nonempty position and load columns.')
    strata = {}
    for key in sorted(inputs):
        row = inputs[key]
        if row.get('source_partition') != 'train':
            raise ValueError('Measured joint alternatives require explicit TRAIN membership.')
        columns = tuple(row['record_columns'])
        if len(columns) != len(set(columns)) or set(columns) != set(declared):
            raise ValueError('Declare all record columns as positions or loads exactly once.')
        records = np.asarray(row['records'], dtype=np.float64)
        controls = tuple(row['numeric_controls'])
        if (records.ndim != 2 or records.shape[1] != len(columns) or not np.isfinite(records).all()
                or not np.isfinite(controls).all()):
            raise ValueError('Expect finite member records and operating controls.')
        def multiset(names):
            return sorted(map(tuple, records[:, [columns.index(name) for name in names]]))
        group = (row['compatibility'], tuple(row['numeric_control_names']), controls, len(records),
                 tuple(row.get('numeric_control_units', ())), tuple(row.get('record_units', ())), columns)
        strata.setdefault(group, []).append((key, multiset(positions), multiset(loads)))

    pairs = []
    for index, alternatives in enumerate(strata.values()):
        for (first, xy, power), (second, other_xy, other_power) in combinations(alternatives, 2):
            left, right = inputs[first], inputs[second]
            if (left['group_id'] == right['group_id'] or left['assembly_id'] == right['assembly_id']
                    or xy == other_xy or power == other_power):
                continue
            pairs.append(dict(id=f'measured_joint_{first}_to_{second}', left=first, right=second,
                              source_kind='observed', group_id=f'measured_joint_stratum_{index}',
                              endpoint_groups=[left['group_id'], right['group_id']],
                              action_family='measured_joint_layout_and_load',
                              changed_inputs=list(declared), held_inputs=[*left['numeric_control_names'],
                              'record count', 'compatibility declaration'], reliability=1.0))
    return pairs


def fit_prescribed_scales(inputs: Mapping[str, Mapping[str, Any]]):
    """TRAIN-only scales for arbitrary numerical record/control definitions."""
    record_definitions = {tuple(row['record_columns']) for row in inputs.values()}
    control_definitions = {tuple(row['numeric_control_names']) for row in inputs.values()}
    if len(record_definitions) != 1 or len(control_definitions) != 1:
        raise ValueError('One binding must declare consistent numerical column meanings.')
    records = np.concatenate([np.asarray(row['records'], dtype=np.float64) for row in inputs.values()])
    controls = np.asarray([row['numeric_controls'] for row in inputs.values()], dtype=np.float64)
    def scale(array):
        std = array.std(axis=0)
        magnitude = np.maximum(np.abs(array).max(axis=0), 1.)
        return np.where(std > magnitude * np.finfo(np.float32).eps, std, magnitude)
    return {'record_columns': list(next(iter(record_definitions))),
            'numeric_control_names': list(next(iter(control_definitions))),
            'record_scales': scale(records).tolist(),
            'control_scales': scale(controls).tolist(),
            'source': 'original TRAIN prescribed inputs only; constant columns keep their recorded magnitude'}


def _ordered_endpoint(first, second):
    """Align the second endpoint using real original identities in its family."""
    ids_first, ids_second = tuple(first['member_ids']), tuple(second['member_ids'])
    if len(set(ids_first)) != len(ids_first) or set(ids_first) != set(ids_second):
        raise ValueError('A signed member change needs declared stable original identities.')
    lookup = {identity: index for index, identity in enumerate(ids_second)}
    return np.asarray(second['records'], dtype=np.float64)[[lookup[x] for x in ids_first]]


def _comparison_coordinates(target, donor, inputs, scales):
    left, right = inputs[target['left']], inputs[target['right']]
    source, destination = inputs[donor['left']], inputs[donor['right']]
    record_scale = np.asarray(scales['record_scales'], dtype=np.float64)
    control_scale = np.asarray(scales['control_scales'], dtype=np.float64)
    target_start = np.asarray(left['records'], dtype=np.float64) / record_scale
    source_start = np.asarray(source['records'], dtype=np.float64) / record_scale
    if target_start.shape != source_start.shape:
        return None
    target_end = _ordered_endpoint(left, right) / record_scale
    source_end = _ordered_endpoint(source, destination) / record_scale
    rows, columns = linear_sum_assignment(np.square(target_start[:, None] - source_start[None]).mean(-1))
    source_start, source_end = source_start[columns], source_end[columns]
    # This is a temporary comparison in the target's own original-record
    # order, not a case-specific fixed-width dataset or identity assertion.
    record_factor = len(rows) ** -.5
    def context(records, row):
        values = np.asarray(row['numeric_controls'], dtype=np.float64) / control_scale
        return np.concatenate((records.reshape(-1) * record_factor, values))
    return (context(target_start, left), context(target_end, right),
            context(source_start, source), context(source_end, destination))


def solve_donor_estimate(target, pairs: Sequence[Mapping[str, Any]], inputs,
                         scales, *, excluded_groups=(), max_donors=8,
                         locality_radius=2.0, action_radius=0.75,
                         concentration=0.05):
    """Convex donor differences with both endpoint and nuisance screening.

    Defaults are fixed before observing responses. Distances compare complete
    numerical records and controls after TRAIN scaling. Categorical transitions
    and nonmetric settings agree exactly. Every contributing donor is screened;
    cancelling nuisance changes cannot pass on a weighted mean alone.
    """
    if max_donors < 1 or min(locality_radius, action_radius, concentration) <= 0:
        raise ValueError('Positive bounded donor solver settings are required.')
    first, last = inputs[target['left']], inputs[target['right']]
    excluded = set(map(str, excluded_groups)) | set(map(str, target.get('endpoint_groups', ())))
    excluded.update((str(first['group_id']), str(last['group_id'])))
    candidates = []
    for index, pair in enumerate(pairs):
        u, v = inputs[pair['left']], inputs[pair['right']]
        if ({str(u['group_id']), str(v['group_id'])} & excluded or
                pair['action_family'] != target['action_family'] or
                pair.get('categorical_transition') != target.get('categorical_transition') or
                u['compatibility'] != first['compatibility'] or
                v['compatibility'] != last['compatibility']):
            continue
        points = _comparison_coordinates(target, pair, inputs, scales)
        if points is None:
            continue
        b0, b1, d0, d1 = points
        action, donor_action = b1 - b0, d1 - d0
        # Continuous scalar direction must agree; categorical directions were
        # matched exactly above and need no invented numeric metric.
        if first['action_kind'] == 'continuous':
            requested = float(target['action_value_after']) - float(target['action_value_before'])
            donated = float(pair['action_value_after']) - float(pair['action_value_before'])
            if requested * donated <= 0:
                continue
        start_gap = float(np.linalg.norm(d0 - b0))
        end_gap = float(np.linalg.norm(d1 - b1))
        action_gap = float(np.linalg.norm(donor_action - action))
        held = np.abs(action) <= 32 * np.finfo(np.float64).eps
        nuisance = float(np.max(np.abs(donor_action[held]))) if held.any() else 0.
        if max(start_gap, end_gap) > locality_radius or action_gap > action_radius or nuisance > action_radius:
            continue
        candidates.append((start_gap ** 2 + end_gap ** 2 + action_gap ** 2,
                           index, d0, d1, donor_action, nuisance, u['group_id']))
    if not candidates:
        return DonorEstimate((), np.empty(0), False, 'no independent donor passes both endpoint/action/held-input checks')
    # Bound work and avoid counting many related donor edges independently.
    chosen, seen_groups = [], set()
    for item in sorted(candidates, key=lambda x: (x[0], x[1])):
        if item[6] in seen_groups:
            continue
        chosen.append(item); seen_groups.add(item[6])
        if len(chosen) == max_donors:
            break
    if len(chosen) < 2:
        return DonorEstimate((), np.empty(0), False, 'fewer than two independent donor groups')
    amplitude_constraint = None
    if first['action_kind'] == 'continuous':
        before = float(target['action_value_before']); after = float(target['action_value_after'])
        endpoint_values = np.asarray([[pairs[item[1]]['action_value_before'], pairs[item[1]]['action_value_after']]
                                     for item in chosen], dtype=np.float64)
        increments = endpoint_values[:, 1] - endpoint_values[:, 0]
        requested_increment = after - before
        tolerance = 64 * np.finfo(np.float64).eps * max(1., np.abs(endpoint_values).max())
        if (not increments.min() - tolerance <= requested_increment <= increments.max() + tolerance or
                not endpoint_values[:, 0].min() - tolerance <= before <= endpoint_values[:, 0].max() + tolerance or
                not endpoint_values[:, 1].min() - tolerance <= after <= endpoint_values[:, 1].max() + tolerance):
            return DonorEstimate((), np.empty(0), False,
                                 'requested signed amplitude or starting/final control lies outside local donor range')
        # When the donors have different signed amplitudes, reproduce the
        # requested amplitude exactly rather than accepting a small distance
        # that still trains a different finite edit. Constant equal increments
        # need no redundant equality constraint.
        if np.ptp(increments) > tolerance:
            norm = max(1., abs(requested_increment), np.abs(increments).max())
            amplitude_constraint = (increments / norm, requested_increment / norm)
    starts = np.stack([item[2] for item in chosen])
    ends = np.stack([item[3] for item in chosen])
    actions = np.stack([item[4] for item in chosen])
    target_start, target_end, _, _ = _comparison_coordinates(target, pairs[chosen[0][1]], inputs, scales)
    target_action = target_end - target_start
    locality = np.square(starts - target_start).sum(-1) + np.square(ends - target_end).sum(-1)
    def objective(weights):
        return float(np.square(weights @ starts - target_start).sum() +
                     np.square(weights @ ends - target_end).sum() +
                     np.square(weights @ actions - target_action).sum() +
                     weights @ locality + concentration * weights @ weights)
    def derivative(weights):
        return (2 * (starts @ (weights @ starts - target_start)) +
                2 * (ends @ (weights @ ends - target_end)) +
                2 * (actions @ (weights @ actions - target_action)) + locality + 2 * concentration * weights)
    constraints = [dict(type='eq', fun=lambda w: w.sum() - 1, jac=lambda w: np.ones_like(w))]
    if amplitude_constraint is not None:
        values, requested = amplitude_constraint
        constraints.append(dict(type='eq', fun=lambda w: w @ values - requested,
                                jac=lambda w: values))
    result = minimize(objective, np.full(len(chosen), 1 / len(chosen)), jac=derivative,
                      method='SLSQP', bounds=[(0., 1.)] * len(chosen),
                      constraints=constraints,
                      options={'ftol': 1e-11, 'maxiter': 200})
    weights = np.asarray(result.x, dtype=np.float64)
    good = bool(result.success and np.isfinite(weights).all() and weights.min() >= -1e-9
                and abs(weights.sum() - 1) <= 1e-8)
    if good and amplitude_constraint is not None:
        values, requested = amplitude_constraint
        good = abs(weights @ values - requested) <= 1e-9
    if not good:
        return DonorEstimate((), np.empty(0), False, 'simplex solve did not converge')
    weights = np.maximum(weights, 0); weights /= weights.sum()
    active = weights > 1e-8
    if first['action_kind'] == 'continuous':
        contributing = endpoint_values[active]
        if (not contributing[:, 0].min() - tolerance <= before <= contributing[:, 0].max() + tolerance or
                not contributing[:, 1].min() - tolerance <= after <= contributing[:, 1].max() + tolerance):
            return DonorEstimate((), np.empty(0), False,
                                 'requested endpoint control lies outside positive-contributor range')
    # Exact convex coefficients, including tiny positive values, are retained
    # in the runtime recipe; support applies to every nonzero contributor.
    nuisance = np.asarray([item[5] for item in chosen])
    return DonorEstimate(tuple(item[1] for item in chosen), weights, True, 'input-supported convex donor differences',
                         float(1 / (weights @ weights)), int(active.sum()),
                         float(np.linalg.norm(weights @ starts - target_start)),
                         float(np.linalg.norm(weights @ ends - target_end)),
                         float(np.linalg.norm(weights @ actions - target_action)),
                         float(nuisance.max()), float(weights @ nuisance), float(result.fun))


def apply_donor_weights(differences, masks, coefficients):
    """Apply a fixed input-only convex operator to any number of fields."""
    values = np.asarray(differences, dtype=np.float64)
    valid = np.asarray(masks, dtype=bool)
    weights = np.asarray(coefficients, dtype=np.float64)
    if values.shape != valid.shape or values.ndim < 2 or weights.shape != (len(values),):
        raise ValueError('Donor fields, masks and coefficients have incompatible shapes.')
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1., atol=1e-9):
        raise ValueError('Donor coefficients must be finite, nonnegative and sum to one.')
    active = weights > 0
    common = valid[active].all(0) & np.isfinite(values[active]).all(0)
    estimate = np.tensordot(weights, np.where(valid, values, 0.), axes=(0, 0))
    return np.where(common, estimate, 0.), common


def physical_error_summary(prediction, reference, mask, masses, fields):
    """Physical-unit errors on the same positions, masks and fixed measures."""
    prediction, reference = np.asarray(prediction), np.asarray(reference)
    mask, masses = np.asarray(mask, dtype=bool), np.asarray(masses, dtype=np.float64)
    if prediction.shape != reference.shape or mask.shape != reference.shape or masses.shape != mask.shape:
        raise ValueError('Physical summary arrays must have matching observation/field axes.')
    rows = []
    for column, field in enumerate(fields):
        valid = mask[:, column] & np.isfinite(reference[:, column]) & np.isfinite(prediction[:, column])
        mass = np.where(valid, masses[:, column], 0.)
        total = mass.sum()
        row = {'name': field['name'], 'unit': field['unit'], 'available': bool(total > 0),
               'positions': int(valid.sum()), 'retained_mass': float(total)}
        if total > 0:
            weights = mass / total
            difference = np.where(valid, prediction[:, column] - reference[:, column], 0.)
            target = np.where(valid, reference[:, column], 0.)
            floor = float(field['resolution_floor'])
            resolved = valid & (np.abs(target) > floor)
            row.update(rmse=float(np.sqrt(weights @ np.square(difference))),
                       bias=float(weights @ difference),
                       target_rms=float(np.sqrt(weights @ np.square(target))),
                       resolved_sign_accuracy=(float(np.sum(mass[resolved] *
                           (np.sign(prediction[resolved, column]) == np.sign(target[resolved]))) / mass[resolved].sum())
                           if mass[resolved].sum() > 0 else None),
                       near_zero_positions=int((valid & ~resolved).sum()),
                       spurious_near_zero_rms=(float(np.sqrt(np.mean(np.square(prediction[valid & ~resolved, column]))))
                                                if (valid & ~resolved).any() else None))
        rows.append(row)
    return rows
