"""Member priorities from executed contextual reductions for budgeted edit screening."""
import numpy as np


TOLERANCE = 1e-12


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def member_mass(stages, active_ids):
    """Normalize actual M-donor use within a directed stage, then average stages."""
    ids = [int(i) for i in active_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Active original M IDs must be unique and nonempty.')
    index = {member: i for i, member in enumerate(ids)}
    records = []
    stage_vectors = []
    for stage in stages:
        if stage['donor_role'] != 'M':
            continue
        gate = _array(stage['gate'])
        allowed = _array(stage['allowed']).astype(bool)
        donors = _array(stage['donor_ids'])
        receivers = _array(stage['receiver_ids'])
        if (gate.shape != allowed.shape or gate.ndim != 3 or gate.shape[0] != 1
                or donors.shape != (1, gate.shape[2]) or receivers.shape != (1, gate.shape[1])):
            raise ValueError('Expected one baseline scene with aligned original donor and receiver IDs.')
        available = allowed[0] & (gate[0] > 0)
        provenance = ('stage', 'route', 'donor_role', 'receiver_role', 'source_state_version')
        record = {key: stage[key] for key in provenance}
        record['valid_edge_count'] = int(available.sum())
        if not available.any():
            records.append(dict(record, contributing_head_rows=0, exclusion='No applied M-donor edge.'))
            continue
        if stage['coefficients'] is None:
            raise ValueError('An active stage is missing its applied per-head reduction coefficients.')
        coefficients = _array(stage['coefficients']).astype(np.float64)
        if coefficients.ndim != 4 or coefficients.shape[0] != 1 or coefficients.shape[2:] != available.shape:
            raise ValueError('Applied coefficient axes do not match the stage and original IDs.')
        heads = coefficients[0]
        if not np.isfinite(heads).all() or np.any(heads < -TOLERANCE):
            raise ValueError('Nonfinite or negative contextual donor coefficient.')
        if np.any(np.abs(heads[:, ~available]) > 1e-7):
            raise ValueError('A coefficient carries mass outside an applied permitted edge.')
        active_cols = np.flatnonzero(available.any(axis=0))
        original_ids = [int(donors[0, j]) for j in active_cols]
        if len(set(original_ids)) != len(original_ids) or any(i not in index for i in original_ids):
            raise ValueError('Active contextual donor does not map uniquely to an original physical member.')
        weights = np.where(available[None, :, :], np.maximum(heads, 0.0), 0.0)[:, :, active_cols]
        totals = weights.sum(axis=-1)
        used = totals > 0
        if not used.any():
            records.append(dict(record, contributing_head_rows=0, exclusion='Applied edge with zero reduction mass.'))
            continue
        shares = (weights[used] / totals[used, None]).mean(axis=0)
        mass = np.zeros(len(ids))
        mass[[index[i] for i in original_ids]] = shares
        stage_vectors.append(mass)
        records.append({
            **record,
            'contributing_head_rows': int(used.sum()),
            'heads': int(heads.shape[0]),
            'receiver_ids': [int(receivers[0, k]) for k in np.flatnonzero(used.any(axis=0))],
            'donor_ids': ids,
            'normalized_mass': mass.tolist(),
        })
    if not stage_vectors:
        records.append({'fallback':'No contributing M-donor stage. Geometry weighting used.'})
        return np.full(len(ids), 1.0 / len(ids)), records
    mass = np.mean(stage_vectors, axis=0)
    return mass / mass.sum(), records


def shortlist(active_ids, mass, displacements):
    """Pick the least-disruptive alternative on the half-mass priority set."""
    ids = [int(i) for i in active_ids]
    weights = np.asarray(mass, dtype=np.float64)
    if not ids or len(set(ids)) != len(ids) or weights.shape != (len(ids),):
        raise ValueError('Supply one mass for each distinct active original member.')
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError('Expected finite nonnegative weights with positive total mass.')
    if not displacements:
        raise ValueError('The screen requires at least one legal nonbaseline edit.')

    weights = weights / weights.sum()
    descending = np.sort(weights)[::-1]
    boundary_index = np.searchsorted(np.cumsum(descending), 0.5, side='left')
    retained = weights >= descending[boundary_index] - TOLERANCE
    conditional_weights = weights[retained] / weights[retained].sum()
    scores = {}
    for action, distance in displacements.items():
        distance = np.asarray(distance, dtype=np.float64)
        if distance.shape != (len(ids),) or not np.isfinite(distance).all() or (distance < 0).any():
            raise ValueError('A legal edit needs a nonnegative finite distance for each active member.')
        if str(action) in scores:
            raise ValueError('Candidate identifiers must remain distinct when recorded as text.')
        squared = np.square(distance)
        scores[str(action)] = {
            'priority_rms': float(np.sqrt(conditional_weights @ squared[retained])),
            'uniform_rms': float(np.sqrt(np.mean(squared))),
        }

    minimum = min(score['priority_rms'] for score in scores.values())
    tied = [key for key, score in scores.items() if score['priority_rms'] <= minimum + TOLERANCE]
    minimum_geometry = min(scores[key]['uniform_rms'] for key in tied)
    tied = [key for key in tied if scores[key]['uniform_rms'] <= minimum_geometry + TOLERANCE]
    selected = min(tied, key=int) if all(key.isdecimal() for key in tied) else min(tied)
    return {
        'selected': selected,
        'priority_member_ids': [member for member, keep in zip(ids, retained) if keep],
        'original_member_ids': ids,
        'normalized_mass': weights.tolist(),
        'retained_mass': float(weights[retained].sum()),
        'scores': scores,
    }
