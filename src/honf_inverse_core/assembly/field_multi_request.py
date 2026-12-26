"""Shared construction and scoring of fixed-action physical field questions."""

from dataclasses import asdict, replace
from itertools import combinations
from math import fsum

import numpy as np
from scipy.spatial.distance import cdist

from .field_encoding import FieldPreference, FieldRequest
from .spatial_conditions import SpatialCondition, SpatialRow, SpatialTerm, coefficients


MIN_PREFERENCE_VARIATION = .10


def read_request(record):
    """Restore the shared field request wire format without any private labels."""
    hard = dict(record["hard"])
    rows = []
    for item in hard["rows"]:
        row = dict(item)
        row["terms"] = tuple(SpatialTerm(**dict(term, factors=tuple(term["factors"]))) for term in row["terms"])
        row["required_factors"] = tuple(map(tuple, row["required_factors"]))
        for name in ("required_sites", "roles"):
            row[name] = tuple(row[name])
        rows.append(SpatialRow(**row))
    hard["rows"] = tuple(rows)
    hard["required_sites"] = tuple(hard["required_sites"])
    hard["required_factors"] = tuple(map(tuple, hard["required_factors"]))
    return FieldRequest(SpatialCondition(**hard), tuple(FieldPreference(**item) for item in record["preferences"]))


def write_request(request):
    record = asdict(request)
    # Keep historical records byte-compatible when no extra support is requested.
    for preference in record["preferences"]:
        if not preference["mandatory"]:
            del preference["mandatory"]
    return record


def hard_key(hard):
    """Equate scaled or expanded functionals while preserving masks and interval semantics."""
    keys = set()
    for row in hard.rows:
        polynomial = sorted(coefficients(row).items())
        norm = fsum(abs(weight) for _, weight in polynomial) or 1.
        sign = -1. if polynomial and polynomial[0][1] < 0 else 1.
        ends = ((row.low, row.low_closed), (row.high, row.high_closed))
        bounds = tuple((None, False) if value is None else (round(sign * value / norm, 12), bool(closed))
                       for value, closed in ends[::int(sign)])
        keys.add((row.dimension, row.mode, row.role, tuple(sorted(set(row.roles) | {row.role})),
                  tuple((atom, round(sign * weight / norm, 12)) for atom, weight in polynomial),
                  bounds, round(row.scale / norm, 12), round(row.hint_strength, 12),
                  tuple(sorted(set(row.required_sites))), tuple(sorted(set(row.required_factors)))))
    return (hard.impossible, tuple(sorted(set(hard.required_sites))), tuple(sorted(set(hard.required_factors))),
            frozenset(keys))


def preference_key(request, *, sign=1):
    records = []
    for pref in request.preferences:
        importance = pref.importance
        total = fsum(importance) or 1.
        records.append((pref.factor, pref.sites, pref.projection, pref.specified_mean, round(pref.scale, 12),
                        tuple(np.round(importance / total, 12)), tuple(np.round(sign * pref.desired, 12))))
        if pref.mandatory:
            records[-1] += ("mandatory",)
    return tuple(records)


def request_keys(request):
    """Return exact and sign-twin physical keys independently of permission labels."""
    hard = hard_key(request.hard)
    positive, negative = preference_key(request), preference_key(request, sign=-1)
    return (hard, positive), (hard, min(positive, negative))


def group_key(parent, history, permissions, request, identities):
    ordered = tuple(sorted(identities))
    if len(ordered) != len(set(ordered)):
        raise ValueError("A fixed offer set requires distinct physical edit identities")
    return parent, history, permissions, hard_key(request.hard), ordered


def action_permutation(identities, order=None):
    """Map presentation to canonical physical order and provide its inverse."""
    order = sorted(range(len(identities)), key=identities.__getitem__) if order is None else order
    forward = np.asarray(order, dtype=int)
    if len(set(identities)) != len(identities) or not np.array_equal(np.sort(forward), np.arange(len(identities))):
        raise ValueError("Expected a permutation of distinct physical edit identities")
    return forward, np.argsort(forward)


def relocated_support(observation, anchor_sites, factor, rng, *, allowed=None, metric=None, attempts=6):
    """Draw a different valid footprint with the anchor's physical quadrature measure."""
    available = observation.valid[:, factor] & (observation.measure > 0)
    if allowed is not None:
        available &= np.asarray(allowed, bool)
    sites = np.flatnonzero(available)
    if len(sites) < 2:
        return ()
    target = fsum(observation.measure[list(anchor_sites)])
    measures = observation.measure[sites]
    if target <= 0. or fsum(measures) + 1e-12 < target:
        return ()
    probabilities = measures / measures.sum()
    positions = observation.positions[sites]
    for _ in range(attempts):
        at = rng.choice(len(sites), p=probabilities)
        center = positions[at:at + 1]
        distances = np.linalg.norm(positions - center, axis=1) if metric is None else metric(positions, center)[:, 0]
        order = np.lexsort((sites, distances))
        mass = np.cumsum(measures[order])
        eligible_ends = np.arange(1, len(mass))
        end = int(eligible_ends[np.abs(mass[eligible_ends] - target).argmin()])
        indices = tuple(sorted(map(int, sites[order[:end + 1]])))
        if indices != tuple(sorted(anchor_sites)) and abs(mass[end] - target) <= measures[order[end]] + 1e-12:
            return indices
    return ()


def support_overlap(first, second, measure):
    left, right = set(first), set(second)
    common = fsum(measure[sorted(left & right)])
    return common / fsum(measure[sorted(left | right)])


def smooth_preference(observation, pref, sites, rng, *, metric=None, distance=None):
    """Draw a physical-coordinate pattern from the parent, with no candidate response inputs."""
    old_measure = observation.measure[list(pref.sites)]
    old_mass = old_measure * pref.importance
    if len(sites) < 2 or not observation.valid[list(sites), pref.factor].all() or old_mass.sum() <= 0:
        return None
    if tuple(sites) == pref.sites:
        importance = pref.importance
    elif np.ptp(pref.importance) <= 1e-12:
        importance = np.full(len(sites), pref.importance[0])
    else:
        # A relocated importance measure needs an explicit mapping from its case adapter.
        return None
    mass = observation.measure[list(sites)] * importance
    if mass.sum() <= 0. or np.count_nonzero(mass) < 2:
        return None
    weights = mass / mass.sum()
    old_weights = old_mass / old_mass.sum()
    amplitude = np.sqrt(old_weights @ np.square(pref.desired))
    pos = observation.positions[list(sites)]
    if distance is None:
        distance = (cdist if metric is None else metric)(pos, pos)
    diameter = float(distance.max())
    if diameter <= 1e-12 or amplitude <= 1e-12:
        return None
    centers = rng.choice(len(sites), min(4, np.count_nonzero(mass)), replace=False,
                         p=observation.measure[list(sites)] / observation.measure[list(sites)].sum())
    widths = diameter * rng.uniform(.12, .60, len(centers))
    radial = np.exp(-.5 * np.square(distance[:, centers] / widths))
    shape = radial @ rng.normal(size=len(centers))
    shape -= weights @ shape
    norm = np.sqrt(weights @ np.square(shape))
    if norm <= 1e-12:
        return None
    return replace(pref, sites=tuple(sites), importance=importance, desired=shape * (amplitude / norm))


def signed_similarity(first, second, measure):
    """Compare centered preference shapes in physical units, on the union of their sites."""
    if first.factor != second.factor or first.projection != second.projection:
        return None

    def coordinates(pref):
        weight = measure[list(pref.sites)] * pref.importance
        if not weight.sum():
            return {}
        change = pref.desired - (weight @ pref.desired / weight.sum())
        return dict(zip(pref.sites, change * np.sqrt(weight), strict=True))

    a, b = coordinates(first), coordinates(second)
    denom = np.linalg.norm(tuple(a.values())) * np.linalg.norm(tuple(b.values()))
    return float(fsum(a[site] * b[site] for site in a.keys() & b.keys()) / denom) if denom else None


def order_by_identity(identities, votes):
    """State a strict order on the common physical identities regardless of presentation."""
    order = {}
    for preferred, other, strength in votes:
        if strength <= 0 or preferred == other:
            continue
        left, right = identities[preferred], identities[other]
        pair = tuple(sorted((left, right)))
        direction = 1 if left < right else -1
        if pair in order and direction != order[pair]:
            raise ValueError("A robust dyad cannot prefer both actions")
        order[pair] = direction
    return order


def matched_order(candidate, taught):
    common = candidate.keys() & taught.keys()
    retained = tuple(sorted(key for key in common if candidate[key] == taught[key]))
    switched = tuple(sorted(common - set(retained)))
    return retained, switched


def sign_copyable(candidate, taught):
    if not candidate or not candidate.keys() <= taught.keys():
        return False
    signs = {direction * taught[key] for key, direction in candidate.items()}
    return len(signs) == 1


def order_metrics(truth, predicted, *, retained=(), switched=()):
    """Report named dyads, counting ties as half and uncovered predictions as abstentions."""
    def accuracy(keys):
        if not keys:
            return None
        return fsum(.5 if predicted.get(key) == 0 else int(predicted.get(key) == truth[key])
                    for key in keys) / len(keys)

    return {"accuracy": accuracy(truth), "retained_accuracy": accuracy(retained),
            "switched_accuracy": accuracy(switched), "both": bool(retained and switched)
            and all(predicted.get(key) == truth[key] for key in (*retained, *switched)),
            "dyads": len(truth), "covered": sum(key in predicted for key in truth)}


def non_antipodal_count(preferences, measure):
    unique = []
    for candidate in preferences:
        similarities = (signed_similarity(candidate, known, measure) for known in unique)
        if all(value is None or abs(value) < 1. - 1e-10 for value in similarities):
            unique.append(candidate)
    return len(unique)


def score_order(identities, scores, *, tolerance=1e-12):
    """Convert lower-is-better private discrepancies to an identity-aligned order."""
    order = {}
    for left, right in combinations(range(len(identities)), 2):
        first, second = sorted((left, right), key=identities.__getitem__)
        a, b = scores[first], scores[second]
        if np.isfinite(a) and np.isfinite(b):
            order[identities[first], identities[second]] = (0 if abs(a - b) <= tolerance else int(np.sign(b - a)))
    return order
