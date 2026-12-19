"""Compile signed per-operation routing features from one present Thermal layout."""

from dataclasses import dataclass
from zlib import crc32

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial.distance import cdist

from honf_inverse_core.assembly.inventory_paths import geometry_profile


NETWORK_BINS = 16
ENVIRONMENT_FEATURES = 8
DOMAIN = np.array([12.0, 6.0])
GEOMETRY = "Geometry_Field_Flow"
MASS = "Mass_Field_Flow"
MEMBER = "Member_Field_Flow"
ROUTED = "Routed_Field_Flow"
REASSIGNED = "Reassigned_Field_Flow"
REASSIGN_M = "Reassign_M_Donors"
REASSIGN_E = "Reassign_E_Donors"
ADDRESS_MARGINALS = "Address_Donor_Independence"
TRAINING_ROUTES = (GEOMETRY, MASS, MEMBER, ROUTED, REASSIGNED)
INFERENCE_ROUTES = (REASSIGN_M, REASSIGN_E, ADDRESS_MARGINALS)


@dataclass(frozen=True)
class PreparedRoutes:
    """Group and signed side axes, then physical receiver bin and donor axes.

    Positive and negative support are stored in that order. Graph and geometry
    schedule profiles retain the full physical receiver axis and are only
    populated when requested. They use unit absolute mass per operation.
    """

    member: np.ndarray
    environment_mass: np.ndarray
    environment_features: np.ndarray
    group_support: np.ndarray
    schedule_member: np.ndarray | None = None
    schedule_geometry: np.ndarray | None = None
    intervention: dict | None = None


def _normalized_kernel(distance, length):
    score = -0.5 * (distance / length) ** 2
    probability = np.exp(score - score.max(axis=1, keepdims=True))
    return probability / probability.sum(axis=1, keepdims=True)


def environment_descriptors(observation):
    """Eight geometry descriptors, expressed in domain-relative units."""
    xy = observation.environment_positions / DOMAIN
    x, y = xy.T
    nearest = cdist(xy, observation.field.members[:, :2] / DOMAIN).min(axis=1)
    wall = np.minimum(xy, 1.0 - xy).min(axis=1)
    area = np.sqrt(observation.environment_measure / DOMAIN.prod())
    return np.column_stack((x, y, x * x, x * y, y * y, area, nearest, wall))


def _matched_permutation(positions, masses, labels, rng):
    """Change donor correspondence within compatible records at minimum cost."""
    permutation = np.arange(len(positions))
    for group in np.unique(labels):
        slots = np.flatnonzero(labels == group)
        if len(slots) < 2:
            continue
        # Physical coordinates anchor the seeded tie order independently of
        # the donor's original slot or arbitrary record name.
        slots = slots[np.lexsort(positions[slots].T[::-1])]
        geometry = cdist(positions[slots], positions[slots])
        distance_scale = np.median(geometry[geometry > 0]) if (geometry > 0).any() else 1.0
        weight = masses[slots]
        # Relative aggregate strengths and physical distance have comparable
        # influence. The seed only settles geometrically comparable pairings.
        strength = np.abs(weight[:, None] - weight[None, :]) / max(np.median(weight), 1e-12)
        cost = geometry / distance_scale + strength
        cost += rng.uniform(0, .02, size=cost.shape)
        np.fill_diagonal(cost, cost.max() * len(slots) + 1.0)
        rows, columns = linear_sum_assignment(cost)
        permutation[slots[rows]] = slots[columns]
    return permutation


def _support_stats(indices, old, changed, new, *, queries, addresses, donors):
    shape = (queries * addresses, donors)

    def matrix(path, weight):
        row = path[:, 0].astype(np.int64) * addresses + path[:, 1]
        return coo_matrix((weight.astype(np.float64), (row, path[:, 2])), shape=shape).tocsr()

    native = matrix(indices, old)
    other = matrix(changed, new)
    union = native.minimum(other)
    original_mass = float(native.sum())
    added = other - other.multiply(native.astype(bool))
    added.eliminate_zeros()
    denominator = max(original_mass, 1e-30)
    overlap = float(union.sum()) / denominator
    return dict(total_mass=original_mass, overlap=overlap if original_mass > 0 else 1.0,
                changed_mass=float(abs(native - other).sum()) / 2.0,
                introduced_paths=int(added.nnz), introduced_mass=float(added.sum()))


def reassign_donors(observation, *, key, locks=None, role="both"):
    """Disrupt donor correspondence by role while preserving path masses.

    ``locks`` has one row per incumbent with survival and per-axis lock flags.
    Equivalent lock patterns may exchange coefficients without exchanging the
    immutable physical records. The frozen reader is never re-executed here.
    """
    if role not in ("M", "E", "both"):
        raise ValueError("Choose M, E or both donor roles.")
    field = observation.field
    n, e = len(field.members), len(observation.environment_ids)
    donor_xy = np.concatenate((field.members[:, :2], observation.environment_positions))
    native = observation.indices
    coefficients = observation.coefficients
    totals = np.bincount(native[:, 2], weights=coefficients, minlength=n + e)
    permutation = np.arange(n + e)
    if role in ("M", "both"):
        lock_flags = np.zeros((n, 4), bool) if locks is None else np.asarray(locks, bool)
        if lock_flags.shape != (n, 4):
            raise ValueError("Each incumbent needs survival and three axis lock flags.")
        labels = lock_flags @ (1 << np.arange(4))
        labels += (totals[:n] > 0) * 16
        rng = np.random.default_rng(crc32(f"{key}:M".encode("utf-8")))
        permutation[:n] = _matched_permutation(donor_xy[:n], totals[:n], labels, rng)
    if role in ("E", "both"):
        categories = np.column_stack((observation.environment_measure, totals[n:] > 0))
        _, labels = np.unique(categories, axis=0, return_inverse=True)
        rng = np.random.default_rng(crc32(f"{key}:E".encode("utf-8")))
        permutation[n:] = n + _matched_permutation(donor_xy[n:], totals[n:], labels, rng)
    replaced = native.copy()
    replaced[:, 2] = permutation[native[:, 2]]
    statistics = {}
    queries = field.positions[native[:, 0]]
    for name, part in (("M", native[:, 2] < n), ("E", native[:, 2] >= n)):
        original, changed, weights = native[part], replaced[part], coefficients[part]
        result = _support_stats(original, weights, changed, weights,
                                queries=len(field.fields), addresses=e, donors=n + e)
        start, end = donor_xy[original[:, 2]], donor_xy[changed[:, 2]]
        distance_delta = np.linalg.norm(queries[part] - end, axis=1) - np.linalg.norm(queries[part] - start, axis=1)
        receiver = observation.environment_positions[original[:, 1]]
        separation_delta = np.linalg.norm(receiver - end, axis=1) - np.linalg.norm(receiver - start, axis=1)
        denominator = max(result["total_mass"], 1e-30)
        result.update(
            reassigned_mass=float(weights[original[:, 2] != changed[:, 2]].sum(dtype=np.float64)),
            mean_query_donor_distance_change=float(weights @ distance_delta / denominator),
            mean_absolute_query_donor_distance_change=float(weights @ abs(distance_delta) / denominator),
            mean_absolute_receiver_donor_distance_change=float(weights @ abs(separation_delta) / denominator),
        )
        statistics[name] = result
    return replaced, coefficients, statistics


def independent_address_donors(observation):
    """Replace the conditional correspondence by the product of the two marginals."""
    indices, coefficients = observation.indices, observation.coefficients
    n = len(observation.field.members)
    queries, addresses = len(observation.field.fields), len(observation.environment_ids)
    donors = n + addresses
    paths, values, stats = [], [], {}
    for name, mask in (("M", indices[:, 2] < n), ("E", indices[:, 2] >= n)):
        selected, weighted = indices[mask], coefficients[mask]
        offsets = np.searchsorted(selected[:, 0], np.arange(queries + 1))
        pieces, weights = [], []
        for query in np.flatnonzero(np.diff(offsets)):
            segment = slice(offsets[query], offsets[query + 1])
            row, weight = selected[segment], weighted[segment]
            address_ids, ai = np.unique(row[:, 1], return_inverse=True)
            donor_ids, di = np.unique(row[:, 2], return_inverse=True)
            address_mass = np.bincount(ai, weights=weight)
            donor_mass = np.bincount(di, weights=weight)
            redistributed = (address_mass[:, None] * donor_mass / donor_mass.sum()).ravel()
            pieces.append(np.column_stack((np.full(redistributed.size, query),
                                           np.repeat(address_ids, len(donor_ids)),
                                           np.tile(donor_ids, len(address_ids)))))
            weights.append(redistributed)
        new_paths = np.concatenate(pieces) if pieces else np.empty((0, 3), dtype=np.int64)
        new_values = np.concatenate(weights) if weights else np.empty(0, dtype=np.float64)
        paths.append(new_paths)
        values.append(new_values)
        stats[name] = _support_stats(selected, weighted, new_paths, new_values,
                                     queries=queries, addresses=addresses, donors=donors)
    return np.concatenate(paths), np.concatenate(values), stats


def _physical_weights(group_weights, observation):
    weights = np.asarray(group_weights, dtype=np.float64)
    if weights.ndim != 2 or weights.shape[1] != len(observation.field.fields) or not np.isfinite(weights).all():
        raise ValueError("Group weights must be finite [group, query] in the saved physical order.")
    if np.any((weights != 0) & ~observation.field.native_support):
        raise ValueError("A required address path cannot silently drop an unsupported observation.")
    signed = np.stack((weights.clip(min=0), (-weights).clip(min=0)), axis=1)
    total = signed.sum((1, 2), keepdims=True).reshape(-1, 1)
    unit = np.divide(abs(weights), total, out=np.zeros_like(weights), where=total > 0)
    return csr_matrix(signed.reshape(-1, weights.shape[1])), csr_matrix(unit), signed.sum(axis=-1)


def member_address_profiles(observation, group_weights, *, paths=None):
    """Full physical member-by-address profile for each operation's allowed support."""
    _, unit, _ = _physical_weights(group_weights, observation)
    n, a = len(observation.field.members), len(observation.environment_ids)
    indices, coefficients = (observation.indices, observation.coefficients) if paths is None else paths
    selected = indices[:, 2] < n
    q, address, donor = indices[selected].astype(np.int64).T
    matrix = coo_matrix((coefficients[selected].astype(np.float64), (q, donor * a + address)),
                        shape=(unit.shape[1], n * a)).tocsr()
    return (unit @ matrix).toarray().reshape(-1, n, a)


def geometry_address_profiles(observation, group_weights, length):
    """Geometry-only member-by-address profile on the same operation support."""
    if not np.isfinite(length) or length <= 0:
        raise ValueError("The geometry schedule needs a positive fitting length.")
    _, unit, _ = _physical_weights(group_weights, observation)
    address_xy = observation.environment_positions
    observed = _normalized_kernel(cdist(observation.field.positions, address_xy), length)
    return geometry_profile(observation.field.members[None], address_xy[None], unit @ observed, length)


def _receiver_bins(positions):
    fine = np.clip(np.floor(4 * positions / DOMAIN).astype(np.int64), 0, 3)
    return 4 * fine[:, 1] + fine[:, 0]


def _address_basis(observation, indices, coefficients, donor_features, bins):
    q, a, donor = indices.astype(np.int64).T
    queries = len(observation.field.fields)
    members = len(observation.field.members)
    destination = q * NETWORK_BINS + bins[a]
    slots = queries * NETWORK_BINS
    module = donor < members
    m_keys = destination[module] * members + donor[module]
    m_basis = np.bincount(m_keys, weights=coefficients[module], minlength=slots * members)
    e_dst = destination[~module]
    e_values = coefficients[~module]
    e_donor = donor[~module] - members
    e_basis = np.column_stack((np.bincount(e_dst, weights=e_values, minlength=slots), *(
        np.bincount(e_dst, weights=e_values * value[e_donor], minlength=slots)
        for value in donor_features.T
    )))
    return m_basis.reshape(queries, -1), e_basis.reshape(queries, -1)


def _geometry_basis(observation, treatment, donor_features, bins):
    field = observation.field
    # Same receiver kernel for all three anonymous-address treatments. The
    # smoothing length is derived from the physical E cell measure only.
    bandwidth = float(np.sqrt(np.median(observation.environment_measure)))
    e_distances = cdist(field.positions, observation.environment_positions)
    geometry_e = _normalized_kernel(e_distances, bandwidth)
    receiver = geometry_e @ np.eye(NETWORK_BINS)[bins]
    if treatment == MEMBER:
        member, environment = field.module_coefficients, field.environment_coefficients
    else:
        member = _normalized_kernel(cdist(field.positions, field.members[:, :2]), 2 * bandwidth)
        environment = geometry_e
        if treatment == MASS:
            member *= field.module_mass[:, None]
            environment = environment * field.environment_mass[:, None]
    environment = np.column_stack((environment.sum(axis=1), environment @ donor_features))
    m_basis = (receiver[:, :, None] * member[:, None, :]).reshape(len(receiver), -1)
    e_basis = (receiver[:, :, None] * environment[:, None, :]).reshape(len(receiver), -1)
    return m_basis, e_basis


def prepare_routes(observation, group_weights, *, treatment=ROUTED, locks=None, key="", geometry_length=None,
                   schedule=False):
    """Compile source-only strata; only routed variants see live receiver identity."""
    signed, _, support = _physical_weights(group_weights, observation)
    donor_features = environment_descriptors(observation)
    bins = _receiver_bins(observation.environment_positions)
    intervention = None
    paths = (observation.indices, observation.coefficients)
    if treatment in (GEOMETRY, MASS, MEMBER):
        m_basis, e_basis = _geometry_basis(observation, treatment, donor_features, bins)
    elif treatment in (ROUTED, REASSIGNED, *INFERENCE_ROUTES):
        if treatment == ADDRESS_MARGINALS:
            indices, coefficients, intervention = independent_address_donors(observation)
            paths = (indices, coefficients)
        elif treatment != ROUTED:
            role = {REASSIGNED: "both", REASSIGN_M: "M", REASSIGN_E: "E"}[treatment]
            indices, coefficients, intervention = reassign_donors(observation, key=key, locks=locks, role=role)
            paths = (indices, coefficients)
        m_basis, e_basis = _address_basis(observation, *paths, donor_features, bins)
    else:
        raise ValueError(f"Unknown attachment treatment: {treatment}")
    g, n = len(support), len(observation.field.members)
    member = (signed @ m_basis).reshape(g, 2, NETWORK_BINS, n)
    environment = (signed @ e_basis).reshape(g, 2, NETWORK_BINS, ENVIRONMENT_FEATURES + 1)
    mass = environment[..., 0]
    mean = np.divide(environment[..., 1:], mass[..., None], out=np.zeros_like(environment[..., 1:]),
                     where=mass[..., None] > 0)
    route_profile = member_address_profiles(observation, group_weights, paths=paths) if schedule else None
    geometry_profile = (geometry_address_profiles(observation, group_weights, geometry_length)
                        if schedule and geometry_length is not None else None)
    return PreparedRoutes(member.astype(np.float32), mass.astype(np.float32), mean.astype(np.float32),
                          support.astype(np.float32), route_profile, geometry_profile, intervention)


def compile_operations(observation, operations, *, treatment=ROUTED, locks=None, key="", geometry_length=None,
                       schedule=False):
    """Map operation IDs to the prepared arrays in one batched reduction."""
    if not operations:
        return {}
    prepared = prepare_routes(observation, np.stack(list(operations.values())), treatment=treatment,
                              locks=locks, key=key, geometry_length=geometry_length, schedule=schedule)
    return {name: PreparedRoutes(
        prepared.member[index], prepared.environment_mass[index], prepared.environment_features[index],
        prepared.group_support[index], None if prepared.schedule_member is None else prepared.schedule_member[index],
        None if prepared.schedule_geometry is None else prepared.schedule_geometry[index], prepared.intervention,
    ) for index, name in enumerate(operations)}
