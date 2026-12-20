"""Query-indexed joint paths and the matched Thermal route interventions."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack
from scipy.spatial.distance import cdist

from .inventory_encoding import SLOTS
from .inventory_routes import DOMAIN, environment_descriptors, reassign_donors

COMPILED_MOMENTS = "Compiled_Moment_Flow"
FROZEN_MOMENTS = "Frozen_R8_Moments"
SPATIAL_GEOMETRY = "Spatial_Geometry_Flow"
SPATIAL_MEMBER = "Spatial_Member_Flow"
SPATIAL_MARGINAL = "Spatial_Marginal_Flow"
SPATIAL_REASSIGNED = "Spatial_Reassigned_Flow"
SPATIAL_ROUTED = "Spatial_Routed_Flow"
SPATIAL_CONFIGURATIONS = (SPATIAL_GEOMETRY, SPATIAL_MEMBER, SPATIAL_MARGINAL, SPATIAL_REASSIGNED, SPATIAL_ROUTED)
CONFIGURATIONS = (COMPILED_MOMENTS, *SPATIAL_CONFIGURATIONS)


@dataclass(frozen=True)
class SpatialRoutes:
    matrix: csr_matrix
    environment: np.ndarray
    statistics: dict | None

    @property
    def donors(self):
        return SLOTS + len(self.environment)


def _matrix(indices, weights, queries, addresses, donors):
    q, a, i = indices.astype(np.int64, copy=False).T
    return coo_matrix((weights, (q, a * donors + i)), shape=(queries, addresses * donors)).tocsr()


def _marginals(indices, weights, queries, addresses, donors):
    q, a, i = indices.astype(np.int64, copy=False).T
    receiver = coo_matrix((weights, (q, a)), shape=(queries, addresses)).tocsr()
    donor = coo_matrix((weights, (q, i)), shape=(queries, donors)).tocsr()
    return receiver, donor


def _outer(receiver, donor, *, independent=False):
    """Cartesian products only within each query, formed from its active records."""
    slots = np.diff(donor.indptr)
    counts = np.diff(receiver.indptr) * slots
    begin = np.cumsum(counts, dtype=np.int64) - counts
    queries = np.repeat(np.arange(len(counts)), counts)
    offset = np.arange(len(queries)) - begin[queries]
    a = receiver.indptr[queries] + offset // slots[queries]
    d = donor.indptr[queries] + offset % slots[queries]
    mass = receiver.data[a] * donor.data[d]
    if independent:
        total = np.asarray(receiver.sum(axis=1)).ravel()
        mass /= total[queries]
    return np.column_stack((queries, receiver.indices[a], donor.indices[d])), mass


def _overlap(native, changed):
    total = float(native.sum(dtype=np.float64))
    same = float(native.minimum(changed).sum(dtype=np.float64))
    moved = float(abs(native - changed).sum(dtype=np.float64)) / 2
    return dict(total_mass=total, changed_mass=moved, unchanged_fraction=same / total if total else 1.,
                native_pairs=int(native.nnz), changed_pairs=int(changed.nnz))


def independent_paths(indices, weights, queries, addresses, members):
    """Preserve actual receiver and donor marginals separately for each role."""
    donors = members + addresses
    paths, masses, statistics = [], [], {}
    for role, chosen in (("M", indices[:, 2] < members), ("E", indices[:, 2] >= members)):
        original, mass = indices[chosen], weights[chosen].astype(np.float64)
        receiver, donor = _marginals(original, mass, queries, addresses, donors)
        new_paths, new_mass = _outer(receiver, donor, independent=True)
        native = _matrix(original, mass, queries, addresses, donors)
        changed = _matrix(new_paths, new_mass, queries, addresses, donors)
        new_receiver, new_donor = _marginals(new_paths, new_mass, queries, addresses, donors)
        delta_receiver = new_receiver - receiver
        delta_donor = new_donor - donor
        statistics[role] = dict(
            **_overlap(native, changed),
            receiver_max_error=float(np.max(abs(delta_receiver.data), initial=0.)),
            donor_max_error=float(np.max(abs(delta_donor.data), initial=0.)),
        )
        paths.append(new_paths)
        masses.append(new_mass)
    return np.concatenate(paths), np.concatenate(masses), statistics


def _geometry_kernel(positions, nodes, length, maximum=None):
    distance = cdist(positions, nodes)
    if maximum is None or maximum >= len(nodes):
        nearby = np.broadcast_to(np.arange(len(nodes)), distance.shape)
    else:
        # Physical coordinate order settles equal distances without relying on node slots.
        physical_order = np.lexsort(nodes.T[::-1])
        nearest = np.argsort(distance[:, physical_order], axis=1, kind="stable")[:, :maximum]
        nearby = physical_order[nearest]
    score = -.5 * (np.take_along_axis(distance, nearby, axis=1) / length) ** 2
    mass = np.exp(score - score.max(axis=1, keepdims=True))
    mass /= mass.sum(axis=1, keepdims=True)
    queries = np.broadcast_to(np.arange(len(positions))[:, None], nearby.shape)
    return coo_matrix((mass.ravel(), (queries.ravel(), nearby.ravel())), shape=distance.shape).tocsr()


def prepare_routes(observation, treatment, *, locks=None, key=""):
    """Return path coefficients without early receiver bins or donor aggregation."""
    field = observation.field
    n = len(field.members)
    q, a = len(field.fields), len(observation.environment_ids)
    native = observation.indices
    coefficients = observation.coefficients
    statistics = None
    if treatment == SPATIAL_ROUTED:
        indices, weights = native, coefficients
    elif treatment == SPATIAL_REASSIGNED:
        indices, weights, statistics = reassign_donors(observation, key=key, locks=locks)
        for role in statistics.values():
            role["unchanged_fraction"] = role["overlap"]
    elif treatment == SPATIAL_MARGINAL:
        indices, weights, statistics = independent_paths(native, coefficients, q, a, n)
    elif treatment in (SPATIAL_MEMBER, SPATIAL_GEOMETRY):
        length = float(np.sqrt(np.median(observation.environment_measure)))
        xy, environment = field.positions, observation.environment_positions
        anonymous_receivers = _geometry_kernel(xy, environment, length, maximum=4)
        if treatment == SPATIAL_MEMBER:
            _, donor = _marginals(native, coefficients, q, a, n + a)
            statistics = dict(receiver="geometry", donors="actual query marginals")
        else:
            # Each role has unit mass without looking at any HONF coefficients.
            module = _geometry_kernel(xy, field.members[:, :2], 2 * length)
            environment = _geometry_kernel(xy, environment, length, maximum=8)
            donor = hstack((module, environment), format="csr")
        indices, weights = _outer(anonymous_receivers, donor)
    else:
        raise ValueError(f"Unknown spatial routing treatment {treatment!r}")
    # The fixed source slots include a reserved birth slot. E indices remain distinct
    # from these slots and from their separate use as receivers.
    indices = indices.astype(np.int64, copy=True)
    indices[:, 2] += (indices[:, 2] >= n) * (SLOTS - n)
    geometry = environment_descriptors(observation).astype(np.float32)
    return SpatialRoutes(_matrix(indices, weights.astype(np.float32), q, a, SLOTS + a), geometry, statistics)


def contract_terms(routes, sites, basis, weight):
    """Integrate one signed side separately for every actual receiver and donor.

    A linear learned term map commutes with this reduction. Receiver and donor
    maps act on the corresponding physical records in the model after the join.
    The first column is the weighted measure and the remainder are term sums.
    """
    selected = routes.matrix[sites]
    edges, back = np.unique(selected.indices, return_inverse=True)
    compact = csr_matrix((selected.data, back, selected.indptr), shape=(len(sites), len(edges)))
    features = np.column_stack((weight, weight[:, None] * basis))
    sums = compact.T @ features
    return edges, sums
