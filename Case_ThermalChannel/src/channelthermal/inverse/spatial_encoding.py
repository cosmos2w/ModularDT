"""Compile a physical Thermal condition for online and sampled training use."""

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import csr_matrix

from honf_inverse_core.assembly.spatial_network import restore_model

from .inventory_encoding import CAPACITY, CENTER, MAX_ROWS, RANGE, SLOTS, receiver_features, row_features, source_arrays
from .inventory_routes import DOMAIN, NETWORK_BINS, _address_basis, _receiver_bins, environment_descriptors
from .spatial_conditions import FACTOR_MASK, NEUTRAL_SITES, XY
from .spatial_routes import (
    COMPILED_MOMENTS, FROZEN_MOMENTS, SPATIAL_CONFIGURATIONS, SpatialRoutes, contract_terms, prepare_routes,
)


@dataclass(frozen=True)
class _RowRead:
    groups: np.ndarray
    xy: np.ndarray
    level: float
    edge_index: np.ndarray
    edge_mass: np.ndarray
    edge_terms: np.ndarray


@dataclass
class PreparedSource:
    """Reusable source-only route tables and a bounded cache of contracted rows."""

    configuration: str
    arrays: dict
    physical: np.ndarray
    standard: np.ndarray
    valid: np.ndarray
    field_scale: np.ndarray
    cache_bytes: int = 0
    routes: SpatialRoutes | None = None
    moment_paths: tuple[csr_matrix, csr_matrix] | None = None
    _rows: OrderedDict = field(default_factory=OrderedDict)
    _bytes: int = 0

    def get_row(self, row, key=None):
        if self.cache_bytes <= 0:
            return _moment_read(self, row) if self.routes is None else _spatial_read(self, row)
        if key is None:
            key = row.terms, row.physical_multiplier if self.configuration == FROZEN_MOMENTS else 1.
        present = self._rows.get(key)
        if present is not None:
            self._rows.move_to_end(key)
            return present[0]
        value = _moment_read(self, row) if self.routes is None else _spatial_read(self, row)
        arrays = value if self.routes is None else vars(value).values()
        size = sum(item.nbytes for item in arrays if isinstance(item, np.ndarray))
        if size <= self.cache_bytes:
            while self._bytes + size > self.cache_bytes:
                _, (_, removed) = self._rows.popitem(last=False)
                self._bytes -= removed
            self._rows[key] = (value, size)
            self._bytes += size
        return value


def prepare_source(snapshot, normalization, configuration, *, cache_bytes=0):
    """Build a query index once, applying factor permissions before feature construction."""
    source, observation = snapshot.source, snapshot.observation
    current = observation.field
    if (current.fields.shape != FACTOR_MASK.shape or not np.array_equal(current.positions, XY)
            or not np.array_equal(current.cell_indices, np.arange(len(XY)))):
        raise ValueError("Spatial conditioning requires the full Thermal native site map in physical order")
    mean, scale = (np.asarray(normalization[key], dtype=np.float64) for key in ("field_mean", "field_std"))
    if mean.shape != (5,) or scale.shape != (5,) or not np.isfinite([mean, scale]).all() or (scale <= 0).any():
        raise ValueError("Expected finite training means and positive scales for the native field channels")
    valid = current.valid & FACTOR_MASK & np.isfinite(current.fields)
    physical = np.where(valid, current.fields, 0.).astype(np.float64)
    standard = np.where(valid, (physical - mean) / scale, 0.)
    result = PreparedSource(configuration, source_arrays(source), physical, standard, valid, scale, cache_bytes)
    if configuration in (COMPILED_MOMENTS, FROZEN_MOMENTS):
        descriptor = environment_descriptors(observation)
        bins = _receiver_bins(observation.environment_positions)
        paths = _address_basis(observation, observation.indices, observation.coefficients, descriptor, bins)
        result.moment_paths = tuple(csr_matrix(value) for value in paths)
    elif configuration in SPATIAL_CONFIGURATIONS:
        locks = np.column_stack((source["locked_survival"], source["locked_axes"]))
        result.routes = prepare_routes(observation, configuration, locks=locks, key=source["capture_id"])
    else:
        raise ValueError(f"Unknown spatial flow configuration {configuration!r}")
    return result


def _term_arrays(source, row):
    n = len(row.terms)
    sites = np.fromiter((t.site for t in row.terms), dtype=np.int64, count=n)
    weight = np.fromiter((t.weight for t in row.terms), dtype=np.float64, count=n)
    reference = np.fromiter((t.reference for t in row.terms), dtype=np.float64, count=n)
    selected = np.zeros((n, 5), dtype=bool)
    preference = np.zeros((n, 5), dtype=np.float64)
    has_preference = np.zeros(n, dtype=bool)
    for j, term in enumerate(row.terms):
        for k, factor in enumerate(term.factors):
            selected[j, factor] = True
            if term.preference is not None:
                preference[j, factor] = term.preference[k]
                has_preference[j] = True
    if not source.valid[sites][selected].all():
        raise ValueError("Invalid source factor in a spatial term")
    return sites, weight, reference, selected, preference, has_preference


def _term_basis(source, row):
    sites, weights, reference, selected, hint, has_hint = _term_arrays(source, row)
    physical = source.physical[sites]
    product = selected.sum(1) == 2
    raw = (physical * selected).sum(1)
    raw[product] = physical[product, 0] * (physical[product, 4] - reference[product])
    valid = source.valid[sites]
    auxiliary = np.where(valid[:, 0] & valid[:, 4], physical[:, 0] * physical[:, 4], 0.)
    auxiliary /= source.field_scale[0] * source.field_scale[4]
    standard_scale = selected @ source.field_scale
    standard_scale[product] = source.field_scale[0] * source.field_scale[4]
    target = (hint * selected).sum(1)
    target[product] = ((physical[product, 0] + hint[product, 0])
                       * (physical[product, 4] + hint[product, 4] - reference[product]) - raw[product])
    weight = weights * standard_scale
    xy = XY[sites] / DOMAIN
    centroid = (abs(weight) @ xy) / abs(weight).sum() if len(sites) else np.zeros(2)
    x, y = xy.T
    basis = np.column_stack((selected, source.standard[sites], valid, auxiliary, xy, xy - centroid,
                             x * x, x * y, y * y, raw / standard_scale, reference / source.field_scale[4],
                             product, hint / source.field_scale, has_hint, target / standard_scale))
    return sites, weight, basis.astype(np.float32), centroid.astype(np.float32), float(weights @ raw)


def _spatial_read(prepared, row):
    sites, signed, basis, xy, level = _term_basis(prepared, row)
    masses, features, indices, sides = [], [], [], []
    for side, sign in enumerate((1., -1.)):
        live = signed * sign > 0
        weight = abs(signed[live]).astype(np.float32)
        values = basis[live]
        sides.append(np.r_[weight.sum(), weight @ values])
        edge, terms = contract_terms(prepared.routes, sites[live], values, weight)
        mass = terms[:, 0]
        pos = mass > 0
        edge, mass, terms = edge[pos], mass[pos], terms[pos, 1:]
        masses.append(mass)
        features.append(terms / mass[:, None])
        a, i = np.divmod(edge, prepared.routes.donors)
        indices.append(np.column_stack((np.full(len(edge), side), a, i)).astype(np.int64))
    return _RowRead(np.stack(sides), xy, level, np.concatenate(indices), np.concatenate(masses),
                    np.concatenate(features))


def _moment_read(prepared, row):
    """Reproduce the old basis from sparse weights, masking both product factors."""
    sites, weight, shift, selected, hint, has_hint = _term_arrays(prepared, row)
    frozen = prepared.configuration == FROZEN_MOMENTS
    multiplier = row.physical_multiplier if frozen else 1.
    weight *= multiplier
    product = selected.sum(1) == 2
    if frozen and (len(sites) == 0 or not np.all(selected == selected[0]) or not np.all(shift == shift[0])):
        raise ValueError("The Frozen R8 reference requires one common factor transform per row")
    factor = selected.any(0)
    fields, mask = prepared.standard[sites], prepared.valid[sites]
    physical = prepared.physical[sites]
    auxiliary = np.where(mask[:, 0] & mask[:, 4], physical[:, 0] * (physical[:, 4] - shift), 0.)
    neutral = np.asarray(NEUTRAL_SITES)
    available = ~np.isin(neutral, sites)
    routes = [[], []]
    terms = [factor, [product.any(), shift[0] if len(shift) and np.all(shift == shift[0]) else 0.]]
    hints = []
    for sign in (1., -1.):
        abs_weight = (weight * sign).clip(min=0.)
        mass = abs_weight.sum()
        relative = abs_weight / max(mass, 1e-12)
        terms.extend(([mass, (relative @ auxiliary) / (prepared.field_scale[0] * prepared.field_scale[4])],
                      relative @ (XY[sites] / DOMAIN), relative @ fields, relative @ fields ** 2, relative @ mask))
        for out, matrix in zip(routes, prepared.moment_paths, strict=True):
            out.append(matrix[sites].T @ abs_weight)
        hints.extend((relative @ (hint / prepared.field_scale), [relative @ has_hint]))
    terms.extend(((prepared.standard[neutral] * available[:, None]).ravel(),
                  (prepared.valid[neutral] & available[:, None]).ravel()))
    m_routes = np.stack(routes[0]).reshape(2, NETWORK_BINS, -1)
    e_routes = np.stack(routes[1]).reshape(2, NETWORK_BINS, -1)
    e_mass = e_routes[..., 0]
    e_mean = np.divide(e_routes[..., 1:], e_mass[..., None], out=np.zeros_like(e_routes[..., 1:]),
                       where=e_mass[..., None] > 0.)
    return (np.concatenate(terms).astype(np.float32), np.pad(m_routes, ((0, 0), (0, 0), (0, SLOTS - m_routes.shape[-1]))),
            receiver_features(e_mass, e_mean), np.concatenate(hints).astype(np.float32))


def _bounds(row, multiplier=1.):
    low, high, lc, hc = row.low, row.high, row.low_closed, row.high_closed
    if multiplier < 0:
        low, high, lc, hc = high, low, hc, lc
    return row_features(dict(
        scale=row.scale * abs(multiplier), low=None if low is None else low * multiplier,
        high=None if high is None else high * multiplier, low_closed=lc, high_closed=hc, kind=row.role,
    ))


def _check_support(prepared, condition):
    if condition.impossible:
        raise ValueError("Cannot condition on an empty physical target")
    sites = np.asarray(condition.required_sites, dtype=np.int64)
    if not prepared.valid[sites].any(1).all():
        raise ValueError("A required spatial site is occluded or unavailable")
    if condition.required_factors:
        site, factor = zip(*condition.required_factors, strict=True)
        if not prepared.valid[site, factor].all():
            raise ValueError("A required spatial factor is unavailable")


def _spatial_condition(prepared, condition, reads):
    arrays = prepared.arrays.copy()
    xy, groups, indices, masses, terms = [], [], [], [], []
    for j, (row, read) in enumerate(zip(condition.rows, reads, strict=True)):
        mass = read.groups[:, :1]
        group = np.concatenate((np.log1p(mass / row.scale), read.groups[:, 1:] / (mass + 1e-6)), axis=1)
        shape = [row.dimension.endswith("length"), row.dimension.endswith("area")]
        controls = [row.mode == "absolute", row.hint_strength, np.arcsinh(read.level / row.scale), *shape]
        groups.append(np.r_[group.ravel(), _bounds(row), controls].astype(np.float32))
        xy.append(read.xy)
        indices.append(np.column_stack((np.full(len(read.edge_index), j, dtype=np.int64), read.edge_index)))
        masses.append(read.edge_mass / row.scale)
        terms.append(read.edge_terms)
    neutral = np.asarray(NEUTRAL_SITES)
    available = prepared.valid[neutral] & ~np.isin(neutral, condition.required_sites)[:, None]
    neutral_values = np.column_stack((XY[neutral] / DOMAIN, np.where(available, prepared.standard[neutral], 0), available))
    arrays.update(
        groups=np.stack(groups), group_xy=np.stack(xy), group_valid=np.ones(len(groups), dtype=bool),
        member_query_xy=((arrays["members"][:, :2] * RANGE[:2] + CENTER[:2]) / DOMAIN).astype(np.float32),
        edge_index=np.concatenate(indices), edge_terms=np.concatenate(terms), edge_mass=np.concatenate(masses),
        environment_nodes=prepared.routes.environment, neutral=neutral_values.astype(np.float32),
        neutral_valid=available.any(1),
    )
    arrays["edge_valid"] = np.ones(len(arrays["edge_index"]), dtype=bool)
    return arrays


def _moment_condition(prepared, condition, reads):
    arrays = prepared.arrays.copy()
    groups, paths, environment = [], [], []
    frozen = prepared.configuration == FROZEN_MOMENTS
    if len(condition.rows) > MAX_ROWS:
        raise ValueError(f"The fixed moment model accepts at most {MAX_ROWS} joint rows")
    for row, (fields, m_routes, e_routes, hint) in zip(condition.rows, reads, strict=True):
        multiplier = row.physical_multiplier if frozen else 1.
        values = np.r_[fields, _bounds(row, multiplier)]
        if not frozen:
            values = np.r_[values, hint, row.hint_strength, row.mode == "absolute"]
        elif row.mode != "relative" or row.hint_strength or any(t.preference is not None for t in row.terms):
            raise ValueError("The Frozen R8 transfer accepts relative rows without hints")
        groups.append(values)
        paths.append(m_routes)
        environment.append(e_routes)
    arrays["group_valid"] = np.arange(MAX_ROWS) < len(groups)
    for name, values in (("groups", groups), ("routes", paths), ("environment", environment)):
        values = np.stack(values).astype(np.float32)
        fixed = np.zeros((MAX_ROWS, *values.shape[1:]), dtype=np.float32)
        fixed[:len(values)] = values
        arrays[name] = fixed
    return arrays


def pack_condition(prepared, condition, *, row_keys=None):
    """Join current observation, request rows and permissions without child inputs."""
    _check_support(prepared, condition)
    keys = (None,) * len(condition.rows) if row_keys is None else row_keys
    reads = [prepared.get_row(row, key) for row, key in zip(condition.rows, keys, strict=True)]
    pack = _spatial_condition if prepared.routes is not None else _moment_condition
    return pack(prepared, condition, reads)


def _segment_indices(array):
    _, side, receiver, donor = array["edge_index"].T
    address_count = len(array["environment_nodes"])
    destinations = (("donor", 2 * donor + side, 2 * (SLOTS + address_count)),
                    ("receiver", 4 * receiver + 2 * (donor >= SLOTS) + side, 4 * address_count))
    return {key: value for name, indices, length in destinations for key, value in (
        (f"{name}_order", np.argsort(indices, kind="stable")),
        (f"{name}_lengths", np.bincount(indices, minlength=length)),
    )}


def conditioning(snapshot, condition, normalization, configuration):
    """Return one inference-ready input with its route-intervention receipt."""
    prepared = prepare_source(snapshot, normalization, configuration)
    arrays = pack_condition(prepared, condition)
    intervention = None
    if prepared.routes is not None:
        arrays.update(_segment_indices(arrays))
        _, side, receiver, donor = arrays["edge_index"].T
        mass = arrays["edge_mass"]
        intervention = {"roles": {}, "source_intervention": prepared.routes.statistics}
        for role, live in (("M", donor < SLOTS), ("E", donor >= SLOTS)):
            by_receiver = np.bincount(receiver[live], weights=mass[live])
            total = by_receiver.sum()
            intervention["roles"][role] = dict(
                signed_pair_count=int(live.sum()), receivers=int(np.count_nonzero(by_receiver)),
                donors=int(np.unique(donor[live]).size),
                positive_mass=float(mass[live & (side == 0)].sum()),
                negative_mass=float(mass[live & (side == 1)].sum()),
                largest_receiver_share=float(by_receiver.max(initial=0.) / total) if total else 0.,
            )
    return arrays, intervention


def _permute(array, permutation):
    array = array.copy()
    for key in ("members", "free", "valid", "present", "power", "member_query_xy"):
        if key in array:
            array[key] = array[key][permutation]
    for key in ("allowed", "patterns", "routes"):
        if key in array:
            array[key] = array[key][..., permutation]
    if "edge_index" in array:
        edge = array["edge_index"].copy()
        donor = edge[:, -1]
        is_module = donor < SLOTS
        donor[is_module] = np.argsort(permutation)[donor[is_module]]
        array["edge_index"] = edge
    return array


def stack_conditioning(items, permutations=None, device="cpu"):
    """Pad physical rows and exact pairs, preserving validity at tail batches."""
    arrays = tuple(items)
    if not arrays:
        raise ValueError("Cannot build an empty conditioning batch")
    if permutations is not None:
        arrays = tuple(_permute(a, p) for a, p in zip(arrays, permutations, strict=True))
    if "edge_index" in arrays[0]:
        rows = max(len(a["groups"]) for a in arrays)
        pairs = max(len(a["edge_index"]) for a in arrays)
        padded = []
        for a in arrays:
            extras = {}
            for names, length in ((["groups", "group_xy", "group_valid"], rows),
                                  (["edge_index", "edge_terms", "edge_mass", "edge_valid"], pairs)):
                for name in names:
                    values = a[name]
                    buffer = np.zeros((length, *values.shape[1:]), dtype=values.dtype)
                    buffer[:len(values)] = values
                    extras[name] = buffer
            item = dict(a, **extras)
            item.update(_segment_indices(item))
            padded.append(item)
        arrays = padded
    return {key: torch.as_tensor(np.stack([a[key] for a in arrays]), device=device) for key in arrays[0]}


def spatial_model(arrays, configuration, *, width=96, heads=4):
    dimensions = dict(member_dim=arrays["members"].shape[-1], global_dim=arrays["context"].shape[-1],
                      group_dim=arrays["groups"].shape[-1], width=width, heads=heads, max_members=CAPACITY)
    if "edge_index" in arrays:
        dimensions.update(term_dim=arrays["edge_terms"].shape[-1], environment_dim=arrays["environment_nodes"].shape[-1],
                          neutral_dim=arrays["neutral"].shape[-1])
    else:
        dimensions["address_dim"] = arrays["environment"].shape[-1]
    return restore_model(configuration, dimensions), dimensions
