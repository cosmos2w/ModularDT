"""Request-independent site batches and sparse maps for public requests."""

from typing import NamedTuple

import numpy as np
import torch

from .field_encoding import GEOMETRIC_RESPONSE, GEOMETRY


class EffectSites(NamedTuple):
    members: torch.Tensor
    member_positions: torch.Tensor
    free: torch.Tensor
    reference: torch.Tensor
    leverage: torch.Tensor
    context: torch.Tensor
    receiving: torch.Tensor
    incident: torch.Tensor
    position: torch.Tensor
    standard: torch.Tensor
    valid: torch.Tensor
    projected: torch.Tensor
    projected_valid: torch.Tensor
    member_index: torch.Tensor
    member_receiver: torch.Tensor
    beta: torch.Tensor
    gamma: torch.Tensor
    gamma_valid: torch.Tensor
    receiver_index: torch.Tensor
    alpha: torch.Tensor
    environment: torch.Tensor


class EffectRequestRoutes(NamedTuple):
    edge: torch.Tensor
    factor: torch.Tensor
    weights: torch.Tensor
    lengths: torch.Tensor


def projected_value_chart(sources, owners, value_dim=None):
    """Pad distinct per-head values and indicate when each source provides them."""
    first = sources[0]
    widths = {source.projected_values.shape[-1] for source in sources
              if source.projected_values is not None}
    value_dim = (next(iter(widths)) if widths else 0) if value_dim is None else value_dim
    if value_dim < 0 or widths - {value_dim}:
        raise ValueError("All available projected donor values must share the supplied width")
    values = np.zeros((len(sources), owners, first.contrast.shape[-1], value_dim), "f")
    valid = np.zeros((len(sources), owners), bool)
    for i, source in enumerate(sources):
        if source.projected_values is not None and source.treatment not in (GEOMETRY, GEOMETRIC_RESPONSE):
            values[i, :len(source.members)] = source.projected_values
            valid[i, :len(source.members)] = True
    return values, valid


def _effect_arrays(sources, sites, owners, receiver_value_dim):
    sources, sites = tuple(sources), tuple(sites)
    if not sources or len(sources) != len(sites):
        raise ValueError("Expected one selected site list per prepared parent")
    first, count = sources[0], len(sources)
    sites = tuple(np.asarray(index, dtype=np.int64) if not len(index) else np.asarray(index) for index in sites)
    for source, index in zip(sources, sites, strict=True):
        if (index.ndim != 1 or not np.issubdtype(index.dtype, np.integer)
                or np.any(index < 0) or np.any(index >= len(source.position))):
            raise ValueError("Selected response sites must index physical positions in each current parent")
    max_owners = max(len(source.members) for source in sources)
    owners = max_owners if owners is None else owners
    if owners < max_owners:
        raise ValueError("The collated response batch is smaller than a scene's member count")
    receivers = max(len(source.receivers) for source in sources)
    queries = max(1, max(map(len, sites)))
    fields, dimensions = first.standard.shape[-1], first.position.shape[-1]
    axes = first.free.shape[-1]

    def pad(name, capacity):
        sample = getattr(first, name)
        output = np.zeros((count, capacity, *sample.shape[1:]), dtype=sample.dtype)
        for i, source in enumerate(sources):
            rows = getattr(source, name)
            output[i, :len(rows)] = rows
        return output

    projected, projected_valid = projected_value_chart(sources, owners, receiver_value_dim)
    arrays = dict(
        members=pad("members", owners), member_positions=pad("member_positions", owners),
        free=pad("free", owners), reference=pad("axis_reference", owners),
        leverage=np.zeros((count, owners, axes), "f"), receiving=pad("receiving", receivers),
        context=np.stack([source.context for source in sources]), projected=projected, projected_valid=projected_valid,
        incident=np.zeros((count, receivers, owners), "f"),
        position=np.zeros((count, queries, dimensions), "f"),
        standard=np.zeros((count, queries, fields), "f"),
        valid=np.zeros((count, queries, fields), bool),
    )
    paths = {name: [] for name in ("member_index", "member_receiver", "beta", "gamma", "gamma_valid",
                                   "receiver_index", "alpha", "environment")}
    receiver_offset = 0
    for i, (source, sites_i) in enumerate(zip(sources, sites, strict=True)):
        members = len(source.members)
        arrays["leverage"][i, :members] = source.projector.diagonal().reshape(members, axes)
        arrays["incident"][i, :len(source.receivers), :members] = source.effect_incidence
        arrays["position"][i, :len(sites_i)] = source.position[sites_i]
        arrays["standard"][i, :len(sites_i)] = source.standard[sites_i]
        arrays["valid"][i, :len(sites_i)] = source.observation.valid[sites_i]
        site, receiver, donor, mass = source.effect_paths(sites_i)
        group, inverse = np.unique(site * receivers + receiver, return_inverse=True)
        receiver_site, receiver_slot = np.divmod(group, receivers)
        direct = donor < members
        paths["member_index"].append(np.column_stack((np.full(direct.sum(), i), site[direct],
                                                     receiver[direct], donor[direct])))
        paths["member_receiver"].append(inverse[direct] + receiver_offset)
        paths["beta"].append(mass[direct])
        paths["gamma"].append(source.contrast[receiver[direct], donor[direct]])
        paths["gamma_valid"].append(source.contrast_valid[receiver[direct], donor[direct]])
        paths["receiver_index"].append(np.column_stack((np.full(len(group), i), receiver_site, receiver_slot)))
        alpha = np.bincount(inverse, weights=mass, minlength=len(group))
        environment = np.zeros((len(group), dimensions + 1), dtype=np.float64)
        env_offset = source.environment[donor[~direct] - members] - source.receivers[receiver[~direct]]
        env_features = np.column_stack((env_offset, np.ones(len(env_offset))))
        np.add.at(environment, inverse[~direct], env_features * mass[~direct, None])
        paths["alpha"].append(alpha.astype("f"))
        paths["environment"].append((environment / np.where(alpha[:, None] > 0., alpha[:, None], 1.)).astype("f"))
        receiver_offset += len(group)
    arrays.update({name: np.concatenate(chunks) for name, chunks in paths.items()})
    return arrays


def _site_tensors(arrays, device):
    return EffectSites(*(torch.as_tensor(arrays[name], device=device) for name in EffectSites._fields))


def _physical_source(source):
    if source.response_scene is None:
        raise ValueError("No physical response view was prepared for this current observation")
    return source.response_scene


def stack_effect_sites(sources, sites, device="cpu", *, owners=None, receiver_value_dim=None, physical=False):
    """Stack current observations in the caller's site order, with unavailable padding."""
    if physical:
        sources = tuple(map(_physical_source, sources))
    return _site_tensors(_effect_arrays(sources, sites, owners, receiver_value_dim), device)


def _request_routes(index, site, factor, row, weights, queries, capacity, groups, device):
    path_site = index[:, 0] * queries + index[:, 1]
    start = np.searchsorted(path_site, site)
    counts = np.searchsorted(path_site, site, side="right") - start
    atom = np.repeat(np.arange(len(site)), counts)
    path = start[atom] + np.arange(len(atom)) - (np.cumsum(counts) - counts)[atom]
    group = row[atom] * capacity + index[path, -1]
    order = np.argsort(group, kind="stable")
    lengths = np.bincount(group, minlength=groups * capacity)
    return EffectRequestRoutes(*(torch.as_tensor(value, device=device)
                                 for value in (path[order], factor[atom[order]], weights[atom[order]], lengths)))


def stack_effect_request(packets, device, owners, rows, receiver_value_dim=None, *, physical=False):
    """Map each public atom to raw state features, with signed quadrature once."""
    sources = tuple(packet.source for packet in packets)
    if physical:
        sources = tuple(map(_physical_source, sources))
    sites = tuple(np.unique(packet.atom_sites) for packet in packets)
    arrays = _effect_arrays(sources, sites, owners, receiver_value_dim)
    queries = arrays["position"].shape[1]
    records = []
    for i, (packet, selected) in enumerate(zip(packets, sites, strict=True)):
        atom_rows = packet.atom_rows
        placed = np.searchsorted(selected, packet.atom_sites) + i * queries
        # The field packet already applies soft quadrature and hard row
        # coefficients in its respective measures. Keep the coefficient lobes
        # available even when a satisfied guard has zero current violation.
        preference = packet.atoms[:, -3].astype(bool)
        coefficient = np.where(preference, packet.atoms[:, -6], packet.atoms[:, -9])
        residual = packet.rows[atom_rows, 2]
        demand = np.where(preference, coefficient, residual * np.sign(coefficient))
        lobes = np.column_stack((coefficient >= 0., coefficient < 0.,
                                 np.maximum(demand, 0.), np.maximum(-demand, 0.)))
        available = packet.rows[atom_rows, 10].astype(bool)
        weight = packet.atom_mass * available
        first, second = packet.atom_factors.T
        product = first != second
        # A product with two distinct factors contributes both channel
        # features under the same total measure. The outer row is still exact.
        weight = weight / (1. + product)
        active = weight > 0.
        other = product & active
        atom = np.r_[np.flatnonzero(active), np.flatnonzero(other)]
        records.append((placed[atom], np.r_[first[active], second[other]],
                        atom_rows[atom] + i * rows, (lobes[atom] * weight[atom, None]).astype("f")))
    site, factor, row, weights = (np.concatenate(chunks) for chunks in zip(*records, strict=True))
    member = _request_routes(arrays["member_index"], site, factor, row, weights, queries, owners,
                             len(packets) * rows, device)
    receiver = _request_routes(arrays["receiver_index"], site, factor, row, weights, queries,
                               arrays["receiving"].shape[1], len(packets) * rows, device)
    return _site_tensors(arrays, device), member, receiver
