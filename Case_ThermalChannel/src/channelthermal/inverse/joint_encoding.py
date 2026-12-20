"""Bind source-only paths, signed interval demands and frozen response features."""

from collections import OrderedDict
from dataclasses import replace

import numpy as np
import torch

from honf_inverse_core.assembly.joint_coordinates import tangent

from .inventory_encoding import source_arrays
from .joint_response import Potential, Response, bounds, contract
from .spatial_encoding import _check_support, _spatial_condition, prepare_source
from .spatial_routes import SPATIAL_GEOMETRY, SPATIAL_MARGINAL, SPATIAL_REASSIGNED, SPATIAL_ROUTED


def route_treatment(configuration):
    return {"Geometry": SPATIAL_GEOMETRY, "Marginal": SPATIAL_MARGINAL,
            "Reassigned": SPATIAL_REASSIGNED, "Routed": SPATIAL_ROUTED}[configuration.split("_")[0]]


class JointEncoder:
    """Cache only observation-dependent features, never target bands or child fields."""

    @torch.inference_mode(False)
    def __init__(self, snapshot, normalization, configuration, guidance, *, derivative_root=None,
                 cache_bytes=16 << 20, packet_bytes=0):
        self.snapshot = snapshot
        self.configuration = configuration
        self.normalization = normalization
        self.prepared = prepare_source(snapshot, normalization, route_treatment(configuration),
                                       cache_bytes=cache_bytes)
        self.prepared.arrays["free"][-1] = True
        self.potential = Potential(snapshot.source, guidance)
        self.gradient = None
        self.cached = OrderedDict()
        self._term_keys = {}
        self._term_indices = {}
        self.packet_bytes = packet_bytes
        self._packets = OrderedDict()
        self._used = 0
        self.reassigned = {}
        self.permissions = {}
        self.available = np.zeros(len(self.prepared.valid), dtype=bool)
        if derivative_root is not None:
            self.gradient = self.potential.cache(derivative_root, self.prepared.valid)
            self.available[:] = True

    def _ensure_sites(self, rows):
        sites = sorted({term.site for row in rows for term in row.terms if not self.available[term.site]})
        if sites:
            if self.gradient is None:
                n = len(self.potential.members)
                self.gradient = np.zeros((len(self.available), len(self.potential.guidance.scale), n, 3), "f")
            self.gradient[sites] = self.potential.derivatives(sites, self.prepared.valid)
            self.available[sites] = True

    def _term_key(self, row):
        # Lattice and archive rows share immutable term tuples. Resolve equal
        # tuples once so lookup cost does not grow with the number of sites.
        if not self.packet_bytes:
            return (row.terms, 1.)
        identity = id(row.terms)
        if identity not in self._term_keys:
            token = self._term_indices.setdefault(row.terms, len(self._term_indices))
            self._term_keys[identity] = row.terms, token
        return self._term_keys[identity][1]

    def _derivative(self, row):
        key = self._term_key(row), row.scale
        if key not in self.cached:
            if len(self.cached) >= 4096:
                self.cached.popitem(last=False)
            self.cached[key] = contract(row, self.prepared.physical, self.gradient)
        return self.cached[key]

    def precompute(self, rows):
        rows = tuple(rows)
        self._ensure_sites(rows)
        for row in rows:
            self.prepared.get_row(row, self._term_key(row))
            self._derivative(row)

    @torch.inference_mode(False)
    def response(self, condition):
        _check_support(self.prepared, condition)
        levels = [self.prepared.get_row(row).level for row in condition.rows]
        return Response(self.potential, condition, self.prepared.physical, levels)

    def _source(self, source):
        if source is None or source is self.snapshot.source:
            return self.prepared
        old = self.snapshot.source
        if any(not np.array_equal(source[k], old[k]) for k in ("members", "reynolds")):
            raise ValueError("Cannot change the physical observation when overriding permissions")
        if self.prepared.configuration == SPATIAL_REASSIGNED:
            locks = np.column_stack((source["locked_survival"], source["locked_axes"]))
            original = np.column_stack((old["locked_survival"], old["locked_axes"]))
            if not np.array_equal(locks, original):
                key = locks.astype(bool).tobytes()
                if key not in self.reassigned:
                    self.reassigned[key] = prepare_source(replace(self.snapshot, source={**source, "member_ids": old["member_ids"]}),
                                                          self.normalization, SPATIAL_REASSIGNED,
                                                          cache_bytes=self.prepared.cache_bytes)
                return self.reassigned[key]
        return self.prepared

    def pack(self, condition, *, row_keys=None, ignore_intervals=False, source=None):
        current = self.snapshot.source if source is None else source
        key = (current["power_mode"], tuple(current["power_bounds"]), tuple(current["allowed_counts"]),
               tuple(current["locked_survival"]), np.asarray(current["locked_axes"], bool).tobytes())
        cache_key = (id(condition), key, ignore_intervals)
        if self.packet_bytes and cache_key in self._packets:
            self._packets.move_to_end(cache_key)
            return self._packets[cache_key][1]
        prepared = self._source(source)
        _check_support(prepared, condition)
        rows = condition.rows
        keys = (self._term_key(row) for row in rows) if row_keys is None else row_keys
        reads = [prepared.get_row(row, key) for row, key in zip(rows, keys, strict=True)]
        arrays = _spatial_condition(prepared, condition, reads)
        if key not in self.permissions:
            inputs = source_arrays(current)
            inputs["free"][-1] = True
            active = inputs["free"] & inputs["present"][:, None]
            constraints = [np.broadcast_to([0., 0., 1.], active.shape)] if inputs["fixed"] else []
            scales = self.normalization.get("coordinate_scales", np.ones(3))
            inputs["source_projector"] = tangent(active, scales, constraints).astype("f")
            self.permissions[key] = inputs
        arrays.update(self.permissions[key])
        if self.gradient is None or not self.available.all():
            self._ensure_sites(rows)
        jacobian, supported = zip(*(self._derivative(row) for row in rows), strict=True)
        intervals = bounds(rows, [read.level for read in reads])
        residual = np.clip(np.zeros(len(rows), "f"), *intervals.T)
        margins = np.where(np.isfinite(intervals), intervals, 0.)
        if ignore_intervals:
            # Remove the two endpoints, finite/closure flags and signed residual.
            arrays["groups"][:, -13:-7] = 0.
            residual.fill(0)
            margins.fill(0)
        arrays.update(jacobian=np.stack(jacobian), residual=residual, supported=np.asarray(supported),
                      margins=margins)
        if self.packet_bytes:
            # Keep the immutable condition alive while its identity is used for lookup.
            size = sum(value.nbytes for value in arrays.values())
            if size <= self.packet_bytes:
                while self._used + size > self.packet_bytes:
                    self._used -= self._packets.popitem(last=False)[1][2]
                self._packets[cache_key] = (condition, arrays, size)
                self._used += size
        return arrays
