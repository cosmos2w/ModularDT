"""Frozen Thermal HONF fields at native sites, with one receipt per issued scene."""

from collections import Counter
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .assembly_evaluation import _PUBLIC_FIELDS
from .redesign_service_reading import ServiceReader
from .spatial_reader import POSITIONS, SITES, visible_field_mask
from .transport_reader import _member_identity


@dataclass(frozen=True)
class ThermalHONFFields:
    """Unstandardized public fields [layout, site, channel], zero-filled outside valid."""

    fields: np.ndarray
    valid: np.ndarray
    sites: np.ndarray
    positions: np.ndarray
    teacher: dict
    work: dict
    timing: dict
    receipts: tuple
    channels = tuple(_PUBLIC_FIELDS)
    units = tuple(_PUBLIC_FIELDS.values())
    cell_area = (6 / 64) ** 2

    def supports(self, required):
        """Require every specified factor, including both factors of a product."""
        required = np.asarray(required)
        if required.shape != self.valid.shape[1:] or required.dtype != bool:
            raise ValueError("Expected a boolean site-by-channel requirement in returned order")
        return (self.valid | ~required).all(axis=(1, 2))


class ThermalHONFQuery:
    """Share a ProjectedValueReader's frozen weights and build a fresh scene per layout.

    No field, organization or scene caching. The caller owns exact reuse, mandatory
    support checks and fallback. Use a separate ledger from paid public observations.
    A full reference read is charged by the original reader through this ledger.
    """

    def __init__(self, reader, *, mode="on_demand", batch_size=4, ledger, quota, profile=False):
        if mode not in ("full", "dense", "on_demand"):
            raise ValueError("Expected full, dense or on_demand native Thermal reads")
        if type(batch_size) is not int or batch_size < 1 or ledger is None or type(quota) is not int:
            raise ValueError("A batch size, persistent ledger and layout quota are required")
        compiler = reader.native.compiler
        if not (np.array_equal(compiler.cell_indices, SITES) and np.array_equal(compiler.positions, POSITIONS)):
            raise ValueError("Expected the public Thermal spatial reader")
        self.reader = reader
        self.mode = mode
        self.batch_size = batch_size
        self.profile = profile
        self.counter = ServiceReader(reader.native, mode="batched_dense", ledger=ledger, quota=quota)

    def _bind(self, sites):
        # Keep the public reader's dense coordinates and telemetry untouched.
        reader = copy(self.reader)
        reader.native = native = copy(self.reader.native)
        reader.counter = self.counter
        if self.mode == "on_demand":
            compiler = native.compiler = copy(native.compiler)
            compiler.cell_indices = sites
            compiler.positions = POSITIONS[sites]
            compiler.normalized_positions = compiler.positions / (12, 6)
            compiler.query_ids = tuple(f"cell_{i:04d}" for i in sites)
            for name in ("_public_coordinates", "_public_cells", "_capture_targets"):
                native.__dict__.pop(name, None)
        return reader

    def _dispatch(self, reader, keys, members, reynolds, member_ids):
        if self.mode == "full":
            return [item[0].field for item in reader.read(keys, members, reynolds, member_ids)]
        self.counter._charge(keys, self.mode)
        return reader.native.read_batch(
            members, reynolds, member_ids=member_ids, case_keys=keys,
            organization=False, native_grid=self.mode == "dense",
        )

    def read(self, keys, members, reynolds, member_ids, sites):
        """One charge key, [member,3] array, Reynolds number and ID sequence per layout.

        Sites are native integer cells shared across layouts. Repeated sites and
        arbitrary ordering are restored after evaluating their ordered union.
        """
        source = self.reader.native
        source._sync()
        start = perf_counter()
        profile = self.profile and source.device.type == "cuda"
        if profile:
            torch.cuda.reset_peak_memory_stats(source.device)
        keys = tuple(keys)
        count = len(keys)
        if (not count or not count == len(members) == len(reynolds) == len(member_ids)
                or not all(isinstance(key, str) and key for key in keys)):
            raise ValueError("Every layout needs a key, physical members, Reynolds number and member IDs")
        sites = np.asarray(sites)
        if (sites.ndim != 1 or not len(sites) or sites.dtype.kind not in "iu"
                or np.any(sites >= len(SITES)) or np.any(sites < 0)):
            raise ValueError("Expected a nonempty vector of native Thermal cell indices")
        sites = sites.astype(np.int64)
        unique, first, inverse = np.unique(sites, return_index=True, return_inverse=True)
        order = first.argsort()
        union = unique[order]
        sparse = self.mode == "on_demand"
        selection = order.argsort()[inverse] if sparse else sites
        requested = union if sparse else SITES
        rows = [np.asarray(row, dtype=float) for row in members]
        for row, control, ids in zip(rows, reynolds, member_ids, strict=True):
            if ids is None:
                raise ValueError("Original member IDs are required")
            _member_identity(ids, len(row))
            source._design_config(row, control)
        teacher = source.identity  # Verify and restore once, before sharing weights.
        reader = self._bind(union)
        native = reader.native
        work = Counter(requested_sites=len(sites) * count, distinct_requested_sites=len(union) * count)
        timing = Counter()
        fields, valid, receipts = [], [], []
        for begin in range(0, count, self.batch_size):
            part = slice(begin, begin + self.batch_size)
            batch = keys[part]
            observations = self._dispatch(reader, batch, rows[part], reynolds[part], member_ids[part])
            native._sync()
            actual = native.last_batch_work
            if (actual["native_field_calls"] != len(batch) or actual["additional_reader_calls"]
                    or actual["native_fluid_queries"] != len(batch) * len(requested)):
                raise RuntimeError("Unexpected native evaluation count")
            work.update(actual)
            timing.update(native.last_batch_timing)
            for key, obs in zip(batch, observations, strict=True):
                if not np.array_equal(obs.cell_indices, requested):
                    raise RuntimeError("Native field site order changed")
                mask = obs.valid if self.mode == "full" else visible_field_mask(obs, requested)
                mask = mask[selection]
                fields.append(np.where(mask, obs.fields[selection], 0.))
                valid.append(mask)
                receipts.append(dict(task=key, mode=self.mode, valid_factors=int(mask.sum()), **obs.work))
            del observations, obs
        source._sync()
        if profile:
            work["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(source.device)
            work["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(source.device)
        result = ThermalHONFFields(np.stack(fields), np.stack(valid), sites, POSITIONS[sites], teacher,
                                   dict(work), dict(timing), tuple(receipts))
        result.timing["seconds"] = perf_counter() - start
        return result
