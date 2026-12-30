"""Fixed-inventory Thermal design from prescribed inputs and frozen forward readings."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from honf_forward_core.interaction_reused_member_routing.anchored import observe_applied_address_reads
from honf_inverse_core.assembly.field_encoding import FieldObservation

from ..native_design import native_material_coordinates
from .assembly_bank import DOMAIN
from .field_honf_query import ThermalHONFQuery
from .field_progress import admissible_distance
from .field_reader import ProjectedValueReader
from .inventory_encoding import SLOTS
from .inventory_geometry import LOWER, POWER_ATOL, RANGE, UPPER, static_failures
from .inventory_reader import _AddressCapture
from .joint_chart import chart, project
from .material_observation import bind_material_temperature
from .spatial_conditions import AREA, FACTOR_MASK, XY
from .spatial_reader import SITES, visible_field_mask
from .transport_reader import _member_identity


def _site_union(sites, material=False):
    rows = np.asarray(tuple(sites))
    size = len(SITES) + (len(native_material_coordinates(64)[0]) if material else 0)
    if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu"
            or np.any(rows < 0) or np.any(rows >= size)):
        raise ValueError("Expected native cell IDs or rows of the selected material disk")
    return np.unique(rows.astype(int))


class ThermalChart:
    """Flat normalized displacements from the original prescribed order and resource law."""

    def __init__(self, source, sites=()):
        self.source = dict(source)
        self.root = np.array(source["members"], dtype=float)
        count = len(self.root)
        _member_identity(source["member_ids"], count)
        self.final = np.arange(SLOTS) < count
        self.active = np.zeros((SLOTS, 3), bool)
        locked = np.asarray(source["locked_axes"], bool)
        if locked.shape != self.root.shape or np.shape(source["locked_survival"]) != (count,):
            raise ValueError("Permissions must follow the prescribed member order")
        self.active[:count] = ~locked
        self.scales = np.broadcast_to(RANGE, self.root.shape)
        sites = tuple(sites)
        rows = _site_union(sites, material=True) if sites else np.empty(0, dtype=int)
        self.required = XY[rows[rows < len(XY)]]
        if self.failures(self.root):
            raise ValueError(f"Invalid Thermal origin: {self.failures(self.root)}")
        _, projection = chart(self.source, self.final, self.active, RANGE)
        self.projector = projection[:self.root.size, :self.root.size]
        self.lower = np.where(locked, 0., (LOWER - self.root) / RANGE).ravel()
        self.upper = np.where(locked, 0., (UPPER - self.root) / RANGE).ravel()
        self.linear = None
        if source["power_mode"] == "bounded":
            total = self.root[:, 2].sum()
            row = np.tile([0., 0., RANGE[2]], count)[None]
            low, high = source["power_bounds"]
            self.linear = row, np.array([[max(low, count) - total, min(high, 1.5 * count) - total]])

    def failures(self, layout):
        layout = np.asarray(layout, float)
        if layout.shape != self.root.shape:
            return ("inventory_changed",)
        fixed = self.source["power_mode"] == "fixed"
        low, high = self.source["power_bounds"]
        issues = static_failures(layout, allowed_counts=self.source["allowed_counts"],
                                 fixed_total=low if fixed else None, required_xy=self.required)
        if not low - POWER_ATOL <= layout[:, 2].sum() <= high + POWER_ATOL:
            issues += ("power_bounds",)
        if np.any((layout != self.root) & ~self.active[:len(layout)]):
            issues += ("locked_axis",)
        return issues

    def realize(self, x):
        """Project locks and resources in FP64 and reject collisions without moving other members."""
        x = np.asarray(x, float)
        if x.shape != (self.root.size,) or not np.isfinite(x).all():
            raise ValueError("Expected one finite normalized offset per original coordinate")
        step = (self.projector @ x).reshape(self.root.shape)
        if not step.any():
            return self.root.copy()
        values = np.zeros(self.active.shape)
        values[self.final] = self.root + self.scales * step
        layout = project(self.source, self.final, self.active, values)[self.final]
        return None if self.failures(layout) else layout

    def relocate(self, delta, *, cumulative=False):
        """Realize a displacement in diameters, preserving locks, geometry and loads.

        Cumulative layouts may contain several legal increments. The caller
        separately constrains each increment to two one-diameter moves.
        """
        delta = np.asarray(delta, float)
        if delta.shape != self.root[:, :2].shape or not np.isfinite(delta).all():
            raise ValueError("Expected a finite planar displacement for every original member")
        if not cumulative and (np.count_nonzero(delta.any(axis=1)) > 2
                               or (np.linalg.norm(delta, axis=1) > 1. + 1.e-12).any()):
            return None
        layout = self.root.copy()
        layout[:, :2] += (2. * DOMAIN["module_radius"]) * delta
        return None if self.failures(layout) else layout

    def motion(self, layout):
        layout = np.asarray(layout, float)
        if layout.shape != self.root.shape:
            raise ValueError("Expected the same physical inventory")
        return ((layout - self.root) / self.scales).ravel()

    def distance(self, left, right):
        return admissible_distance(self.source, left, right)


def _exterior(values, valid, cells, reynolds):
    """Scatter only observed factors to their original native rows."""
    dense = np.zeros(FACTOR_MASK.shape, dtype=values.dtype)
    mask = np.zeros_like(FACTOR_MASK)
    dense[cells] = values
    mask[cells] = valid & FACTOR_MASK[cells]
    return FieldObservation(dense, mask, XY, np.full(len(XY), AREA),
                            frame="thermal_native_cell_centers", scenario=float(reynolds))


def _material(raw, source, material_ids):
    exterior = _exterior(raw.fields, visible_field_mask(raw), SITES, source["reynolds"])
    return bind_material_temperature(
        raw.fields, raw.members, raw.member_ids, domain=DOMAIN, scenario=exterior.scenario,
        requested_members=material_ids, exterior=exterior,
    )


class FrozenThermalReader:
    """One resident forward model and charge ledger, with no learned search assets.

    The caller owns the physical archive. External observations use native row IDs.
    A requested heater adds its local-temperature rows after the native rows.
    """

    def __init__(self, checkpoint, *, device, ledger, quota, mode="on_demand", batch_size=16, profile=False):
        reader = ProjectedValueReader.from_prescribed(checkpoint, device=device, ledger=ledger, quota=quota)
        self.mode = mode
        self.query = ThermalHONFQuery(reader, mode=mode, batch_size=1 if mode == "full" else batch_size,
                                     ledger=ledger, quota=quota, profile=profile)
        self.native = reader.native
        self.last_work = {}
        self.last_timing = {}

    @property
    def identity(self):
        return self.native.identity

    @classmethod
    def from_provider(cls, checkpoint, *, epoch, weights, **options):
        """Bind an explicit development predictor while keeping historical defaults strict."""
        reader = cls(checkpoint, **options)
        reader.native.select_provider(epoch=epoch, weights=weights)
        return reader

    def read(self, source, layouts, sites, *, key, material_id=None):
        """Evaluate a batch in physical units. No call reuses a previous scene."""
        started = perf_counter()
        rows = _site_union(sites, material_id is not None)
        layouts = list(layouts)
        count = len(layouts)
        keys = [f"{key}:{i}" for i in range(count)]
        controls = [source["reynolds"]] * count
        labels = [source["member_ids"]] * count
        if material_id is None:
            result = self.query.read(keys, layouts, controls, labels, rows)
            self.last_work = result.work
            self.last_timing = result.timing
            fields = [_exterior(values, valid, rows, source["reynolds"])
                      for values, valid in zip(result.fields, result.valid, strict=True)]
        else:
            if material_id not in source["member_ids"] or not 1 <= count <= self.query.batch_size:
                raise ValueError("Material reads need a present heater and a single supported batch")
            observations = self.materials(source, layouts, (material_id,), key=key)
            fields = [obs.field for obs in observations]
            self.last_work = dict(self.native.last_batch_work, distinct_requested_sites=len(rows) * count)
            self.last_timing = dict(self.native.last_batch_timing)
        self.last_timing["seconds"] = perf_counter() - started
        return fields

    def materials(self, source, layouts, material_ids, *, key):
        """Bind several moving disks and the fixed exterior to one dense read per layout."""
        layouts = list(layouts)
        material_ids = tuple(material_ids)
        if (not 1 <= len(layouts) <= self.query.batch_size or not material_ids
                or len(set(material_ids)) != len(material_ids) or not set(material_ids) <= set(source["member_ids"])):
            raise ValueError("Expected a supported batch and distinct original heater IDs")
        keys = [f"{key}:{i}" for i in range(len(layouts))]
        self.query.counter._charge(keys, "dense_material")
        native = self.native.read_batch(layouts, [source["reynolds"]] * len(layouts),
                                        member_ids=[source["member_ids"]] * len(layouts),
                                        case_keys=keys, organization=False, native_grid=True)
        return [_material(raw, source, material_ids) for raw in native]

    def paths(self, source, sites, *, key, material_id=None):
        """Charge one parent read and retain the applied query, receiver and original donor slots.

        Column zero of indices contains native row IDs, including material rows.
        The compact raw field records its own cell_indices and is for capture audits only.
        """
        self.native._sync()
        start = perf_counter()
        rows = _site_union(sites, material_id is not None)
        if material_id is not None and material_id not in source["member_ids"]:
            raise ValueError("The selected heater is absent")
        _ = self.identity
        sparse = self.mode == "on_demand" and material_id is None
        native = self.query._bind(rows).native if sparse else self.native
        capture = _AddressCapture(native._capture_targets)
        profile = self.query.profile and native.device.type == "cuda"
        if profile:
            torch.cuda.reset_peak_memory_stats(native.device)
        self.query.counter._charge([key], "on_demand_paths" if sparse else "dense_paths")
        with observe_applied_address_reads(capture):
            raw = native.read_batch([source["members"]], [source["reynolds"]],
                                    member_ids=[source["member_ids"]], case_keys=[key],
                                    native_grid=not sparse, organization=True)
        observed, = capture.readout(raw)
        indices = observed.indices.copy()
        indices[:, 0] = observed.field.cell_indices[indices[:, 0]]
        keep = np.isin(indices[:, 0], rows)
        indices, values = indices[keep], observed.coefficients[keep]
        attached = rows[rows >= len(SITES)]
        if len(attached):
            material = _material(observed.field, source, (material_id,))
            added, coefficients = material.applied_paths(observed, attached)
            indices = np.vstack((indices, added))
            values = np.concatenate((values, coefficients))
        native._sync()
        self.last_work = dict(native.last_batch_work, distinct_requested_sites=len(rows), path_reads=1)
        if profile:
            self.last_work.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(native.device),
                                  peak_reserved_bytes=torch.cuda.max_memory_reserved(native.device))
        self.last_timing = dict(native.last_batch_timing, seconds=perf_counter() - start)
        return replace(observed, indices=indices, coefficients=values)

    @staticmethod
    def mass(paths, weights):
        """Aggregate measured module paths using the supplied physical support weights."""
        members = paths.field.members
        count = len(members)
        receivers = paths.environment_positions
        rows = np.asarray(list(weights))
        values = np.asarray(list(weights.values()), float)
        if (not len(rows) or rows.dtype.kind not in "iu" or rows.min() < 0
                or not np.isfinite(values).all() or (values < 0).any() or not values.sum() > 0):
            raise ValueError("Expected nonnegative observation weights with positive mass")
        query, receiver, donor = paths.indices.astype(np.int64).T
        selected = donor < count
        lookup = np.zeros(max(rows.max(), query.max(initial=0)) + 1)
        lookup[rows] = values
        mass = np.bincount(receiver[selected] * count + donor[selected],
                           weights=lookup[query[selected]] * paths.coefficients[selected],
                           minlength=len(receivers) * count).reshape(len(receivers), count)
        distances = np.linalg.norm(receivers[:, None] - members[None, :, :2], axis=-1)
        return mass, distances
