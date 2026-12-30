"""Frozen epoch-5000 Thermal measurements for each realized transport state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_forward_core.interaction_reused_member_routing.anchored import observe_applied_member_reads
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.relation_anchored_inference import restore_relation_anchored_predictor

from ..native_design import build_native_design, build_native_field_inputs, score_native_design
from ..native_observations import native_cell_center_stencil
from .assembly_bank import CONTROLS, DOMAIN, FIXED_CONDITIONS, RequestCompiler
from .assembly_evaluation import _PUBLIC_FIELDS
from .constrained_reader import _organization_evidence
from .local_assembly import QUERY_IDS
from .local_assembly_assessment import _geometry_support, _numbers, _reduction_values

TRANSPORT_TEACHER_RUN = "2026-12-14_Protected_Factual_Response_Retained_Activations_Thermal_Train600_Fresh_R17_22"
TRANSPORT_TEACHER_EPOCH = 5000
TRANSPORT_TEACHER_WEIGHTS = "averaged"


@dataclass
class _PrescribedCells:
    """Physical inputs for batched prediction, without fitted request statistics."""

    domain: dict
    controls: tuple
    fixed_conditions: dict
    cell_indices: np.ndarray
    positions: np.ndarray
    normalized_positions: np.ndarray
    query_ids: tuple


@dataclass(frozen=True)
class TransportObservation:
    """The realized native public fields and the aligned optional read coefficients.

    Invalid field slots retain their numerical decoder outputs and have
    `valid=False`. Original member IDs label columns in the input order.
    Coefficients and masses are preserved for every observed cell, with
    conditional shares exposed only on valid rows with positive module mass.
    """

    fields: np.ndarray
    valid: np.ndarray
    fluid: np.ndarray
    native_support: np.ndarray
    members: np.ndarray
    member_ids: tuple[int | str, ...]
    query_ids: tuple[str, ...]
    cell_indices: np.ndarray
    positions: np.ndarray
    identity: dict
    timing_seconds: dict
    work: dict
    shares: np.ndarray | None = None
    module_mass: np.ndarray | None = None
    environment_mass: np.ndarray | None = None
    organization_available: np.ndarray | None = None
    module_coefficients: np.ndarray | None = None
    environment_coefficients: np.ndarray | None = None
    environment_ids: np.ndarray | None = None


class _AppliedReadCapture:
    """Collect only the needed cell coefficients from the actual decoder tiles."""

    def __init__(self, targets, *, keep_prepared=False):
        self.lookup, self.positions, self.corner_indices, self.corner_weights = targets
        self.keep_prepared = keep_prepared
        self.prepared = None
        self.weights = None
        self.tiles = 0

    def __call__(self, prepared, query, keys, coefficients):
        self.tiles += 1
        scene = prepared.scene
        count = scene.num_modules + scene.num_environment_tokens
        if self.weights is None:
            self.weights = coefficients.new_zeros((query.batch_size, len(self.positions), count))
            self.seen = torch.zeros(self.weights.shape[:2], device=coefficients.device, dtype=torch.int32)
            self.coordinates_match = torch.ones((), device=coefficients.device, dtype=torch.bool)
            self.member_slots = torch.arange(count, device=coefficients.device)
            self.scene = scene
            if self.keep_prepared:
                self.prepared = prepared

        # Query IDs are physical grid indices even in a sparse or padded tile.
        wanted = self.lookup[query.query_ids]
        batch, row = ((wanted >= 0) & query.query_mask).nonzero(as_tuple=True)
        if row.numel() == 0:
            return
        target = wanted[batch, row]
        self.coordinates_match.logical_and_((query.coordinates[batch, row] == self.positions[target]).all())
        self.seen.view(-1).index_add_(0, batch * len(self.positions) + target, torch.ones_like(row, dtype=torch.int32))

        # The observer reports sorted (batch, query, slot) keys for actual
        # coalesced paths, indexed within this tile's own query width.
        destination = (batch * query.num_queries + row) * count
        requested = destination[:, None] + self.member_slots
        if keys.numel():
            index = torch.searchsorted(keys, requested).clamp_max(keys.numel() - 1)
            self.weights[batch, target] = torch.where(keys[index] == requested, coefficients[index], 0.0)

    def readout(self, source_ids):
        if self.weights is None or not bool((self.seen == 1).all()) or not bool(self.coordinates_match):
            raise ValueError("The applied reader did not visit each declared physical cell exactly once.")
        if not torch.equal(self.scene.module_ids, source_ids):
            raise ValueError("Applied Thermal reads have different original member columns.")
        data = self.weights[:, self.corner_indices]
        sampled = (data * self.corner_weights[None, ..., None]).sum(-2).cpu().numpy()
        if not np.isfinite(sampled).all() or np.any(sampled < 0):
            raise ValueError("Applied Thermal coefficients must be finite and nonnegative.")
        modules = self.scene.num_modules
        return sampled[..., :modules], sampled[..., modules:], self.scene.environment_ids.cpu().numpy()


def _member_identity(member_ids, count):
    if member_ids is None:
        return tuple(range(count)), np.arange(count, dtype=np.int64)
    values = tuple(int(value) if isinstance(value, np.integer) else value for value in member_ids)
    if len(values) != count or len(set(values)) != count:
        raise ValueError("Each original Thermal member needs a unique ID in the input order.")
    if all(type(value) is int and value >= 0 for value in values):
        return values, np.asarray(values, dtype=np.int64)
    if not all(isinstance(value, str) and value for value in values):
        raise ValueError("Thermal member IDs must be nonnegative integers or nonempty strings.")
    slot_by_id = {value: slot for slot, value in enumerate(sorted(values))}
    return values, np.asarray([slot_by_id[value] for value in values], dtype=np.int64)


class TransportReader:
    """Read fresh prescribed inputs through the completed averaged Thermal model."""

    def __init__(self, round1_root: Path, checkpoint: Path, *, device):
        self.compiler = RequestCompiler(Path(round1_root))
        if self.compiler.query_ids != QUERY_IDS or len(np.unique(self.compiler.cell_indices)) != len(QUERY_IDS):
            raise ValueError("The Thermal transport reader needs the original 32 distinct public cells.")
        self._configure(checkpoint, device)

    @classmethod
    def from_native_cells(cls, checkpoint, cells, *, device, domain=DOMAIN, controls=CONTROLS,
                          conditions=FIXED_CONDITIONS):
        """Bind exact native stencils, with IDs supplied by the caller at each read_batch."""
        cells = np.asarray(cells)
        controls = tuple(controls)
        if (domain != DOMAIN or conditions != FIXED_CONDITIONS or not controls
                or not set(controls) <= set(CONTROLS)):
            raise ValueError("Unsupported domain or boundary conditions for the frozen Thermal predictor")
        nx, ny = domain["nx"], domain["ny"]
        if (cells.ndim != 1 or not len(cells) or cells.dtype.kind not in "iu"
                or np.any(cells < 0) or np.any(cells >= nx * ny) or len(np.unique(cells)) != len(cells)):
            raise ValueError("Expected distinct native Thermal cell indices")
        cells = cells.astype(np.int64)
        axes = np.array([domain["lx"], domain["ly"]])
        xy = (np.column_stack((cells % nx, cells // nx)) + .5) * axes / (nx, ny)
        reader = cls.__new__(cls)
        reader.compiler = _PrescribedCells(dict(domain), controls, dict(conditions), cells,
                                            xy, xy / axes, tuple(f"cell_{i:04d}" for i in cells))
        reader._configure(checkpoint, device)
        return reader

    def _configure(self, checkpoint, device):
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        self.device = torch.device(device)
        self._provider = None
        self.last_batch_timing = {}
        self.last_batch_work = {}

    def select_provider(self, *, epoch, weights):
        """Choose explicit inference weights before loading a prescribed scene."""
        if self._provider is not None or "model" in vars(self):
            raise ValueError("The provider of an existing reader cannot change.")
        if type(epoch) is not int or epoch < 1 or weights not in ("raw", "averaged"):
            raise ValueError("Expected a positive epoch and raw or averaged inference weights.")
        self._provider = epoch, weights

    @cached_property
    @torch.inference_mode(False)
    def model(self):
        saved = load_trusted_checkpoint(self.checkpoint, map_location="cpu")
        recipe = saved["experiment_identity"]["recipe"]
        average = saved.get("parameter_averaging_state") or {}
        expected_epoch, weights = self._provider or (TRANSPORT_TEACHER_EPOCH, TRANSPORT_TEACHER_WEIGHTS)
        if saved["epoch"] != expected_epoch:
            raise ValueError(f"Expected Thermal epoch {expected_epoch}, received {saved['epoch']}.")
        if self._provider is None and (recipe["name"], saved["epoch"], average["start_epoch"], average["initialization_epoch"],
                average["last_completed_epoch"], average["half_life_epochs"], average["count"]) != (
                    TRANSPORT_TEACHER_RUN, expected_epoch, 1000, 1000, expected_epoch, 50.0, 4001):
            raise ValueError("The transport reader requires the terminal averaged Thermal R17-22 epoch-5000 checkpoint.")
        model = restore_relation_anchored_predictor(saved, device="cpu", weights=weights)
        if model.SCHEMA != "thermal_interaction_reused_detail_anchored_member_routing_adapter_v1":
            raise ValueError("A Thermal native predictor is required.")
        actual = dict(model.named_parameters(remove_duplicate=False))
        selected = average["parameters"] if weights == "averaged" else saved["model_state_dict"]
        if ((weights == "averaged" and actual.keys() != selected.keys())
                or any(not torch.equal(weight, selected[name]) for name, weight in actual.items())):
            raise ValueError("The restored Thermal parameters differ from the selected weights.")
        model = model.to(self.device).eval().requires_grad_(False)
        self._identity = {
            "run": recipe["name"],
            "checkpoint": str(self.checkpoint),
            "epoch": saved["epoch"],
            "weights": weights,
            "averaging_contributions": average.get("count", 0),
            "averaging_start_epoch": average.get("start_epoch"),
            "averaging_half_life_epochs": average.get("half_life_epochs"),
            "verified_parameter_tensors": len(actual),
            "adapter": model.SCHEMA,
            "read_mode": "full",
            "tau": 2.0,
        }
        return model

    @property
    def identity(self):
        _ = self.model
        return dict(self._identity)

    @cached_property
    def _public_coordinates(self):
        return torch.as_tensor(self.compiler.positions, dtype=torch.float32, device=self.device)[None]

    @cached_property
    def _native_coordinates(self):
        nx, ny, lx, ly = (self.compiler.domain[key] for key in ("nx", "ny", "lx", "ly"))
        x = np.linspace(0.0, lx, nx, endpoint=False) + 0.5 * lx / nx
        y = np.linspace(0.0, ly, ny, endpoint=False) + 0.5 * ly / ny
        xx, yy = np.meshgrid(x, y)
        return torch.as_tensor(
            np.column_stack((xx.ravel(), yy.ravel())), dtype=torch.float32, device=self.device
        )[None]

    @cached_property
    def _public_cells(self):
        return torch.as_tensor(self.compiler.cell_indices, dtype=torch.long, device=self.device)

    @cached_property
    def _capture_targets(self):
        domain = self.compiler.domain
        nx, ny, lx, ly = (domain[name] for name in ("nx", "ny", "lx", "ly"))
        positions = torch.tensor(self.compiler.positions[None], dtype=torch.float32)
        stencil = native_cell_center_stencil(positions, torch.tensor([[lx, ly]]), nx=nx, ny=ny)
        corners, weights = stencil.indices[0].numpy(), stencil.weights[0].numpy()
        active = weights > 0
        if not np.array_equal(corners[:, 0], self.compiler.cell_indices) or not np.all(weights[:, 0] == 1):
            raise ValueError("The public observation positions changed from their original native cell centres.")
        cells = np.unique(corners[active])
        lookup = np.full(nx * ny, -1, dtype=np.int64)
        lookup[cells] = np.arange(len(cells))
        xy = (np.column_stack((cells % nx, cells // nx)) + .5) * (lx / nx, ly / ny)
        mapped = np.where(active, lookup[corners], 0)
        return (
            torch.as_tensor(lookup, device=self.device),
            torch.as_tensor(xy, dtype=torch.float32, device=self.device),
            torch.as_tensor(mapped, device=self.device),
            torch.as_tensor(weights, device=self.device),
        )

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _design_config(self, members, reynolds):
        if members.ndim != 2 or members.shape[1] != 3 or not len(members) or not np.isfinite(members).all():
            raise ValueError("A Thermal transport state needs finite physical [x, y, heat] member records.")
        if reynolds not in self.compiler.controls:
            raise ValueError("Thermal transport requires a supported Reynolds number.")
        conditions = self.compiler.fixed_conditions
        return {
            "domain": self.compiler.domain,
            "layout": {"num_modules": len(members), "centers": members[:, :2], "heat_powers": members[:, 2]},
            "flow": {"re": reynolds, "u_in": conditions["u_in"]},
            "thermal": {name: value for name, value in conditions.items() if name != "u_in"},
            "local_module": {"n_interface_points": 64, "local_grid_size": 64},
        }

    def _observation(self, fields, fluid, supported, members, member_ids, timing, work, applied=None):
        valid = supported[:, None] & np.isfinite(fields)
        observation = TransportObservation(
            fields, valid, fluid, supported, members.copy(), member_ids, self.compiler.query_ids,
            self.compiler.cell_indices, self.compiler.positions, self.identity, timing, work,
        )
        if applied is None:
            return observation
        module, environment, environment_ids = applied
        module = module[:, :len(member_ids)].copy()
        mass = module.sum(-1, dtype=np.float64)
        available = valid.any(-1) & (mass > 0)
        shares = np.divide(module, mass[:, None], out=np.zeros_like(module), where=available[:, None])
        return replace(
            observation, shares=shares, module_mass=mass.astype(module.dtype),
            environment_mass=environment.sum(-1, dtype=np.float64).astype(environment.dtype),
            organization_available=available, module_coefficients=module,
            environment_coefficients=environment, environment_ids=environment_ids,
        )

    @torch.inference_mode()
    def read_batch(self, members, reynolds, *, member_ids=None, case_keys=None, organization=True, native_grid=False):
        """Measure the bound cells with either a compact union or all native receivers."""
        started = perf_counter()
        rows = [np.asarray(row, dtype=np.float64) for row in members]
        batch = len(rows)
        self.last_batch_timing = {}
        self.last_batch_work = {"native_field_calls": 0}
        if not batch:
            return []
        keys = tuple(case_keys) if case_keys is not None else tuple(f"transport:{idx}" for idx in range(batch))
        if len(keys) != batch:
            raise ValueError("Thermal case keys must align with the batch.")
        ids = [None] * batch if member_ids is None else member_ids
        identities = [_member_identity(labels, len(row)) for labels, row in zip(ids, rows, strict=True)]
        phase = perf_counter()
        model = self.model
        self._sync()
        timing = {"restore": perf_counter() - phase}
        phase = perf_counter()
        slots = max(len(row) for row in rows)
        inputs, heat, fluid = zip(*(
            build_native_field_inputs(self._design_config(row, control), self.compiler.positions, slots=slots)
            for row, control in zip(rows, reynolds, strict=True)
        ), strict=True)
        ids_array = np.full((batch, slots), -1, dtype=np.int64)
        for index, (_, numeric) in enumerate(identities):
            ids_array[index, :len(numeric)] = numeric
        device_tensor = lambda records: torch.as_tensor(np.stack(records), device=self.device)
        source_ids = torch.as_tensor(ids_array, device=self.device)
        structure = {name: device_tensor([scene[name] for scene in inputs]) for name in inputs[0]}
        structure["module_source_ids"] = source_ids
        heat = device_tensor(heat)
        self._sync()
        timing["native_inputs_and_transfer"] = perf_counter() - phase
        phase = perf_counter()
        xy = self._native_coordinates if native_grid else self._public_coordinates
        prepared = model.prepare_native(
            structure, xy.expand(batch, -1, -1),
            physical_heat=heat, local_query_points=None, ntheta=64, scene_key=keys,
            field_only=True, centered_field_only=True,
        )
        capture = _AppliedReadCapture(self._capture_targets) if organization else None
        self._sync()
        timing["native_prepare"] = perf_counter() - phase
        phase = perf_counter()
        with model.core.read_execution("full"), observe_applied_member_reads(capture):
            predicted, decoded, _ = model.apply_native_with_work_counts(prepared, heat)
        self._sync()
        timing["native_decode"] = perf_counter() - phase
        phase = perf_counter()
        field_tensor = predicted["pred_field"]
        mask_tensor = prepared.stencils["fluid"].valid
        if native_grid:
            field_tensor = field_tensor.index_select(1, self._public_cells)
            mask_tensor = mask_tensor.index_select(1, self._public_cells)
        fields = field_tensor.cpu().numpy()
        supported = np.stack(fluid) & mask_tensor.cpu().numpy()
        union_rows = prepared.union.unique_counts.cpu().numpy()
        applied = capture.readout(source_ids) if capture else None
        timing["output_transfer_and_capture_readout"] = perf_counter() - phase
        phase = perf_counter()
        self.last_batch_timing = timing
        from_core = {f"core_prepare_primary_{key}": int(value)
                     for key, value in prepared.organization.work_counts.items()}
        from_decode = {f"core_decode_primary_{key}": int(value) for key, value in decoded.items()}
        self.last_batch_work = {
            "native_field_calls": batch,
            "native_dispatches": 1,
            "native_union_rows": int(union_rows.sum()),
            "native_fluid_queries": batch * xy.shape[1],
            "native_local_pairs": int(prepared.query_batch.local_weights.numel()),
            "native_tiles_observed": capture.tiles if capture else 0,
            "member_routing_read_mode_full": batch,
            "additional_reader_calls": 0,
            **from_core,
            **from_decode,
        }
        if isinstance(self.compiler, _PrescribedCells):
            self.last_batch_work["native_union_rows_with_padding"] = int(prepared.union.grid_indices.numel())
        observations = [
            self._observation(
                fields[index], fluid[index], supported[index], rows[index], original, timing,
                {"native_field_calls": 1, "native_union_rows": int(union_rows[index]),
                 "native_fluid_queries": xy.shape[1], "additional_reader_calls": 0},
                None if applied is None else tuple(array[index] for array in applied),
            )
            for index, (original, _) in enumerate(identities)
        ]
        timing["readout"] = perf_counter() - phase
        timing["total"] = perf_counter() - started
        return observations

    @torch.inference_mode()
    def read_dense(self, members, reynolds, *, requests=(), member_ids=None, case_key="transport_replay",
                   organization=True, keep_organization=False):
        """Replay one accepted state using the authoritative full native scorer."""
        started = perf_counter()
        locations = self.compiler.positions
        cells = self.compiler.cell_indices
        members = np.asarray(members, dtype=np.float64)
        original, numeric = _member_identity(member_ids, len(members))
        design = build_native_design(
            self._design_config(members, reynolds), case_key, member_ids=tuple(map(str, original)), device=self.device,
        )
        if not np.array_equal(design.fluid_xy_source[cells], locations):
            raise ValueError("Authoritative Thermal replay resolved different public cell coordinates.")
        source_ids = torch.as_tensor(numeric[None], device=self.device)
        design = replace(design, structure={**design.structure, "module_source_ids": source_ids})
        masks, coverage = _geometry_support(design, self.compiler)
        minimum = self.compiler.metadata["minimum_requested_rectangle_fluid_fraction"]
        missing = sorted({
            support.name for request in requests for term in request.terms for support in term.supports
            if not coverage[support.name]["valid"]
            or (support.kind == "fluid_rectangle" and coverage[support.name]["fraction"] < minimum)
        })
        self._sync()
        timing = {"native_inputs_and_support": perf_counter() - started}
        if missing:
            timing["total"] = perf_counter() - started
            return None, {"coverage": coverage, "missing_support": missing, "timing_seconds": timing,
                          "work": {"native_field_calls": 0}}, None

        phase = perf_counter()
        model = self.model
        self._sync()
        timing["restore"] = perf_counter() - phase
        phase = perf_counter()
        capture = _AppliedReadCapture(self._capture_targets, keep_prepared=keep_organization) if organization else None
        with observe_applied_member_reads(capture):
            native = score_native_design(model, design, tau=2.0, mode="full")
        self._sync()
        timing["native_replay"] = perf_counter() - phase
        phase = perf_counter()
        fields = native["fields"]
        fluid_values = np.column_stack([fields[name]["prediction"].cpu().numpy().ravel()
                                        for name in _PUBLIC_FIELDS.values()])
        native_mask = fields["flow/u"]["mask"].cpu().numpy().ravel()
        material = fields["temperature/material"]
        material_values, material_mask = material["prediction"].cpu().numpy(), material["mask"].cpu().numpy()
        rectangles = {name: mask & native_mask for name, mask in masks.items()}
        for name, mask in rectangles.items():
            valid, total = int(mask.sum()), coverage[name]["total"]
            coverage[name] = {"valid": valid, "total": total, "fraction": valid / total if total else 0.0}
        coverage["all_present_disk_samples"]["valid"] = int(material_mask.sum())
        reductions = _reduction_values(coverage, minimum, rectangles, fluid_values, material_values, material_mask)
        applied = None if capture is None else tuple(array[0] for array in capture.readout(source_ids))
        work = {
            **native["work"], "native_field_calls": 1, "native_dispatches": 1, "additional_reader_calls": 0,
            "native_tiles_observed": capture.tiles if capture else 0,
        }
        observation = self._observation(
            fluid_values[cells], design.fluid_valid[cells], native_mask[cells],
            members, original, timing, work, applied,
        )
        dense = {
            "fields": fluid_values.reshape(design.ny, design.nx, -1),
            "mask": native_mask.reshape(design.ny, design.nx),
            "locations": locations,
            "material_temperature": material_values,
            "material_mask": material_mask,
        }
        if keep_organization and capture:
            metadata = {
                **observation.identity,
                "case": case_key, "partition": "inverse transport replay", "reynolds_number": float(reynolds),
                "inference_weights": observation.identity["weights"], "coordinate_units": "Thermal native coordinates",
                "applied_query_read_mode": "full", "restricted_directory_retained_mass_setting": model.core.retained_mass,
            }
            evidence = _organization_evidence(capture.prepared, self.compiler.domain, metadata)
            evidence["arrays"]["original_module_ids"] = np.asarray(original)
            dense["organization"] = evidence
        receipt = {
            "teacher": observation.identity, "coverage": coverage, "missing_support": [],
            "fields": _numbers(observation.fields), "valid": observation.valid.tolist(),
            "reductions": reductions, "work": work, "timing_seconds": timing,
        }
        timing["measurements"] = perf_counter() - phase
        timing["total"] = perf_counter() - started
        return observation, receipt, dense

    def replay(self, members, reynolds, **options):
        """Use the native replay receipt and arrays without unpacking the observation."""
        _, receipt, dense = self.read_dense(members, reynolds, **options)
        return receipt, dense
