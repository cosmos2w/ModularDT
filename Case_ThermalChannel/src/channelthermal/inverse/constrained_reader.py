"""Current-field and original-member reads of one prescribed Thermal design."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from honf_forward_core.interaction_reused_member_routing.anchored import observe_applied_member_reads

from .local_assembly_assessment import LocalNativeAssessment
from .local_assembly_data import TEACHER_IDENTITY


class _NativeReadCapture:
    """Gather the public cells across the actual native decoder tiles."""

    def __init__(self, compiler, *, organization):
        self.positions = compiler.positions
        self.cell_indices = compiler.cell_indices
        self.public_row = np.full(compiler.domain["nx"] * compiler.domain["ny"], -1, dtype=np.int64)
        self.public_row[self.cell_indices] = np.arange(len(self.cell_indices))
        self.seen = np.zeros(len(self.cell_indices), dtype=bool)
        self.tiles = 0
        self.seconds = 0.0
        self.weights = None
        self.prepared = None
        self.keep_organization = organization

    def __call__(self, prepared, query, keys, coefficients):
        started = perf_counter()
        self.tiles += 1
        if query.batch_size != 1 or query.query_ids is None:
            raise ValueError("Thermal member reads require one native scene and explicit cell IDs.")
        cells = query.query_ids[0].cpu().numpy()
        active = np.flatnonzero(query.query_mask[0].cpu().numpy())
        if np.any(cells[active] < 0) or np.any(cells[active] >= len(self.public_row)):
            raise ValueError("An active Thermal query ID is outside the declared native cells.")
        public_rows = self.public_row[cells[active]]
        keep = public_rows >= 0
        rows, public_rows = active[keep], public_rows[keep]
        if rows.size:
            self._capture_rows(prepared, query, keys, coefficients, rows, public_rows)
        self.seconds += perf_counter() - started

    def _capture_rows(self, prepared, query, keys, coefficients, rows, public_rows):
        xy = query.coordinates[0].cpu().numpy()[rows]
        if not np.array_equal(xy, self.positions[public_rows].astype(xy.dtype)):
            raise ValueError("The native member read coordinates disagree with the declared physical cells.")
        if self.seen[public_rows].any() or len(np.unique(public_rows)) != len(public_rows):
            raise ValueError("A public cell was visited more than once by the native member reader.")
        values = coefficients.detach().cpu().numpy()
        if self.weights is None:
            scene = prepared.scene
            self.module_ids = scene.module_ids[0].cpu().numpy().copy()
            self.environment_ids = scene.environment_ids[0].cpu().numpy().copy()
            if self.keep_organization:
                self.prepared = prepared
            count = len(self.module_ids) + len(self.environment_ids)
            self.weights = np.zeros((len(self.cell_indices), count), dtype=values.dtype)
        packed = keys.cpu().numpy()
        count = self.weights.shape[1]
        bounds = np.searchsorted(packed, np.stack((rows * count, (rows + 1) * count), axis=-1))
        for public, (start, end) in zip(public_rows, bounds, strict=True):
            self.weights[public, packed[start:end] % count] = values[start:end]
        self.seen[public_rows] = True

    def readout(self, field_valid):
        if not self.seen.all():
            missing = self.cell_indices[~self.seen].tolist()
            raise ValueError(f"The native member reader omitted public cells {missing}.")
        if not np.isfinite(self.weights).all() or np.any(self.weights < 0):
            raise ValueError("Applied Thermal member coefficients must be finite and nonnegative.")
        module, environment = np.split(self.weights, [len(self.module_ids)], axis=-1)
        module_mass = module.sum(-1, dtype=np.float64)
        shares = np.divide(module, module_mass[:, None], out=np.zeros_like(module), where=module_mass[:, None] > 0)
        return {
            "module_coefficients": module,
            "environment_coefficients": environment,
            "strength": module_mass.astype(module.dtype),
            "environment_strength": environment.sum(-1, dtype=np.float64).astype(environment.dtype),
            "shares": shares,
            "available": np.asarray(field_valid, dtype=bool).any(-1) & (module_mass > 0),
            "module_ids": self.module_ids,
            "environment_ids": self.environment_ids,
        }


def _organization_evidence(prepared, domain, metadata):
    """Serialize actual packed E addresses and final-cycle gates for the HONF plotter."""
    scene = prepared.scene
    arrays = {
        "module_xy": scene.module_coordinates[0].cpu().numpy().copy(),
        "module_ids": scene.module_ids[0].cpu().numpy().copy(),
        "module_mask": scene.module_mask[0].cpu().numpy().copy(),
        "environment_xy": scene.environment_coordinates[0].cpu().numpy().copy(),
        "environment_ids": scene.environment_ids[0].cpu().numpy().copy(),
        "domain_bounds": np.asarray([0.0, domain["lx"], 0.0, domain["ly"]]),
        "radius": np.asarray(domain["module_radius"]),
    }
    member_ids = np.r_[arrays["module_ids"], arrays["environment_ids"]]
    directory = prepared.e_access_directory
    for mode in ("full", "restricted"):
        packed = getattr(directory, mode)
        offsets = packed.offsets[0].cpu().numpy()
        cols = packed.member_index.cpu().numpy()
        stored_ids = packed.original_id.cpu().numpy()
        if not np.array_equal(member_ids[cols], stored_ids) or not np.array_equal(
            packed.is_module.cpu().numpy(), cols < scene.num_modules
        ):
            raise ValueError("Prepared Thermal access rows disagree with original member and role IDs.")
        rows = np.repeat(np.arange(scene.num_environment_tokens), np.diff(offsets))
        weights = packed.access_weight.cpu().numpy()
        dense = np.zeros((scene.num_environment_tokens, len(member_ids)), dtype=weights.dtype)
        dense[rows, cols] = weights
        arrays[f"C_{mode}"] = dense

    route_metadata = {stage["stage"]: stage for stage in prepared.context_stage_metadata}
    routes = {}
    original_by_role = {"m": scene.module_ids, "e": scene.environment_ids}
    for route, stage in prepared.final_applied_context_stages.items():
        snapshot, gate = stage["snapshot"], stage["incidence"]
        if snapshot is None:
            continue
        if gate is None:
            gate = snapshot.applied_incidence
        if gate is None:
            continue
        receivers, donors = original_by_role[route[0]], original_by_role[route[1]]
        if not snapshot.destination_ids.equal(receivers) or not snapshot.donor_ids.equal(donors):
            raise ValueError("Actual Thermal context gates disagree with original receiver or donor IDs.")
        stage_id = snapshot.stage_identity
        arrays[f"context_{stage_id.replace('/', '_')}"] = gate[0].cpu().numpy().copy()
        routes[route] = {
            "stage": stage_id,
            "source_state_version": route_metadata[stage_id]["source_state_version"],
            "application": route_metadata[stage_id]["application"],
            "receiver_role": route[0].upper(),
            "donor_role": route[1].upper(),
        }
    metadata["contextual_stages"] = routes
    metadata["route_provenance"] = {
        route: entry["stage_identity"] for route, entry in prepared.anchored_route_provenance.items()
    }
    return {"arrays": arrays, "metadata": metadata}


class SourceReader(LocalNativeAssessment):
    """Replay one legal source and optionally retain its prepared organization."""

    def read(self, members, re, *, requests=(), case_key="generated_revision_source", organization=False):
        """Return ``((receipt, dense_fields), applied_reads)`` from the same forward pass.

        The coefficients and masses include every public query cell visited by
        the native reader. ``available`` restricts prior input to cells with a
        realized fluid value and positive module mass. If a required support
        is absent, the replay precheck returns its receipt and no read data.
        """
        started = perf_counter()
        compiler = self.original.compiler
        capture = _NativeReadCapture(compiler, organization=organization)
        with observe_applied_member_reads(capture):
            replay = self.replay(np.asarray(members, dtype=np.float64), re, requests=requests, case_key=case_key)
        receipt, dense = replay
        if dense is None:
            return replay, None

        phase = perf_counter()
        reads = capture.readout(receipt["valid"])
        reads.update(query_ids=compiler.query_ids, cell_indices=compiler.cell_indices, positions=compiler.positions)
        times = {"member_read_capture_in_native_replay": capture.seconds, "readout": perf_counter() - phase}
        if organization:
            phase = perf_counter()
            metadata = {
                "case": case_key,
                "partition": "inverse source",
                "epoch": TEACHER_IDENTITY["epoch"],
                "checkpoint": str(self.original.root / "teacher/latest_snapshot.pt"),
                "inference_weights": TEACHER_IDENTITY["weights"],
                "averaging_contributions": TEACHER_IDENTITY["averaging_contributions"],
                "coordinate_units": "Thermal native coordinates",
                "reynolds_number": float(re),
                "applied_query_read_mode": "full",
                "restricted_directory_retained_mass_setting": self.original._model.core.retained_mass,
            }
            reads["organization"] = _organization_evidence(capture.prepared, compiler.domain, metadata)
            times["organization_evidence"] = perf_counter() - phase
        times["elapsed_including_native_replay"] = perf_counter() - started
        reads["timing_seconds"] = times
        reads["work"] = {
            "native_field_calls": 1,
            "additional_reader_calls": 0,
            "native_tiles_observed": capture.tiles,
            "public_query_rows_captured": int(capture.seen.sum()),
            "additional_backward_calls": 0,
        }
        return replay, reads


def save_organization(evidence, destination: Path):
    """Write the native organization NPZ and adjacent plotter metadata JSON."""
    destination = Path(destination).with_suffix(".npz")
    np.savez_compressed(destination, **evidence["arrays"])
    destination.with_suffix(".json").write_text(
        json.dumps(evidence["metadata"], indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
