"""Evaluate recorded Thermal assembly draws on their native physical supports."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.relation_anchored_inference import restore_relation_anchored_predictor

from ..native_design import build_native_design, score_native_design
from .assembly_bank import (
    DOMAIN,
    MEMBER_HIGH,
    MEMBER_LOW,
    MIN_CENTER_DISTANCE,
    RequestCompiler,
    ThermalAssemblyRequest,
    read_train_designs,
)

_MEMBER_SCALES = (DOMAIN["lx"], DOMAIN["ly"], MEMBER_HIGH[2] - MEMBER_LOW[2])
_PUBLIC_FIELDS = {
    "u": "flow/u",
    "v": "flow/v",
    "p": "flow/p",
    "omega": "flow/omega",
    "temperature": "temperature/fluid",
}
_OBSERVATION_FIELDS = {**_PUBLIC_FIELDS, "module_internal_temperature": "temperature/material"}
_TEACHER_RUN = "2026-12-14_Protected_Factual_Response_Retained_Activations_Thermal_Train600_Fresh_R17_22"
_TEACHER_EPOCH = 2138


def geometry_penalty(members: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Per-draw mean of squared normalized bound and pair-clearance violations.

    Members contain physical x, y and heat power. Normalize their bound margins
    by domain width, height and power range. Normalize the pair margin by the
    specified separation. Average pairs and members over their active support.
    """
    members = members.masked_fill(~active[..., None], 0.0)
    scales = members.new_tensor(_MEMBER_SCALES)
    below = ((members.new_tensor(MEMBER_LOW) - members).relu() / scales).square()
    above = ((members - members.new_tensor(MEMBER_HIGH)).relu() / scales).square()
    bounds = ((below + above).sum(-1) * active).sum(-1) / active.sum(-1).clamp_min(1)

    centers = members[..., :2]
    delta = centers[:, :, None] - centers[:, None, :]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    pairs = (active[:, :, None] & active[:, None, :]).triu(1)
    clearance = (1.0 - distance / MIN_CENTER_DISTANCE).relu().square()
    return bounds + (clearance * pairs).sum((-1, -2)) / pairs.sum((-1, -2)).clamp_min(1)


def _geometry(
    request: ThermalAssemblyRequest, members: np.ndarray, control: float, controls: tuple[float, ...]
) -> tuple[dict[str, float | None], list[str]]:
    margins = dict.fromkeys(
        ("x_lower", "y_lower", "power_lower", "x_upper", "y_upper", "power_upper", "pair_clearance")
    )
    if members.ndim != 2 or members.shape[1] != 3 or not np.isfinite(members).all():
        return margins, ["invalid_member_records"]

    failures = []
    if len(members) not in request.allowed_counts:
        failures.append("count_outside_request")
    if control not in controls:
        failures.append("unsupported_reynolds_number")
    if request.re is not None and control != request.re:
        failures.append("fixed_reynolds_number_changed")
    if request.fixed_members and not np.array_equal(members[: len(request.fixed_members)], request.fixed_members):
        failures.append("fixed_member_changed")

    if len(members):
        bounds = [*(members - MEMBER_LOW).min(axis=0), *(MEMBER_HIGH - members).min(axis=0)]
        for name, margin in zip(margins, bounds):
            margins[name] = float(margin)
    if len(members) > 1:
        left, right = np.triu_indices(len(members), k=1)
        delta = members[left, :2] - members[right, :2]
        distance = np.hypot(delta[:, 0], delta[:, 1])
        margins["pair_clearance"] = float(distance.min() - MIN_CENTER_DISTANCE)
    failures.extend(name for name, value in margins.items() if value is not None and value < 0.0)
    return margins, failures


def _interval_margin(value: float | None, lower: float | None, upper: float | None) -> float | None:
    if value is None:
        return None
    return min(
        value - lower if lower is not None else float("inf"), upper - value if upper is not None else float("inf")
    )


@dataclass(frozen=True)
class _StoredDesign:
    case_id: str
    members: np.ndarray
    control: float
    values: dict[str, float | None]


class Evaluator:
    """Score with the frozen averaged R17-22 epoch-2138 predictor and TRAIN lookup."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.compiler = RequestCompiler(self.root)

    @cached_property
    def _model(self):
        saved = load_trusted_checkpoint(self.root / "teacher/latest_snapshot.pt", map_location="cpu")
        recipe = saved["experiment_identity"]["recipe"]
        average = saved["parameter_averaging_state"]
        if (saved["epoch"], recipe["name"], average["start_epoch"], average["half_life_epochs"], average["count"]) != (
            _TEACHER_EPOCH,
            _TEACHER_RUN,
            1000,
            50.0,
            1139,
        ):
            raise ValueError("Expected the frozen Thermal R17-22 averaged epoch-2138 snapshot.")
        return restore_relation_anchored_predictor(saved, device="cpu", weights="averaged")

    @cached_property
    def _designs(self) -> list[_StoredDesign]:
        designs = []
        path = self.root / "dataset/train_factual_kpis.csv"
        with path.open() as reference:
            for design, kpis in zip(read_train_designs(self.root), csv.DictReader(reference), strict=True):
                if design["case_id"] != kpis["case_id"]:
                    raise ValueError("TRAIN design and factual outcome rows must agree in source order.")
                if design["use_as_unique_state"]:
                    designs.append(
                        _StoredDesign(
                            design["case_id"],
                            np.column_stack((design["centers"], design["heat_powers"])),
                            design["condition"]["re"],
                            {
                                name: float(kpis[name]) if kpis[name] else None
                                for name in self.compiler.metadata["terms"]
                            },
                        )
                    )
        return designs

    @cached_property
    def _designs_by_count(self) -> dict[int, list[_StoredDesign]]:
        designs: dict[int, list[_StoredDesign]] = {}
        for design in self._designs:
            designs.setdefault(len(design.members), []).append(design)
        return designs

    def _native_config(self, members: np.ndarray, control: float) -> dict[str, Any]:
        conditions = self.compiler.fixed_conditions
        return {
            "domain": self.compiler.domain,
            "layout": {"num_modules": len(members), "centers": members[:, :2], "heat_powers": members[:, 2]},
            "flow": {"re": control, "u_in": conditions["u_in"]},
            "thermal": {name: value for name, value in conditions.items() if name != "u_in"},
            "local_module": {"n_interface_points": 64, "local_grid_size": 64},
        }

    def _native_measurements(self, fields: dict[str, Any], xy: np.ndarray) -> dict[str, Any]:
        meta = self.compiler.metadata
        predictions = {
            name: fields[key]["prediction"].detach().cpu().numpy().ravel() for name, key in _OBSERVATION_FIELDS.items()
        }
        fluid = fields["flow/u"]["mask"].detach().cpu().numpy().ravel()
        material = fields["temperature/material"]["mask"].detach().cpu().numpy().ravel()
        cells = self.compiler.cell_indices
        point_indices = dict(zip(self.compiler.query_ids, cells, strict=True))

        coverage, masks = {}, {}
        x, y = xy.T
        for name, (xmin, xmax, ymin, ymax) in meta["rectangles"].items():
            rectangle = (xmin <= x) & (x < xmax) & (ymin <= y) & (y < ymax)
            masks[name] = rectangle & fluid
            valid, total = int(masks[name].sum()), int(rectangle.sum())
            coverage[name] = {"valid": valid, "total": total, "fraction": valid / total if total else 0.0}
        material_support = "all_present_disk_samples"
        masks[material_support] = material
        coverage[material_support] = {"valid": int(material.sum()), "total": int(material.size)}

        def reduce(field: np.ndarray, support: str, *, maximum: bool) -> float | None:
            if (
                support != material_support
                and coverage[support]["fraction"] < meta["minimum_requested_rectangle_fluid_fraction"]
            ):
                return None
            data = field[masks[support]]
            if not data.size or not np.isfinite(data).all():
                return None
            return float(data.max() if maximum else data.mean(dtype=np.float64))

        values: dict[str, float | None] = {}
        for name, term in meta["terms"].items():
            field, operator, support = predictions[term["field"]], term["operator"], term["support"]
            if operator == "point":
                cell = point_indices[support]
                coverage[support] = {"valid": int(fluid[cell]), "total": 1}
                values[name] = float(field[cell]) if fluid[cell] and np.isfinite(field[cell]) else None
            elif operator == "area_mean_inlet_minus_outlet":
                inlet, outlet = support.split(",")
                left, right = reduce(field, inlet, maximum=False), reduce(field, outlet, maximum=False)
                values[name] = left - right if left is not None and right is not None else None
            else:
                values[name] = reduce(field, support, maximum=operator == "maximum")

        panel = np.stack([predictions[name][cells] for name in _PUBLIC_FIELDS], axis=-1)
        available = fluid[cells] & np.isfinite(panel).all(axis=-1)
        return {
            "values": values,
            "coverage": coverage,
            "public_valid": available.tolist(),
            "public_fields": [
                row.tolist() if valid else [None] * len(_PUBLIC_FIELDS)
                for row, valid in zip(panel, available, strict=True)
            ],
        }

    def score(self, request: dict, members: list[list[float]], control: float) -> dict[str, Any]:
        """Check the recorded proposal once and return native values and signed margins."""
        start = perf_counter()
        compiled = self.compiler.parse(request)
        proposed = np.asarray(members, dtype=np.float64)
        geometry_margins, failures = _geometry(compiled, proposed, control, self.compiler.controls)
        times = {
            "geometry": perf_counter() - start,
            "restore": 0.0,
            "native_build": 0.0,
            "native_replay": 0.0,
            "measurements": 0.0,
        }
        result = {
            "valid_geometry": not failures,
            "geometry_margins": geometry_margins,
            "invalid_reasons": failures,
            "values": dict.fromkeys(self.compiler.metadata["terms"]),
            "coverage": {},
            "work": {},
            "public_fields": None,
            "public_valid": None,
            "timing_seconds": times,
        }
        if not failures:
            phase = perf_counter()
            model = self._model
            times["restore"] = perf_counter() - phase
            phase = perf_counter()
            with torch.no_grad():
                design = build_native_design(self._native_config(proposed, control), "assembly_draw", device="cpu")
                times["native_build"] = perf_counter() - phase
                phase = perf_counter()
                native = score_native_design(model, design, tau=2.0, mode="full")
                times["native_replay"] = perf_counter() - phase
            phase = perf_counter()
            result.update(self._native_measurements(native["fields"], design.fluid_xy_source), work=native["work"])
            times["measurements"] = perf_counter() - phase

        margins, native_violations, violations = {}, {}, {}
        for term in compiled.requirements:
            name = term.observable
            margin = _interval_margin(result["values"][name], term.lower, term.upper)
            margins[name] = margin
            native_violations[name] = max(0.0, -margin) if margin is not None else None
            violations[name] = native_violations[name] / self.compiler.scales[name] if margin is not None else None
        missing = [name for name, value in margins.items() if value is None] if not failures else []
        times["total"] = perf_counter() - start
        return {
            **result,
            "success": not failures and all(gap is not None and gap >= 0.0 for gap in margins.values()),
            "margins": margins,
            "native_violations": native_violations,
            "violations": violations,
            "missing_observables": missing,
        }

    def retrieve(self, request: dict) -> str | None:
        """Return the first eligible distinct TRAIN state with factual outcomes."""
        compiled = self.compiler.parse(request)
        for design in self._designs:
            if len(design.members) not in compiled.allowed_counts or (
                compiled.re is not None and design.control != compiled.re
            ):
                continue
            if any(not np.any(np.all(design.members == member, axis=1)) for member in compiled.fixed_members):
                continue
            margins = (
                _interval_margin(design.values[term.observable], term.lower, term.upper)
                for term in compiled.requirements
            )
            if all(gap is not None and gap >= 0.0 for gap in margins):
                return design.case_id
        return None

    def nearest(self, request: dict, members: list[list[float]], control: float) -> dict[str, Any]:
        """Find the smallest equal-count distances using unordered member matches.

        Coordinate RMS uses native length units. For the full state, scale the
        three member attributes by their allowed ranges and add the squared
        Reynolds-number difference scaled by its supported range before taking
        the root. Free-coordinate RMS uses the free rows of the coordinate
        assignment. Report copies at FP32 input precision and source precision.
        """
        from scipy.optimize import linear_sum_assignment

        compiled = self.compiler.parse(request)
        fixed_count = len(compiled.fixed_members)
        proposed = np.asarray(members, dtype=np.float64)
        matches = {"coordinate": None, "state": None, "free_coordinate": None}
        copies = dict.fromkeys(("coordinate_copy", "state_copy", "exact_coordinate_copy", "exact_state_copy"))
        count_control_seen = False
        if proposed.ndim == 2 and proposed.shape[1] == 3 and np.isfinite(proposed).all() and np.isfinite(control):
            span = np.subtract(MEMBER_HIGH, MEMBER_LOW)
            control_span = max(self.compiler.controls) - min(self.compiler.controls)
            for design in self._designs_by_count.get(len(proposed), ()):
                delta = proposed[:, None] - design.members[None, :]
                coord_cost = np.square(delta[..., :2]).sum(-1)
                coord_rows, coord_cols = linear_sum_assignment(coord_cost)
                squared_center = coord_cost[coord_rows, coord_cols]
                distances = {"coordinate": float(np.sqrt(squared_center.mean()))}
                if 0 < fixed_count < len(proposed):
                    distances["free_coordinate"] = float(np.sqrt(squared_center[coord_rows >= fixed_count].mean()))

                state_cost = np.square(delta / span).sum(-1)
                state_rows, state_cols = linear_sum_assignment(state_cost)
                control_distance = (control - design.control) / control_span
                distances["state"] = float(np.sqrt(state_cost[state_rows, state_cols].mean() + control_distance**2))
                for name, distance in distances.items():
                    if matches[name] is None or distance < matches[name]["rms"]:
                        matches[name] = {"case_id": design.case_id, "rms": distance}

                same_control = control == design.control
                count_control_seen |= same_control
                coordinate_records = proposed[coord_rows, :2], design.members[coord_cols, :2]
                state_records = proposed[state_rows], design.members[state_cols]
                for name, (current, reference) in (("coordinate", coordinate_records), ("state", state_records)):
                    if name == "state" and not same_control:
                        continue
                    if copies[f"{name}_copy"] is None and np.array_equal(
                        current.astype(np.float32), reference.astype(np.float32)
                    ):
                        copies[f"{name}_copy"] = design.case_id
                    if copies[f"exact_{name}_copy"] is None and np.array_equal(current, reference):
                        copies[f"exact_{name}_copy"] = design.case_id
        return {
            **matches,
            **{name: value is not None for name, value in copies.items()},
            "copy_case_ids": copies,
            "count_control_seen_in_train": count_control_seen,
        }
