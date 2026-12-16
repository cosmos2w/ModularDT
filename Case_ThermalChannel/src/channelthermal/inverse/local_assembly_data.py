"""Private factual membership, fit statistics and matched Thermal flow batches."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.bank import align_ids, dense_role_reads
from honf_inverse_core.assembly.local_objective import LocalBatch, align_local_slots
from honf_inverse_core.assembly.local_types import LocalInitial, LocalPublic, LocalSpec
from honf_inverse_core.normalization import MIN_STD

from .assembly_bank import CONTROLS, FIELD_CHANNELS, MEMBER_LOW, TEACHER_CONTEXTS, _physical_targets, read_train_designs
from .local_assembly import (
    LOCAL_COUNTS,
    QUERY_IDS,
    SUPPORT_REDUCTIONS,
    BaseSamplingError,
    ThermalLocalCompiler,
    ThermalLocalRequest,
    ThermalLocalScales,
    ThermalSupport,
    ThermalTerm,
    conditions,
    geometry_penalty,
    sample_legal_base,
    thermal_geometry,
)

VIEW_FAMILIES = ("four_values", "one_value", "point_band", "contrast", "aggregate")
TEACHER_EPOCH = 2138
TEACHER_IDENTITY = {
    "run": "2026-12-14_Protected_Factual_Response_Retained_Activations_Thermal_Train600_Fresh_R17_22",
    "epoch": TEACHER_EPOCH,
    "weights": "averaged",
    "averaging_contributions": 1139,
}


@dataclass(frozen=True)
class _Stencil:
    points: tuple[int, int]
    primary: str
    other: str
    reduction: str
    aggregate_with_contrast: bool = False

    @property
    def coordinates(self) -> tuple[tuple[int, str], ...]:
        return tuple((point, field) for point in self.points for field in (self.primary, self.other))


STENCILS = (
    _Stencil((13, 21), "temperature", "u", "middle_mean_T", True),
    _Stencil((10, 18), "p", "u", "upper_peak_T", True),
    _Stencil((15, 23), "u", "p", "pressure_drop"),
    _Stencil((15, 23), "temperature", "p", "material_peak_T"),
)


@dataclass(frozen=True)
class StencilCalibration:
    threshold: float
    point_edges: tuple[float, float]
    aggregate_edges: tuple[float, float]
    exact_tolerances: tuple[float, ...]
    contrast_iqr: float
    aggregate_iqr: float


@dataclass(frozen=True)
class ThermalFactualState:
    case_id: str
    group: str
    source_row: int
    source_group: str
    re: float
    members: np.ndarray
    member_ids: np.ndarray
    fields: np.ndarray
    valid: np.ndarray
    reductions: dict[str, float | None]
    coverage: dict[str, float | int]

    @property
    def count(self) -> int:
        return len(self.members)


@dataclass(frozen=True)
class ThermalFactualLink:
    case_id: str
    split: str
    view_index: int
    family: str
    stencil_index: int
    request: ThermalLocalRequest
    label_provenance: str = "saved_native_fields"


def _csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def _split_designs(designs: list[dict], memberships: list[dict]) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    selected = []
    geometry_by_centers = {}
    centers_by_group = {}
    exact_states = set()
    for design in designs:
        count = design["module_count"]
        total = sum(design["heat_powers"])
        if not design["use_as_unique_state"] or count not in LOCAL_COUNTS or not count <= total <= 1.5 * count:
            continue
        centers = tuple(sorted(map(tuple, design["centers"])))
        group = design["geometry_group"]
        if (
            geometry_by_centers.setdefault(centers, group) != group
            or centers_by_group.setdefault(group, centers) != centers
        ):
            raise ValueError("Thermal geometry groups disagree with unordered source positions")
        state = (
            tuple(sorted(zip(map(tuple, design["centers"]), design["heat_powers"], strict=True))),
            tuple(sorted(design["condition"].items())),
        )
        if state in exact_states:
            raise ValueError("Duplicate physical state in Thermal inverse membership")
        exact_states.add(state)
        selected.append(design)

    fit, dev = [], []
    for design, row in zip(selected, memberships, strict=True):
        identifiers = (design["case_id"], design["geometry_group"], design["module_count"], design["condition"]["re"])
        if identifiers != (row["case_id"], row["geometry_group"], int(row["module_count"]), float(row["re"])):
            raise ValueError("Thermal inverse membership must match the eligible TRAIN source order and geometry IDs")
        if row["split"] == "generator_fit":
            fit.append(design)
        elif row["split"] == "generator_dev":
            dev.append(design)
        else:
            raise ValueError(f"Unknown Thermal inverse split {row['split']!r}")
    if {row["geometry_group"] for row in fit} & {row["geometry_group"] for row in dev}:
        raise ValueError("A Thermal geometry is shared by inverse fit and development")
    fit_cells = defaultdict(set)
    for row in fit:
        fit_cells[row["module_count"], row["condition"]["re"]].add(row["geometry_group"])
    if any(len(fit_cells[row["module_count"], row["condition"]["re"]]) < 2 for row in dev):
        raise ValueError("A Thermal development condition has fewer than two fit geometry groups")
    return tuple(fit), tuple(dev)


def _fit_physical_scales(fields: np.ndarray, valid_fluid: np.ndarray, fit_rows: list[int]) -> ThermalLocalScales:
    present = fields[fit_rows][valid_fluid[fit_rows]]
    if not len(present) or not np.isfinite(present).all():
        raise ValueError("The inverse fit membership has no finite, physically available observations")
    mean = present.mean(axis=0, dtype=np.float64)
    deviation = present.std(axis=0, dtype=np.float64)
    return ThermalLocalScales(tuple(mean.tolist()), tuple(np.where(deviation >= MIN_STD, deviation, 1.0).tolist()))


def _factual_states(round1_root, compiler, designs, fit_designs, dev_designs, fields, valid_fluid):
    dataset = round1_root / "dataset"
    kpis = _csv_rows(dataset / "train_factual_kpis.csv")
    native_counts = _csv_rows(dataset / "train_kpi_support_counts.csv")
    source_ids = [design["case_id"] for design in designs]
    if source_ids != [row["case_id"] for row in kpis] or source_ids != [row["case_id"] for row in native_counts]:
        raise ValueError("Thermal factual CSVs and TRAIN designs disagree in source order")

    def build(design: dict) -> ThermalFactualState:
        case_id, row = design["case_id"], design["source_row"]
        count, re = design["module_count"], design["condition"]["re"]
        raw = np.column_stack((design["centers"], design["heat_powers"])).astype(np.float64)
        ids = np.asarray(design["member_ids"])
        expected_conditions = conditions(re)
        if (
            ids.shape != (count,)
            or ids.dtype.kind not in "iu"
            or (ids < 0).any()
            or len(set(ids)) != count
            or re not in CONTROLS
            or set(design["condition"]) != set(expected_conditions)
            or any(
                not np.isclose(expected, design["condition"][name], rtol=1e-12, atol=0.0)
                for name, expected in expected_conditions.items()
            )
            or thermal_geometry(raw, count)[1]
        ):
            raise ValueError(f"Ineligible factual Thermal state {case_id}")
        valid = np.broadcast_to(valid_fluid[row, :, None], fields[row].shape).copy()
        if not np.isfinite(fields[row][valid]).all():
            raise ValueError(f"Nonfinite native measurement on available support for {case_id}")
        reductions, coverage = {}, {}
        for name, (_, _, supports) in SUPPORT_REDUCTIONS.items():
            available = True
            for support in supports:
                samples = int(native_counts[row][support.name])
                if support.kind == "fluid_rectangle":
                    coverage[support.name] = samples / compiler.rectangle_cells[support.name]
                    available &= coverage[support.name] >= compiler.minimum_rectangle_coverage
                else:
                    coverage[support.name] = samples
                    available &= samples > 0
            value = float(kpis[row][name]) if kpis[row][name] else None
            reductions[name] = value if available and value is not None and np.isfinite(value) else None
        return ThermalFactualState(
            case_id,
            design["geometry_group"],
            row,
            design["source_group"],
            float(re),
            raw,
            ids,
            fields[row],
            valid,
            reductions,
            coverage,
        )

    return tuple(map(build, fit_designs)), tuple(map(build, dev_designs))


def _point(state: ThermalFactualState, index: int, field: str) -> float | None:
    column = FIELD_CHANNELS.index(field)
    return float(state.fields[index, column]) if state.valid[index, column] else None


def _contrast(state: ThermalFactualState, stencil: _Stencil) -> float | None:
    first, second = (_point(state, index, stencil.primary) for index in stencil.points)
    return first - second if first is not None and second is not None else None


def _iqr(values: list[float]) -> float:
    first, third = np.quantile(values, (0.25, 0.75))
    return float(third - first)


def _available(values) -> list[float]:
    return [value for value in values if value is not None]


def _calibrate_views(fit_states: tuple[ThermalFactualState, ...]) -> tuple[StencilCalibration, ...]:
    result = []
    for index, stencil in enumerate(STENCILS):
        contrasts = _available(_contrast(state, stencil) for state in fit_states)
        points = [_available(_point(state, q, field) for state in fit_states) for q, field in stencil.coordinates]
        reductions = _available(state.reductions[stencil.reduction] for state in fit_states)
        contrast_iqr = _iqr(contrasts)
        result.append(
            StencilCalibration(
                threshold=0.5 if index == 0 else 0.10 * contrast_iqr,
                point_edges=tuple(np.quantile(points[0], (1 / 3, 2 / 3)).tolist()),
                aggregate_edges=tuple(np.quantile(reductions, (1 / 3, 2 / 3)).tolist()),
                exact_tolerances=tuple(0.15 * _iqr(values) for values in points),
                contrast_iqr=contrast_iqr,
                aggregate_iqr=_iqr(reductions),
            )
        )
    return tuple(result)


def _band(edges: tuple[float, float], label: int) -> dict:
    if label == 0:
        return {"upper": edges[0], "upper_closed": False}
    if label == 1:
        return {"lower": edges[0], "upper": edges[1], "upper_closed": False}
    if label == 2:
        return {"lower": edges[1]}
    raise ValueError(f"Unsupported Thermal tercile index {label!r}")


def _signed_band(threshold: float, label: int) -> dict:
    if label == -1:
        return {"upper": -threshold}
    if label == 0:
        return {"lower": -threshold, "upper": threshold, "lower_closed": False, "upper_closed": False}
    if label == 1:
        return {"lower": threshold}
    raise ValueError(f"Unsupported Thermal contrast sign {label!r}")


def _view_request(count, re, stencil: _Stencil, calibration: StencilCalibration, family, labels) -> ThermalLocalRequest:
    if family not in VIEW_FAMILIES:
        raise ValueError(f"Unknown Thermal view family {family!r}")
    needed = 4 if family == "four_values" else 2 if family == "aggregate" and stencil.aggregate_with_contrast else 1
    if len(labels) != needed:
        raise ValueError(f"Thermal {family} view requires {needed} label values")
    terms = []
    if family in {"four_values", "one_value"}:
        for (index, field), value, tolerance in zip(stencil.coordinates, labels, calibration.exact_tolerances):
            terms.append(
                ThermalTerm(
                    "point",
                    field,
                    (ThermalSupport("point", QUERY_IDS[index]),),
                    value=float(value),
                    tolerance=tolerance,
                )
            )
    if family == "point_band":
        support = (ThermalSupport("point", QUERY_IDS[stencil.points[0]]),)
        terms.append(ThermalTerm("point", stencil.primary, support, **_band(calibration.point_edges, labels[0])))
    if family == "contrast" or (family == "aggregate" and stencil.aggregate_with_contrast):
        supports = tuple(ThermalSupport("point", QUERY_IDS[index]) for index in stencil.points)
        terms.append(
            ThermalTerm("difference", stencil.primary, supports, **_signed_band(calibration.threshold, labels[0]))
        )
    if family == "aggregate":
        reducer, channel, supports = SUPPORT_REDUCTIONS[stencil.reduction]
        terms.append(ThermalTerm(reducer, channel, supports, **_band(calibration.aggregate_edges, labels[-1])))
    return ThermalLocalRequest(count, re, tuple(terms))


def _state_links(states, split, calibration):
    links, eligible = [], []
    for state in states:
        family_views = [[] for _ in VIEW_FAMILIES]
        for index, (stencil, scale) in enumerate(zip(STENCILS, calibration, strict=True)):
            values = tuple(_point(state, point, field) for point, field in stencil.coordinates)
            contrast, reduced = _contrast(state, stencil), state.reductions[stencil.reduction]
            observations = {}
            if all(value is not None for value in values):
                observations["four_values"] = values
            if values[0] is not None:
                observations["one_value"] = (values[0],)
                observations["point_band"] = (int(np.searchsorted(scale.point_edges, values[0], side="right")),)
            if contrast is not None:
                signed = (int(contrast >= scale.threshold) - int(contrast <= -scale.threshold),)
                observations["contrast"] = signed
            if reduced is not None and (contrast is not None or not stencil.aggregate_with_contrast):
                level = (int(np.searchsorted(scale.aggregate_edges, reduced, side="right")),)
                observations["aggregate"] = (*signed, *level) if stencil.aggregate_with_contrast else level
            for family, labels in observations.items():
                family_index = VIEW_FAMILIES.index(family)
                view_index = family_index * len(STENCILS) + index
                request = _view_request(state.count, state.re, stencil, scale, family, labels)
                family_views[family_index].append(view_index)
                links.append(ThermalFactualLink(state.case_id, split, view_index, family, index, request))
        eligible.append(tuple(map(tuple, family_views)))
    return tuple(links), tuple(eligible)


@dataclass(frozen=True)
class _TeacherTargets:
    vectors: np.ndarray
    dimensions: tuple[int, ...]
    incidence: np.ndarray | None
    strength: np.ndarray | None


def _load_teacher(root: Path, compiler, states, *, members: bool) -> _TeacherTargets:
    target_root = root / "teacher" / "train_targets"
    receipt = json.loads((target_root / "receipt.json").read_text(encoding="utf-8"))
    if receipt["source_epoch"] != TEACHER_EPOCH or receipt["weights"] != "averaged":
        raise ValueError("Thermal inverse targets require the frozen averaged teacher at epoch 2138")
    if not {state.case_id for state in states} <= set(receipt["case_ids"]):
        raise ValueError("The frozen teacher receipt is missing Thermal inverse source IDs")
    align_ids(receipt["public_query_ids"], compiler.query_ids, label="Frozen teacher query axis")
    shape = len(states), len(compiler.query_ids)
    incidence = np.zeros((*shape, max(LOCAL_COUNTS)), dtype=np.float32) if members else None
    strength = np.zeros((*shape, 2), dtype=np.float32) if members else None
    context, dimensions = [], None
    for row, state in enumerate(states):
        with np.load(target_root / f"{state.case_id}.npz", allow_pickle=False) as saved:
            label = f"Frozen teacher target {state.case_id}"
            order = align_ids(saved["public_query_ids"], compiler.query_ids, label=f"{label} query axis")
            if not np.array_equal(saved["physical_xy"][order], compiler.positions) or not np.array_equal(
                saved["query_cell_index"][order],
                compiler.cell_indices,
            ):
                raise ValueError(f"{label} has different coordinates for the same query IDs")
            vectors = [saved[name][order] for name in TEACHER_CONTEXTS]
            if any(vector.shape != (shape[1], 128) or not np.isfinite(vector).all() for vector in vectors):
                raise ValueError(f"{label} has invalid context blocks")
            dimensions = tuple(vector.shape[-1] for vector in vectors)
            context.append(np.concatenate(vectors, axis=-1))
            if members:
                align_ids(saved["module_ids"], state.member_ids, label=f"{label} original module IDs")
                environment = saved["environment_ids"]
                if (
                    environment.ndim != 1
                    or environment.dtype.kind not in "iu"
                    or (environment < 0).any()
                    or len(set(environment)) != len(environment)
                ):
                    raise ValueError(f"{label} has invalid original environment IDs")
                for column, (role, ids) in enumerate((("M", state.member_ids), ("E", environment))):
                    weights = dense_role_reads(
                        saved[f"query_index_{role}"],
                        saved[f"original_id_{role}"],
                        saved[f"coefficient_{role}"],
                        order,
                        ids,
                        label=f"{label} {role}",
                    )
                    total = weights.sum(axis=-1, keepdims=True)
                    strength[row, :, column] = total[:, 0]
                    if role == "M":
                        shares = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
                        incidence[row, :, : state.count] = shares
    return _TeacherTargets(np.stack(context), dimensions, incidence, strength)


def _state_weights(states) -> np.ndarray:
    counts = Counter(state.group for state in states)
    values = np.asarray([1.0 / counts[state.group] for state in states], dtype=np.float64)
    return (values / values.mean()).astype(np.float32)


@dataclass(frozen=True)
class _Partition:
    states: tuple[ThermalFactualState, ...]
    members: torch.Tensor
    member_ids: torch.Tensor
    fields: torch.Tensor
    field_valid: torch.Tensor
    weights: torch.Tensor
    public: LocalPublic
    view_rows: np.ndarray


class LocalAssemblyProvider:
    """Round-2 training data with private factual targets and an independent public compiler."""

    geometry_penalty = staticmethod(geometry_penalty)

    def __init__(self, round1_root: Path, support_root: Path, *, context: bool = False, members: bool = False):
        if members and not context:
            raise ValueError("Round-2 member supervision requires the context objective")
        self.round1_root, self.support_root = Path(round1_root), Path(support_root)
        self.use_context, self.use_members = context, members
        designs = read_train_designs(self.round1_root)
        fit_designs, dev_designs = _split_designs(designs, _csv_rows(self.support_root / "membership.csv"))
        fields, fluid = _physical_targets(self.round1_root, tuple(row["case_id"] for row in designs), QUERY_IDS)
        self.scales = _fit_physical_scales(fields, fluid, [design["source_row"] for design in fit_designs])
        self.public_normalization = self.scales.to_record()
        self.compiler = ThermalLocalCompiler(self.round1_root, self.scales)
        self.fit_states, self.dev_states = _factual_states(
            self.round1_root,
            self.compiler,
            designs,
            fit_designs,
            dev_designs,
            fields,
            fluid,
        )
        self.fit_ids = tuple(state.case_id for state in self.fit_states)
        self.dev_ids = tuple(state.case_id for state in self.dev_states)
        self.states_by_id = {state.case_id: state for state in (*self.fit_states, *self.dev_states)}
        self.fit_by_condition = defaultdict(list)
        for state in self.fit_states:
            self.fit_by_condition[state.count, state.re].append(state)
        self.view_calibration = _calibrate_views(self.fit_states)
        self.fit_links, self.fit_views = _state_links(self.fit_states, "fit", self.view_calibration)
        self.dev_links, self.dev_views = _state_links(self.dev_states, "dev", self.view_calibration)
        self._term_iqrs = {}
        self._verify_support()
        self.validation_views = self._validation_views()
        self._fit = self._partition(self.fit_states, self.fit_links, weights=_state_weights(self.fit_states))
        self.training_normalization = {"physical": self.public_normalization}
        self._context_stats = None
        self._fit_teacher = None
        context_dimensions = ()
        if self.use_context:
            targets = _load_teacher(self.round1_root, self.compiler, self.fit_states, members=self.use_members)
            present = self._fit.field_valid[..., 0].numpy()
            vectors = targets.vectors[present]
            mean = vectors.mean(axis=0, dtype=np.float64)
            deviation = vectors.std(axis=0, dtype=np.float64)
            varying = deviation >= MIN_STD
            scale = np.where(varying, deviation, 1.0)
            self._context_stats = mean, scale, varying
            self.training_normalization["teacher"] = {
                **TEACHER_IDENTITY,
                "context_blocks": list(TEACHER_CONTEXTS),
                "context_dimensions": list(targets.dimensions),
                "context_mean": mean.tolist(),
                "context_std": scale.tolist(),
                "context_variable": varying.tolist(),
            }
            context_dimensions = targets.dimensions
            self._fit_teacher = self._standardize_teacher(targets, present)
        self.spec = LocalSpec(
            spatial_dim=2,
            member_dim=len(MEMBER_LOW),
            field_dim=len(FIELD_CHANNELS),
            member_types=1,
            term_dim=self.compiler.term_dim,
            condition_dim=self.compiler.condition_dim,
            context_dims=context_dimensions,
        )

    def _verify_support(self):
        saved = json.loads((self.support_root / "support.json").read_text(encoding="utf-8"))
        for split, states, links in (
            ("fit", self.fit_states, self.fit_links),
            ("dev", self.dev_states, self.dev_links),
        ):
            sizes = {
                "states": len(states),
                "geometries": len({s.group for s in states}),
                "cells": len({(s.count, s.re) for s in states}),
            }
            if sizes != saved[split] or len(links) != saved[f"{split}_views"]["links"]:
                raise ValueError(f"Thermal {split} membership or factual support does not match the prepared records")
        for scale, stencil, expected in zip(self.view_calibration, STENCILS, saved["scales"], strict=True):
            measured = (scale.threshold, *scale.aggregate_edges, *scale.point_edges, *scale.exact_tolerances)
            expected_values = (
                expected["threshold"],
                *expected["terciles"],
                *expected["point_terciles"],
                *expected["exact_tolerances"],
            )
            if (
                tuple(expected["points"]) != stencil.points
                or (expected["primary"], expected["other"], expected["reduction"])
                != (stencil.primary, stencil.other, stencil.reduction)
                or not np.allclose(measured, expected_values, rtol=1e-12, atol=1e-12)
            ):
                raise ValueError(f"Refit Thermal bounds do not match the measured calibration for {stencil}")

    def _validation_views(self) -> tuple[int, ...]:
        selected = {}
        for row in _csv_rows(self.support_root / "assessment_private.csv"):
            if row["family"] == "four_values":
                case_id, index = row["source_id"], int(row["stencil_index"])
                if row["small_panel"] != "1" or case_id in selected:
                    raise ValueError("Duplicate or non-panel Thermal four-value validation view")
                selected[case_id] = index
        if set(selected) != set(self.dev_ids):
            raise ValueError("Thermal four-value validation views do not match the development membership")
        result = tuple(selected[case_id] for case_id in self.dev_ids)
        if any(index not in views[0] for index, views in zip(result, self.dev_views, strict=True)):
            raise ValueError("Thermal validation includes a four-value view without all native observations")
        return result

    def _partition(self, states, links, *, weights: np.ndarray) -> _Partition:
        row_by_id = {state.case_id: row for row, state in enumerate(states)}
        # A public key can have many factual witnesses. Compile it once.
        requests = {}
        view_rows = np.full((len(states), len(VIEW_FAMILIES) * len(STENCILS)), -1, dtype=np.int64)
        for link in links:
            view_rows[row_by_id[link.case_id], link.view_index] = requests.setdefault(link.request, len(requests))
        valid = np.stack([state.valid for state in states])
        physical = np.stack([state.fields for state in states])
        fields = np.where(valid, self.scales.encode_fields(physical), 0.0).astype(np.float32)
        members = np.zeros((len(states), max(LOCAL_COUNTS), len(MEMBER_LOW)), dtype=np.float64)
        member_ids = np.full(members.shape[:2], -1, dtype=np.int64)
        for row, state in enumerate(states):
            members[row, : state.count] = state.members
            member_ids[row, : state.count] = state.member_ids
        return _Partition(
            states,
            torch.from_numpy(members),
            torch.from_numpy(member_ids),
            torch.from_numpy(fields),
            torch.from_numpy(valid),
            torch.from_numpy(weights),
            self.compiler._compile(tuple(requests)),
            view_rows,
        )

    @cached_property
    def _dev(self) -> _Partition:
        return self._partition(self.dev_states, self.dev_links, weights=np.ones(len(self.dev_ids), dtype=np.float32))

    def _standardize_teacher(self, targets: _TeacherTargets, valid: np.ndarray) -> _TeacherTargets:
        mean, scale, varying = self._context_stats
        vectors = np.where(valid[..., None] & varying, (targets.vectors - mean) / scale, 0.0).astype(np.float32)
        return _TeacherTargets(vectors, targets.dimensions, targets.incidence, targets.strength)

    @cached_property
    def _dev_teacher(self) -> _TeacherTargets | None:
        if not self.use_context:
            return None
        targets = _load_teacher(self.round1_root, self.compiler, self.dev_states, members=self.use_members)
        return self._standardize_teacher(targets, self._dev.field_valid[..., 0].numpy())

    def view(self, count: int, re: float, stencil_index: int, family: str, label_or_level) -> ThermalLocalRequest:
        """Resolve an assessment view using only its public inputs and fit-calibrated bounds."""
        if not 0 <= stencil_index < len(STENCILS):
            raise ValueError("Unknown Thermal stencil index")
        labels = json.loads(label_or_level) if isinstance(label_or_level, str) else label_or_level
        request = _view_request(
            count, re, STENCILS[stencil_index], self.view_calibration[stencil_index], family, labels
        )
        return self.compiler.parse(request.to_record())

    def fit_answers(self, request: ThermalLocalRequest) -> tuple[ThermalFactualState, ...]:
        """Find measured answers in fit order using all required native supports and tolerances."""
        return tuple(
            state
            for state in self.fit_by_condition.get((request.count, request.re), ())
            if all(
                score["met"]
                for score in self.compiler.score_terms(request, state.fields, state.valid, state.reductions)
            )
        )

    def term_iqr(self, term: ThermalTerm) -> float | None:
        key = term.reducer, term.channel, term.supports
        if key not in self._term_iqrs:
            values = _available(
                self.compiler.term_value(term, state.fields, state.valid, state.reductions) for state in self.fit_states
            )
            self._term_iqrs[key] = _iqr(values) if values else None
        return self._term_iqrs[key]

    def batch(
        self,
        state_rows,
        view_indexes,
        rng: np.random.Generator,
        *,
        fixed_time: float | None = None,
        split: str = "fit",
        initial: LocalInitial | None = None,
    ) -> LocalBatch:
        """Couple each public base to its witness and align its original teacher columns."""
        if split == "fit":
            partition, teacher = self._fit, self._fit_teacher
        elif split == "dev":
            partition, teacher = self._dev, self._dev_teacher
        else:
            raise ValueError(f"Unknown Thermal inverse batch split {split!r}")
        rows = np.asarray(state_rows, dtype=np.int64)
        views = np.asarray(view_indexes, dtype=np.int64)
        if (
            rows.ndim != 1
            or not len(rows)
            or rows.shape != views.shape
            or (rows < 0).any()
            or (rows >= len(partition.states)).any()
            or (views < 0).any()
            or (views >= partition.view_rows.shape[1]).any()
        ):
            raise ValueError("Thermal batch needs associated state and view index sequences")
        public_rows = partition.view_rows[rows, views]
        if (public_rows < 0).any():
            raise ValueError("A requested Thermal training view lacks required native support")
        public = partition.public.select(torch.from_numpy(public_rows))
        shape = tuple(public.fixed.shape)
        states = tuple(partition.states[row] for row in rows)
        center_trials = attribute_trials = None
        if initial is None:
            raw_base = np.zeros(shape, dtype=np.float64)
            center_trials = torch.empty(len(states), dtype=torch.int64)
            attribute_trials = torch.empty_like(center_trials)
            for index, state in enumerate(states):
                try:
                    raw_base[index, : state.count], trials = sample_legal_base(state.count, rng)
                except BaseSamplingError as error:
                    raise RuntimeError(
                        f"Thermal {split} base failed for {state.case_id}. {error}. {error.trials}"
                    ) from error
                center_trials[index] = sum(trials.center_trials)
                attribute_trials[index] = trials.power_trials
            field_noise = rng.standard_normal(tuple(public.values.shape), dtype=np.float32)
            initial = self.compiler.encode_initial(public, raw_base, field_noise)
        else:
            if initial.members.shape != public.fixed.shape or initial.fields.shape != public.values.shape:
                raise ValueError("Thermal initial tensors do not match the selected views")
            raw_base = self.scales.decode_members(initial.members.detach().cpu().numpy())

        physical = partition.members[rows]
        permutations = align_local_slots(torch.from_numpy(raw_base[..., :2]), physical[..., :2], None, public.active)
        matched = physical.gather(1, permutations[..., None].expand_as(physical))
        original_ids = partition.member_ids[rows].gather(1, permutations)
        targets = torch.as_tensor(self.scales.encode_members(matched.numpy()), dtype=torch.float32)
        targets = targets.masked_fill(~public.active[..., None], 0.0)
        if fixed_time is None:
            time = torch.from_numpy(rng.random(len(rows), dtype=np.float32))
        else:
            if not 0.0 <= fixed_time <= 1.0:
                raise ValueError("A Thermal flow time must lie in [0, 1]")
            time = torch.full((len(rows),), fixed_time, dtype=torch.float32)
        valid = partition.field_valid[rows]
        physical_valid = valid[..., 0]
        context = incidence = strength = variable = None
        if teacher is not None:
            context = torch.from_numpy(teacher.vectors[rows])
            variable = torch.from_numpy(self._context_stats[2])
            if teacher.incidence is not None:
                matched_shares = np.take_along_axis(teacher.incidence[rows], permutations.numpy()[:, None, :], axis=-1)
                incidence = torch.from_numpy(matched_shares)
                strength = torch.from_numpy(teacher.strength[rows])
        return LocalBatch(
            public=public,
            initial=initial,
            target_members=targets,
            target_fields=partition.fields[rows],
            field_valid=valid,
            time=time,
            state_weight=partition.weights[rows],
            teacher_context=context,
            context_valid=physical_valid if teacher is not None else None,
            context_variable=variable,
            teacher_incidence=incidence,
            teacher_strength=strength,
            teacher_valid=physical_valid if incidence is not None else None,
            original_member_ids=original_ids,
            base_center_trials=center_trials,
            base_attribute_trials=attribute_trials,
        )
