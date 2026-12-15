"""Thermal public requests and the prepared factual assembly TRAIN bank."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.bank import (
    TrainingBank,
    align_ids,
    dense_role_reads,
    geometry_membership,
    standardize_targets,
)
from honf_inverse_core.assembly.types import Normalization, Public, Spec

DOMAIN = {
    "nx": 128,
    "ny": 64,
    "lx": 12.0,
    "ly": 6.0,
    "module_radius": 0.45,
    "min_gap": 0.2,
    "inlet_margin": 1.0,
    "outlet_margin": 1.0,
    "wall_margin": 0.55,
}
FIXED_CONDITIONS = {
    "u_in": 1.0,
    "solid_alpha": 0.01,
    "fluid_alpha": 0.02,
    "solid_k": 1.0,
    "fluid_k": 1.0,
    "t_in": 0.0,
    "t_wall": 0.0,
}
MEMBER_LOW = (1.45, 1.0, 0.5)
MEMBER_HIGH = (10.55, 5.0, 2.0)
MIN_CENTER_DISTANCE = 1.10
COUNTS = (1, 2, 3, 4, 5, 6, 7, 9, 10, 12)
CONTROLS = (
    20.0,
    30.0,
    40.0,
    50.0,
    60.0,
    70.0,
    80.0,
    90.0,
    100.0,
    110.0,
    120.0,
    130.0,
    140.0,
    150.0,
    160.0,
    180.0,
    200.0,
)
FIELD_CHANNELS = ("u", "v", "p", "omega", "temperature")
TEACHER_CONTEXTS = ("module_context", "environment_context", "receiver_message")


class RequestError(ValueError):
    """A public request outside the adapter vocabulary or with contradictory inputs."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Requirement:
    observable: str
    lower: float | None
    upper: float | None


@dataclass(frozen=True)
class ThermalAssemblyRequest:
    """Validated physical values, with source precision retained for fixed members."""

    requirements: tuple[Requirement, ...]
    fixed_members: tuple[tuple[float, float, float], ...]
    count: int | None
    re: float | None
    allowed_counts: tuple[int, ...]
    extrapolated_observables: tuple[str, ...]


def _read_jsonl(path: Path) -> list:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _number(value, label: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise RequestError("unsupported", f"{label} must be a finite number")


def _integer(value, label: str) -> int:
    count = _number(value, label)
    if not count.is_integer():
        raise RequestError("unsupported", f"{label} must be an integer")
    return int(count)


def _member_geometry_error(members: np.ndarray) -> str | None:
    if (members < MEMBER_LOW).any() or (members > MEMBER_HIGH).any():
        return "Member coordinates or heat lie outside the supported physical bounds"
    left, right = np.triu_indices(len(members), k=1)
    offset = members[left, :2] - members[right, :2]
    if (np.hypot(offset[:, 0], offset[:, 1]) < MIN_CENTER_DISTANCE).any():
        return f"Members violate the minimum center separation of {MIN_CENTER_DISTANCE:g}"
    return None


class RequestCompiler:
    """Compile only the public vocabulary, coordinates and explicitly fixed inputs."""

    def __init__(self, root: Path):
        dataset = Path(root) / "dataset"
        self.metadata = json.loads((dataset / "kpi_requests.json").read_text(encoding="utf-8"))
        self.domain = DOMAIN.copy()
        self.fixed_conditions = FIXED_CONDITIONS.copy()
        self.counts = COUNTS
        self.controls = CONTROLS

        query_rows = json.loads((dataset / "public_queries.json").read_text(encoding="utf-8"))["queries"]
        self.query_ids = tuple(row["query_id"] for row in query_rows)
        self.positions = np.asarray([row["xy"] for row in query_rows], dtype=np.float64)
        nx, ny = self.domain["nx"], self.domain["ny"]
        grid_indices = np.asarray([(row["ix"], row["iy"]) for row in query_rows])
        axis_lengths = np.asarray([self.domain["lx"], self.domain["ly"]])
        if (
            not self.query_ids
            or len(set(self.query_ids)) != len(self.query_ids)
            or grid_indices.dtype.kind not in "iu"
            or (grid_indices < 0).any()
            or (grid_indices >= (nx, ny)).any()
            or not np.array_equal(self.positions, (grid_indices + 0.5) * axis_lengths / (nx, ny))
        ):
            raise ValueError("Prepared public query IDs, coordinates or native cell indices are inconsistent")
        self.cell_indices = grid_indices[:, 1] * nx + grid_indices[:, 0]
        self.normalized_positions = self.positions / axis_lengths

        terms = self.metadata["terms"]
        observables = tuple(sorted(terms))
        operators = tuple(sorted({term["operator"] for term in terms.values()}))
        supports = tuple(sorted({term["support"] for term in terms.values()}))
        self.term_dim = len(observables) + len(operators) + len(supports) + 5
        self.observed_limits = {}
        self.scales = {}
        self._medians = {}
        self._terms = {}
        self._supports = {}
        for index, observable in enumerate(observables):
            term = terms[observable]
            bottom, lower_q, median, upper_q, top = self.metadata["train_quantiles"][observable]
            scale = upper_q - lower_q
            if not np.isfinite([bottom, median, top, scale]).all() or scale <= 0:
                raise ValueError(f"Invalid TRAIN calibration for {observable}")
            self.observed_limits[observable] = (bottom, top)
            self.scales[observable] = scale
            self._medians[observable] = median
            token = np.zeros(self.term_dim, dtype=np.float32)
            token[index] = 1
            token[len(observables) + operators.index(term["operator"])] = 1
            token[len(observables) + len(operators) + supports.index(term["support"])] = 1
            token[-1] = math.log(scale)
            self._terms[observable] = token
            self._supports[observable] = self._query_support(term)

    def _query_support(self, term: Mapping) -> np.ndarray:
        support = term["support"]
        if support == "all_present_disk_samples":
            # Attached material support is represented by its token. The public
            # points are Eulerian fluid observations in a different frame.
            return np.zeros(len(self.query_ids), dtype=np.float32)
        if term["operator"] == "point":
            if support not in self.query_ids:
                raise ValueError(f"Prepared point observation {support!r} has no public coordinate")
            return (np.asarray(self.query_ids) == support).astype(np.float32)

        x, y = self.positions.T
        result = np.zeros(len(x), dtype=np.float32)
        for name, sign in zip(support.split(","), (1, -1)):
            xlo, xhi, ylo, yhi = self.metadata["rectangles"][name]
            result += sign * ((xlo <= x) & (x < xhi) & (ylo <= y) & (y < yhi))
        return result

    def _requirements(self, payload) -> tuple[Requirement, ...]:
        if not isinstance(payload, (list, tuple)) or not payload:
            raise RequestError("unsupported", "Requirements must contain at least one observable bound")
        intervals = {}
        for term in payload:
            if not isinstance(term, Mapping) or set(term) - {"observable", "lower", "upper"}:
                raise RequestError("unsupported", "Each requirement must define an observable and native bounds")
            observable = term.get("observable")
            if not isinstance(observable, str) or observable not in self._terms:
                raise RequestError("unsupported", f"Unknown observable {observable!r}")
            lower, upper = term.get("lower"), term.get("upper")
            if lower is None and upper is None:
                raise RequestError("unsupported", f"{observable} requires at least one bound")
            previous_lower, previous_upper = intervals.get(observable, (-math.inf, math.inf))
            lower = max(previous_lower, -math.inf if lower is None else _number(lower, f"{observable} lower"))
            upper = min(previous_upper, math.inf if upper is None else _number(upper, f"{observable} upper"))
            if lower > upper:
                raise RequestError("conflict", f"{observable} bounds have an empty intersection")
            intervals[observable] = lower, upper
        return tuple(
            Requirement(observable, lower if math.isfinite(lower) else None, upper if math.isfinite(upper) else None)
            for observable, (lower, upper) in sorted(intervals.items())
        )

    def _fixed_members(self, fixed: Mapping, requirements: tuple[Requirement, ...]) -> tuple:
        if "member" in fixed and "members" in fixed:
            raise RequestError("conflict", "Supply fixed inventory through either member or members")
        payload = [fixed["member"]] if "member" in fixed else fixed.get("members", ())
        if not isinstance(payload, (list, tuple)) or any(
            not isinstance(row, (list, tuple)) or len(row) != 3 for row in payload
        ):
            raise RequestError("unsupported", "Each fixed member requires [x, y, heat_power]")
        members = tuple(tuple(_number(value, "Fixed member attribute") for value in row) for row in payload)
        if not members:
            return members
        attributes = np.asarray(members)
        error = _member_geometry_error(attributes)
        if error:
            raise RequestError("conflict", error)
        for term in requirements:
            if self.metadata["terms"][term.observable]["operator"] == "point":
                point = self.positions[self._supports[term.observable].astype(bool)][0]
                offset = attributes[:, :2] - point
                if (np.hypot(offset[:, 0], offset[:, 1]) <= self.domain["module_radius"]).any():
                    raise RequestError("conflict", f"A fixed member covers the required {term.observable} fluid point")
        return members

    def parse(self, payload: Mapping) -> ThermalAssemblyRequest:
        if not isinstance(payload, Mapping) or set(payload) - {"fixed", "requirements"}:
            raise RequestError("unsupported", "Assembly requests accept only fixed and requirements")
        fixed = payload.get("fixed", {})
        if not isinstance(fixed, Mapping):
            raise RequestError("unsupported", "Fixed inputs must be an object")
        unknown = set(fixed) - {"count", "count_range", "re", "member", "members"}
        if unknown:
            raise RequestError("unsupported", f"Unsupported fixed inputs {sorted(unknown)}")
        requirements = self._requirements(payload.get("requirements"))
        count = _integer(fixed["count"], "Fixed count") if "count" in fixed else None
        if count is not None and count not in self.counts:
            raise RequestError("unsupported", f"Fixed count {count} is outside observed marginal support")
        re = _number(fixed["re"], "Fixed Reynolds number") if "re" in fixed else None
        if re is not None and re not in self.controls:
            raise RequestError("unsupported", f"Fixed Reynolds number {re:g} is outside observed marginal support")

        low, high = self.counts[0], self.counts[-1]
        if "count_range" in fixed:
            count_range = fixed["count_range"]
            if not isinstance(count_range, (list, tuple)) or len(count_range) != 2:
                raise RequestError("unsupported", "Count range requires [minimum, maximum]")
            low, high = (_integer(value, "Count range endpoint") for value in count_range)
        if low > high or (count is not None and not low <= count <= high):
            raise RequestError("conflict", "Count constraints have an empty intersection")
        supported = tuple(n for n in self.counts if low <= n <= high and (count is None or n == count))
        if not supported:
            raise RequestError("unsupported", "Count range contains no supported count")
        members = self._fixed_members(fixed, requirements)
        allowed = tuple(n for n in supported if n >= len(members))
        if not allowed:
            raise RequestError("conflict", "Count constraints cannot contain the supplied fixed inventory")
        extrapolated = tuple(
            term.observable
            for term in requirements
            if (term.lower is not None and term.lower > self.observed_limits[term.observable][1])
            or (term.upper is not None and term.upper < self.observed_limits[term.observable][0])
        )
        return ThermalAssemblyRequest(requirements, members, count, re, allowed, extrapolated)

    def compile(self, requests: list[dict], norm: Normalization) -> Public:
        return self._compile_parsed([self.parse(request) for request in requests], norm)

    def _compile_parsed(self, requests: list[ThermalAssemblyRequest], norm: Normalization) -> Public:
        if not requests:
            raise RequestError("unsupported", "Compile at least one public request")
        batch, queries = len(requests), len(self.query_ids)
        term_count = max(len(request.requirements) for request in requests)
        fixed_count = max(1, max(len(request.fixed_members) for request in requests))
        terms = np.zeros((batch, term_count, self.term_dim), dtype=np.float32)
        support = np.zeros((batch, queries, term_count), dtype=np.float32)
        term_mask = torch.zeros((batch, term_count), dtype=torch.bool)
        fixed = torch.zeros((batch, fixed_count, len(MEMBER_LOW)), dtype=torch.float32)
        fixed_mask = torch.zeros((batch, fixed_count), dtype=torch.bool)
        for row, request in enumerate(requests):
            for column, term in enumerate(request.requirements):
                observable = term.observable
                terms[row, column] = self._terms[observable]
                for index, bound in enumerate((term.lower, term.upper)):
                    if bound is not None:
                        normalized = (bound - self._medians[observable]) / self.scales[observable]
                        if abs(normalized) > np.finfo(np.float32).max:
                            raise RequestError("unsupported", f"{observable} bound cannot be encoded in native scale")
                        terms[row, column, -5 + index] = normalized
                        terms[row, column, -3 + index] = 1
                support[row, :, column] = self._supports[observable]
            term_mask[row, : len(request.requirements)] = True
            if request.fixed_members:
                fixed[row, : len(request.fixed_members)] = torch.tensor(request.fixed_members, dtype=torch.float32)
                fixed_mask[row, : len(request.fixed_members)] = True
        if fixed_mask.any():
            fixed[fixed_mask] = norm.to("cpu").encode(fixed[fixed_mask])
        positions = torch.as_tensor(self.normalized_positions, dtype=torch.float32).expand(batch, -1, -1)
        return Public(
            terms=torch.from_numpy(terms),
            term_mask=term_mask,
            support=torch.from_numpy(support),
            positions=positions,
            measure=torch.full((batch, queries), float(self.metadata["cell_area"]), dtype=torch.float32),
            fixed=fixed,
            fixed_mask=fixed_mask,
            allowed=torch.tensor([[n in request.allowed_counts for n in self.counts] for request in requests]),
            count=torch.tensor(
                [self.counts.index(request.count) if request.count is not None else -1 for request in requests]
            ),
            control=torch.tensor(
                [self.controls.index(request.re) if request.re is not None else -1 for request in requests]
            ),
        )


def read_train_designs(root: Path) -> list[dict]:
    """Read the authoritative TRAIN design rows without opening labels or teacher targets."""
    designs = _read_jsonl(Path(root) / "dataset" / "training_designs.jsonl")
    seen = set()
    if not designs:
        raise ValueError("Prepared TRAIN design list is empty")
    for row, design in enumerate(designs):
        key = design["case_id"]
        if (
            design["source_split"] != "train"
            or design["train_mask"] is not True
            or design["source_row"] != row
            or not isinstance(key, str)
            or not key
            or Path(key).name != key
            or key in {".", ".."}
            or key in seen
        ):
            raise ValueError(f"Invalid ordered TRAIN design entry at row {row}: {key!r}")
        seen.add(key)
    return designs


def _factual_geometry(designs: list[dict]) -> tuple[np.ndarray, ...]:
    size = len(designs)
    raw = np.zeros((size, max(COUNTS), len(MEMBER_LOW)), dtype=np.float64)
    ids = np.full(raw.shape[:2], -1, dtype=np.int64)
    counts = np.empty(size, dtype=np.int64)
    controls = np.empty(size, dtype=np.int64)
    weights = np.empty(size, dtype=np.float64)
    for index, design in enumerate(designs):
        case_id = design["case_id"]
        count = design["module_count"]
        condition = design["condition"]
        re = condition["re"]
        original = np.asarray(design["member_ids"])
        centers = np.asarray(design["centers"], dtype=np.float64)
        powers = np.asarray(design["heat_powers"], dtype=np.float64)
        if (
            count not in COUNTS
            or re not in CONTROLS
            or original.shape != (count,)
            or centers.shape != (count, 2)
            or powers.shape != (count,)
            or original.dtype.kind not in "iu"
            or (original < 0).any()
            or len(set(original)) != count
            or not np.isfinite(centers).all()
            or not np.isfinite(powers).all()
        ):
            raise ValueError(f"Invalid TRAIN inventory or controls for {case_id}")
        if (
            set(condition) != {"re", "nu", *FIXED_CONDITIONS}
            or any(condition[key] != value for key, value in FIXED_CONDITIONS.items())
            or not math.isclose(condition["nu"], 0.9 / re, rel_tol=1e-12)
        ):
            raise ValueError(f"Non-native fixed conditions or derived viscosity for {case_id}")
        attributes = np.column_stack((centers, powers))
        error = _member_geometry_error(attributes)
        if error:
            raise ValueError(f"{case_id}: {error}")
        raw[index, :count] = attributes
        ids[index, :count] = original
        counts[index] = COUNTS.index(count)
        controls[index] = CONTROLS.index(re)
        weights[index] = design["uniform_geometry_then_unique_state_weight"]
    if not np.isfinite(weights).all() or (weights <= 0).any() or not math.isclose(float(weights.sum()), 1.0):
        raise ValueError("Prepared TRAIN sampling weights must be positive, finite and sum to one")
    return raw, ids, counts, controls, weights


def _physical_targets(
    root: Path, case_ids: tuple[str, ...], query_ids: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(root / "dataset" / "train_public_query_fields.npz", allow_pickle=False) as saved:
        case_order = align_ids(saved["case_ids"], case_ids, label="Physical case axis")
        query_order = align_ids(saved["query_ids"], query_ids, label="Physical query axis")
        field_order = align_ids(saved["channels"], FIELD_CHANNELS, label="Physical field axis")
        fields, valid = saved["fields"], saved["valid_fluid"]
        expected = (len(case_ids), len(query_ids))
        if fields.shape != (*expected, len(FIELD_CHANNELS)) or valid.shape != expected or valid.dtype.kind != "b":
            raise ValueError("Prepared physical field and validity arrays do not match their declared axes")
        return fields[np.ix_(case_order, query_order, field_order)], valid[np.ix_(case_order, query_order)]


def _teacher_targets(
    root: Path, compiler: RequestCompiler, case_ids: tuple[str, ...], ids: np.ndarray, teacher_epoch: int
):
    path = root / "teacher" / "train_targets"
    receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
    if receipt["source_epoch"] != teacher_epoch or receipt["weights"] != "averaged":
        raise ValueError(
            f"Expected averaged teacher at epoch {teacher_epoch}, found "
            f"{receipt['weights']} weights at epoch {receipt['source_epoch']}"
        )
    align_ids(receipt["case_ids"], case_ids, label="Teacher receipt case membership")
    align_ids(receipt["public_query_ids"], compiler.query_ids, label="Teacher receipt query membership")
    shape = len(case_ids), len(compiler.query_ids)
    coefficients = np.zeros((*shape, ids.shape[1]), dtype=np.float64)
    strength = np.empty((*shape, 2), dtype=np.float64)
    contexts = encoded = None
    for index, case_id in enumerate(case_ids):
        with np.load(path / f"{case_id}.npz", allow_pickle=False) as saved:
            label = f"Teacher target {case_id}"
            query_order = align_ids(saved["public_query_ids"], compiler.query_ids, label=f"{label} query IDs")
            if not np.array_equal(saved["physical_xy"][query_order], compiler.positions) or not np.array_equal(
                saved["query_cell_index"][query_order], compiler.cell_indices
            ):
                raise ValueError(f"{label} has different physical coordinates for the joined query IDs")
            inventory = ids[index, ids[index] >= 0]
            align_ids(saved["module_ids"], inventory, label=f"{label} original member IDs")
            environment = saved["environment_ids"]
            if (
                environment.ndim != 1
                or environment.dtype.kind not in "iu"
                or (environment < 0).any()
                or len(set(environment)) != len(environment)
            ):
                raise ValueError(f"{label} has invalid original environment IDs")
            for role, role_ids, strength_column in (("M", inventory, 0), ("E", environment, 1)):
                reads = dense_role_reads(
                    saved[f"query_index_{role}"],
                    saved[f"original_id_{role}"],
                    saved[f"coefficient_{role}"],
                    query_order,
                    role_ids,
                    label=f"{label} {role}",
                )
                if role == "M":
                    coefficients[index, :, : len(inventory)] = reads
                strength[index, :, strength_column] = reads.sum(axis=-1)

            vectors = [saved[key] for key in ("encoded_query", *TEACHER_CONTEXTS)]
            if encoded is None:
                if vectors[0].ndim != 2 or vectors[0].shape[-1] == 0:
                    raise ValueError(f"{label} has no encoded query channels")
                width = vectors[0].shape[-1]
                encoded = np.empty((*shape, width), dtype=np.float32)
                contexts = np.empty((*shape, len(TEACHER_CONTEXTS) * width), dtype=np.float32)
            if any(vector.shape != (shape[1], width) or not np.isfinite(vector).all() for vector in vectors):
                raise ValueError(f"{label} has invalid query vectors")
            encoded[index] = vectors[0][query_order]
            for block, vector in enumerate(vectors[1:]):
                contexts[index, :, block * width : (block + 1) * width] = vector[query_order]
    diagnostics = {"teacher_epoch": receipt["source_epoch"], "teacher_weights": receipt["weights"]}
    return contexts, encoded, coefficients, strength, diagnostics


def _fit_associations(root: Path, compiler: RequestCompiler, case_ids: tuple[str, ...]):
    raw = _read_jsonl(root / "intervals" / "fit_requests.jsonl")
    fit_sets = {
        frozenset(template["term_ids"])
        for template in compiler.metadata["templates"]
        if template["request_role"] == "fit"
    }
    parsed = [compiler.parse(request) for request in raw]
    if len(set(parsed)) != len(parsed):
        raise ValueError("Prepared fitting requests must be distinct")
    for payload, request in zip(raw, parsed, strict=True):
        terms = frozenset(term.observable for term in request.requirements)
        if terms not in fit_sets or payload.get("fixed") or request.allowed_counts != compiler.counts:
            raise ValueError(f"Fitting request contains a withheld composition or fixed inputs: {sorted(terms)}")

    slots = {case_id: index for index, case_id in enumerate(case_ids)}
    associations = [[] for _ in case_ids]
    seen = set()
    for case_id, request_row in _read_jsonl(root / "intervals" / "fit_join.jsonl"):
        key = case_id, request_row
        if case_id not in slots or type(request_row) is not int or not 0 <= request_row < len(parsed) or key in seen:
            raise ValueError(f"Invalid prepared TRAIN fitting association {key!r}")
        seen.add(key)
        associations[slots[case_id]].append(request_row)
    if not all(associations):
        absent = [case_id for case_id, matches in zip(case_ids, associations) if not matches]
        raise ValueError(f"Missing fitting requests for TRAIN cases {absent}")
    return parsed, associations


def load_bank(root: Path, *, teacher_epoch: int = 2138) -> TrainingBank:
    """Load the private TRAIN bank in memory, with no validation or solver access."""
    root = Path(root)
    compiler = RequestCompiler(root)
    designs = read_train_designs(root)
    case_ids = tuple(design["case_id"] for design in designs)
    raw, ids, counts, controls, weights = _factual_geometry(designs)
    active = ids >= 0
    parsed, requests = _fit_associations(root, compiler, case_ids)
    fields, valid = _physical_targets(root, case_ids, compiler.query_ids)
    contexts, encoded, coefficients, strength, teacher = _teacher_targets(root, compiler, case_ids, ids, teacher_epoch)
    norm, members, queries = standardize_targets(
        raw, active, np.asarray(MEMBER_LOW), np.asarray(MEMBER_HIGH), fields, valid, contexts
    )
    mass = strength[..., 0:1]
    honf = np.divide(coefficients, mass, out=np.zeros_like(coefficients), where=mass > 0)
    centers = raw[..., :2] / (compiler.domain["lx"], compiler.domain["ly"])
    geometry, entropy = geometry_membership(compiler.normalized_positions, centers, active, honf, mass[..., 0])
    spec = Spec(
        compiler.term_dim,
        raw.shape[-1],
        fields.shape[-1],
        encoded.shape[-1],
        centers.shape[-1],
        compiler.counts,
        compiler.controls,
    )
    return TrainingBank(
        spec=spec,
        norm=norm,
        public=compiler._compile_parsed(parsed, norm),
        weights=torch.from_numpy(weights),
        requests=requests,
        count=torch.from_numpy(counts),
        control=torch.from_numpy(controls),
        members=members,
        ids=torch.from_numpy(ids),
        queries=queries,
        valid=torch.from_numpy(valid),
        honf=torch.as_tensor(honf, dtype=torch.float32),
        geometry=torch.as_tensor(geometry, dtype=torch.float32),
        strength=torch.as_tensor(strength, dtype=torch.float32),
        diagnostics={
            **teacher,
            **entropy,
            "train_cases": len(case_ids),
            "fit_requests": len(parsed),
            "fit_associations": sum(map(len, requests)),
            "valid_physical_query_rows": int(valid.sum()),
        },
        case_ids=case_ids,
        encoded_queries=torch.from_numpy(encoded),
    )
