"""Public Round-2 Thermal requests, physical support and base sampling."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.local_types import LocalInitial, LocalPublic

from .assembly_bank import (
    CONTROLS,
    COUNTS,
    DOMAIN,
    FIELD_CHANNELS,
    FIXED_CONDITIONS,
    MEMBER_HIGH,
    MEMBER_LOW,
    MIN_CENTER_DISTANCE,
)

LOCAL_COUNTS = tuple(count for count in COUNTS if count > 1)
FIELD_UNITS = ("dataset velocity", "dataset velocity", "dataset pressure", "dataset vorticity", "dataset temperature")
AXIS_LENGTHS = (DOMAIN["lx"], DOMAIN["ly"])
REDUCERS = ("point", "difference", "area_mean", "maximum")
SUPPORT_KINDS = ("point", "fluid_rectangle", "material")
MATERIAL_SAMPLES = "all_present_disk_samples"
QUERY_IDS = tuple(f"q{index:02d}" for index in range(32))


@dataclass(frozen=True)
class ThermalSupport:
    kind: str
    name: str


SUPPORT_REDUCTIONS = {
    "middle_mean_T": ("area_mean", "temperature", (ThermalSupport("fluid_rectangle", "middle_fluid"),)),
    "upper_peak_T": ("maximum", "temperature", (ThermalSupport("fluid_rectangle", "upper_fluid"),)),
    "pressure_drop": (
        "difference",
        "p",
        (ThermalSupport("fluid_rectangle", "inlet_strip"), ThermalSupport("fluid_rectangle", "outlet_strip")),
    ),
    "material_peak_T": ("maximum", "temperature", (ThermalSupport("material", MATERIAL_SAMPLES),)),
}
_NATIVE_REDUCTION_IDS = {spec: name for name, spec in SUPPORT_REDUCTIONS.items()}


@dataclass(frozen=True)
class ThermalTerm:
    reducer: str
    channel: str
    supports: tuple[ThermalSupport, ...]
    lower: float | None = None
    upper: float | None = None
    lower_closed: bool = True
    upper_closed: bool = True
    value: float | None = None
    tolerance: float | None = None

    @property
    def reduction_id(self) -> str | None:
        return _NATIVE_REDUCTION_IDS.get((self.reducer, self.channel, self.supports))

    @property
    def is_global(self) -> bool:
        return self.supports[0].kind == "material"


def _term_key(term: ThermalTerm) -> str:
    return json.dumps(asdict(term), sort_keys=True, allow_nan=False)


def conditions(re: float) -> dict[str, float]:
    return {"re": re, "nu": 0.9 / re, **FIXED_CONDITIONS}


@dataclass(frozen=True)
class ThermalLocalRequest:
    """One request at fixed count and control, in native Thermal units."""

    count: int
    re: float
    terms: tuple[ThermalTerm, ...]

    @property
    def budget(self) -> tuple[float, float]:
        return float(self.count), 1.5 * self.count

    def to_record(self) -> dict:
        """Serialize the public fixture and terms without any factual-scene information."""
        return {
            "count": self.count,
            "re": self.re,
            "domain": {
                **DOMAIN,
                "coordinate_units": "dataset length",
                "position_scale": list(AXIS_LENGTHS),
                "native_cell_area": math.prod(AXIS_LENGTHS) / (DOMAIN["nx"] * DOMAIN["ny"]),
            },
            "inventory": {
                "type": "disk",
                "radius": DOMAIN["module_radius"],
                "count": self.count,
                "variables": ["x", "y", "power"],
                "free": [True, True, True],
                "lower": list(MEMBER_LOW),
                "upper": list(MEMBER_HIGH),
                "minimum_center_distance": MIN_CENTER_DISTANCE,
            },
            "budget": {"variable": "power", "unit": "dataset power", "sum_interval": list(self.budget)},
            "conditions": conditions(self.re),
            "query_support": {
                "positions_from": "public_queries.json",
                "ids": list(QUERY_IDS),
                "representative_area": math.prod(AXIS_LENGTHS) / len(QUERY_IDS),
                "channel_units": dict(zip(FIELD_CHANNELS, FIELD_UNITS, strict=True)),
            },
            "terms": [json.loads(_term_key(term)) for term in sorted(self.terms, key=_term_key)],
        }


@dataclass(frozen=True)
class ThermalLocalScales:
    field_mean: tuple[float, ...]
    field_std: tuple[float, ...]

    def __post_init__(self):
        if (
            len(self.field_mean) != len(FIELD_CHANNELS)
            or len(self.field_std) != len(FIELD_CHANNELS)
            or not np.isfinite(self.field_mean).all()
            or not np.isfinite(self.field_std).all()
            or min(self.field_std) <= 0
        ):
            raise ValueError("Thermal physical normalization has invalid channel statistics")

    def to_record(self) -> dict:
        return {
            "field_channels": list(FIELD_CHANNELS),
            "field_mean": list(self.field_mean),
            "field_std": list(self.field_std),
            "member_lower": list(MEMBER_LOW),
            "member_upper": list(MEMBER_HIGH),
        }

    @classmethod
    def from_record(cls, record: Mapping) -> ThermalLocalScales:
        scales = cls(tuple(record["field_mean"]), tuple(record["field_std"]))
        if scales.to_record() != dict(record):
            raise ValueError("Thermal public normalization does not match the declared channels and bounds")
        return scales

    @staticmethod
    def encode_members(members: np.ndarray) -> np.ndarray:
        return 2.0 * (members - MEMBER_LOW) / (np.asarray(MEMBER_HIGH) - MEMBER_LOW) - 1.0

    @staticmethod
    def decode_members(members):
        if isinstance(members, torch.Tensor):
            lower, upper = members.new_tensor(MEMBER_LOW), members.new_tensor(MEMBER_HIGH)
        else:
            lower, upper = np.asarray(MEMBER_LOW), np.asarray(MEMBER_HIGH)
        return (members + 1.0) * (upper - lower) / 2.0 + lower

    def encode_fields(self, fields: np.ndarray) -> np.ndarray:
        return (fields - self.field_mean) / self.field_std

    def decode_fields(self, fields):
        if isinstance(fields, torch.Tensor):
            mean, std = fields.new_tensor(self.field_mean), fields.new_tensor(self.field_std)
        else:
            mean, std = np.asarray(self.field_mean), np.asarray(self.field_std)
        return fields * std + mean


@dataclass(frozen=True)
class BaseTrials:
    center_trials: tuple[int, ...]
    power_trials: int


class BaseSamplingError(RuntimeError):
    def __init__(self, message: str, trials: BaseTrials):
        super().__init__(
            f"{message}. Consumed {sum(trials.center_trials)} center and {trials.power_trials} power trials"
        )
        self.trials = trials


def sample_legal_base(count: int, rng: np.random.Generator) -> tuple[np.ndarray, BaseTrials]:
    """Sample a feasible design using only the public count and physical constraints."""
    if count not in LOCAL_COUNTS:
        raise ValueError("Unsupported Thermal base inventory count")
    lower, upper = np.asarray(MEMBER_LOW), np.asarray(MEMBER_HIGH)
    centers = np.empty((count, 2), dtype=np.float64)
    attempts = []
    for row in range(count):
        for trial in range(1, 129):
            position = rng.uniform(lower[:2], upper[:2])
            delta = centers[:row] - position
            if (np.einsum("ij,ij->i", delta, delta) >= MIN_CENTER_DISTANCE**2).all():
                centers[row] = position
                attempts.append(trial)
                break
        else:
            raise BaseSamplingError("Thermal base placement exhausted", BaseTrials((*attempts, 128), 0))
    for trial in range(1, 33):
        power = rng.uniform(MEMBER_LOW[2], MEMBER_HIGH[2], size=count)
        if count <= power.sum() <= 1.5 * count:
            members = np.column_stack((centers, power))[rng.permutation(count)]
            return members, BaseTrials(tuple(attempts), trial)
    raise BaseSamplingError("Thermal base power sampling exhausted", BaseTrials(tuple(attempts), 32))


def thermal_geometry(members: np.ndarray, count: int) -> tuple[dict[str, float | None], list[str]]:
    """Signed native feasibility margins for the realized records."""
    names = (
        "x_lower",
        "y_lower",
        "power_lower",
        "x_upper",
        "y_upper",
        "power_upper",
        "budget_lower",
        "budget_upper",
        "pair_clearance",
    )
    margins = dict.fromkeys(names)
    members = np.asarray(members, dtype=np.float64)
    if members.ndim != 2 or members.shape[1] != len(MEMBER_LOW) or not np.isfinite(members).all():
        return margins, ["invalid_member_records"]
    if len(members) != count or count not in LOCAL_COUNTS:
        return margins, ["count_outside_request"]
    lower = (members - MEMBER_LOW).min(axis=0)
    upper = (MEMBER_HIGH - members).min(axis=0)
    total = members[:, 2].sum()
    left, right = np.triu_indices(count, 1)
    offset = members[left, :2] - members[right, :2]
    clearance = np.hypot(offset[:, 0], offset[:, 1]).min() - MIN_CENTER_DISTANCE
    margins = dict(zip(names, map(float, (*lower, *upper, total - count, 1.5 * count - total, clearance)), strict=True))
    return margins, [name for name, value in margins.items() if value < 0.0]


def geometry_penalty(members: torch.Tensor, public: LocalPublic) -> torch.Tensor:
    """Largest positive violation divided by its physical constraint range."""
    active = public.active
    raw = ThermalLocalScales.decode_members(members)
    bounds = ((members.abs() - 1.0) / 2.0).relu()
    bounds = bounds.masked_fill(~active[..., None], 0.0).flatten(1).amax(dim=1)
    power = raw[..., 2].masked_fill(~active, 0.0).sum(-1)
    count = active.sum(dim=-1).to(power)
    budget = (torch.maximum(count - power, power - 1.5 * count) / (0.5 * count).clamp_min(0.5)).relu()
    centers = raw[..., :2]
    difference = centers[:, :, None] - centers[:, None, :]
    distance = torch.linalg.vector_norm(difference, dim=-1)
    pairs = (active[:, :, None] & active[:, None, :]).triu(1)
    clearance = (1.0 - distance / MIN_CENTER_DISTANCE).relu().masked_fill(~pairs, 0.0).flatten(1).amax(dim=1)
    return torch.maximum(torch.maximum(bounds, budget), clearance)


def _finite_number(value, label: str) -> float:
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{label} must be a finite number")


class ThermalLocalCompiler:
    """Compile only the public fixture, fit statistics and caller-supplied request."""

    condition_dim = len(FIXED_CONDITIONS) + 4  # Re, viscosity and the two power-budget sides
    term_dim = len(REDUCERS) + len(FIELD_CHANNELS) + 9 + 2 * (len(SUPPORT_KINDS) + 4)

    def __init__(self, round1_root: Path, normalization: ThermalLocalScales | Mapping):
        dataset = Path(round1_root) / "dataset"
        rows = json.loads((dataset / "public_queries.json").read_text(encoding="utf-8"))["queries"]
        self.query_ids = tuple(row["query_id"] for row in rows)
        self.positions = np.asarray([row["xy"] for row in rows], dtype=np.float64)
        grid = np.asarray([(row["ix"], row["iy"]) for row in rows])
        shape = np.asarray([DOMAIN["nx"], DOMAIN["ny"]])
        if (
            self.query_ids != QUERY_IDS
            or grid.dtype.kind not in "iu"
            or (grid < 0).any()
            or (grid >= shape).any()
            or len(np.unique(grid, axis=0)) != len(grid)
            or not np.array_equal(self.positions, (grid + 0.5) * np.asarray(AXIS_LENGTHS) / shape)
        ):
            raise ValueError("Thermal public query IDs, native coordinates or grid indices are inconsistent")
        self.cell_indices = grid[:, 1] * DOMAIN["nx"] + grid[:, 0]
        native_support = json.loads((dataset / "kpi_requests.json").read_text(encoding="utf-8"))
        self.rectangles = native_support["rectangles"]
        self.rectangle_cells = native_support["grid_cells_by_support"]
        self.minimum_rectangle_coverage = native_support["minimum_requested_rectangle_fluid_fraction"]
        self.scales = (
            normalization
            if isinstance(normalization, ThermalLocalScales)
            else ThermalLocalScales.from_record(normalization)
        )
        self.domain = DOMAIN.copy()
        self.fixed_conditions = FIXED_CONDITIONS.copy()
        self._support_data = {}
        for kind, names in zip(SUPPORT_KINDS, (self.query_ids, self.rectangles, (MATERIAL_SAMPLES,)), strict=True):
            for name in names:
                support = ThermalSupport(kind, name)
                self._support_data[support] = self._make_support(support)

    def _make_support(self, support: ThermalSupport) -> tuple[np.ndarray, np.ndarray]:
        incidence = np.zeros(len(self.query_ids), dtype=np.float32)
        feature = np.zeros(len(SUPPORT_KINDS) + 4, dtype=np.float32)
        feature[SUPPORT_KINDS.index(support.kind)] = 1.0
        if support.kind == "point":
            index = self.query_ids.index(support.name)
            x, y = self.positions[index] / AXIS_LENGTHS
            incidence[index] = 1.0
            feature[-4:] = (x, x, y, y)
        elif support.kind == "fluid_rectangle":
            xlo, xhi, ylo, yhi = self.rectangles[support.name]
            lx, ly = AXIS_LENGTHS
            x, y = self.positions.T
            incidence[:] = (xlo <= x) & (x < xhi) & (ylo <= y) & (y < yhi)
            feature[-4:] = (xlo / lx, xhi / lx, ylo / ly, yhi / ly)
        return incidence, feature

    def _parse_term(self, payload: Mapping) -> ThermalTerm:
        allowed = {
            "reducer",
            "channel",
            "supports",
            "lower",
            "upper",
            "lower_closed",
            "upper_closed",
            "value",
            "tolerance",
        }
        if not isinstance(payload, Mapping) or set(payload) - allowed:
            raise ValueError("A Thermal term must use the typed support and bound vocabulary")
        support_rows = payload.get("supports", ())
        if not isinstance(support_rows, (list, tuple)) or any(
            not isinstance(item, Mapping)
            or set(item) != {"kind", "name"}
            or not all(isinstance(value, str) for value in item.values())
            for item in support_rows
        ):
            raise ValueError("Thermal term supports require a kind and public support name")
        supports = tuple(ThermalSupport(**item) for item in support_rows)
        reducer, channel = payload.get("reducer"), payload.get("channel")
        if (
            channel not in FIELD_CHANNELS
            or reducer not in REDUCERS
            or any(support not in self._support_data for support in supports)
            or len(supports) != (2 if reducer == "difference" else 1)
        ):
            raise ValueError("Unsupported Thermal reducer, field or support")
        kinds = tuple(support.kind for support in supports)
        if not (
            reducer == "point"
            and kinds == ("point",)
            or reducer == "difference"
            and kinds == ("point", "point")
            and supports[0] != supports[1]
            or (reducer, channel, supports) in _NATIVE_REDUCTION_IDS
        ):
            raise ValueError("No native measurement is available for the requested Thermal reduction")
        values = {
            key: None if payload.get(key) is None else _finite_number(payload[key], key)
            for key in ("lower", "upper", "value", "tolerance")
        }
        lower, upper, value, tolerance = (values[key] for key in ("lower", "upper", "value", "tolerance"))
        lower_closed, upper_closed = (payload.get(key, True) for key in ("lower_closed", "upper_closed"))
        if type(lower_closed) is not bool or type(upper_closed) is not bool:
            raise ValueError("Thermal interval side closure must be Boolean")
        if value is not None:
            if reducer != "point" or tolerance is None or tolerance <= 0 or lower is not None or upper is not None:
                raise ValueError("Exact point observations require a positive tolerance and no interval sides")
        elif tolerance is not None or (lower is None and upper is None):
            raise ValueError("A Thermal demand requires at least one interval side")
        elif (
            lower is not None
            and upper is not None
            and (lower > upper or (lower == upper and not (lower_closed and upper_closed)))
        ):
            raise ValueError("Contradictory Thermal interval sides")
        return ThermalTerm(
            reducer,
            channel,
            supports,
            lower,
            upper,
            lower is None or lower_closed,
            upper is None or upper_closed,
            value,
            tolerance,
        )

    def parse(self, payload: Mapping) -> ThermalLocalRequest:
        """Validate public inputs independently of the factual bank."""
        keys = {"count", "re", "domain", "inventory", "budget", "conditions", "query_support", "terms"}
        if not isinstance(payload, Mapping) or set(payload) - keys:
            raise ValueError("Thermal public request contains unsupported keys")
        count, re = (_finite_number(payload.get(key), key) for key in ("count", "re"))
        if count not in LOCAL_COUNTS or re not in CONTROLS:
            raise ValueError("Unsupported Thermal inventory count or Reynolds number")
        rows = payload.get("terms", ())
        if not isinstance(rows, (list, tuple)):
            raise TypeError("Thermal terms must be an ordered list of typed records")
        terms = tuple(sorted({self._parse_term(row) for row in rows}, key=_term_key))
        request = ThermalLocalRequest(int(count), re, terms)
        fixed = request.to_record()
        for key in set(payload) - {"terms"}:
            if fixed[key] != payload[key]:
                raise ValueError(f"Inconsistent Thermal public {key}")
        self._validate_constraints(terms)
        return request

    @staticmethod
    def _validate_constraints(terms: tuple[ThermalTerm, ...]):
        intervals = {}
        exact = {}
        for term in terms:
            key = term.reducer, term.channel, term.supports
            lower, upper = intervals.get(key, ((-math.inf, False), (math.inf, False)))
            if term.lower is not None:
                lower = max(lower, (term.lower, not term.lower_closed))
            if term.upper is not None:
                # At a coincident upper limit the open side is stricter.
                upper = min(upper, (term.upper, term.upper_closed))
            if term.value is not None and exact.setdefault(key, term.value) != term.value:
                raise ValueError("Conflicting exact values for the same Thermal point and channel")
            if lower[0] > upper[0] or (lower[0] == upper[0] and (lower[1] or not upper[1])):
                raise ValueError("Conflicting Thermal bounds for the same reduction")
            intervals[key] = lower, upper
        for key, value in exact.items():
            (lower, open_lower), (upper, closed_upper) = intervals[key]
            if (
                value < lower
                or value > upper
                or (value == lower and open_lower)
                or (value == upper and not closed_upper)
            ):
                raise ValueError("Exact Thermal value falls outside the corresponding interval")

    def compile(self, requests: Sequence[ThermalLocalRequest]) -> LocalPublic:
        """Encode observed values, ordered supports and conditions as model tensors."""
        return self._compile(tuple(self.parse(request.to_record()) for request in requests))

    def _compile(self, requests: Sequence[ThermalLocalRequest]) -> LocalPublic:
        if not requests:
            raise ValueError("At least one Thermal request is needed to compile a batch")
        batch, queries, width = len(requests), len(self.query_ids), len(FIELD_CHANNELS)
        term_count = max(1, max(len(request.terms) for request in requests))
        max_members = max(LOCAL_COUNTS)
        terms = np.zeros((batch, term_count, self.term_dim), dtype=np.float32)
        term_mask = np.zeros((batch, term_count), dtype=bool)
        support = np.zeros((batch, queries, term_count, 2), dtype=np.float32)
        global_terms = np.zeros_like(term_mask)
        observed = np.zeros((batch, queries, width), dtype=bool)
        values = np.zeros((batch, queries, width), dtype=np.float32)
        active = np.arange(max_members) < np.asarray([request.count for request in requests])[:, None]
        condition = np.empty((batch, self.condition_dim), dtype=np.float32)
        param_start = len(REDUCERS) + width
        role_width = len(SUPPORT_KINDS) + 4
        for row, request in enumerate(requests):
            numeric = conditions(request.re)
            condition[row] = (
                request.re / max(CONTROLS),
                numeric["nu"] / (0.9 / min(CONTROLS)),
                *FIXED_CONDITIONS.values(),
                *(side / (max_members * MEMBER_HIGH[2]) for side in request.budget),
            )
            for index, term in enumerate(request.terms):
                field = FIELD_CHANNELS.index(term.channel)
                token = terms[row, index]
                token[REDUCERS.index(term.reducer)] = 1.0
                token[len(REDUCERS) + field] = 1.0
                mean = 0.0 if term.reducer == "difference" else self.scales.field_mean[field]
                std = self.scales.field_std[field]
                token[param_start : param_start + 9] = (
                    *[
                        (value - mean) / std if value is not None else 0.0
                        for value in (term.lower, term.upper, term.value)
                    ],
                    term.tolerance / std if term.tolerance is not None else 0.0,
                    term.lower is not None,
                    term.upper is not None,
                    term.lower is not None and term.lower_closed,
                    term.upper is not None and term.upper_closed,
                    term.value is not None,
                )
                for role, item in enumerate(term.supports):
                    incidence, feature = self._support_data[item]
                    support[row, :, index, role] = incidence
                    start = param_start + 9 + role * role_width
                    token[start : start + role_width] = feature
                term_mask[row, index] = True
                global_terms[row, index] = term.is_global
                if term.value is not None:
                    query = self.query_ids.index(term.supports[0].name)
                    observed[row, query, field] = True
                    values[row, query, field] = (term.value - mean) / std

        positions = torch.as_tensor(self.positions / AXIS_LENGTHS, dtype=torch.float32)
        return LocalPublic(
            terms=torch.from_numpy(terms),
            term_mask=torch.from_numpy(term_mask),
            support=torch.from_numpy(support),
            global_terms=torch.from_numpy(global_terms),
            positions=positions.expand(batch, -1, -1),
            measure=torch.full((batch, queries), math.prod(AXIS_LENGTHS) / queries, dtype=torch.float32),
            observed=torch.from_numpy(observed),
            values=torch.from_numpy(values),
            member_types=torch.zeros((batch, max_members), dtype=torch.long),
            active=torch.from_numpy(active),
            fixed=torch.zeros((batch, max_members, len(MEMBER_LOW)), dtype=torch.float32),
            free=torch.from_numpy(np.broadcast_to(active[..., None], (batch, max_members, len(MEMBER_LOW))).copy()),
            condition=torch.from_numpy(condition),
        )

    def encode_initial(self, public: LocalPublic, members: np.ndarray, field_noise: np.ndarray) -> LocalInitial:
        members = self.scales.encode_members(members)
        encoded = torch.from_numpy(members.astype(np.float32)).masked_fill(~public.active[..., None], 0.0)
        fields = torch.where(public.observed, public.values, torch.as_tensor(field_noise, dtype=torch.float32))
        return LocalInitial(encoded, fields)

    def draw_initial(
        self,
        requests: Sequence[ThermalLocalRequest],
        rngs: Sequence[np.random.Generator],
        *,
        public: LocalPublic | None = None,
    ) -> tuple[LocalInitial, tuple[BaseTrials, ...]]:
        """Draw each base on its own RNG stream, independent of demands and batch shape."""
        public = self.compile(requests) if public is None else public
        members = np.zeros(tuple(public.fixed.shape), dtype=np.float64)
        fields = np.empty(tuple(public.values.shape), dtype=np.float32)
        trials = []
        for index, (request, rng) in enumerate(zip(requests, rngs, strict=True)):
            members[index, : request.count], setup = sample_legal_base(request.count, rng)
            fields[index] = rng.standard_normal(fields.shape[1:], dtype=np.float32)
            trials.append(setup)
        return self.encode_initial(public, members, fields), tuple(trials)

    def term_value(self, term: ThermalTerm, fields: np.ndarray, valid: np.ndarray, reductions: Mapping) -> float | None:
        """Evaluate required supports without inferring any missing physical value."""
        points = all(support.kind == "point" for support in term.supports)
        if not points:
            value = reductions.get(term.reduction_id)
            return float(value) if value is not None and math.isfinite(value) else None
        channel = FIELD_CHANNELS.index(term.channel)
        values = []
        for support in term.supports:
            index = self.query_ids.index(support.name)
            present = valid[index] if valid.ndim == 1 else valid[index, channel]
            if not present or not math.isfinite(fields[index, channel]):
                return None
            values.append(float(fields[index, channel]))
        return values[0] - values[1] if term.reducer == "difference" else values[0]

    def score_terms(
        self,
        request: ThermalLocalRequest,
        fields: np.ndarray,
        valid: np.ndarray,
        reductions: Mapping,
        *,
        iqrs: Sequence[float | None] | None = None,
    ) -> list[dict]:
        """Score native-unit values with their exact inclusive or strict sides."""
        fields, valid = np.asarray(fields), np.asarray(valid)
        if fields.shape != (len(self.query_ids), len(FIELD_CHANNELS)) or valid.shape not in {
            fields.shape,
            fields.shape[:1],
        }:
            raise ValueError("Thermal measurements must follow public query and channel order")
        if iqrs is None:
            iqrs = (None,) * len(request.terms)
        result = []
        for term, iqr in zip(request.terms, iqrs, strict=True):
            value = self.term_value(term, fields, valid, reductions)
            margin = error = violation = None
            open_failure = False
            if value is not None:
                if term.value is not None:
                    error = value - term.value
                    margin = term.tolerance - abs(error)
                else:
                    lower = math.inf if term.lower is None else value - term.lower
                    upper = math.inf if term.upper is None else term.upper - value
                    margin = min(lower, upper)
                    open_failure = (lower == 0 and not term.lower_closed) or (upper == 0 and not term.upper_closed)
                violation = max(-margin, 0.0)
            result.append(
                {
                    "value": value,
                    "margin": margin,
                    "error": error,
                    "met": margin is not None and margin >= 0 and not open_failure,
                    "native_violation": violation,
                    "open_boundary_failure": open_failure,
                    "zero_iqr": None if iqr is None else iqr == 0.0,
                    "normalized_violation": violation / iqr
                    if violation is not None and iqr is not None and iqr > 0
                    else None,
                }
            )
        return result
