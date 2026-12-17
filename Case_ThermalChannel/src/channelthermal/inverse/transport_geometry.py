"""Protected Thermal starts and moves in source physical precision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from zlib import crc32

import numpy as np
from scipy.optimize import minimize

from honf_inverse_core.assembly.constrained_sampling import AffineRegion

from .local_assembly import (
    DOMAIN,
    LOCAL_COUNTS,
    MEMBER_HIGH,
    MEMBER_LOW,
    MIN_CENTER_DISTANCE,
    BaseSamplingError,
    BaseTrials,
    ThermalLocalRequest,
    sample_legal_base,
    thermal_geometry,
)

_LOWER = np.asarray(MEMBER_LOW)
_UPPER = np.asarray(MEMBER_HIGH)
MEMBER_RANGE = _UPPER - _LOWER
SENSOR_DISTANCE = DOMAIN["module_radius"] + 1e-5
_BUFFER = 1e-5
_PLANE_TOL = 1e-11
_RESTORATION_SOLVES = 6
_SOLVER_ITERATIONS = 60


def _records(values):
    if values is None:
        return None
    return np.where(np.isfinite(values), values, None).tolist()


@dataclass(frozen=True)
class StartResult:
    members: np.ndarray | None
    raw_members: np.ndarray | None
    member_ids: tuple
    source: str
    status: str
    failure: str | None
    raw_margins: dict
    raw_failures: list[str]
    margins: dict
    last_candidate: np.ndarray | None
    displacement_rms: float | None
    attempts: tuple[dict, ...]
    seconds: float
    trials: BaseTrials | None = None

    @property
    def solves(self):
        return len(self.attempts)

    def to_record(self):
        return {
            "source": self.source,
            "status": self.status,
            "failure": self.failure,
            "member_ids": list(self.member_ids),
            "raw_members": _records(self.raw_members),
            "raw_margins": self.raw_margins,
            "raw_failures": self.raw_failures,
            "members": _records(self.members),
            "margins": self.margins,
            "last_candidate": _records(self.last_candidate) if self.members is None else None,
            "displacement": _records(self.last_candidate - self.raw_members) if self.last_candidate is not None else None,
            "displacement_rms": self.displacement_rms,
            "base_trials": None if self.trials is None else asdict(self.trials),
            "solves": self.solves,
            "solver_iterations_cap": _SOLVER_ITERATIONS,
            "attempts": list(self.attempts),
            "seconds": self.seconds,
        }


@dataclass(frozen=True)
class MoveResult:
    members: np.ndarray | None
    failure: str | None
    proposed_increment: np.ndarray
    accepted_increment: np.ndarray | None
    margins: dict
    correction_rms: float | None
    solves: int
    solve_seconds: float
    seconds: float
    zero: bool

    def to_record(self):
        return {
            "failure": self.failure,
            "proposed_increment": _records(self.proposed_increment),
            "accepted_increment": _records(self.accepted_increment),
            "margins": self.margins,
            "correction_rms": self.correction_rms,
            "zero": self.zero,
            "solve": bool(self.solves),
            "solves": self.solves,
            "solver_iterations_cap": _SOLVER_ITERATIONS,
            "solve_seconds": self.solve_seconds,
            "seconds": self.seconds,
        }


@dataclass(frozen=True)
class TransportPlanes:
    """Complete native inequalities `slack + matrix · physical_increment >= 0`."""

    matrix: np.ndarray
    slack: np.ndarray
    labels: tuple[tuple, ...]
    power_rows: np.ndarray


def _direction(*ids):
    """A reproducible unit direction for an exactly coincident physical record."""
    code = crc32(repr(ids).encode("utf-8"))
    angle = code * (2 * np.pi / 2**32)
    return np.array((np.cos(angle), np.sin(angle)))


class TransportGeometry:
    """The public box, power budget and point exclusions for one inventory."""

    def __init__(self, request: ThermalLocalRequest, sensors, *, member_ids=None, free=None):
        self.request = request
        count = request.count
        if count not in LOCAL_COUNTS:
            raise ValueError("Unsupported Thermal transport inventory")
        ids = (f"module:{index}" for index in range(count)) if member_ids is None else member_ids
        self.member_ids = tuple(key.item() if isinstance(key, np.generic) else key for key in ids)
        if (
            len(self.member_ids) != count
            or any(type(key) not in (str, int) or key == "" for key in self.member_ids)
            or len({str(key) for key in self.member_ids}) != count
        ):
            raise ValueError("One unique original member ID is needed for each Thermal record")
        self.free = np.ones((count, 3), dtype=bool) if free is None else np.asarray(free, dtype=bool).copy()
        if self.free.shape != (count, 3):
            raise ValueError("The free-axis mask must follow the member and variable order")
        self.sensor_ids = tuple(sorted(sensors))
        self._sensors = np.asarray([sensors[key] for key in self.sensor_ids], dtype=float).reshape(-1, 2)
        if not np.isfinite(self._sensors).all():
            raise ValueError("Required Thermal sensor coordinates must be finite")
        pairs_left, pairs_right = np.triu_indices(count, 1)
        self._pairs = len(pairs_left)
        self._left = np.r_[pairs_left, np.repeat(np.arange(count), len(self.sensor_ids))]
        self._right = pairs_right
        self._clearance = np.repeat(
            (MIN_CENTER_DISTANCE, SENSOR_DISTANCE), (self._pairs, count * len(self.sensor_ids))
        )

    @classmethod
    def from_request(cls, compiler, request, *, member_ids=None, free=None):
        required = {support.name for term in request.terms for support in term.supports if support.kind == "point"}
        sensors = {key: compiler.positions[compiler.query_ids.index(key)] for key in required}
        return cls(request, sensors, member_ids=member_ids, free=free)

    def _offsets(self, members):
        left, right = self._left[: self._pairs], self._right
        pair = members[left, :2] - members[right, :2]
        sensor = members[:, None, :2] - self._sensors
        return np.concatenate((pair, sensor.reshape(-1, 2)))

    def _planes(self, members):
        offsets = self._offsets(members)
        distance = np.hypot(*offsets.T)
        normals = offsets / np.where(distance == 0, 1, distance)[:, None]
        for row in np.flatnonzero(distance == 0):
            left = str(self.member_ids[self._left[row]])
            if row < self._pairs:
                right = str(self.member_ids[self._right[row]])
                normals[row] = _direction("pair", *sorted((left, right)))
                if left > right:
                    normals[row] *= -1
            else:
                sensor = self.sensor_ids[(row - self._pairs) % len(self.sensor_ids)]
                normals[row] = _direction("sensor", left, sensor)
        return normals, distance - self._clearance

    def _matrix(self, normals, rows):
        matrix = np.zeros((len(rows), self.request.count, 3))
        columns = np.arange(len(rows))
        matrix[columns, self._left[rows], :2] = normals[rows]
        pairs = rows < self._pairs
        matrix[columns[pairs], self._right[rows[pairs]], :2] = -normals[rows[pairs]]
        return matrix

    def current_planes(self, members, *, clearance_buffer=_BUFFER):
        """Return all current pair, sensor, budget and member-box inequalities."""
        members = np.asarray(members, dtype=float)
        if members.shape != self.free.shape or not np.isfinite(members).all():
            raise ValueError("Physical planes require matching finite member records")
        if not np.isfinite(clearance_buffer) or clearance_buffer < 0:
            raise ValueError("Expected a finite nonnegative clearance buffer")
        normals, slack = self._planes(members)
        # Keep hold feasible when the source is closer than the requested buffer.
        slack -= np.clip(slack, 0.0, clearance_buffer)
        clearance = self._matrix(normals, np.arange(len(slack)))
        power = np.zeros_like(members)
        power[:, 2] = 1.0
        axes = ("x", "y", "power")
        box = np.eye(members.size).reshape(-1, *members.shape)
        lower, upper = self.request.budget
        total = members[:, 2].sum()
        ids = self.member_ids
        labels = (
            *(('pair', ids[i], ids[j]) for i, j in zip(self._left[:self._pairs], self._right, strict=True)),
            *(('sensor', member, sensor) for member in ids for sensor in self.sensor_ids),
            ('power_lower',),
            ('power_upper',),
            *((side, member, axis) for side in ('member_lower', 'member_upper') for member in ids for axis in axes),
        )
        power_rows = np.zeros(len(labels), dtype=bool)
        power_rows[len(slack):len(slack) + 2] = True
        return TransportPlanes(
            np.concatenate((clearance, power[None], -power[None], box, -box)),
            np.r_[slack, total - lower, upper - total, (members - _LOWER).ravel(), (_UPPER - members).ravel()],
            labels,
            power_rows,
        )

    def check(self, members):
        """Check bounds, pair distances and the native inclusive sensor ownership."""
        members = np.asarray(members, dtype=float)
        margins, failures = thermal_geometry(members, self.request.count)
        if self.sensor_ids and members.shape == self.free.shape and np.isfinite(members).all():
            dx, dy = (members[:, None, :2] - self._sensors).transpose(2, 0, 1)
            for key, distance in zip(self.sensor_ids, np.hypot(dx, dy).min(axis=0), strict=True):
                native = float(distance - DOMAIN["module_radius"])
                margin = float(distance - SENSOR_DISTANCE)
                margins[f"native_sensor_clearance_{key}"] = native
                margins[f"sensor_clearance_{key}"] = margin
                if native <= 0:
                    failures.append(f"occupied_sensor_{key}")
                elif margin < 0:
                    failures.append(f"sensor_buffer_{key}")
        return margins, failures

    def _immutable_failure(self, raw):
        if (((raw < _LOWER) | (raw > _UPPER)) & ~self.free).any():
            return "fixed_record_outside_box"
        low, high = self.request.budget
        mutable_power = self.free[:, 2]
        if (
            np.where(mutable_power, _LOWER[2], raw[:, 2]).sum() > high
            or np.where(mutable_power, _UPPER[2], raw[:, 2]).sum() < low
        ):
            return "impossible_fixed_power_budget"
        fixed_position = ~self.free[:, :2].any(axis=1)
        fixed_pair = fixed_position[self._left[: self._pairs]] & fixed_position[self._right]
        fixed_sensor = np.repeat(fixed_position, len(self.sensor_ids))
        if (np.hypot(*self._offsets(raw).T)[np.r_[fixed_pair, fixed_sensor]]
                < self._clearance[np.r_[fixed_pair, fixed_sensor]]).any():
            return "fixed_clearance_violation"
        return None

    def _clip_box_and_power(self, raw):
        """Project the power interval exactly up to a small interior rounding allowance."""
        current = np.where(self.free, np.clip(raw, _LOWER, _UPPER), raw)
        low, high = self.request.budget
        total = current[:, 2].sum()
        if low <= total <= high:
            return current
        free = self.free[:, 2]
        fixed = current[~free, 2].sum()
        power = raw[free, 2]
        feasible_low = max(low, fixed + free.sum() * _LOWER[2])
        feasible_high = min(high, fixed + free.sum() * _UPPER[2])
        inset = min(_BUFFER, (feasible_high - feasible_low) / 2)
        target = (feasible_low + inset if total < low else feasible_high - inset) - fixed
        left, right = _LOWER[2] - power.max(), _UPPER[2] - power.min()
        for _ in range(55):
            middle = 0.5 * left + 0.5 * right
            if np.clip(power + middle, _LOWER[2], _UPPER[2]).sum() < target:
                left = middle
            else:
                right = middle
        current[free, 2] = np.clip(power + 0.5 * left + 0.5 * right, _LOWER[2], _UPPER[2])
        return current

    def _restore_centers(self, raw, current, softened):
        started = perf_counter()
        normals, slack = self._planes(current)
        free = self.free.copy()
        free[:, 2] = False
        scale = np.broadcast_to(MEMBER_RANGE, free.shape)[free]
        matrix = self._matrix(normals, np.arange(len(slack)))[:, free] * scale
        lower = (np.broadcast_to(_LOWER, free.shape)[free] - current[free]) / scale
        upper = (np.broadcast_to(_UPPER, free.shape)[free] - current[free]) / scale
        can_reach = slack + (np.where(matrix > 0, upper, lower) * matrix).sum(axis=1)
        allowance = np.clip(can_reach / 2, 0, _BUFFER)
        slack = slack - allowance
        initial = np.zeros(len(scale))
        target = (raw - current)[free] / scale
        weights = np.ones_like(initial)
        bounds = list(zip(lower, upper, strict=True))
        linear = np.zeros_like(initial)
        if softened:
            n = len(slack)
            matrix = np.column_stack((matrix, np.eye(n)))
            initial = np.r_[initial, np.maximum(0, -slack)]
            weights = np.r_[weights, np.full(n, 20.0)]
            linear = np.r_[linear, np.full(n, 10.0)]
            target = np.r_[target, np.zeros(n)]
            bounds.extend([(0.0, None)] * n)
        solution = minimize(
            lambda value: 0.5 * np.dot(weights, (value - target) ** 2) + np.dot(linear, value),
            initial,
            jac=lambda value: weights * (value - target) + linear,
            method="SLSQP",
            bounds=bounds,
            constraints=({"type": "ineq", "fun": lambda value: matrix @ value + slack, "jac": lambda _: matrix},),
            options={"ftol": 1e-11, "maxiter": _SOLVER_ITERATIONS},
        )
        finite = np.isfinite(solution.x).all()
        candidate = current.copy()
        if finite:
            candidate[free] = current[free] + solution.x[: len(scale)] * scale
            candidate[free] = np.clip(candidate, _LOWER, _UPPER)[free]
        return candidate, {
            "kind": "slack" if softened else "hard",
            "success": bool(solution.success),
            "solver_message": str(solution.message),
            "iterations": int(solution.nit),
            "max_slack": float(solution.x[len(scale):].max()) if softened and finite else None,
            "seconds": perf_counter() - started,
        }

    def repair(self, raw_members):
        """Restore one submitted layout without using a field or a target witness."""
        return self._repair(np.asarray(raw_members, dtype=float).copy(), "supplied", None, perf_counter())

    def _repair(self, raw, source, trials, started):
        raw_margins, raw_failures = self.check(raw)
        attempts = []
        current = None
        failure = None
        if not raw_failures:
            current = raw
        elif raw.shape != self.free.shape or not np.isfinite(raw).all():
            failure = "invalid_start_records"
        else:
            failure = self._immutable_failure(raw)
            if failure is None:
                current = self._clip_box_and_power(raw)
                if self.check(current)[1]:
                    for index in range(_RESTORATION_SOLVES):
                        softened = index in (1, 3)
                        candidate, attempt = self._restore_centers(raw, current, softened)
                        attempts.append(attempt)
                        if not softened and not self.check(candidate)[1]:
                            current = candidate
                            break
                        if softened:
                            current = candidate
                    else:
                        current = candidate
                        failure = "restoration_exhausted"
        margins = self.check(current)[0] if current is not None else {}
        rmse = float(np.sqrt(np.mean(((current - raw) / MEMBER_RANGE)[self.free] ** 2))) if (
            current is not None and self.free.any()
        ) else (0.0 if current is not None else None)
        status = "restoration_failed" if failure else "repaired" if raw_failures else "unchanged"
        return StartResult(
            current if failure is None else None, raw, self.member_ids, source, status, failure, raw_margins,
            raw_failures, margins, current, rmse, tuple(attempts), perf_counter() - started, trials,
        )

    def start(self, rng, *, raw_members=None, independent=False):
        """Draw a single legal-law or independent-box source and retain its restoration."""
        started = perf_counter()
        if raw_members is not None:
            if independent:
                raise ValueError("Select either supplied records or independent box sampling")
            return self._repair(np.asarray(raw_members, dtype=float).copy(), "supplied", None, started)
        if independent:
            raw = rng.uniform(_LOWER, _UPPER, size=self.free.shape)
            return self._repair(raw, "independent_box", None, started)
        try:
            raw, trials = sample_legal_base(self.request.count, rng)
        except BaseSamplingError as error:
            return StartResult(
                None, None, self.member_ids, "legal_sampling", "base_exhausted", str(error), {}, [], {}, None, None,
                (), perf_counter() - started, error.trials,
            )
        return self._repair(raw, "legal_sampling", trials, started)

    def _project_move(self, current, raw, cap, normals, slack):
        # Every closest feasible point is at most the distance to the feasible zero move.
        target = np.where(self.free, raw - current, 0.0)
        reach = np.linalg.norm(target / MEMBER_RANGE) * MEMBER_RANGE
        low = np.maximum.reduce((_LOWER - current, -cap, target - reach))
        high = np.minimum.reduce((_UPPER - current, cap, target + reach))
        low = np.where(self.free, low, 0)
        high = np.where(self.free, high, 0)
        left = self._left
        least = (np.where(normals > 0, low[left, :2], high[left, :2]) * normals).sum(axis=1)
        right_normals = -normals[: self._pairs]
        least[: self._pairs] += (
            np.where(right_normals > 0, low[self._right, :2], high[self._right, :2]) * right_normals
        ).sum(axis=1)
        rows = np.flatnonzero(least + np.maximum(0, slack - _BUFFER) <= _PLANE_TOL)
        matrix = self._matrix(normals, rows).reshape(len(rows), current.size)
        power = np.broadcast_to((0, 0, 1), current.shape).ravel().copy()
        total = current[:, 2].sum()
        budget = self.request.budget
        cap_rows = np.flatnonzero(self.free & (cap < current - _LOWER))
        cap_rows_upper = np.flatnonzero(self.free & (cap < _UPPER - current))
        limit_rows = np.r_[cap_rows, cap_rows_upper]
        step_matrix = np.zeros((len(limit_rows), current.size))
        step_matrix[np.arange(len(limit_rows)), limit_rows] = np.repeat(
            (1, -1), (len(cap_rows), len(cap_rows_upper))
        )
        region = AffineRegion(
            _LOWER,
            _UPPER,
            np.vstack((matrix, power, -power, step_matrix)),
            np.r_[np.maximum(slack[rows], 0), total - budget[0], budget[1] - total, cap.ravel()[limit_rows]],
            (),
            _BUFFER,
        )
        return current + region.project(current, raw, self.free)

    def move(self, current, proposed, *, step_fraction=None, roundtrip=None):
        """Accept one physical increment under conservative segment constraints."""
        started = perf_counter()
        current, proposed = np.asarray(current, dtype=float), np.asarray(proposed, dtype=float)
        if current.shape != self.free.shape or proposed.shape != self.free.shape:
            raise ValueError("Transport movement needs matching active physical records")
        fraction = float("inf") if step_fraction is None else step_fraction
        cap = np.broadcast_to(np.asarray(fraction) * MEMBER_RANGE, self.free.shape)
        if np.isnan(cap).any() or (cap < 0).any():
            raise ValueError("Transport step caps must be nonnegative")
        raw = proposed - current
        margins, failures = self.check(current)
        candidate = None
        solves, solve_time = 0, 0.0
        failure = "infeasible_move_start" if failures else None
        if failure is None and not np.isfinite(raw).all():
            failure = "nonfinite_proposal"
        if failure is None:
            normals, slack = self._planes(current)

            def validate(value):
                result, failed = self.check(value)
                if failed or not np.array_equal(value[~self.free], current[~self.free]):
                    return result, False
                plane = (normals * self._offsets(value)).sum(axis=1)
                valid = (plane >= self._clearance - _PLANE_TOL).all()
                return result, bool(valid and (np.abs(value - current) <= cap + _PLANE_TOL).all())

            candidate = np.where(self.free, proposed, current)
            margins, valid = validate(candidate)
            if not valid:
                solves = 1
                before = perf_counter()
                try:
                    candidate = self._project_move(current, proposed, cap, normals, slack)
                except ArithmeticError:
                    failure = "coupled_projection_failed"
                finally:
                    solve_time = perf_counter() - before
            if failure is None and (solves or roundtrip is not None):
                if roundtrip is not None:
                    candidate = np.asarray(roundtrip(candidate), dtype=float)
                margins, valid = validate(candidate)
                if not valid:
                    failure = "invalid_decoded_projection"
        if failure is not None:
            return MoveResult(None, failure, raw, None, margins, None, solves, solve_time, perf_counter() - started, False)
        accepted = candidate - current
        correction = float(np.sqrt(np.mean(((accepted - raw) / MEMBER_RANGE) ** 2)))
        return MoveResult(
            candidate, None, raw, accepted, margins, correction, solves, solve_time, perf_counter() - started,
            bool(np.array_equal(candidate, current)),
        )
