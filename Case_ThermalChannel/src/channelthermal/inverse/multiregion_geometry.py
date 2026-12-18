"""Physical layout checks and bounded motion repairs for Thermal Round 7."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .local_assembly import MEMBER_HIGH, MEMBER_LOW, QUERY_IDS, ThermalLocalRequest
from .transport_geometry import MEMBER_RANGE, TransportGeometry

POWER_RULES = ("ordinary", "fixed_total")
POWER_ATOL = 1e-8
LOCAL_RADIUS = 0.03
POSITION_RADII = (0.03, 0.06, 0.12, 0.16, 0.20, 0.24)
POWER_RADII = (0.05, 0.15, 0.30)
OUTLET_ANCHORS = ("q07", "q15", "q23", "q31")
_GEOMETRY_ATOL = 1e-12
_REPAIR_BUFFER = 1e-8
_LOWER = np.asarray(MEMBER_LOW)
_UPPER = np.asarray(MEMBER_HIGH)


@dataclass(frozen=True)
class GeometryMove:
    members: np.ndarray | None
    motion: np.ndarray | None
    failure: str | None
    proposed_motion: np.ndarray
    blockers: tuple
    margins: dict
    repairs: int
    power_residual: float | None
    correction_rms: float | None
    lost_fraction: float | None
    cosine: float | None
    tangent_clear: bool
    segment_clear: bool
    endpoint_clear: bool

    @property
    def zero(self):
        return self.motion is not None and not np.any(self.motion)

    def to_record(self):
        return {
            "proposed_motion": self.proposed_motion.tolist(),
            "motion": None if self.motion is None else self.motion.tolist(),
            "failure": self.failure,
            "blockers": self.blockers,
            "margins": self.margins,
            "repairs": self.repairs,
            "power_residual": self.power_residual,
            "correction_rms": self.correction_rms,
            "lost_fraction": self.lost_fraction,
            "cosine": self.cosine,
            "tangent_clear": self.tangent_clear,
            "segment_clear": self.segment_clear,
            "endpoint_clear": self.endpoint_clear,
        }


@dataclass(frozen=True)
class GeometryStart:
    geometry: TransportGeometry
    members: np.ndarray
    margins: dict
    failures: tuple
    offsets: np.ndarray
    length: np.ndarray


def prepare_geometry_start(geometry, members):
    """Reuse start-only native geometry across independent commands on one legal state."""
    members = np.asarray(members, dtype=np.float64)
    margins, failures = geometry.check(members)
    offsets = geometry._offsets(members) if not failures else np.empty((0, 2))
    return GeometryStart(geometry, members, margins, tuple(failures), offsets, np.hypot(*offsets.T))


def geometry_for_state(state, positions, query_ids=QUERY_IDS, *, required_queries=None):
    """The state supplies inventory and free axes. Only required points exclude disks."""
    required = state["required_queries"] if required_queries is None else required_queries
    sensors = dict(zip(query_ids, positions, strict=True))
    request = ThermalLocalRequest(len(state["member_ids"]), state["reynolds"], ())
    return TransportGeometry(
        request, {name: sensors[name] for name in required},
        member_ids=state["member_ids"], free=state["free"],
    )


def _nearest_approach(start, finish):
    delta = finish - start
    squared = np.einsum("ij,ij->i", delta, delta)
    fraction = np.zeros_like(squared)
    np.divide(-np.einsum("ij,ij->i", start, delta), squared, out=fraction, where=squared > 0)
    fraction = np.clip(fraction, 0, 1)
    nearest = np.where(fraction[:, None] == 1, finish, start + fraction[:, None] * delta)
    return np.hypot(*nearest.T)


def segment_clearance(geometry, base, child):
    """Native pair and required-point margins at the closest approach on a segment."""
    return _nearest_approach(geometry._offsets(base), geometry._offsets(child)) - geometry._clearance


def _clearance_labels(geometry, blocked):
    ids = geometry.member_ids
    return (
        *(("pair", ids[left], ids[right])
          for left, right, fail in zip(
              geometry._left[:geometry._pairs], geometry._right, blocked[:geometry._pairs], strict=True
          ) if fail),
        *(("sensor", member, sensor)
          for (member, sensor), fail in zip(
              ((member, sensor) for member in ids for sensor in geometry.sensor_ids),
              blocked[geometry._pairs:], strict=True,
          ) if fail),
    )


def _power_projection(proposed, lower, upper, budget, total):
    """Project capped powers onto the ordinary sum interval or fixed-total plane."""
    values = np.clip(proposed, lower, upper)
    actual = float(values.sum())
    target = float(np.clip(actual, *budget)) if total is None else total
    if actual == target or (total is not None and abs(actual - target) <= _GEOMETRY_ATOL):
        return values
    if target < lower.sum() - _GEOMETRY_ATOL or target > upper.sum() + _GEOMETRY_ATOL:
        return None
    if total is None:
        # Keep rounding at an active ordinary power bound on its legal side.
        if actual < target:
            target = min(target + _GEOMETRY_ATOL, float(upper.sum()))
        else:
            target = max(target - _GEOMETRY_ATOL, float(lower.sum()))
    left, right = float(np.min(lower - proposed)), float(np.max(upper - proposed))
    for _ in range(53):
        shift = (left + right) / 2
        if np.clip(proposed + shift, lower, upper).sum() < target:
            left = shift
        else:
            right = shift
    projected = np.clip(proposed + (left + right) / 2, lower, upper)
    # Avoid introducing floating-point changes on frozen coordinates.
    return np.where(lower == upper, lower, projected)


def _tangent_repair(geometry, base, candidate, movable, cap):
    if not np.any(movable[:, :2]):
        return candidate
    spatial = movable.copy()
    spatial[:, 2] = False
    sensors = dict(zip(geometry.sensor_ids, geometry._sensors, strict=True))
    position_geometry = TransportGeometry(
        geometry.request, sensors, member_ids=geometry.member_ids, free=spatial,
    )
    proposal = candidate.copy()
    proposal[:, 2] = base[:, 2]
    repaired = position_geometry.move(base, proposal, step_fraction=cap).members
    if repaired is not None:
        repaired[:, 2] = candidate[:, 2]
    return repaired


def _relocation_repair(geometry, candidate, movable, lower, upper):
    """One bounded linearized position correction around the proposed destinations."""
    spatial = movable.copy()
    spatial[:, 2] = False
    if not spatial.any():
        return None
    low = (lower - candidate)[spatial] / np.broadcast_to(MEMBER_RANGE, candidate.shape)[spatial]
    high = (upper - candidate)[spatial] / np.broadcast_to(MEMBER_RANGE, candidate.shape)[spatial]
    normals, slack = geometry._planes(candidate)
    rows = np.flatnonzero(slack <= 0.40)
    if not len(rows):
        return None
    matrix = geometry._matrix(normals, rows)[:, spatial] * np.broadcast_to(
        MEMBER_RANGE, candidate.shape
    )[spatial]
    active = np.any(matrix != 0, axis=1)
    if np.any(slack[rows][~active] < 0):
        return None
    matrix, slack = matrix[active], slack[rows][active]
    valid = LinearConstraint(matrix, -slack + _REPAIR_BUFFER, np.inf)
    solution = minimize(
        lambda x: 0.5 * (x @ x), np.zeros_like(low), jac=lambda x: x, method="SLSQP",
        bounds=list(zip(low, high, strict=True)), constraints=[valid],
        options={"ftol": 1e-11, "maxiter": 20},
    )
    if not solution.success:
        return None
    delta = np.zeros_like(candidate)
    delta[spatial] = solution.x
    return np.clip(candidate + delta * MEMBER_RANGE, lower, upper)


def move(
    geometry, base, normalized_motion, *, position_cap, power_cap,
    power_rule="ordinary", total_power=None, mode="tangent", preserve_subset=False, max_repairs=2, prepared=None,
):
    """Decode a command in units of free ranges, enforcing the declared motion rule.

    A tangent move uses the original protected local solver. Segment mode tests
    the straight motion itself and rejects a blocked path. Relocation may repair
    only requested coordinates near the destination and certifies the endpoint.
    """
    base = np.asarray(base, dtype=np.float64)
    raw = np.asarray(normalized_motion, dtype=np.float64)
    if raw.shape != geometry.free.shape or base.shape != raw.shape:
        raise ValueError("The physical start, command and member mask must align")
    if power_rule not in POWER_RULES or mode not in ("tangent", "segment", "relocation"):
        raise ValueError("Unknown Thermal resource or geometry rule")
    if not np.isfinite((position_cap, power_cap)).all() or min(position_cap, power_cap) < 0:
        raise ValueError("Expected finite nonnegative position and power caps")
    if not 0 <= max_repairs <= 2:
        raise ValueError("At most two geometry repairs may be attempted")
    if total_power is not None and (power_rule != "fixed_total" or not np.isfinite(total_power)):
        raise ValueError("An explicit total requires the fixed-total rule and a finite value")
    if power_rule == "fixed_total" and total_power is None:
        total_power = float(base[:, 2].sum())
    start = prepare_geometry_start(geometry, base) if prepared is None else prepared
    if start.geometry is not geometry or start.members is not base:
        raise ValueError("Prepared geometry belongs to a different start")
    margins, failures = start.margins, start.failures
    residual = None if total_power is None else float(base[:, 2].sum() - total_power)
    if failures or (residual is not None and abs(residual) > POWER_ATOL) or not np.isfinite(raw).all():
        failure = "infeasible_move_start" if failures or np.isfinite(raw).all() else "nonfinite_proposal"
        return GeometryMove(None, None, failure, raw, tuple(failures), margins, 0, residual,
                            None, None, None, False, False, False)

    movable = geometry.free.copy()
    if preserve_subset or mode == "relocation":
        movable &= raw != 0
    # Keep uncommanded properties exact for purely geometric or purely power moves.
    movable[:, :2] &= np.any(raw[:, :2] != 0)
    movable[:, 2] &= np.any(raw[:, 2] != 0)
    cap = np.asarray((position_cap, position_cap, power_cap)) * MEMBER_RANGE
    lower = np.where(movable, np.maximum(_LOWER, base - cap), base)
    upper = np.where(movable, np.minimum(_UPPER, base + cap), base)
    physical = base + raw * MEMBER_RANGE
    candidate = np.clip(physical, lower, upper)
    powers = _power_projection(physical[:, 2], lower[:, 2], upper[:, 2],
                               geometry.request.budget, total_power)
    if powers is None:
        return GeometryMove(None, None, "unreachable_power_total", raw, ("power_total",),
                            margins, 0, residual, None, None, None, False, False, False)
    candidate[:, 2] = powers

    def checks(value):
        end = geometry._offsets(value)
        plane = np.einsum("ij,ij->i", start.offsets, end) / start.length
        tangent = plane - geometry._clearance
        segment = _nearest_approach(start.offsets, end) - geometry._clearance
        endpoint = np.hypot(*end.T) - geometry._clearance
        return tangent, segment, endpoint

    tangent, segment, endpoint = checks(candidate)
    tangent_clear = bool(np.all(tangent >= -_GEOMETRY_ATOL) and np.all(endpoint >= 0))
    segment_clear = bool(np.all(segment >= 0))
    endpoint_clear = bool(np.all(endpoint >= 0))
    blocked = {"tangent": tangent, "segment": segment, "relocation": endpoint}[mode] < 0
    blockers = _clearance_labels(geometry, blocked)
    repairs = 0
    if mode == "tangent" and not tangent_clear and max_repairs:
        repairs = 1
        candidate = _tangent_repair(geometry, base, candidate, movable, position_cap)
    elif mode == "relocation" and not endpoint_clear:
        radius = min(0.03, 0.25 * position_cap) * MEMBER_RANGE
        repair_lower, repair_upper = np.maximum(lower, candidate - radius), np.minimum(upper, candidate + radius)
        while repairs < max_repairs:
            repairs += 1
            candidate = _relocation_repair(geometry, candidate, movable, repair_lower, repair_upper)
            if candidate is None or np.all(checks(candidate)[2] >= 0):
                break

    failure = None
    if candidate is None:
        failure = "geometry_projection_failed"
    else:
        margins, failures = geometry.check(candidate)
        plane, path, _ = checks(candidate) if repairs else (tangent, segment, endpoint)
        residual = None if total_power is None else float(candidate[:, 2].sum() - total_power)
        if failures:
            failure = "illegal_endpoint"
        elif (np.abs(candidate - base) > cap + _GEOMETRY_ATOL).any() or not np.array_equal(
            candidate[~movable], base[~movable],
        ):
            failure = "repair_violated_step_constraints"
        elif residual is not None and abs(residual) > POWER_ATOL:
            failure = "fixed_total_residual"
        elif mode == "tangent" and np.any(plane < -_GEOMETRY_ATOL):
            failure = "tangent_clearance"
        elif mode == "segment" and np.any(path < 0):
            failure = "segment_clearance"
        blockers = (*blockers, *failures)
    # The three flags above describe the clipped command before geometric repair.
    if failure:
        return GeometryMove(None, None, failure, raw, blockers, margins, repairs, residual,
                            None, None, None, tangent_clear, segment_clear, endpoint_clear)
    motion = (candidate - base) / MEMBER_RANGE
    requested, executed = np.linalg.norm(raw), np.linalg.norm(motion)
    cosine = float(np.clip(np.sum(raw * motion) / (requested * executed), -1, 1)) if requested * executed else None
    return GeometryMove(
        candidate, motion, None, raw, blockers, margins, repairs, residual,
        float(np.sqrt(np.mean((motion - raw)**2))),
        float(1.0 - executed / requested) if requested else 0.0,
        cosine, tangent_clear, segment_clear, endpoint_clear,
    )


def relocation_directions(geometry, base, rng, *, attempts=8, position_cap=0.20):
    """Generate normalized moves to geometry-only gaps for one or two disks."""
    base = np.asarray(base, dtype=np.float64)
    movable = np.flatnonzero(geometry.free[:, :2].any(axis=1))
    if not len(movable):
        return []
    points = rng.uniform(_LOWER[:2], _UPPER[:2], size=(attempts, len(base), 2))
    directions = []
    for index, gaps in enumerate(points):
        take = min(len(movable), 1 + index % 2)
        chosen = rng.choice(movable, size=take, replace=False)
        command = np.zeros_like(base)
        command[chosen, :2] = np.clip((gaps[:take] - base[chosen, :2]) / MEMBER_RANGE[:2],
                                     -position_cap, position_cap)
        command *= geometry.free
        directions.append(command)
    return directions
