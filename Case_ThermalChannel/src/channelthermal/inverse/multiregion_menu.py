"""Shared fixed-work Thermal motion supply for direct, field and action proposals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .local_assembly import MEMBER_HIGH, MEMBER_LOW, BaseSamplingError, ThermalLocalRequest, sample_legal_base
from .multiregion_geometry import GeometryMove, prepare_geometry_start, move, relocation_directions
from .multiregion_operations import CELLS, XY
from .transport_geometry import MEMBER_RANGE, SENSOR_DISTANCE, TransportGeometry

_LOCAL_LIMIT = 0.06
_POWER_LIMIT = 0.30
_WIDE_LIMIT = 0.24
_TOLERANCE = 1e-10
_LOW = np.array(MEMBER_LOW)
_HIGH = np.array(MEMBER_HIGH)


@dataclass(frozen=True)
class Slot:
    name: str
    kind: str
    wide: bool
    mode: int | None
    move: GeometryMove
    eligible: bool
    duplicate: bool
    solves: int
    geometry: str
    position_cap: float
    power_cap: float

    def record(self):
        return {
            "name": self.name, "kind": self.kind, "wide": self.wide, "mode": self.mode,
            "eligible": self.eligible, "duplicate": self.duplicate, "solves": self.solves,
            "geometry": self.geometry, "position_cap": self.position_cap, "power_cap": self.power_cap,
            **self.move.to_record(),
        }


def _geometry(request):
    # A point farther than the guard from the admissible center box cannot bind.
    # In particular all native inlet/outlet band cells are outside that guard.
    required = request.required.any(-1)
    cells = np.flatnonzero(required)
    locations = XY[cells]
    closest = np.clip(locations, _LOW[:2], _HIGH[:2])
    binding = np.linalg.norm(locations - closest, axis=-1) < SENSOR_DISTANCE
    sensors = {
        f"q{index:02d}" if index < 32 else f"cell_{CELLS[index]:04d}": XY[index]
        for index in cells[binding]
    }
    return TransportGeometry(
        ThermalLocalRequest(len(request.start), request.re, ()), sensors,
        member_ids=request.member_ids or None, free=request.free or None,
    )


def _layout_key(members):
    rounded = np.round(members, decimals=12)
    return rounded[np.lexsort(rounded.T[::-1])].tobytes()


def _empty_move(members, failure):
    return GeometryMove(None, None, failure, np.zeros_like(members), (), {}, 0, None,
                        None, None, None, False, False, False)


def _project_sum(value, low, high, lower_total, upper_total):
    """Project onto capped coordinates and an interval for their sum."""
    clipped = np.clip(value, low, high)
    total = clipped.sum()
    wanted = np.clip(total, lower_total, upper_total)
    if abs(wanted - total) <= _TOLERANCE:
        return clipped
    knots = np.sort(np.r_[low - value, high - value])
    sums = np.clip(value[None] + knots[:, None], low, high).sum(1)
    if wanted < sums[0] - _TOLERANCE or wanted > sums[-1] + _TOLERANCE:
        return None
    shift = np.interp(wanted, sums, knots)
    return np.clip(value + shift, low, high)


def _limit_step(slack, movement):
    # A binding face can have a negative margin of a few ulps after projection.
    # A tangent or inward correction cannot make that face less feasible.
    violations = (movement < 0) & (slack + movement < 0)
    if not np.any(violations):
        return 1.0
    return max(0.0, float((np.maximum(0, slack[violations]) / -movement[violations]).min()))


class _LinearMotion:
    """Solve the normalized quadratic objective inside the local native constraints."""

    def __init__(self, geometry, base, fixed_power):
        self.geometry = geometry
        self.base = base
        self.fixed_power = fixed_power
        self.free = geometry.free.ravel()
        self.power_axes = np.broadcast_to((False, False, True), base.shape).ravel()[self.free]
        self.min_box = ((np.minimum(0, _LOW - base)) / MEMBER_RANGE).ravel()[self.free]
        self.max_box = ((np.maximum(0, _HIGH - base)) / MEMBER_RANGE).ravel()[self.free]
        self.total = float(base[:, 2].sum())
        self.power_low, self.power_high = geometry.request.budget
        self.power_target = None if fixed_power is None else (fixed_power - self.total) / MEMBER_RANGE[2]
        normals, slack = geometry._planes(base)
        self.matrix = (geometry._matrix(normals, np.arange(len(slack))) * MEMBER_RANGE).reshape(
            len(slack), base.size,
        )[:, self.free]
        self.slack = slack
        self.cache = {}
        self.systems = {}

    def _region(self, radius, power_radius):
        key = (radius, power_radius)
        if key not in self.cache:
            width = np.where(self.power_axes, power_radius, radius)
            low = np.maximum(self.min_box, -width)
            high = np.minimum(self.max_box, width)
            reach = np.einsum("ij,ij->i", self.matrix, np.where(self.matrix >= 0, low, high))
            rows = self.slack + reach <= 1e-8
            matrix = self.matrix[rows]
            slack = np.maximum(0, self.slack[rows] - 1e-8)
            power = self.power_axes.astype(float)
            if self.power_target is None and np.any(power):
                matrix = np.vstack((matrix, power, -power))
                budget = (self.total - self.power_low, self.power_high - self.total)
                slack = np.r_[slack, np.maximum(0, np.asarray(budget) / MEMBER_RANGE[2])]
            self.cache[key] = low, high, matrix, slack
        return self.cache[key]

    def solve(self, hessian, force, radius, power_radius):
        motion = np.zeros(self.base.size)
        if not np.any(self.free):
            return motion.reshape(self.base.shape), 0
        system = id(hessian)
        if system not in self.systems:
            restricted = hessian[np.ix_(self.free, self.free)]
            if not np.isfinite(restricted).all():
                return None, 0
            try:
                self.systems[system] = restricted, np.linalg.inv(restricted)
            except np.linalg.LinAlgError:
                return None, 1
        hessian, inverse = self.systems[system]
        force = np.asarray(force)[self.free]
        if not np.isfinite(force).all():
            return None, 0
        equality = self.power_target is not None and self.power_axes.any()
        raw = inverse @ force
        if equality:
            power = self.power_axes.astype(float)
            normal = inverse @ power
            raw -= (power @ raw - self.power_target) / (power @ normal) * normal
        low, high, matrix, slack = self._region(radius, power_radius)
        if (raw >= low).all() and (raw <= high).all() and (matrix @ raw + slack >= 0).all():
            motion[self.free] = raw
            return motion.reshape(self.base.shape), 1

        initial = np.clip(raw, low, high)
        powers = self.power_axes
        if powers.any():
            low_total, high_total = (
                ((self.power_low - self.total) / MEMBER_RANGE[2], (self.power_high - self.total) / MEMBER_RANGE[2])
                if not equality else (self.power_target, self.power_target)
            )
            projected = _project_sum(raw[powers], low[powers], high[powers], low_total, high_total)
            if projected is None:
                return None, 1
            initial[powers] = projected
        initial *= _limit_step(slack, matrix @ initial)

        # One Newton correction within the binding faces of the initial feasible step.
        gradient = hessian @ initial - force
        low_active = (initial <= low + _TOLERANCE) & (gradient >= 0)
        high_active = (initial >= high - _TOLERANCE) & (gradient <= 0)
        plane_margin = matrix @ initial + slack
        plane_active = (plane_margin <= _TOLERANCE) & (matrix @ gradient >= 0)
        rows = [matrix[plane_active], np.eye(len(initial))[low_active | high_active | (low == high)]]
        if equality:
            rows.append(power[None])
        face = np.concatenate(rows)
        correction = raw - initial
        if len(face):
            dual = inverse @ face.T
            coefficients = np.linalg.lstsq(face @ dual, face @ correction, rcond=1e-9)[0]
            correction -= dual @ coefficients
        correction[np.abs(correction) <= _TOLERANCE] = 0
        amount = min(
            _limit_step(plane_margin, matrix @ correction),
            _limit_step(initial - low, correction), _limit_step(high - initial, -correction),
        )
        motion[self.free] = initial + amount * correction
        return motion.reshape(self.base.shape), 2


class _Menu:
    def __init__(self, request, members):
        self.geometry = _geometry(request)
        self.members = members
        self.rule = "fixed_total" if request.fixed_total else "ordinary"
        self.total = request.target_power
        self.slots = []
        self.seen = set()
        self.prepared = prepare_geometry_start(self.geometry, members)

    def add(self, name, kind, command, radius, power_radius, *, wide=False, mode=None,
            geometry="tangent", strict_subset=False, solves=0):
        if command is None or not np.isfinite(command).all():
            result = _empty_move(self.members, "unavailable_direction")
        else:
            result = move(
                self.geometry, self.members, command,
                position_cap=radius, power_cap=power_radius, mode=geometry,
                power_rule=self.rule, total_power=self.total, preserve_subset=strict_subset,
                prepared=self.prepared,
            )
        identity = None if result.members is None else _layout_key(result.members)
        duplicate = identity is not None and identity in self.seen
        eligible = identity is not None and not duplicate
        if eligible:
            self.seen.add(identity)
        self.slots.append(Slot(
            name, kind, wide, mode, result, eligible, duplicate, solves, geometry, radius, power_radius,
        ))
        return self.slots[-1]


def _rng(key, position):
    return np.random.default_rng((int(key), int(position)))


def _geometry_controls(menu, radius, key):
    free = menu.geometry.free
    rng = _rng(key, 1)
    order = rng.permutation(len(free))
    for axis, label in enumerate(("x", "y")):
        chosen = next((index for index in order if free[index, axis]), None)
        for sign in (-1, 1):
            command = None
            if chosen is not None:
                command = np.zeros_like(menu.members)
                command[chosen, axis] = sign * radius
            menu.add(f"single_disk_{label}_{sign:+d}", "geometry_control", command,
                     radius, radius, strict_subset=True)
    power = [index for index in order if free[index, 2]]
    for sign in (-1, 1):
        command = None
        if len(power) >= (2 if menu.total is not None else 1):
            command = np.zeros_like(menu.members)
            command[power[0], 2] = sign * radius
            if menu.total is not None:
                command[power[1], 2] = -sign * radius
        menu.add(f"signed_power_{sign:+d}", "resource_control", command,
                 radius, radius, strict_subset=True)
    direction = np.zeros_like(menu.members)
    direction[:, :2] = .60 * radius * rng.choice((-1, 1), size=2)
    menu.add("joint_translation", "geometry_control", direction, radius, radius)


def _scale_command(command, free, radius):
    command = np.where(free, command, 0.)
    spatial = float(np.abs(command[:, :2]).max())
    power = float(np.abs(command[:, 2]).max())
    if spatial > _TOLERANCE:
        scaled = command * (radius / spatial)
    elif power > _TOLERANCE:
        scaled = command * (min(_POWER_LIMIT, 1.5 * radius) / power)
    else:
        return command
    scaled[:, 2] = np.clip(scaled[:, 2], -_POWER_LIMIT, _POWER_LIMIT)
    return scaled


def gap_pool(request, members, *, key, wide_radius, segment_only=False):
    """Up to eight distinct legal destinations, using only the current required geometry."""
    base = np.asarray(members, dtype=np.float64)
    geometry = _geometry(request)
    if not 0 <= wide_radius <= _WIDE_LIMIT:
        raise ValueError("Thermal gap radius exceeds the declared coordinate range")
    rng = _rng(key, 32)
    proposals = relocation_directions(geometry, base, rng, attempts=24, position_cap=wide_radius)
    if not proposals:
        return np.empty((0, *base.shape))
    proposed = np.asarray(proposals)
    child = np.clip(base + proposed * MEMBER_RANGE, _LOW, _HIGH)
    left, right = np.triu_indices(len(base), 1)
    pair_diff = child[:, left, :2] - child[:, right, :2]
    sensor_diff = child[:, :, None, :2] - geometry._sensors
    relative = np.concatenate((pair_diff, sensor_diff.reshape(len(child), -1, 2)), axis=1)
    if segment_only:
        start = geometry._offsets(base)[None]
        delta = relative - start
        square = np.einsum("ijk,ijk->ij", delta, delta)
        closest = np.zeros_like(square)
        np.divide(-np.sum(start * delta, axis=-1), square, out=closest, where=square > 0)
        fraction = np.clip(closest, 0, 1)[..., None]
        relative = np.where(fraction == 1, relative, start + fraction * delta)
    lengths = np.linalg.norm(relative, axis=-1)
    keep = (lengths >= geometry._clearance).all(1)
    seen = {_layout_key(base)}
    valid = []
    for index in np.flatnonzero(keep):
        identity = _layout_key(child[index])
        if identity not in seen:
            valid.append((child[index] - base) / MEMBER_RANGE)
            seen.add(identity)
        if len(valid) == 8:
            break
    return np.asarray(valid).reshape(-1, *base.shape)


def _wider_directions(commands, menu, key):
    # Select two supplied directions with different support or sign.
    distinct = []
    seen = set()
    for command in commands:
        if command is None:
            continue
        direction = _scale_command(command, menu.geometry.free, .16)
        if np.max(np.abs(direction)) <= _TOLERANCE:
            continue
        signature = np.round(direction, 7).tobytes()
        if signature not in seen:
            seen.add(signature)
            distinct.append(direction)
        if len(distinct) == 2:
            return distinct
    rng = _rng(key, 18)
    for _ in range(2 - len(distinct)):
        direction = np.zeros_like(menu.members)
        direction[:, :2] = rng.choice((-1., 1.), size=2)
        distinct.append(direction * menu.geometry.free)
    return distinct


def _add_wider(menu, request, commands, jacobian, target, key, widening, radius, gaps, segment_only):
    directions = _wider_directions(commands, menu, key)
    if widening == "simple":
        for index, seed in enumerate(directions):
            for rung in (.12, .16, .20):
                command = _scale_command(seed, menu.geometry.free, rung)
                menu.add(f"scaled_direction_{index}_{rung:.2f}", "coordinated", command, rung, _POWER_LIMIT,
                         wide=True, geometry="segment")
        return
    free = menu.geometry.free
    for index, seed in enumerate(directions):
        command = _scale_command(seed, free, radius)
        menu.add(f"coordinated_{index}", "coordinated", command, radius, _POWER_LIMIT,
                 wide=True, geometry="segment")

    gradient = np.einsum("t,tna->na", target, jacobian)
    base = menu.members
    command = np.zeros_like(base)
    spatial = np.flatnonzero(free[:, :2].any(1))
    if len(spatial) >= 2:
        center = spatial[np.argmax(np.linalg.norm(gradient[spatial, :2], axis=1))]
        independent = spatial[spatial != center]
        blocker = independent[np.argmin(np.linalg.norm(base[independent, :2] - base[center, :2], axis=1))]
        rel = (base[center, :2] - base[blocker, :2]) / MEMBER_RANGE[:2]
        turn = np.array((-rel[1], rel[0]))
        sign = -1 if np.dot(gradient[center, :2] - gradient[blocker, :2], turn) < 0 else 1
        command[center, :2] = sign * turn
        command[blocker, :2] = -sign * turn + 0.4 * rel
    menu.add("two_disk_rearrangement", "rearrangement", _scale_command(command, free, radius), radius, 0,
             wide=True, geometry="segment", strict_subset=True)
    command = np.zeros_like(base)
    movable = np.flatnonzero(free[:, 2])
    if len(movable) >= 2:
        order = movable[np.argsort(gradient[movable, 2], kind="stable")]
        command[order[[0, -1]], 2] = (-_POWER_LIMIT, _POWER_LIMIT)
    menu.add("large_power_exchange", "redistribution", command, 0, _POWER_LIMIT,
             wide=True, geometry="segment", strict_subset=True)

    if gaps is None:
        gaps = gap_pool(request, base, key=key, wide_radius=radius, segment_only=segment_only)
        predicted = np.einsum("tna,kna->kt", jacobian, gaps)
        ranking = np.argsort(np.square(predicted - target).sum(1), kind="stable")
        gaps = gaps[ranking]
    else:
        gaps = np.asarray(gaps, dtype=np.float64)
        if gaps.size == 0:
            gaps = np.empty((0, *base.shape))
        if gaps.ndim != 3 or gaps.shape[1:] != base.shape or len(gaps) > 8:
            raise ValueError("An ordered gap menu must have up to eight inventory-shaped increments")
    for index in range(2):
        command = None if index >= len(gaps) else gaps[index]
        menu.add(f"gap_relocation_{index}", "relocation", command, radius, 0,
                 wide=True, geometry="segment" if segment_only else "relocation", strict_subset=True)


def build_menu(
    request, members, jacobian, target, *, key, radius=.03, wide_radius=.16,
    widening="local", directions=None, curvature=None, rhs=None, gaps=None, segment_only=False,
    preferred_mode=None,
):
    """Return the common 24 physical candidate slots, including holds and masked work."""
    members = np.asarray(members, dtype=np.float64)
    jacobian, target = np.asarray(jacobian, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if members.shape != (len(request.start), 3) or jacobian.shape != (target.size, *members.shape):
        raise ValueError("The KPI derivative, target and active inventory must align")
    if target.ndim != 1 or not np.isfinite(jacobian).all() or not np.isfinite(target).all():
        raise ValueError("The KPI linearization requires finite signed inputs")
    if not 0 <= radius <= _LOCAL_LIMIT or not 0 <= wide_radius <= _WIDE_LIMIT:
        raise ValueError("The Thermal coordinate radius exceeds the configured menu range")
    if widening not in ("local", "simple", "relocation"):
        raise ValueError("Unknown Thermal widening recipe")
    field = curvature is not None and rhs is not None
    if (curvature is None) != (rhs is None) or (field and directions is not None):
        raise ValueError("Field curvature and signed right-hand sides travel together")
    if directions is not None:
        directions = np.asarray(directions, dtype=np.float64)
        if directions.ndim != 3 or directions.shape[1:] != members.shape or not len(directions):
            raise ValueError("The proposed action modes must follow the physical inventory")
    if field:
        curvature, rhs = np.asarray(curvature, dtype=np.float64), np.atleast_2d(np.asarray(rhs, dtype=np.float64))
        if curvature.shape != (members.size, members.size) or rhs.shape[1:] != (members.size,) or not len(rhs):
            raise ValueError("Field least-squares equations must follow the physical inventory")
    modes = len(rhs) if field else len(directions) if directions is not None else 1
    if preferred_mode is not None and not 0 <= preferred_mode < modes:
        raise ValueError("The preferred proposal mode is unavailable")
    menu = _Menu(request, members)
    source = np.asarray(request.start, dtype=np.float64)
    if not np.array_equal(members[~menu.geometry.free], source[~menu.geometry.free]):
        raise ValueError("The service state changed a prescribed fixed member coefficient")
    solver = _LinearMotion(menu.geometry, members, menu.total)
    menu.add("hold", "hold", np.zeros_like(members), 0, 0)
    _geometry_controls(menu, radius, key)

    linear = jacobian.reshape(target.size, members.size)
    direct_h = linear.T @ linear + 0.01 * np.eye(members.size)
    direct_rhs = linear.T @ target
    direct = []
    for index, scale in enumerate((1., .50, 1.50, 2.0)):
        command, solves = solver.solve(direct_h, scale * direct_rhs, radius, radius)
        menu.add(f"common_direct_{index}", "direct", command, radius, radius, solves=solves)
        direct.append(command)

    supplied = []
    if modes == 1:
        recipe = [(0, direction, factor) for direction in range(4) for factor in (1., .65, 1.35)]
    else:
        mode_order = list(range(modes))
        if preferred_mode is not None:
            mode_order.remove(preferred_mode)
            mode_order.insert(0, preferred_mode)
        recipe = [(mode_order[index % modes], index // modes, (1., .65, 1.35, .90)[index // modes % 4])
                  for index in range(12)]
    if widening != "local":
        recipe = recipe[:6]
    perturbation = {}
    for index, (mode, variant, factor) in enumerate(recipe):
        if variant not in perturbation:
            rng = _rng(key, 60 + variant)
            perturbation[variant] = np.zeros_like(members) if not variant else rng.uniform(-.28, .28, members.shape) * radius
        shift = perturbation[variant]
        if field:
            force = factor * rhs[mode] + curvature @ shift.ravel()
            command, solves = solver.solve(curvature, force, radius, radius)
            kind = "field"
        elif directions is not None:
            command, solves = factor * directions[mode] + shift, 0
            kind = "action"
        else:
            force = factor * direct_rhs + direct_h @ shift.ravel()
            command, solves = solver.solve(direct_h, force, radius, radius)
            kind = "direct"
        supplied.append(command)
        menu.add(f"treatment_{index:02d}", kind, command, radius, radius,
                 mode=mode if field or directions is not None else None, solves=solves)
    if widening != "local":
        _add_wider(menu, request, [*supplied, *direct], jacobian, target,
                   key, widening, wide_radius, gaps, segment_only)
    return menu.slots


def independent_draw(request, *, key):
    """Draw one independent legal layout at the original count and operating controls."""
    geometry = _geometry(request)
    base = np.asarray(request.start, dtype=np.float64)
    radius = 1.0
    rng = _rng(key, 89)
    for _ in range(4):
        try:
            sample, _ = sample_legal_base(len(base), rng)
        except BaseSamplingError:
            continue
        command = np.where(geometry.free, (sample - base) / MEMBER_RANGE, 0)
        result = move(
            geometry, base, command, position_cap=radius, power_cap=radius,
            power_rule="fixed_total" if request.fixed_total else "ordinary",
            total_power=request.target_power, mode="relocation",
        )
        if result.members is not None and not result.zero:
            return result.members
    return None
