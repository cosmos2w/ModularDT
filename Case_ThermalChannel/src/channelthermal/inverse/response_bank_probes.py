"""Plan shared feasible perturbations before measuring any edited state."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from time import perf_counter

import numpy as np

from .assembly_bank import FIELD_CHANNELS
from .local_assembly import QUERY_IDS, ThermalLocalRequest
from .transport_geometry import MEMBER_RANGE, MoveResult, TransportGeometry

PROBE_SEED = 20261225
POPULATIONS = ("fit_factual", "fit_protected", "dev_factual", "dev_magnitude", "dev_joint")
AXIAL_RADII = (0.01, 0.03)
COUPLED_RADII = (0.03, 0.06)
_AXIS_NAMES = ("x", "y", "power")
_MIN_RADIUS = 1e-12
_FACTUAL_REQUIRED = ((15, 0), (15, 4), (23, 0), (23, 4))


def required_rows(request):
    """Protect only the native point and channel pairs required by this task."""
    return tuple(
        sorted(
            {
                (QUERY_IDS.index(support.name), FIELD_CHANNELS.index(term.channel))
                for term in request.terms
                for support in term.supports
                if support.kind == "point"
            }
        )
    )


@dataclass(frozen=True)
class ProbeBase:
    base_id: str
    partition: str
    population: str
    count: int
    reynolds: float
    required_rows: tuple
    request_ids: tuple
    axial_radii: tuple
    seed: int | tuple[int, ...]
    source_members: np.ndarray | None = None
    member_ids: tuple | None = None
    source_row: int | None = None
    geometry_group: str | None = None

    @property
    def required_queries(self):
        return tuple(QUERY_IDS[index] for index in sorted({index for index, _ in self.required_rows}))

    def geometry(self, compiler):
        sensors = {key: compiler.positions[compiler.query_ids.index(key)] for key in self.required_queries}
        return TransportGeometry(
            ThermalLocalRequest(self.count, self.reynolds, ()), sensors, member_ids=self.member_ids
        )


def factual_base(state, partition, request_ids=()):
    return ProbeBase(
        state.case_id,
        partition,
        f"{partition.lower()}_factual",
        state.count,
        state.re,
        _FACTUAL_REQUIRED,
        tuple(request_ids),
        AXIAL_RADII,
        (PROBE_SEED, int(partition == "DEV"), state.source_row),
        state.members,
        tuple(map(int, state.member_ids)),
        state.source_row,
        state.group,
    )


@dataclass(frozen=True)
class ProbePlan:
    bases: tuple[ProbeBase, ...]
    fit_pairs: tuple[dict, ...]
    dev_pairs: tuple[dict, ...]
    dev_joints: tuple[dict, ...]
    requests: dict


def plan_probe_bases(data, panels, *, limit=None):
    """Use the original FIT pairs and Round-4 DEV source noise and draw zero."""
    requests = {entry.key: entry.request for rows in data.fit_requests.values() for entry in rows}
    dev_factual = {panels.metadata[key]["source_id"]: key for key in panels.small_ids}
    for key in panels.small_ids:
        requests[key] = panels.requests[key].request
    bases = {key: [] for key in POPULATIONS}
    bases["fit_factual"] = [factual_base(state, "FIT") for state in data.fit_states]
    bases["dev_factual"] = [factual_base(state, "DEV", (dev_factual[state.case_id],)) for state in data.dev_states]
    fit_pairs, dev_pairs, dev_joints = [], [], []
    for index, (near, far) in enumerate(data.magnitude_pairs):
        key = f"fit_protected_{index + 1:04d}"
        fit_pairs.append({"base_id": key, "near": near.key, "far": far.key})
        request = near.request
        if (request.count, request.re, required_rows(request)) != (
            far.request.count,
            far.request.re,
            required_rows(far.request),
        ):
            raise ValueError("FIT bands must share current controls and required cells")
        bases["fit_protected"].append(
            ProbeBase(
                key,
                "FIT",
                "fit_protected",
                request.count,
                request.re,
                required_rows(request),
                (near.key, far.key),
                (AXIAL_RADII[index % 2],),
                (PROBE_SEED, index),
            )
        )
    for index, pair in enumerate(panels.magnitude_pairs):
        key = f"dev_magnitude_{index + 1:03d}"
        near, far = (panels.requests[pair[side]] for side in ("near", "far"))
        request = near.request
        if near.seed != far.seed or required_rows(request) != required_rows(far.request):
            raise ValueError("DEV bands must share current controls, required cells and draw seed")
        request_ids = (near.request_id, far.request_id)
        dev_pairs.append({**pair, "base_id": key})
        requests.update({near.request_id: request, far.request_id: far.request})
        bases["dev_magnitude"].append(
            ProbeBase(
                key,
                "DEV",
                "dev_magnitude",
                request.count,
                request.re,
                required_rows(request),
                request_ids,
                (AXIAL_RADII[index % 2],),
                near.stream_seeds(0)[0],
            )
        )
    by_start = {}
    for key in panels.joint_ids:
        item = panels.requests[key]
        request = item.request
        seed = item.stream_seeds(0)[0]
        counterpart_ids = tuple(panels.metadata[key]["counterparts"])
        requests.update({item: panels.requests[item].request for item in (key, *counterpart_ids)})
        start_key = (seed, request.count, request.re, required_rows(request))
        # Two joint labels may refer to exactly the same protected draw.
        if start_key in by_start:
            index = by_start[start_key]
            base = bases["dev_joint"][index]
            bases["dev_joint"][index] = replace(base, request_ids=(*base.request_ids, key))
        else:
            index = len(bases["dev_joint"])
            by_start[start_key] = index
            base = ProbeBase(
                f"dev_joint_{index + 1:03d}",
                "DEV",
                "dev_joint",
                request.count,
                request.re,
                required_rows(request),
                (key,),
                (AXIAL_RADII[index % 2],),
                seed,
            )
            bases["dev_joint"].append(base)
        dev_joints.append({"base_id": base.base_id, "request_id": key, "counterparts": counterpart_ids})
    selected = tuple(base for group in bases.values() for base in group[:limit])
    selected_ids = {base.base_id for base in selected}
    pairs = tuple(
        tuple(row for row in records if row["base_id"] in selected_ids)
        for records in (fit_pairs, dev_pairs, dev_joints)
    )
    return ProbePlan(selected, *pairs, requests)


def start_probe(base, geometry):
    if base.source_members is None:
        result = geometry.start(np.random.default_rng(base.seed))
        return result.members, result.to_record()
    margins, failures = geometry.check(base.source_members)
    trace = {
        "source": "original_factual",
        "margins": margins,
        "failures": failures,
        "status": "failed" if failures else "unchanged",
    }
    if failures:
        trace["raw_members"] = base.source_members.tolist()
    return (None if failures else base.source_members), trace


@dataclass(frozen=True)
class Probe:
    edit_id: str
    pair_id: str | None
    family: str
    axis: str | None
    member_ids: tuple
    radius: float
    sign: int
    full_command: np.ndarray
    movement: MoveResult
    ray_radius: float | None = None

    def to_record(self):
        movement = self.movement.to_record()
        return {
            "edit_id": self.edit_id,
            "pair_id": self.pair_id,
            "family": self.family,
            "axis": self.axis,
            "moved_member_ids": list(self.member_ids),
            "radius": self.radius,
            "sign": self.sign,
            "command_increment": self.full_command.tolist(),
            "ray_radius": self.ray_radius,
            "accepted_radius": None
            if self.movement.accepted_increment is None
            else float(np.abs(self.movement.accepted_increment / MEMBER_RANGE).max()),
            "geometry": movement,
        }


def _ray(planes, direction):
    slopes = np.einsum("rij,ij->r", planes.matrix, direction)
    active = slopes < -1e-14
    if not active.any():
        return float("inf")
    return float(np.min(np.maximum(0.0, planes.slack[active]) / -slopes[active]))


def _accept_ray(geometry, current, direction, radius, *, exchange):
    """Accept exactly the specified axes using a one-ray bound and native precision."""
    started = perf_counter()
    proposed = radius * direction
    if radius <= _MIN_RADIUS:
        return MoveResult(None, "blocked_ray", proposed, None, {}, None, 0, 0.0, perf_counter() - started, False)
    margins = {}
    for amount in (radius, max(0.0, radius - _MIN_RADIUS)):
        candidate = current + amount * direction
        if exchange:
            debit, credit = np.flatnonzero(direction[:, 2])
            candidate[credit, 2] = current[debit, 2] + current[credit, 2] - candidate[debit, 2]
            original_sum = current[:, 2].sum()
            total = candidate[:, 2].sum()
            lower, upper = geometry.request.budget
            if (total < lower or total > upper) and abs(total - original_sum) < 1e-12:
                candidate[credit, 2] = np.nextafter(candidate[credit, 2], np.inf if total < lower else -np.inf)
        margins, failures = geometry.check(candidate)
        if not failures:
            accepted = candidate - current
            correction = float(np.sqrt(np.mean(((accepted - proposed) / MEMBER_RANGE) ** 2)))
            return MoveResult(
                candidate,
                None,
                proposed,
                accepted,
                margins,
                correction,
                0,
                0.0,
                perf_counter() - started,
                np.array_equal(candidate, current),
            )
    return MoveResult(
        None, "invalid_decoded_ray", proposed, None, margins, None, 0, 0.0, perf_counter() - started, False
    )


def _signed_ray_pair(base, geometry, current, planes, pair_key, family, axis, indices, direction, radius):
    signed = (-direction, direction)
    limits = tuple(_ray(planes, value) for value in signed)
    radii = tuple(min(radius, limit) for limit in limits)
    if family in ("position", "exchange") and min(radii) > _MIN_RADIUS:
        radii = (min(radii),) * 2
    pair_id = f"{base.base_id}:{pair_key}"
    ids = tuple(geometry.member_ids[index] for index in indices)
    for sign, value, limit, amount in zip((-1, 1), signed, limits, radii, strict=True):
        movement = _accept_ray(geometry, current, value, amount, exchange=family == "exchange")
        yield Probe(
            f"{pair_id}:{sign:+d}",
            pair_id,
            family,
            axis,
            ids,
            radius,
            sign,
            radius * value,
            movement,
            limit if np.isfinite(limit) else None,
        )


def plan_probes(base, geometry, current):
    """Visit each signed axial command and two pairs each of exchanges and mixed moves."""
    planes = geometry.current_planes(current)
    order = sorted(range(len(geometry.member_ids)), key=lambda slot: str(geometry.member_ids[slot]))
    for radius in base.axial_radii:
        for rank, slot in enumerate(order):
            for channel, axis in enumerate(_AXIS_NAMES):
                direction = np.zeros_like(current)
                direction[slot, channel] = MEMBER_RANGE[channel]
                family = "power" if axis == "power" else "position"
                key = f"{family}:{axis}:{rank}:{radius:.2f}"
                if not geometry.free[slot, channel]:
                    # A fixed coordinate still has two attempted signs in the coverage table.
                    for sign in (-1, 1):
                        motion = MoveResult(
                            None, "fixed_axis", np.zeros_like(current), None, {}, None, 0, 0.0, 0.0, False
                        )
                        yield Probe(
                            f"{base.base_id}:{key}:{sign:+d}",
                            f"{base.base_id}:{key}",
                            family,
                            axis,
                            (geometry.member_ids[slot],),
                            radius,
                            sign,
                            sign * radius * direction,
                            motion,
                            0.0,
                        )
                    continue
                yield from _signed_ray_pair(
                    base, geometry, current, planes, key, family, axis, (slot,), direction, radius
                )
    entropy = base.seed if isinstance(base.seed, tuple) else (base.seed,)
    rng = np.random.default_rng((*entropy, PROBE_SEED))
    pairs = list(combinations(order, 2))
    pairs = [pairs[index] for index in rng.permutation(len(pairs))]
    power_pairs = [pair for pair in pairs if geometry.free[list(pair), 2].all()]
    used = set()
    for index, radius in enumerate(COUPLED_RADII):
        if not power_pairs:
            break
        slots = power_pairs[index % len(power_pairs)]
        direction = np.zeros_like(current)
        direction[list(slots), 2] = (-MEMBER_RANGE[2], MEMBER_RANGE[2])
        yield from _signed_ray_pair(
            base, geometry, current, planes, f"exchange:{index}", "exchange", None, slots, direction, radius
        )
        used.add(slots)
    mixed_pairs = [
        pair
        for pair in pairs
        if geometry.free[list(pair)].any(axis=1).all()
        and geometry.free[list(pair), :2].any()
        and geometry.free[list(pair), 2].any()
    ]
    mixed_pairs.sort(key=used.__contains__)
    for index, radius in enumerate(COUPLED_RADII):
        if not mixed_pairs:
            break
        slots = mixed_pairs[index % len(mixed_pairs)]
        axes = np.where(geometry.free[list(slots)], rng.uniform(-1.0, 1.0, size=(2, 3)), 0.0)
        direction = np.zeros_like(current)
        direction[list(slots)] = axes * radius / np.abs(axes).max() * MEMBER_RANGE
        pair_id = f"{base.base_id}:mixed:{index}"
        for sign in (-1, 1):
            command = sign * direction
            movement = geometry.move(current, current + command, step_fraction=radius)
            yield Probe(
                f"{pair_id}:{sign:+d}",
                pair_id,
                "mixed",
                None,
                tuple(geometry.member_ids[slot] for slot in slots),
                radius,
                sign,
                command,
                movement,
            )
