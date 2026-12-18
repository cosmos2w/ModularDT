"""Plan the Round 7 Thermal physical inputs without reading fields or targets."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, islice
from pathlib import Path
from zlib import crc32

import numpy as np
from scipy.optimize import linear_sum_assignment

from .local_assembly import DOMAIN
from .multiregion_geometry import (
    LOCAL_RADIUS,
    OUTLET_ANCHORS,
    POSITION_RADII,
    POWER_ATOL,
    POWER_RADII,
    POWER_RULES,
    geometry_for_state,
    move,
    relocation_directions,
    segment_clearance,
)
from .redesign_bank_plan import input_key, read_json, stratified_sample
from .redesign_metrics import layout_distances
from .transport_geometry import MEMBER_RANGE

SCHEMA = "thermal_multiregion_geometry_v1"
SEED = 2026121707
POOL_LIMIT = 128
DIRECT_LIMIT = 48
TEACHER_ONLY_LIMIT = 48
FIXED_WITNESS_LIMIT = 24
MOTION_BINS = (0.05, 0.08, 0.12)
_SIZE_ATOL = 1e-10


def _rng(*parts):
    return np.random.default_rng(crc32(repr((SEED, *parts)).encode("utf-8")))


def _normalized(command):
    max_coordinate = float(np.max(np.abs(command)))
    return command / max_coordinate if max_coordinate else command


def _layout_key(re, members):
    # Do not let roundoff in a repaired hold or a redundant direction consume a slot.
    return input_key(re, np.round(members, 12), unordered=True)


@dataclass(frozen=True)
class Proposal:
    family: str
    kind: str
    command: np.ndarray
    position_cap: float
    power_cap: float
    geometry: str = "tangent"
    preserve_subset: bool = False
    direction_id: str | None = None


def local_proposals(base, free, rng, power_rule, *, full=True):
    """The fixed menu has both signs per coordinate, plus eight keyed joint trials."""
    if power_rule not in POWER_RULES:
        raise ValueError("Unknown power rule for the Thermal local menu")
    n = len(base)
    indices = np.arange(n) if full else rng.permutation(n)[:6]
    for member in indices:
        for axis, name in enumerate(("x", "y", "power")):
            affected = (member, (member + 1) % n) if axis == 2 and power_rule == "fixed_total" else (member,)
            if not free[list(affected), axis].all():
                continue
            for sign in (-1, 1):
                direction = np.zeros_like(base)
                direction[member, axis] = sign * LOCAL_RADIUS
                if len(affected) == 2:
                    direction[affected[1], axis] = -sign * LOCAL_RADIUS
                kind = "neighbor_power_exchange" if len(affected) == 2 else f"single_disk_{name}"
                yield Proposal("local", kind, direction, LOCAL_RADIUS, LOCAL_RADIUS,
                               preserve_subset=True,
                               direction_id=f"disk_{member}_{name}_{sign:+d}")
    for index in range(8):
        direction = np.where(free, rng.uniform(-1, 1, size=base.shape), 0)
        if power_rule == "fixed_total":
            power = direction[free[:, 2], 2]
            if len(power):
                direction[free[:, 2], 2] = power - power.mean()
        yield Proposal("local", "joint_local", LOCAL_RADIUS * _normalized(direction),
                       LOCAL_RADIUS, LOCAL_RADIUS, direction_id=f"joint_local_{index}")


def _position_directions(base, rng):
    n = len(base)
    anchors = rng.permutation(n)
    separation = base[:, None, :2] - base[None, :, :2]
    for index, member in enumerate(anchors[:2]):
        neighbors = np.argsort(np.linalg.norm(separation[member], axis=1), kind="stable")
        direction = np.zeros_like(base)
        direction[neighbors[:max(2, (n + 1) // 2)], :2] = rng.choice((-1, 1), size=2)
        yield "cluster_translation", index, direction
    for index, member in enumerate(anchors[:2]):
        affected = [idx for idx in np.argsort(np.linalg.norm(separation[member], axis=1)) if idx != member]
        other = affected[0]
        vector = separation[member, other] / MEMBER_RANGE[:2]
        transverse = np.array((-vector[1], vector[0]))
        direction = np.zeros_like(base)
        direction[member, :2] = transverse
        direction[other, :2] = -transverse + (0.45 if index else -0.35) * vector
        yield "two_disk_rearrangement", index, direction
    for index, axis in enumerate((0, 0, 1)):
        direction = np.zeros_like(base)
        direction[:, axis] = (-1, 1, rng.choice((-1, 1)))[index]
        direction[:, 1 - axis] = rng.choice((-0.5, 0.5))
        yield "coordinated_translation", index, direction
    spread = np.zeros_like(base)
    spread[:, :2] = (base[:, :2] - np.median(base[:, :2], axis=0)) / MEMBER_RANGE[:2]
    yield "spacing_adjustment", 0, spread


def _wide_proposals(base, geometry, rng, power_rule, alternates, *, slots):
    """Offer signed and shared-radius position moves, power and gap destinations."""
    proposals = []
    directions = tuple(_position_directions(base, rng))
    moving_power = np.flatnonzero(geometry.free[:, 2])
    # First provide a nonlocal trial for every motion family.
    for kind, index, direction in directions:
        direction = _normalized(np.where(geometry.free, direction, 0))
        for radius in (0.16, 0.20):
            proposals.append(Proposal("wider", kind, radius * direction, radius, 0, "segment",
                                      preserve_subset=True, direction_id=f"{kind}_{index}"))
    for index, direction in enumerate(relocation_directions(geometry, base, rng, attempts=6)):
        proposals.append(Proposal("wider", "gap_relocation", direction, 0.20, 0,
                                  "relocation", direction_id=f"gap_relocation_{index}"))
    for index, alternate in enumerate(alternates):
        delta = base[:, None, :2] - alternate[None, :, :2]
        left, right = linear_sum_assignment((delta**2).sum(2))
        direction = np.zeros_like(base)
        direction[left, :2] = (alternate[right, :2] - base[left, :2]) / MEMBER_RANGE[:2]
        direction *= geometry.free
        proposals.append(Proposal("wider", "alternate_source", direction,
                                  float(np.abs(direction).max()), 0, "relocation",
                                  direction_id=f"alternate_source_{index}"))
    for radius in POWER_RADII:
        for sign in (-1, 1):
            if len(moving_power) < 2:
                continue
            one, two = rng.choice(moving_power, size=2, replace=False)
            direction = np.zeros_like(base)
            direction[[one, two], 2] = [sign * radius, -sign * radius]
            proposals.append(Proposal("power_exchange", "power_exchange", direction,
                                      0, radius, preserve_subset=True))
            if power_rule == "ordinary":
                heating = direction.copy()
                heating[two] = 0
                proposals.append(Proposal("power_control", "single_disk_power", heating,
                                          0, radius, preserve_subset=True))
            for cap in (0.06, 0.12):
                spatial = rng.uniform(-1, 1, size=(len(base), 2)) * geometry.free[:, :2]
                joint = direction.copy()
                joint[:, :2] = cap * _normalized(spatial)
                proposals.append(Proposal("joint_position_power", "position_and_power", joint,
                                          cap, radius, "segment", preserve_subset=True))
    for radius in (0.03, 0.06, 0.12, 0.24):
        for kind, index, direction in directions:
            direction = _normalized(np.where(geometry.free, direction, 0))
            proposals.append(Proposal("wider", kind, radius * direction, radius, 0, "segment",
                                      preserve_subset=True, direction_id=f"{kind}_{index}"))
    # Interleave the scarce typed and paired records when a full local menu fills most slots.
    groups = defaultdict(list)
    for proposal in proposals:
        groups[proposal.kind].append(proposal)
    ordered = []
    group_names = tuple(groups)
    for row in range(max(map(len, groups.values()), default=0)):
        ordered.extend(groups[name][row] for name in group_names if row < len(groups[name]))
    return ordered[:slots]


def _valid_public_sites(members, positions):
    distances = np.linalg.norm(members[:, None, :2] - positions[None, :, :], axis=-1)
    return np.all(distances > DOMAIN["module_radius"], axis=0).tolist()


def _neighbor_order(members):
    offsets = members[:, None, :2] - members[None, :, :2]
    distance = (offsets**2).sum(2)
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="stable")[:, :-1]


def _motion_stats(base, members, motion):
    matched_position, matched_power, _ = layout_distances(base, members[None, :, :])[0]
    source_order, child_order = _neighbor_order(base), _neighbor_order(members)
    return {
        "position_rms": float(matched_position),
        "power_rms": float(matched_power),
        "distance": float(matched_position),
        "identified_position_rms": float(np.sqrt(np.mean(motion[:, :2]**2))),
        "step_rms": float(np.sqrt(np.mean(motion**2))),
        "step_max": float(np.abs(motion).max()),
        "position_bin": int(np.searchsorted(np.asarray(MOTION_BINS) + _SIZE_ATOL, matched_position)),
        "max_disk_position_rms": float(np.sqrt(np.mean(motion[:, :2]**2, axis=1)).max()),
        "max_disk_displacement": float(np.linalg.norm(members[:, :2] - base[:, :2], axis=1).max()),
        "changed_neighbor_rows": np.flatnonzero(np.any(source_order != child_order, axis=1)).tolist(),
    }


@dataclass
class Trial:
    proposal: Proposal
    rule: str
    result: object
    key: bytes | None
    stats: dict
    failure: str | None = None
    probability: float | None = None

    @property
    def admitted(self):
        return self.failure is None and self.key is not None


class _RootBank:
    def __init__(self, source, positions, query_ids, forbidden):
        self.source = source
        self.root = source["root_id"]
        self.role = source["role"]
        self.re = source["reynolds"]
        self.positions = positions
        self.query_ids = query_ids
        self.geometry = geometry_for_state(source, positions, query_ids, required_queries=OUTLET_ANCHORS)
        self.base = np.asarray(source["members"], dtype=np.float64)
        self.total = float(self.base[:, 2].sum())
        legal = self.geometry.check(self.base)[1]
        if legal and self.role != "factual":
            raise ValueError(f"Invalid Round 7 source {self.root}: {legal}")
        key = input_key(self.re, self.base, unordered=True)
        self.root_key = _layout_key(self.re, self.base)
        if source["role"] == "learning" and key in forbidden:
            raise ValueError(f"Historical assessment physically overlaps learning root {self.root}")
        self.forbidden = forbidden if source["role"] == "learning" else ()
        self.states = {
            self.root: {
                **source,
                "physical_id": None,
                "query_fluid": _valid_public_sites(self.base, positions),
                "planned_physical": self.role != "factual",
            }
        }
        self.actions = {}
        self.state_ids = {input_key(self.re, self.base): self.root}
        self.trials = []
        self.records = {}

    def test(self, proposal, rule, base=None):
        base = self.base if base is None else base
        result = move(
            self.geometry, base, proposal.command,
            position_cap=proposal.position_cap, power_cap=proposal.power_cap,
            power_rule=rule, total_power=self.total if rule == "fixed_total" else None,
            mode=proposal.geometry, preserve_subset=proposal.preserve_subset,
        )
        failure, stats, key = result.failure, {}, None
        if result.members is not None:
            if input_key(self.re, result.members, unordered=True) in self.forbidden:
                failure = "historical_assessment_overlap"
            elif result.zero or np.max(np.abs(result.motion)) <= _SIZE_ATOL:
                failure = "hold"
            else:
                key = _layout_key(self.re, result.members)
                stats = _motion_stats(base, result.members, result.motion)
        trial = Trial(proposal, rule, result, key, stats, failure)
        self.trials.append(trial)
        return trial

    def add(self, trial, physical, purpose, *, base_id=None):
        base_id = self.root if base_id is None else base_id
        # A given tested command has one identity even if it serves multiple panels.
        identity = id(trial)
        if identity in self.records:
            action = self.actions[self.records[identity]]
            if purpose not in action["uses"]:
                action["uses"].append(purpose)
            if physical:
                self.states[action["child_id"]]["planned_physical"] = True
            if trial.probability is not None:
                action["selection_probability"] = trial.probability
            return action["action_id"]
        child_id = None
        if trial.admitted:
            members = trial.result.members
            exact = input_key(self.re, members)
            child_id = self.state_ids.get(exact)
            if child_id is None:
                child_id = f"{self.root}:round7:state:{len(self.states):04d}"
                self.state_ids[exact] = child_id
                self.states[child_id] = {
                    "state_id": child_id, "root_id": self.root, "owner_id": self.source["owner_id"],
                    "population": self.source["population"], "role": self.role,
                    "depth": self.states[base_id]["depth"] + 1, "reynolds": self.re,
                    "members": members.tolist(), "member_ids": self.source["member_ids"], "free": self.source["free"],
                    "required_queries": self.source["required_queries"],
                    "query_fluid": _valid_public_sites(members, self.positions),
                    "physical_id": None, "planned_physical": bool(physical),
                }
            elif physical:
                self.states[child_id]["planned_physical"] = True
        key = f"{self.root}:round7:action:{len(self.actions):04d}"
        self.records[identity] = key
        proposal = trial.proposal
        self.actions[key] = {
            **trial.result.to_record(), **trial.stats,
            "action_id": key, "base_id": base_id, "child_id": child_id,
            "family": proposal.family, "kind": proposal.kind, "geometry": proposal.geometry,
            "required_queries": OUTLET_ANCHORS, "member_ids": self.source["member_ids"],
            "power_rule": trial.rule, "fixed_total": self.total if trial.rule == "fixed_total" else None,
            "power_atol": POWER_ATOL, "position_cap": proposal.position_cap, "power_cap": proposal.power_cap,
            "direction_id": proposal.direction_id, "selection_probability": trial.probability,
            "failure": trial.failure, "uses": [purpose],
        }
        return key

    def record_hold(self, rule, purpose):
        trial = self.test(Proposal("hold", "hold", np.zeros_like(self.base), 0, 0), rule)
        trial.key, trial.failure = self.root_key, None
        trial.stats = _motion_stats(self.base, self.base, trial.result.motion)
        return self.add(trial, True, purpose)

    def selection(self, rows, quotas, *, initial=(), exclude=(), purpose):
        rng = _rng(self.root, purpose)
        selected = list(initial)
        seen = set(exclude)
        seen.update(row.key for row in initial)
        for limit, accept in quotas:
            eligible = {}
            for row in rows:
                if row.admitted and row.key not in seen and accept(row):
                    eligible.setdefault(row.key, row)
            count = min(len(eligible), max(0, limit - len(selected)))
            if count == 0:
                continue
            available = list(eligible.values())
            for index in rng.choice(len(available), size=count, replace=False):
                trial = available[index]
                trial.probability = count / len(available)
                selected.append(trial)
                seen.add(trial.key)
        return selected

    def rectangle(self, rule, *, terminal=False):
        rng = _rng(self.root, "rectangle", rule)
        members = rng.permutation(len(self.base))
        radius = 0.015 if terminal else LOCAL_RADIUS
        axes = tuple(
            (member, axis, sign) for member in members for axis in range(2) for sign in rng.permutation((-1, 1))
            if self.geometry.free[member, axis]
        )
        pairs = ((i, j) for i, j in combinations(axes, 2) if i[0] != j[0])
        for i, j in islice(pairs, 12):
            commands = []
            for member, axis, sign in (i, j):
                direction = np.zeros_like(self.base)
                direction[member, axis] = sign * radius
                commands.append(direction)
            rectangle = tuple(
                self.test(Proposal("local", "rectangle_corner", direction, radius, 0,
                                   preserve_subset=True), rule)
                for direction in (*commands, commands[0] + commands[1])
            )
            if (
                all(row.admitted for row in rectangle)
                and len({row.key for row in rectangle}) == 3
                and np.allclose(rectangle[2].result.motion,
                                rectangle[0].result.motion + rectangle[1].result.motion, rtol=0, atol=_SIZE_ATOL)
            ):
                return rectangle
        return ()

    def publish(self, local, wide, rule):
        used = {self.root_key}
        accepted, trials = [], []
        for row in local:
            if row.admitted and row.key in used:
                row.failure = "duplicate_layout"
            key = self.add(row, row.admitted, "fixed_local_menu")
            trials.append(key)
            if row.admitted:
                used.add(row.key)
                accepted.append(key)
        witnesses = self.selection(
            wide, [
                (2, lambda row: row.proposal.kind == "alternate_source"),
                (5, lambda row: row.proposal.geometry == "relocation"),
                (10, lambda row: row.stats["position_bin"] == 3),
                (20, lambda row: row.stats["position_bin"] >= 2),
                (FIXED_WITNESS_LIMIT, lambda row: row.proposal.family == "wider"),
            ], exclude=used, purpose=f"witnesses_{rule}",
        )
        return {
            "hold": self.record_hold(rule, "fixed_local_menu"),
            "local_menu": accepted, "local_trials": trials,
            "witnesses": [self.add(row, True, "private_witness") for row in witnesses],
            "local_eligible_per_disk": {
                str(member): sum(
                    self.actions[key]["direction_id"] is not None
                    and self.actions[key]["direction_id"].startswith(f"disk_{index}_")
                    for key in accepted
                )
                for index, member in enumerate(self.source["member_ids"])
            },
        }

    def continuation(self, first, purpose):
        base_id = self.actions[first]["child_id"]
        base = np.asarray(self.states[base_id]["members"], dtype=np.float64)
        step = np.asarray(self.actions[first]["motion"])
        rule = self.actions[first]["power_rule"]
        compensated = -0.5 * step
        rng = _rng(self.root, first, "continuation")
        alternate = next(_position_directions(base, rng))[2]
        compensated[:, :2] += 0.03 * _normalized(alternate[:, :2])
        indices = []
        for kind, delta in (
            ("contract_previous", -0.55 * step),
            ("continue_previous", 0.50 * step),
            ("reroute_or_compensate", compensated),
        ):
            motion = np.where(self.geometry.free, delta, 0)
            cap = max(LOCAL_RADIUS, float(np.max(np.abs(motion[:, :2]))))
            exchange = float(np.max(np.abs(motion[:, 2])))
            if not np.any(motion):
                continue
            row = self.test(Proposal("continuation", kind, motion, cap, exchange,
                                     "tangent" if cap <= LOCAL_RADIUS else "segment"), rule, base)
            indices.append(self.add(row, row.admitted, purpose, base_id=base_id))
        return indices

    def tally(self):
        coverage = Counter((row.rule, row.proposal.kind, row.stats.get("position_bin"),
                            row.failure or "legal") for row in self.trials)
        return [
            {"power_rule": rule, "kind": kind, "position_bin": size, "outcome": status, "count": count}
            for (rule, kind, size, status), count in coverage.items()
        ]


def _first_actions(direct):
    by_direction = defaultdict(list)
    for row in direct:
        if row.proposal.direction_id is not None:
            by_direction[row.rule, row.proposal.direction_id].append(row)
    pairs = [
        (min(rows, key=lambda row: row.stats["position_rms"]), max(rows, key=lambda row: row.stats["position_rms"]))
        for rows in by_direction.values() if len(rows) >= 2
    ]
    pairs = [(small, large) for small, large in pairs if large.stats["position_rms"] > small.stats["position_rms"] + .015]
    first = []
    if pairs:
        small, large = max(pairs, key=lambda pair: pair[1].stats["position_rms"] - pair[0].stats["position_rms"])
        first += [(small, "paired_small"), (large, "paired_large")]
    keys = {row.key for row, _ in first}
    alternative = next((row for row in direct if row.key not in keys and row.proposal.family == "local"), None)
    if alternative is not None:
        first.append((alternative, "alternative"))
        keys.add(alternative.key)
    overshoot = max((row for row in direct if row.key not in keys),
                    key=lambda row: row.stats["position_rms"], default=None)
    if overshoot is not None:
        first.append((overshoot, "overshoot"))
    keys = {row.key for row, _ in first}
    for row in direct:
        if len(first) == 4:
            break
        if row.key not in keys:
            first.append((row, "alternate_direction"))
            keys.add(row.key)
    return first


def _choose_direct(bank, pools, rectangle):
    rows = [row for pool in pools.values() for row in pool]
    selected = list(rectangle)
    rng = _rng(bank.root, "families")
    rules = list(rng.permutation(POWER_RULES))
    # Reserve a low and high amplitude from the same legal direction when present.
    grouped = defaultdict(list)
    for row in rows:
        if row.admitted and row.proposal.direction_id is not None and row.proposal.family == "wider":
            grouped[row.rule, row.proposal.direction_id].append(row)
    paired = []
    for group in grouped.values():
        small = [row for row in group if row.proposal.position_cap <= .06 and row.stats["position_bin"] == 0]
        large = [row for row in group if row.stats["position_bin"] >= 2]
        if small and large:
            paired.append((small[0], large[-1]))
    if paired:
        low, high = paired[rng.integers(len(paired))]
        selected.extend((low, high))
        low.probability = high.probability = 1 / len(paired)

    local_limit = 24 + int(bool(paired))
    quota_per_rule = len(selected) + (24 - len(rectangle) - int(bool(paired))) // 2
    selected = bank.selection(
        rows, [
            (quota_per_rule, lambda row: row.rule == rules[0] and row.proposal.family == "local"),
            (local_limit, lambda row: row.rule == rules[1] and row.proposal.family == "local"),
            (local_limit, lambda row: row.proposal.family == "local"),
        ], initial=selected, purpose="direct_local",
    )
    mid_limit = len(selected) + 8
    selected = bank.selection(
        rows, [(mid_limit, lambda row: row.stats["position_bin"] == 1)], initial=selected,
        purpose="direct_intermediate",
    )
    has_cluster = any(row.proposal.kind == "cluster_translation" for row in selected)
    has_pair = any(row.proposal.kind == "two_disk_rearrangement" for row in selected)
    wide_limit = len(selected) + 8 - int(bool(paired))
    selected = bank.selection(
        rows, [
            (len(selected) + int(not has_cluster),
             lambda row: row.proposal.kind == "cluster_translation" and row.stats["position_bin"] >= 2),
            (len(selected) + int(not has_cluster) + int(not has_pair),
             lambda row: row.proposal.kind == "two_disk_rearrangement" and row.stats["position_bin"] >= 2),
            (min(wide_limit, len(selected) + 4), lambda row: row.stats["position_bin"] == 3),
            (wide_limit, lambda row: row.stats["position_bin"] >= 2),
        ], initial=selected, purpose="direct_wider",
    )
    power_limit = len(selected) + 4
    selected = bank.selection(
        rows, [
            (power_limit - 2, lambda row: row.rule == "fixed_total" and row.proposal.family == "power_exchange"),
            (power_limit, lambda row: row.proposal.family == "power_exchange"),
            (power_limit + 4, lambda row: row.proposal.family == "joint_position_power"),
        ], initial=selected, purpose="direct_resource",
    )
    has_cluster = any(row.proposal.kind == "cluster_translation" for row in selected)
    has_pair = any(row.proposal.kind == "two_disk_rearrangement" for row in selected)
    return bank.selection(
        rows, [
            (min(DIRECT_LIMIT, len(selected) + int(not has_cluster)),
             lambda row: row.proposal.kind == "cluster_translation"),
            (min(DIRECT_LIMIT, len(selected) + int(not has_cluster) + int(not has_pair)),
             lambda row: row.proposal.kind == "two_disk_rearrangement"),
            (DIRECT_LIMIT, lambda row: row.admitted),
        ], initial=selected, purpose="direct_fill",
    )


_WORKER = None


def _configure_worker(positions, query_ids, forbidden, alternatives):
    global _WORKER
    _WORKER = np.asarray(positions, dtype=np.float64), query_ids, forbidden, alternatives


def _root_plan(spec):
    source, fixed_menu, alternates = spec
    positions, query_ids, forbidden, alternatives = _WORKER
    bank = _RootBank(source, positions, query_ids, forbidden)
    rule_alternates = [alternatives[key] for key in alternates]
    difficulty, pools, direct, auxiliary, continuations, rectangles = {}, {}, [], [], [], {}
    role, root = source["role"], source["root_id"]
    if role in ("learning", "internal", "terminal"):
        for rule in POWER_RULES:
            local = [
                bank.test(proposal, rule) for proposal in local_proposals(
                    bank.base, bank.geometry.free, _rng(root, "local"), rule, full=fixed_menu,
                )
            ]
            wide = [
                bank.test(proposal, rule) for proposal in _wide_proposals(
                    bank.base, bank.geometry, _rng(root, "wider"), rule, rule_alternates,
                    slots=POOL_LIMIT - len(local),
                )
            ]
            if fixed_menu:
                difficulty[rule] = bank.publish(local, wide, rule)
            pools[rule] = local + wide
        rectangle_rule = POWER_RULES[_rng(root, "rectangle_rule").integers(len(POWER_RULES))]
        rectangle = bank.rectangle(rectangle_rule, terminal=role == "terminal")
        rectangles = {
            "power_rule": rectangle_rule,
            "base_id": root,
            "complete_geometry": bool(rectangle),
            "actions": [bank.add(row, True, "rectangle") for row in rectangle],
        }
        if role == "learning":
            chosen = _choose_direct(bank, pools, rectangle)
            if len(chosen) > DIRECT_LIMIT:
                raise RuntimeError(f"The direct trial allocation was exceeded at {root}")
            direct = [bank.add(row, True, "physical_direct") for row in chosen]
            physical_keys = {_layout_key(bank.re, state["members"]) for state in bank.states.values()
                             if state["planned_physical"]}
            remaining = [row for pool in pools.values() for row in pool]
            auxiliary = bank.selection(
                remaining, [
                    (24, lambda row: row.proposal.family == "local"),
                    (32, lambda row: row.proposal.geometry == "relocation"),
                    (40, lambda row: row.stats["position_bin"] == 1),
                    (TEACHER_ONLY_LIMIT, lambda row: row.admitted),
                ], exclude=physical_keys, purpose="teacher_only",
            )
            auxiliary = [bank.add(row, False, "teacher_only") for row in auxiliary]
            for row, purpose in _first_actions(chosen):
                first_id = bank.add(row, True, "first_action")
                continuations.append({
                    "first": first_id, "kind": purpose,
                    "children": bank.continuation(first_id, "training_continuation"),
                })
        elif role == "internal":
            direct = list(dict.fromkeys(action for panel in difficulty.values()
                                        for key in ("local_menu", "witnesses") for action in panel[key]))
    return {
        "root": root, "states": bank.states, "actions": bank.actions, "difficulty": difficulty,
        "direct": direct, "teacher_only": auxiliary, "rectangles": rectangles,
        "continuations": continuations, "coverage": bank.tally(),
    }


def _inherited_inputs(round6):
    previous = read_json(round6 / "development/training_geometry/bank_plan.json")
    terminal = previous["terminal_ids"]
    internal = previous["monitor_ids"]["internal"]
    calibration_diagnostic = previous["monitor_ids"]["calibration"]
    source_roles = previous["roles"]
    counts = Counter(source_roles.values())
    if counts != {"factual": 351, "learning": 295, "calibration": 74, "teacher_only": 41}:
        raise ValueError(f"The R6 cohort membership differs: {counts}")
    if set(terminal) != {root for root, role in source_roles.items() if role == "teacher_only"}:
        raise ValueError("The R6 protected terminal identities differ")
    if len(set(internal)) != 30 or any(source_roles[root] != "learning" for root in internal):
        raise ValueError("Expected the 30 original internal rows")
    if len(set(calibration_diagnostic)) != 7 or any(source_roles[root] != "calibration"
                                                    for root in calibration_diagnostic):
        raise ValueError("Expected the seven original calibration diagnostic rows")
    sources = {}
    for root, role in source_roles.items():
        state = previous["states"][previous["root_states"][root]]
        resolved = "terminal" if role == "teacher_only" else "internal" if root in internal else role
        source = {key: value for key, value in state.items() if key not in ("rectangle_attempts", "physical_id")}
        sources[root] = {**source, "role": resolved, "inherited_role": role, "split": "FIT"}
    terminal_panel = read_json(Path(previous["round5"]) / "assessment/fit_followup/panel.json")
    if {pair["base_id"] for pair in terminal_panel["pairs"]} != set(terminal):
        raise ValueError("The literal 41-root historical terminal schedule differs")
    schedule = [task for task in terminal_panel["schedule"] if task["side"] in ("near", "far", "joint")]
    if len(schedule) != 90 or len({task["request_id"] for task in schedule}) != 90:
        raise ValueError("The historical bridge must contain the original 82 pair and eight joint demands")
    if sum(sources[root]["source_geometry"]["status"] == "repaired" for root in terminal) != 4:
        raise ValueError("The historical terminal starts no longer contain four original repairs")
    if any(sources[row["base_id"]]["members"] != row["start"] for row in schedule):
        raise ValueError("A historical terminal start differs from its literal service input")
    terminal_panel["schedule"] = schedule
    return previous, sources, terminal_panel


def _publish_case_ids(plan, forbidden):
    cases = {}
    owners = {}
    for state in plan["states"].values():
        exact = input_key(state["reynolds"], state["members"])
        unordered = input_key(state["reynolds"], state["members"], unordered=True)
        owner = owners.setdefault(unordered, state["role"])
        if owner != state["role"] and state["role"] == "learning":
            state["quarantine"] = "cross_role_geometry"
            state["planned_physical"] = False
        if state["role"] == "learning" and unordered in forbidden:
            state["quarantine"] = "historical_assessment_overlap"
            state["planned_physical"] = False
        if not state.pop("planned_physical"):
            continue
        case = cases.get(exact)
        if case is None:
            case = {
                "id": f"round7_geometry_{len(cases):06d}", "re": state["reynolds"],
                "members": state["members"], "role": state["role"], "root_id": state["root_id"],
            }
            cases[exact] = case
        state["physical_id"] = case["id"]
        state["physical_source"] = None
    plan["cases"] = list(cases.values())


def build_plan(round6_root, *, workers=1):
    """Build exact FIT roots and directed commands. The caller owns simulation and capture."""
    if workers < 1:
        raise ValueError("Geometry planning needs at least one worker")
    round6 = Path(round6_root).resolve()
    previous, sources, terminal_panel = _inherited_inputs(round6)
    strata = [
        {**state, "base_id": state["root_id"], "count": len(state["members"]), "required_rows": []}
        for state in sources.values() if state["role"] == "learning"
    ]
    scale = stratified_sample(strata, 27, (SEED, "training_scale"))
    fixed_menus = set(scale) | set(previous["monitor_ids"]["internal"]) | set(previous["terminal_ids"])
    historical_cases = read_json(round6 / "assessment/cases.json")
    forbidden = {input_key(row["re"], row["members"], unordered=True) for row in historical_cases}
    forbidden.update(
        input_key(row["reynolds"], row["members"], unordered=True)
        for row in sources.values() if row["role"] != "learning"
    )
    alternatives = {root: np.asarray(source["members"], dtype=np.float64) for root, source in sources.items()}
    alternates = defaultdict(list)
    for root, source in sources.items():
        alternates[source["role"], len(source["members"]), source["reynolds"]].append(root)
    order = {"terminal": 0, "calibration": 1, "internal": 2, "factual": 3, "learning": 4}
    specs = []
    for root, source in sorted(sources.items(), key=lambda item: order[item[1]["role"]]):
        pool = [key for key in alternates[source["role"], len(source["members"]), source["reynolds"]] if key != root]
        indices = _rng(root, "alternate_sources").permutation(len(pool))[:2]
        specs.append((source, root in fixed_menus, [pool[index] for index in indices]))
    plan = {
        "schema": SCHEMA, "seed": SEED, "round6": str(round6),
        "round5": previous["round5"], "round1": previous["round1"], "teacher": previous["teacher"],
        "normalization": previous["normalization"], "positions": previous["positions"],
        "cell_indices": previous["cell_indices"], "query_ids": previous["query_ids"],
        "roles": {root: row["role"] for root, row in sources.items()},
        "inherited_roles": previous["roles"], "root_states": previous["root_states"],
        "monitor_ids": {**previous["monitor_ids"], "training_scales": scale},
        "terminal_ids": previous["terminal_ids"], "terminal_panel": terminal_panel,
        "witness_component": previous["witness_component"], "tasks_by_root": previous["tasks_by_root"],
        "power_rules": POWER_RULES, "fixed_total_atol": POWER_ATOL, "position_bin_edges": MOTION_BINS,
        "states": {}, "actions": {}, "direct": {}, "teacher_only": {}, "difficulty": {},
        "rectangles": {}, "continuations": {}, "geometry_coverage": {},
    }

    def save(groups):
        for group in groups:
            root = group["root"]
            for table in ("states", "actions"):
                plan[table].update(group[table])
            for table in ("direct", "teacher_only", "difficulty", "rectangles", "continuations"):
                if group[table]:
                    plan[table][root] = group[table]
            if group["coverage"]:
                plan["geometry_coverage"][root] = group["coverage"]

    worker_args = (previous["positions"], previous["query_ids"], forbidden, alternatives)
    if workers == 1:
        _configure_worker(*worker_args)
        save(map(_root_plan, specs))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_configure_worker, initargs=worker_args) as pool:
            save(pool.map(_root_plan, specs, chunksize=2))
    _publish_case_ids(plan, forbidden)
    training = {root for root, role in plan["roles"].items() if role == "learning"}
    plan["work"] = {
        "physical_inputs": len(plan["cases"]),
        "physical_inputs_by_role": dict(Counter(row["role"] for row in plan["cases"])),
        "training_direct": sum(len(plan["direct"][root]) for root in training),
        "retained_training_direct": sum(
            plan["states"][plan["actions"][action]["child_id"]]["physical_id"] is not None
            for root in training for action in plan["direct"][root]
        ),
        "training_teacher_only": sum(map(len, plan["teacher_only"].values())),
        "rectangles": sum(row["complete_geometry"] for row in plan["rectangles"].values()),
        "continuation_trials": sum(len(row["children"]) for rows in plan["continuations"].values() for row in rows),
        "quarantined_states": sum("quarantine" in state for state in plan["states"].values()),
        "historical_audit_inputs": len(historical_cases),
        "geometry_trials": sum(row["count"] for rows in plan["geometry_coverage"].values() for row in rows),
    }
    return plan
