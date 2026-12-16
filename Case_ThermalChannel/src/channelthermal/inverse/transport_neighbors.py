"""Shared generated local instructions with fresh observations and private return labels."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from honf_inverse_core.assembly.transport_network import TransportSpec
from honf_runtime.run_store import atomic_write_json

from .assembly_bank import FIELD_CHANNELS
from .constrained_requests import FIT_CONTRAST_SUPPORTS, contrast_request
from .local_assembly import ThermalLocalRequest
from .local_assembly_assessment import read_records, write_records
from .local_assembly_data import ThermalFactualState
from .transport_data import DATA_SEED, _band_level, _native_difference
from .transport_geometry import MEMBER_RANGE, MoveResult, TransportGeometry
from .transport_reader import (
    TRANSPORT_TEACHER_EPOCH,
    TRANSPORT_TEACHER_RUN,
    TRANSPORT_TEACHER_WEIGHTS,
    TransportObservation,
)

CORRUPTION_FRACTIONS = (0.01, 0.03, 0.06, 0.10)
FIRST_ACTION_FRACTION = TransportSpec.ranges[0]
MIN_NONZERO_FRACTION = 0.15
TIGHT_HALF_WIDTH_IQR = 0.05


@dataclass(frozen=True)
class NeighborPlan:
    state: ThermalFactualState
    request: ThermalLocalRequest
    tight_request: ThermalLocalRequest
    stencil: int
    fraction: float
    power_only: bool
    index: int
    movement: MoveResult
    reverse: MoveResult | None

    @property
    def neighbor_id(self):
        movement = "power" if self.power_only else "mixed"
        return f"{self.state.case_id}_{movement}_{self.index + 1}"


def _perturb(compiler, state, request, power_only, fraction, seed):
    free = np.ones_like(state.members, dtype=bool)
    if power_only:
        free[:, :2] = False
    geometry = TransportGeometry.from_request(compiler, request, member_ids=state.member_ids, free=free)
    rng = np.random.default_rng(seed)
    # Assign innovations by persistent ID and then restore the input record order.
    axes = np.empty_like(state.members)
    axes[np.argsort(state.member_ids)] = rng.uniform(-fraction, fraction, size=state.members.shape)
    proposal = state.members + np.where(free, axes * MEMBER_RANGE, 0.0)
    movement = geometry.move(state.members, proposal, step_fraction=fraction)
    reverse = (geometry.move(movement.members, state.members, step_fraction=FIRST_ACTION_FRACTION)
               if movement.members is not None and not movement.zero else None)
    return movement, reverse


def held_neighbor(compiler, state, request, seed, *, fraction=0.06, power_only=False):
    """Apply the FIT corruption law to an already selected held request for recovery assessment."""
    return _perturb(compiler, state, request, power_only, fraction, seed)


def _tightened(data, request, stencil, value):
    first, second, field = FIT_CONTRAST_SUPPORTS[stencil]
    iqr = data.normalization["demand"]["difference_iqr"][first][second][FIELD_CHANNELS.index(field)]
    half_width = iqr * TIGHT_HALF_WIDTH_IQR
    term = request.terms[0]
    lower, upper = value - half_width, value + half_width
    if term.lower is not None:
        lower = max(term.lower, lower)
    if term.upper is not None:
        upper = min(term.upper, upper)
    return replace(request, terms=(replace(term, lower=lower, upper=upper,
                                           lower_closed=lower != term.lower or term.lower_closed,
                                           upper_closed=upper != term.upper or term.upper_closed),))


def plan_local_neighbors(data):
    """Plan four bounded power and four mixed corruptions per original FIT state."""
    for row, state in enumerate(data.fit_states):
        observed = {stencil: value for stencil in range(len(FIT_CONTRAST_SUPPORTS))
                    if (value := _native_difference(state, stencil)) is not None}
        if 3 not in observed:
            raise ValueError(f"FIT state {state.case_id} is missing the q15–q23 temperature support")
        supports = tuple(observed)
        for power_only in (True, False):
            for index, fraction in enumerate(CORRUPTION_FRACTIONS):
                stencil = 3 if power_only else supports[(row + index) % len(supports)]
                value = observed[stencil]
                tau, edges = data.bands[stencil]
                level = _band_level(value, tau, *edges)
                request = contrast_request(state.count, state.re, stencil, level, threshold=tau, edges=edges)
                tight = _tightened(data, request, stencil, value)
                movement, reverse = _perturb(data.compiler, state, request, power_only, fraction,
                                             (DATA_SEED, state.source_row, int(power_only), index))
                yield NeighborPlan(state, request, tight, stencil, fraction, power_only, index, movement, reverse)


def _checked_teacher(identity):
    expected = (TRANSPORT_TEACHER_RUN, TRANSPORT_TEACHER_EPOCH, TRANSPORT_TEACHER_WEIGHTS, 4001)
    if tuple(identity[key] for key in ("run", "epoch", "weights", "averaging_contributions")) != expected:
        raise ValueError("Local transport instruction requires the completed epoch-5000 averaged teacher")


def _record(plan, observation, observation_row, use_tight, measured, tight_measured):
    request, score = (plan.tight_request, tight_measured) if use_tight else (plan.request, measured)
    changed = plan.movement.members
    target = None
    if observation is not None and score["value"] is not None:
        parent_delta = (plan.state.members - changed) / (FIRST_ACTION_FRACTION * MEMBER_RANGE)
        if (np.abs(parent_delta) >= 1.0).any():
            raise ValueError("Realized local return exceeds the stage-one action range")
        target = np.zeros_like(parent_delta) if score["met"] else parent_delta
    movement, reverse = plan.movement, plan.reverse
    return {
        "neighbor_id": plan.neighbor_id,
        "parent_id": plan.state.case_id,
        "parent_geometry": plan.state.group,
        "parent_source_row": plan.state.source_row,
        "member_ids": list(map(int, plan.state.member_ids)),
        "provenance": "generated_neighbor_from_measured_fit_parent",
        "observation_row": observation_row,
        "observation_age": 0,
        "power_only": plan.power_only,
        "index": plan.index,
        "stencil": plan.stencil,
        "corruption_fraction": plan.fraction,
        "request": request.to_record(),
        "base_request": plan.request.to_record() if use_tight else None,
        "tightened": use_tight,
        "forward_geometry": movement.to_record(),
        "reverse_geometry": None if reverse is None else reverse.to_record(),
        "reverse_projection_difference": None if reverse is None else reverse.correction_rms,
        "score": score,
        "target": None if target is None else target.tolist(),
        "timing_seconds": None if observation is None else observation.timing_seconds,
        "work": None if observation is None else observation.work,
    }


def _pack_observations(output, observations):
    """Use numeric arrays with flat member axes and shared public query metadata."""
    stacked = ("fields", "valid", "fluid", "native_support", "module_mass", "environment_mass",
               "organization_available")
    arrays = {name: np.stack([getattr(observation, name) for observation in observations]) for name in stacked}
    arrays["member_offsets"] = np.r_[0, np.cumsum([len(item.member_ids) for item in observations])]
    arrays["environment_offsets"] = np.r_[0, np.cumsum([len(item.environment_ids) for item in observations])]
    for name in ("members", "environment_ids"):
        arrays[name] = np.concatenate([getattr(item, name) for item in observations])
    for name in ("shares", "module_coefficients", "environment_coefficients"):
        arrays[name] = np.concatenate([getattr(item, name).T for item in observations])
    first = observations[0]
    arrays.update(query_ids=first.query_ids, cell_indices=first.cell_indices, positions=first.positions)
    temporary = output.with_name(f"{output.stem}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(output)


def _measure_neighbors(data, reader, identity, plans, batch_size):
    to_read = [i for i, plan in enumerate(plans) if plan.movement.members is not None and not plan.movement.zero]
    observations, read_rows = [], {}
    timing, work = Counter(), Counter()
    for start in range(0, len(to_read), batch_size):
        indices = to_read[start:start + batch_size]
        batch = [plans[i] for i in indices]
        reads = reader.read_batch([plan.movement.members for plan in batch], [plan.state.re for plan in batch],
                                  member_ids=[plan.state.member_ids for plan in batch],
                                  case_keys=[f"round4_local:{plan.neighbor_id}" for plan in batch], organization=True)
        timing.update(reader.last_batch_timing)
        work.update(reader.last_batch_work)
        for i, plan, observation in zip(indices, batch, reads, strict=True):
            if (observation is None or observation.identity != identity
                    or tuple(observation.member_ids) != tuple(plan.state.member_ids)
                    or not np.array_equal(observation.members, plan.movement.members)
                    or observation.query_ids != data.compiler.query_ids
                    or not np.array_equal(observation.cell_indices, data.compiler.cell_indices)
                    or not np.array_equal(observation.positions, data.compiler.positions)):
                raise ValueError(f"Unaligned generated observation on neighbor {plan.neighbor_id}")
            read_rows[i] = len(observations)
            observations.append(observation)
    if not observations:
        raise ValueError("No legal changed FIT designs were available for local instruction")
    return observations, read_rows, timing, work


def _label_neighbors(data, plans, observations, read_rows):
    scored = {}
    density = {name: Counter() for name in ("power_only", "mixed")}
    for i, plan in enumerate(plans):
        label = "power_only" if plan.power_only else "mixed"
        totals = density[label]
        totals.update(attempted=1, invalid=int(plan.movement.members is None), zero=int(plan.movement.zero),
                      clipped=int((plan.movement.correction_rms or 0.0) > 1e-12),
                      reverse_failures=int(plan.reverse is not None and plan.reverse.members is None),
                      reverse_projected=int(plan.reverse is not None and (plan.reverse.correction_rms or 0.0) > 1e-12))
        if i not in read_rows:
            continue
        observation = observations[read_rows[i]]
        native, tight = (data.compiler.score_terms(req, observation.fields, observation.valid, {})[0]
                         for req in (plan.request, plan.tight_request))
        scored[i] = native, tight
        totals.update(reads=1, unavailable=int(native["value"] is None),
                      base_nonzero=int(native["value"] is not None and not native["met"]),
                      tight_nonzero=int(tight["value"] is not None and not tight["met"]))
    tightened = {label: totals["base_nonzero"] < MIN_NONZERO_FRACTION * (totals["reads"] - totals["unavailable"])
                 for label, totals in density.items()}
    records = []
    available_states, useful_states = defaultdict(set), defaultdict(set)
    for i, plan in enumerate(plans):
        label = "power_only" if plan.power_only else "mixed"
        observation_row = read_rows.get(i)
        observation = None if observation_row is None else observations[observation_row]
        record = _record(plan, observation, observation_row, tightened[label], *scored.get(i, (None, None)))
        if record["target"] is not None:
            available_states[label].add(plan.state.case_id)
            if not record["score"]["met"]:
                useful_states[label].add(plan.state.case_id)
        records.append(record)
    coverage = {label: dict(totals, tightened=tightened[label], available_states=len(available_states[label]),
                            nonzero_states=len(useful_states[label])) for label, totals in density.items()}
    return records, coverage


def prepare_local_neighbors(data, reader, output, *, batch_size=16):
    """Read legal changed designs once, and share the completed local corpus between all policies."""
    output = Path(output)
    receipt = output / "local_neighbor_audit.json"
    identity = reader.identity
    _checked_teacher(identity)
    if receipt.exists():
        archive = LocalNeighbors.load(data, output)
        if archive.identity != identity:
            raise ValueError("Prepared local observations belong to a different epoch-5000 checkpoint")
        data.local_neighbors = archive
        return json.loads(receipt.read_text(encoding="utf-8"))
    if batch_size < 1:
        raise ValueError("Local observation batch size must be positive")
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    plans = tuple(plan_local_neighbors(data))
    geometry_seconds = perf_counter() - started
    observations, read_rows, timing, work = _measure_neighbors(data, reader, identity, plans, batch_size)
    records, coverage = _label_neighbors(data, plans, observations, read_rows)
    audit = {
        "teacher": identity,
        "fit_case_ids": data.fit_ids,
        "corruption_fractions": CORRUPTION_FRACTIONS,
        "first_action_fraction": FIRST_ACTION_FRACTION,
        "relabel_below_nonzero_fraction": MIN_NONZERO_FRACTION,
        "tight_half_width_operation_iqr": TIGHT_HALF_WIDTH_IQR,
        "counts_by_kind": coverage,
        "attempts": len(plans),
        "geometry_seconds": geometry_seconds,
        "batch_size": batch_size,
        "teacher_batch_timing_seconds": timing,
        "teacher_batch_work": work,
        "elapsed_seconds": perf_counter() - started,
    }
    _pack_observations(output / "local_neighbor_observations.npz", observations)
    write_records(output / "local_neighbor_private.jsonl", records)
    atomic_write_json(receipt, audit)
    data.load_local_neighbors(output)
    return audit


@dataclass(frozen=True)
class LocalVisit:
    state_id: str
    power_only: bool
    request: ThermalLocalRequest | None = None
    members: np.ndarray | None = None
    observation: TransportObservation | None = None
    target: np.ndarray | None = None
    weight: float = 0.0
    neighbor_id: str | None = None


class LocalNeighbors:
    """The private instruction corpus restored independently of the predictor."""

    def __init__(self, states, visits, identity):
        self.states, self.visits, self.identity = states, visits, identity

    @classmethod
    def load(cls, data, output):
        output = Path(output)
        receipt = json.loads((output / "local_neighbor_audit.json").read_text(encoding="utf-8"))
        identity = receipt["teacher"]
        _checked_teacher(identity)
        if tuple(receipt["fit_case_ids"]) != data.fit_ids or receipt["first_action_fraction"] != FIRST_ACTION_FRACTION:
            raise ValueError("Prepared local corpus disagrees with FIT membership or first action scale")
        with np.load(output / "local_neighbor_observations.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if (tuple(arrays["query_ids"]) != data.compiler.query_ids
                or not np.array_equal(arrays["cell_indices"], data.compiler.cell_indices)
                or not np.array_equal(arrays["positions"], data.compiler.positions)):
            raise ValueError("Prepared generated observations disagree with native public coordinates")
        visits = defaultdict(list)
        records = read_records(output / "local_neighbor_private.jsonl")
        for row in records:
            state = data.fit_by_id[row["parent_id"]]
            if (row["parent_source_row"], row["parent_geometry"], tuple(row["member_ids"])) != (
                state.source_row, state.group, tuple(state.member_ids)
            ):
                raise ValueError(f"Unaligned local parent or original member IDs for {row['neighbor_id']}")
            if row["target"] is None:
                continue
            i = row["observation_row"]
            member_range = slice(*arrays["member_offsets"][i:i + 2])
            environment_range = slice(*arrays["environment_offsets"][i:i + 2])
            members = arrays["members"][member_range]
            if members.shape != state.members.shape or not np.array_equal(
                members - state.members, row["forward_geometry"]["accepted_increment"]
            ):
                raise ValueError(f"Saved local observation does not follow the recorded physical move for {row['neighbor_id']}")
            observation = TransportObservation(
                fields=arrays["fields"][i], valid=arrays["valid"][i], fluid=arrays["fluid"][i],
                native_support=arrays["native_support"][i], members=members, member_ids=tuple(row["member_ids"]),
                query_ids=data.compiler.query_ids, cell_indices=data.compiler.cell_indices, positions=data.compiler.positions,
                identity=identity, timing_seconds=row["timing_seconds"], work=row["work"],
                shares=arrays["shares"][member_range].T, module_mass=arrays["module_mass"][i],
                environment_mass=arrays["environment_mass"][i],
                organization_available=arrays["organization_available"][i],
                module_coefficients=arrays["module_coefficients"][member_range].T,
                environment_coefficients=arrays["environment_coefficients"][environment_range].T,
                environment_ids=arrays["environment_ids"][environment_range],
            )
            request = data.compiler.parse(row["request"])
            target = np.asarray(row["target"], dtype=np.float64)
            visits[state.case_id, row["power_only"]].append(LocalVisit(
                state.case_id, row["power_only"], request, members, observation, target, neighbor_id=row["neighbor_id"]
            ))
        return cls(data.fit_states, dict(visits), identity)

    def epoch(self, epoch, rng):
        """Visit every FIT state, rotating prepared choices within the prescribed corruption schedule."""
        if not 1 <= epoch <= 1000:
            raise ValueError("Local transport needs an epoch in 1–1000")
        selection = []
        for row, state in enumerate(self.states):
            if epoch <= 50:
                power_only, offset = True, epoch - 1
            else:
                first, period = (51, 2) if epoch <= 100 else (101, 4)
                power_only = (row + epoch) % period == 0
                elapsed = epoch - first
                first_power = (-(row + first)) % period
                earlier_power = (elapsed + period - 1 - first_power) // period
                offset = earlier_power if power_only else elapsed - earlier_power
            pool = self.visits.get((state.case_id, power_only), ())
            visit = pool[(row + offset) % len(pool)] if pool else LocalVisit(state.case_id, power_only)
            selection.append(visit)
        counts = Counter(state.group for state, visit in zip(self.states, selection, strict=True)
                         if visit.observation is not None)
        return tuple(
            replace(selection[i], weight=1.0 / counts[self.states[i].group]) if selection[i].observation is not None
            else selection[i]
            for i in rng.permutation(len(selection))
        )
