"""Public Thermal inverse service for matched feedback and independent controls."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .redesign_service_policy import build_menu, decide, prepare_forecast, score_menu
from .redesign_service_reading import PaidRead, ReadTicket, ServiceReader, observation_record, qualify_public_reads
from .redesign_service_returns import (
    RETURN_POLICIES,
    calibration_coverage,
    calibration_paths,
    inward_margin,
    layout_distance,
    return_at_reads,
    stops_on,
)
from .response_motion_terms import number_records, response_outcome
from .rollout_service import _predicted_pass
from .transport_geometry import MEMBER_RANGE

__all__ = [
    "PaidRead",
    "ReadTicket",
    "ServiceConfiguration",
    "ServiceReader",
    "ServiceRequest",
    "build_menu",
    "calibration_coverage",
    "calibration_paths",
    "layout_distance",
    "observation_record",
    "prepare_forecast",
    "qualify_public_reads",
    "return_at_reads",
    "run_service",
    "run_services",
    "score_menu",
]


@dataclass(frozen=True)
class ServiceConfiguration:
    read_limit: int = 9
    return_caps: tuple = ()
    source_policy: str = "feedback"
    supplier: str = "response"
    scorer: str = "response"
    forecast: str = "model"
    return_policy: str = "first_honf"
    radius_policy: str = "parent"
    site_mode: str = "plus_eight"
    intervention: str = "aligned"
    distance_floor: float = 0.0
    diversity: str = "projected"
    branches: int = 1
    early_stop: bool = True
    stop_margin: float | None = None
    planning_margin: float = 0.0
    proposal_entropy: int = 0

    def __post_init__(self):
        definitions = (
            (self.source_policy, ("feedback", "unchanged", "balanced", "hybrid", "restart", "fixed_modes", "lookup")),
            (self.supplier, ("response", "parent", "parent_historical")),
            (self.scorer, ("response", "parent", "random", "largest", "successor")),
            (self.forecast, ("model", "teacher", "corrected")),
            (self.return_policy, RETURN_POLICIES),
            (self.radius_policy, ("parent", "response", "fixed")),
            (self.site_mode, ("required", "plus_eight", "all")),
            (self.intervention, ("aligned", "masked", "cyclic")),
            (self.diversity, ("projected", "isotropic")),
        )
        if any(value not in options for value, options in definitions):
            raise ValueError("Unknown Thermal service configuration")
        if not 1 <= self.read_limit <= 18 or any(not 1 <= cap <= self.read_limit for cap in self.return_caps):
            raise ValueError("Return caps must fall within the positive live read allowance of at most 18")
        if self.branches not in (1, 2) or (
            self.branches == 2 and (self.source_policy != "feedback" or self.read_limit < 3 or not self.read_limit % 2)
        ):
            raise ValueError("Two continuations require an odd feedback budget and one shared initial state")
        numeric = [self.distance_floor, self.planning_margin]
        if self.stop_margin is not None:
            numeric.append(self.stop_margin)
        if any(not np.isfinite(value) or value < 0 for value in numeric):
            raise ValueError("Distance floor, planning margin and stopping allowance must be finite and nonnegative")
        if type(self.proposal_entropy) is not int or self.proposal_entropy < 0:
            raise ValueError("Independent proposal entropy must be a nonnegative integer")

    @property
    def caps(self):
        if self.return_caps:
            return tuple(sorted({*self.return_caps, self.read_limit}))
        if self.branches == 2 or self.source_policy in ("restart", "fixed_modes") or self.scorer == "successor":
            return (self.read_limit,)
        return tuple(sorted({self.read_limit, *(cap for cap in (5, 9, 13) if cap <= self.read_limit)}))


@dataclass(frozen=True)
class ServiceRequest:
    geometry: object
    seeds: tuple
    raw: np.ndarray | None = None
    expected_start: np.ndarray | None = None
    request_id: str | None = None
    data_role: str | None = None


def _corrected_measurement(state):
    terms = state.terms
    values = state.corrected_values
    measurable = np.isfinite(values).all()
    corrected_terms = []
    for index, (value, term, score) in enumerate(zip(values, state.geometry.request.terms, terms.scores, strict=True)):
        met = bool(_predicted_pass(np.array([[value]]), (term,))[0])
        violation = terms.exact.violation(values)[index]
        corrected_terms.append(dict(
            score, value=float(value) if np.isfinite(value) else None, met=met, scale=float(terms.exact.scales[index]),
            normalized_violation=float(violation) if np.isfinite(violation) else None,
        ))
    return {
        "terms": corrected_terms, "success": all(term["met"] for term in corrected_terms),
        "measurable": bool(measurable),
        "worst_normalized_miss": float(np.max(terms.exact.violation(values))) if measurable else None,
    }


def _measurement_record(abstract_measurement):
    measurement = abstract_measurement.to_record()
    measurement["terms"] = [dict(term, zero_iqr=bool(term["zero_iqr"])) for term in measurement["terms"]]
    return measurement


def _state_record(parent, state, paid, members, reference, config, geometry):
    record = observation_record(paid, members, geometry.member_ids)
    distance = layout_distance(members, reference)
    result = dict(
        record, measurement=None, corrected_measurement=None, raw_honf_pass=False, corrected_honf_pass=False,
        raw_margin=None, corrected_margin=None, level_bias=None, distance=distance,
        distance_eligible=bool(distance and (not config.distance_floor or distance["position_rms"] > config.distance_floor)),
    )
    if state is None:
        return result
    terms = state.terms
    measurement = _measurement_record(parent.observations.measure(geometry.request, state.observation))
    measurement["terms"] = [
        dict(term, scale=float(scale)) for term, scale in zip(measurement["terms"], terms.exact.scales, strict=True)
    ]
    corrected = _corrected_measurement(state)
    result.update(
        measurement=measurement, corrected_measurement=corrected,
        raw_honf_pass=bool(terms.success and not paid.failure),
        corrected_honf_pass=bool(corrected["success"] and not paid.failure),
        raw_margin=float(inward_margin(terms.values, terms.exact)) if terms.measurable else None,
        corrected_margin=float(inward_margin(state.corrected_values, terms.exact)) if corrected["measurable"] else None,
        level_bias=number_records(terms.values - state.corrected_values),
        proposal_sites=[state.observation.query_ids[index] for index in np.flatnonzero(state.sites)],
        valid_proposal_site_count=int(np.count_nonzero(state.sites & state.observation.native_support)),
        valid_proposal_field_count=int(np.count_nonzero(state.sites[:, None] & state.observation.valid)),
        scored_sites=[state.observation.query_ids[index] for index in np.flatnonzero(terms.rows.any(axis=(0, 2)))],
        state_inference_seconds=state.inference_seconds,
    )
    if not terms.measurable:
        result["failure"] = paid.failure or "unavailable_measurement"
    return result


def _motion_outcome(action, previous, current, config, radius):
    before, after = previous.terms, current.terms
    prediction = action["accepted_prediction"]
    if not (before.measurable and after.measurable):
        action["outcome"] = {"actual_change": number_records(after.values - before.values), "measurable": False}
        return radius
    teacher = np.asarray(prediction["teacher_change"], dtype=float)
    parent = np.asarray(prediction["parent_values"], dtype=float) - before.values
    result = response_outcome(before, after, teacher, radius)
    result["corrected_actual_change"] = number_records(current.corrected_values - previous.corrected_values)
    result["observed_change_of_offset"] = number_records(
        after.values - current.corrected_values - before.values + previous.corrected_values
    )
    if len(before.values) == 1:
        before_value = before.values[0]
        target = np.clip(before_value, before.exact.lower[0], before.exact.upper[0])
        needed = target - before_value
        if needed:
            result["scalar_amplitude"] = {
                "required": float(needed), "teacher_predicted_over_required": float(teacher[0] / needed),
                "teacher_measured_over_required": float((after.values[0] - before_value) / needed),
            }
    action["outcome"] = result
    updated = response_outcome(before, after, parent, radius) if config.radius_policy == "parent" else result
    next_radius = updated["next_step_fraction"] if config.radius_policy != "fixed" else radius
    reason = updated["radius_reduction_reason"] if config.radius_policy != "fixed" else "fixed_radius"
    if (
        config.radius_policy == "response" and reason is None and result["realized_gain"] > 0.0
        and result["scaled_response_error"] < 0.5 * result["realized_gain"]
    ):
        next_radius = min(0.06, 1.25 * radius)
        reason = "measured_progress_matches_forecast"
    action["radius_update"] = {"policy": config.radius_policy, "radius": next_radius, "reason": reason}
    return next_radius


def _derived_seed(entropy, draw):
    words = (int(entropy),) if isinstance(entropy, (int, np.integer)) else tuple(map(int, entropy))
    return tuple(map(int, np.random.SeedSequence((*words, draw)).generate_state(4, dtype=np.uint64)))


class _Execution:
    def __init__(self, parent, model, item, config, balanced, lookup):
        self.began = perf_counter()
        self.parent, self.model, self.item, self.config = parent, model, item, config
        self.geometry = item.geometry
        self.balanced, self.lookup = balanced, lookup
        self.states, self.actions, self.sources = [], [], []
        self.failure = None
        self.termination = None
        self.start = None
        self.reference = None
        self.allocated_read_seconds = 0.0
        self.suspended_seconds = 0.0
        self.generation_seconds = 0.0
        self.model_evaluations = 0

    def _start(self, seed, raw=None):
        began = perf_counter()
        result = self.geometry.start(np.random.default_rng(seed), raw_members=raw)
        self.generation_seconds += perf_counter() - began
        return result

    def _sense(self, members, branch, parent_read=None, previous=None):
        geometry = self.geometry
        read = len(self.states) + 1
        ticket = ReadTicket(
            members, geometry.request, geometry.member_ids, f"{self.item.request_id or 'request'}/{branch}/{read}",
        )
        suspended = perf_counter()
        paid, allocated = yield ticket
        self.suspended_seconds += perf_counter() - suspended
        self.allocated_read_seconds += allocated
        state = None if paid.observation is None else prepare_forecast(
            self.model, self.parent, geometry, paid.observation,
            site_mode=self.config.site_mode, intervention=self.config.intervention,
        )
        record = _state_record(self.parent, state, paid, members, self.reference, self.config, geometry)
        record.update(
            read=read, attempted=True, branch=branch, parent_read=parent_read, seconds=perf_counter() - self.began,
            allocated_read_seconds=allocated,
            step_rms=None if previous is None else float(np.sqrt(
                np.mean(np.square((members - previous.members) / MEMBER_RANGE))
            )),
        )
        self._stamp(record)
        self.states.append(record)
        return state, record

    def _stamp(self, record):
        # Charge own generation and scoring plus a share of each dense dispatch.
        # Elapsed time includes waiting for other requests in the same batch.
        record["seconds"] = perf_counter() - self.began
        record["allocated_seconds"] = record["seconds"] - self.suspended_seconds + self.allocated_read_seconds

    def _path(self, state, record, branch, mode_seed, moves, *, early_stop):
        config = self.config
        radius = 0.03
        for depth in range(moves + 1):
            if record["failure"] or state is None:
                self.failure = record["failure"] or "unavailable_measurement"
                self.termination = self.failure
                return
            if early_stop and stops_on(record, config.return_policy, config.stop_margin):
                self.termination = "declared_pass"
                return
            if depth == moves:
                self.termination = "read_limit"
                return
            chosen, action = decide(
                state, self.parent, config, source=self.reference, radius=radius, mode_seed=mode_seed, depth=depth,
                remaining_reads=moves - depth,
                # Hold is retained as an eligible read. While budget remains,
                # explore the next nonzero move under the same law at every cap.
                continue_from_hold=True,
            )
            action.update(branch=branch, from_read=record["read"], to_read=None)
            self.actions.append(action)
            if chosen is None or chosen.move.zero:
                self.termination = "no_finite_action" if chosen is None else "hold"
                self.failure = self.termination if chosen is None else None
                return
            before = state
            state, record = yield from self._sense(
                chosen.members, branch, parent_read=record["read"], previous=before,
            )
            action["to_read"] = record["read"]
            if state is not None:
                radius = _motion_outcome(action, before, state, config, radius)
            self._stamp(record)

    def _independent(self, draw):
        config = self.config
        root = self.item.seeds[0]
        words = (int(root),) if isinstance(root, (int, np.integer)) else tuple(map(int, root))
        entropy = (*words, config.proposal_entropy) if config.proposal_entropy else words
        rng_seeds = _derived_seed(entropy, draw)
        start = self.start if draw == 0 else self._start(rng_seeds[0])
        noise = int(self.item.seeds[3]) if draw == 0 and not config.proposal_entropy else rng_seeds[3]
        began = perf_counter()
        result = self.balanced.draw(self.geometry.request, self.geometry, start, np.random.default_rng((noise, 29)))
        self.generation_seconds += perf_counter() - began
        self.model_evaluations += result["model_evaluations"]
        members = result["members"]
        self.sources.append({
            "draw": draw, "seed": list(rng_seeds), "noise_seed": noise, "start": start.to_record(),
            "failure": result["failure"], "seconds": result["generation_seconds"],
            "model_evaluations": result["model_evaluations"], "integration": result["steps"],
            "checkpoint": result.get("checkpoint"),
        })
        label = f"independent_{draw+1}"
        if members is not None:
            return (yield from self._sense(np.asarray(members, dtype=float), label))
        failed = PaidRead(None, {"work": {"native_field_calls": 0}, "timing_seconds": {}, "missing_support": []},
                          result["failure"] or "independent_generation_failed")
        record = _state_record(self.parent, None, failed, None, self.reference, self.config, self.geometry)
        record.update(
            members=None, read=len(self.states) + 1, attempted=False, branch=label, parent_read=None,
            seconds=perf_counter() - self.began, step_rms=None, allocated_read_seconds=0.0,
        )
        self._stamp(record)
        self.states.append(record)
        return None, record

    def _independent_service(self):
        config = self.config
        if self.balanced is None:
            raise ValueError("Balanced and hybrid service require the protected Balanced checkpoint")
        count = min(4, config.read_limit) if config.source_policy == "hybrid" else config.read_limit
        available = []
        for draw in range(count):
            state, record = yield from self._independent(draw)
            if state is not None and not record["failure"]:
                available.append((state, record))
            if config.source_policy == "balanced" and config.early_stop and stops_on(
                record, config.return_policy, config.stop_margin
            ):
                self.termination = "declared_pass"
                return
        self.termination = "independent_limit"
        if not available:
            self.failure = "no_measurable_independent_proposal"
            return
        if config.source_policy == "hybrid" and count < config.read_limit:
            if config.early_stop and any(stops_on(record, config.return_policy, config.stop_margin) for _, record in available):
                self.termination = "declared_pass"
                return
            corrected = config.return_policy == "interior_corrected"
            use = "corrected_measurement" if corrected else "measurement"
            confidence = "corrected_margin" if corrected else "raw_margin"
            state, record = min(
                available, key=lambda pair: (
                    not pair[1]["distance_eligible"],
                    not pair[1][use]["success"],
                    pair[1][use]["worst_normalized_miss"],
                    -pair[1][confidence],
                    pair[1]["read"],
                )
            )
            self.sources.append({"hybrid_reused_read": record["read"]})
            yield from self._path(
                state, record, "local_repair", int(self.item.seeds[1]), config.read_limit-count,
                early_stop=config.early_stop,
            )

    def _lookup_result(self, row):
        if self.lookup is None:
            raise ValueError("Measured retrieval requires the inherited FIT lookup")
        began = perf_counter()
        request = self.geometry.request
        answer = next((
            candidate for candidate in self.lookup(request)
            if not self.geometry.check(candidate.members)[1]
            and self.parent.observations.measure(request, candidate).success
            and (
                not self.config.distance_floor or
                layout_distance(candidate.members, self.reference)["position_rms"] > self.config.distance_floor
            )
        ), None)
        terminal = None if answer is None else np.asarray(answer.members, dtype=float)
        distance = layout_distance(terminal, self.reference)
        measurement = None if answer is None else _measurement_record(self.parent.observations.measure(request, answer))
        declared = bool(measurement and measurement["success"] and (
            not self.config.distance_floor or distance["position_rms"] > self.config.distance_floor
        ))
        elapsed = perf_counter() - began
        result = {
            "policy": "measured_fit_lookup", "decision_basis": "recorded_fit_observation",
            "success": declared, "declared": declared, "raw_honf_pass": None, "corrected_honf_pass": None,
            "initial_pass": False, "rescued": False, "low_confidence": False, "robust_interior": False,
            "abstained": not declared, "failure": None if declared else "measured_lookup_abstained",
            "calls": 0, "dense_attempts": 0, "attempted_reads": 0, "sparse_calls": 0, "seconds": row["seconds"] + elapsed,
            "terminal_members": None if terminal is None else terminal.tolist(), "measurement": measurement,
            "corrected_measurement": None, "selected_read": None, "selected_branch": None, "distance": distance,
            "first_pass_calls": 0 if declared else None, "first_pass_seconds": elapsed if declared else None,
            "declaration_seconds": elapsed if declared else None, "retained_candidate_count": int(declared),
            "fit_case_id": None if answer is None else answer.case_id,
            "lookup_available": answer is not None,
        }
        row["seconds"] += elapsed
        row["lookup"] = result
        return {str(cap): dict(result, allowance=cap) for cap in self.config.caps}

    def _result(self):
        config = self.config
        initial = self.states[0] if self.states and config.source_policy not in ("balanced", "hybrid") else None
        elapsed = perf_counter() - self.began
        counts = defaultdict(int)
        for action in self.actions:
            for key, value in action["counts"].items():
                counts[key] += value
        row = {
            "request": self.geometry.request.to_record(), "request_id": self.item.request_id,
            "data_role": self.item.data_role, "configuration": asdict(config),
            "model_configuration": getattr(self.model, "configuration", None), "seed": getattr(self.model, "seed", None),
            "model_epoch": getattr(self.model, "epoch", None),
            "member_ids": list(self.geometry.member_ids), "free": self.geometry.free.tolist(),
            "start": self.start.to_record(), "sources": self.sources,
            "initial_pass": bool(initial and initial["raw_honf_pass"]), "states": self.states, "actions": self.actions,
            "termination": self.termination, "failure": self.failure,
            "calls": sum(state["calls"] for state in self.states), "sparse_calls": 0,
            "dense_attempts": sum(state["attempted"] for state in self.states),
            "requested_reads": config.read_limit, "seconds": elapsed,
            "generation_seconds": self.generation_seconds, "allocated_read_seconds": self.allocated_read_seconds,
            "inverse_model_evaluations": self.model_evaluations, "candidate_counts": dict(counts),
        }
        if config.source_policy == "lookup":
            row["returns"] = self._lookup_result(row)
        else:
            row["returns"] = {str(cap): return_at_reads(row, cap) for cap in config.caps}
        terminal = row["returns"][str(config.read_limit)]
        row.update(
            terminal_members=terminal["terminal_members"], measurement=terminal["measurement"],
            corrected_measurement=terminal["corrected_measurement"], success=terminal["success"],
            first_pass_calls=terminal["first_pass_calls"], first_pass_seconds=terminal["first_pass_seconds"],
            attempted_reads=row["dense_attempts"], prefixes=row["returns"],
        )
        return row

    def execute(self):
        # The batch constructs every generator before advancing the first one.
        # A peer's initial proposal adds latency, but is not work done by this request.
        self.suspended_seconds = perf_counter() - self.began
        item, config = self.item, self.config
        self.start = self._start(item.seeds[0], item.raw)
        self.reference = self.start.members
        if item.expected_start is not None and not np.array_equal(self.reference, item.expected_start):
            raise ValueError("Regenerated protected source differs from the scheduled layout")
        if self.reference is None:
            self.failure = self.termination = self.start.failure or "unavailable_source"
            return self._result()
        try:
            self.parent.observations.rows(self.geometry.request)
        except ValueError as exc:
            self.failure = self.termination = f"unsupported_request: {exc}"
            return self._result()
        if config.source_policy in ("balanced", "hybrid"):
            yield from self._independent_service()
            return self._result()
        if config.source_policy == "lookup":
            return self._result()
        if config.source_policy in ("restart", "fixed_modes"):
            first_half = (config.read_limit + 1) // 2
            for index, cap in enumerate((first_half, config.read_limit - first_half)):
                if not cap:
                    continue
                branch_seed = _derived_seed((item.seeds[1], config.proposal_entropy), index + 17)
                source = self.start if index == 0 or config.source_policy == "fixed_modes" else self._start(branch_seed[0])
                self.sources.append({"branch": index, "seed": list(branch_seed), "start": source.to_record()})
                if source.members is None:
                    self.failure = source.failure
                    continue
                branch = f"path_{index+1}"
                state, record = yield from self._sense(source.members, branch)
                yield from self._path(state, record, branch, branch_seed[1], cap-1, early_stop=config.early_stop)
            return self._result()
        state, record = yield from self._sense(self.reference, "shared" if config.branches == 2 else "feedback")
        if config.source_policy == "unchanged":
            self.termination = record["failure"] or "unchanged"
            return self._result()
        if config.branches == 2:
            for index in range(2):
                branch_seed = _derived_seed((item.seeds[1], config.proposal_entropy), index)[1]
                self.sources.append({"branch": index, "mode_seed": branch_seed, "shared_read": record["read"]})
                yield from self._path(
                    state, record, f"continuation_{index+1}", branch_seed, (config.read_limit-1)//2,
                    early_stop=False,
                )
        else:
            yield from self._path(
                state, record, "feedback", int(item.seeds[1]), config.read_limit-1, early_stop=config.early_stop,
            )
        return self._result()


def run_services(parent, reader, items, *, model=None, configuration=None, balanced=None, lookup=None, batch_size=1):
    """Execute matched requests, batching only contemporaneous fresh reads across independent tasks."""
    config = ServiceConfiguration() if configuration is None else configuration
    if batch_size < 1:
        raise ValueError("Read batch size must be positive")
    wrapped = reader if hasattr(reader, "read_many") else ServiceReader(reader)
    items, results = tuple(items), []
    for offset in range(0, len(items), batch_size):
        chunk = items[offset : offset+batch_size]
        started = perf_counter()
        generators = [_Execution(parent, model, item, config, balanced, lookup).execute() for item in chunk]
        active, complete = {}, {}
        own_cpu = defaultdict(float)

        def step(index, result=None, *, work=(generators, active, complete, own_cpu)):
            generators, active, complete, own_cpu = work
            before = perf_counter()
            try:
                active[index] = next(generators[index]) if result is None else generators[index].send(result)
            except StopIteration as done:
                active.pop(index, None)
                complete[index] = done.value
            finally:
                own_cpu[index] += perf_counter() - before

        for index in range(len(generators)):
            step(index)
        dispatch_start = len(getattr(wrapped, "dispatches", ()))
        while active:
            # The native reader pads variable counts and retains original member IDs.
            # Snapshot the live requests before step() advances their generators.
            indices, tickets = zip(*active.items(), strict=True)
            before = perf_counter()
            observation_batch = wrapped.read_many(tickets)
            allocated = (perf_counter() - before) / len(tickets)
            for index, observation in zip(indices, observation_batch, strict=True):
                step(index, (observation, allocated))
        elapsed = perf_counter() - started
        dispatches = getattr(wrapped, "dispatches", ())[dispatch_start:]
        for index in range(len(generators)):
            row = complete[index]
            row.update(
                batch_limit=batch_size, batch_request_count=len(chunk),
                batch_wall_seconds=elapsed, batch_dispatch_count=len(dispatches),
                service_cpu_and_model_seconds=own_cpu[index],
                allocated_service_seconds=own_cpu[index] + row["allocated_read_seconds"],
            )
            results.append(row)
    return results


def run_service(parent, reader, geometry, seeds, *, raw=None, expected_start=None, request_id=None, data_role=None, **options):
    """Use the same public schedule as batched execution for one Thermal design request."""
    item = ServiceRequest(geometry, tuple(seeds), raw, expected_start, request_id, data_role)
    return run_services(parent, reader, (item,), **options)[0]
