"""Run scheduled Thermal transport comparisons through the dense native reader."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from platform import machine, processor
from resource import RUSAGE_SELF, getrusage
from socket import gethostname
from time import perf_counter, process_time
from types import SimpleNamespace
from zlib import crc32

import numpy as np
import torch

from honf_inverse_core.assembly.transport_network import INITIAL, MEMBER
from honf_inverse_core.assembly.transport_sampling import sample_actions
from honf_runtime.run_store import atomic_write_json

from .local_assembly import FIELD_CHANNELS, BaseSamplingError, ThermalLocalRequest, sample_legal_base, thermal_geometry
from .local_assembly_assessment import _errors, _numbers, read_records
from .transport_controls import bounded_search, load_direct_control
from .transport_data import TransportData
from .transport_geometry import MEMBER_RANGE, TransportGeometry
from .transport_inference import attempt, restore_policy, sample, trajectory_record
from .transport_neighbors import held_neighbor
from .transport_observations import ThermalObservations, VisibleState
from .transport_panels import AssessmentRequest, prepare_panels
from .transport_reader import TransportReader

METHODS = (
    "transport",
    "matched_direct",
    "historical_direct",
    "legal_raw",
    "legal_protected",
    "bounded_search",
    "factual_lookup",
    "witness",
    "count_uniform",
    "count_empirical",
    "member_read_intervention",
)
DIRECT_CONFIGURATIONS = ("Balanced_Field_Assembly", "Residual_Field_Assembly")
_ADVANCED = ("witness", "count_uniform", "count_empirical", "member_read_intervention")
_POLICY = ("transport", "count_uniform", "count_empirical", "member_read_intervention")
_DISPLAY_NAMES = {
    "legal_raw": "Original_Legal_Start",
    "legal_protected": "Sensor_Protected_Legal_Start",
    "bounded_search": "Fixed_Budget_Local_Search",
    "factual_lookup": "Measured_FIT_Retrieval",
    "witness": "Same_Layout_Forward_Reliability",
}


@dataclass(frozen=True)
class AssessmentTask:
    public: AssessmentRequest
    family: str
    draw: int = 0
    related_request_id: str | None = None
    source_id: str | None = None
    count_choice: dict | None = None
    witness_requests: tuple[AssessmentRequest, ...] = ()

    def shard(self, shards):
        key = self.related_request_id or self.public.request_id
        return crc32(key.encode()) % shards


def _fixed_panel(panels, epoch):
    if epoch == 100:
        return [(key, "broad") for key in panels.small_ids]
    rows = [(key, "broad") for key in panels.broad_ids]
    rows.extend((pair[side], "magnitude") for pair in panels.magnitude_pairs for side in ("near", "far"))
    rows.extend((key, "joint") for key in panels.joint_ids)
    if epoch == 1000:
        rows.extend((pair[side], "reserved") for pair in panels.reserved_pairs for side in ("near", "far"))
    return rows


def assessment_tasks(panels, epoch, *, method, data=None, operational=False):
    """Describe every scheduled outcome before loading a predictor or inverse model."""
    if epoch not in (100, 500, 1000) or method not in METHODS:
        raise ValueError("Thermal assessment requires a declared review age and method")
    if method in _ADVANCED and epoch != 1000:
        raise ValueError("This assessment is scheduled for the terminal review")
    if operational:
        if method != "transport":
            raise ValueError("Operational timing requires a transport policy")
        rows = [(key, "broad") for key in panels.small_ids]
        if epoch == 1000:
            rows.extend((pair[side], "magnitude") for pair in panels.magnitude_pairs for side in ("near", "far"))
        return [AssessmentTask(panels.requests[key], family) for key, family in rows]
    if method == "member_read_intervention":
        return [AssessmentTask(panels.requests[key], "member_read_intervention") for key in panels.small_ids]
    if method in ("count_uniform", "count_empirical"):
        tasks = []
        for choice in panels.count_choices:
            for draw_index in range(4):
                public, quantile = choice.draw(draw_index, empirical=method == "count_empirical")
                tasks.append(
                    AssessmentTask(
                        public,
                        "count_choice",
                        draw_index,
                        count_choice={
                            "law": method,
                            "quantile": quantile,
                            "allowed_counts": choice.counts,
                            "fit_prior": choice.weights,
                            "lookup_available": panels.count_metadata[choice.request_id]["lookup_available"],
                        },
                    )
                )
        return tasks
    if method == "witness":
        if data is None:
            raise ValueError("Same-layout checks require the declared factual states")
        by_source = defaultdict(list)
        for key in panels.primary_ids:
            by_source[panels.metadata[key]["source_id"]].append(panels.requests[key])
        tasks = []
        for key in panels.small_ids:
            source = panels.metadata[key]["source_id"]
            tasks.append(
                AssessmentTask(
                    panels.requests[key], "held_witness", source_id=source, witness_requests=tuple(by_source[source])
                )
            )
        fit_examples = {}
        for record in data.fit_requests["broad"]:
            for case_id in record.case_ids:
                fit_examples.setdefault(case_id, record.request)
        for state in data.diagnostic_states:
            # Geometry and field error use the fixed diagnostic state. Record one compatible
            # demand when available without adding another read at the same layout.
            compatible = fit_examples.get(state.case_id, ThermalLocalRequest(state.count, state.re, ()))
            public = AssessmentRequest(f"fit_diagnostic_{state.case_id}", compatible, (20261224, 0))
            tasks.append(
                AssessmentTask(
                    public,
                    "fit_diagnostic",
                    source_id=state.case_id,
                    witness_requests=(public,) if compatible.terms else (),
                )
            )
        return tasks

    rows = []
    for key, family in _fixed_panel(panels, epoch):
        if method == "historical_direct" and family == "joint":
            continue
        draws = 1
        if epoch == 1000:
            if method in ("matched_direct", "legal_protected"):
                draws = 20 if key in panels.small_ids else 5
            if method in ("transport", "bounded_search") and key in panels.small_ids:
                draws = 4
        rows.extend(AssessmentTask(panels.requests[key], family, draw) for draw in range(draws))
    if epoch == 1000 and method == "transport":
        rows.extend(
            AssessmentTask(single, "joint_single", related_request_id=key)
            for key in panels.joint_ids
            for single in panels.joint_counterparts(key)
        )
        rows.extend(AssessmentTask(panels.requests[key], "raw_repair") for key in panels.small_ids)
        rows.extend(
            AssessmentTask(panels.requests[key], "local_recovery", source_id=panels.metadata[key]["source_id"])
            for key in panels.small_ids
        )
        occupied = {
            task.public.request_id for task in rows if task.family in ("broad", "magnitude", "joint", "reserved")
        }
        examples = dict.fromkeys(
            [pair[side] for pair in panels.demonstrations["examples"] for side in ("low", "high")]
            + [key for curve in panels.demonstrations["curves"] for key in curve["keys"]]
        )
        rows.extend(AssessmentTask(panels.requests[key], "demonstration") for key in examples if key not in occupied)
    return rows


def max_dense_calls(tasks, method, *, operational=False):
    per_task = 0 if method == "factual_lookup" else 1
    if method in _POLICY or method == "bounded_search":
        per_task = 5
    if method == "member_read_intervention":
        per_task = 9
    if operational:
        per_task = 2
    return len(tasks) * per_task


def _failed_measurement(failure):
    return {
        "success": False,
        "measurable": False,
        "worst_normalized_miss": None,
        "cost": 4.0,
        "terms": [],
        "failure": failure,
    }


def _read_record(receipt):
    return {name: receipt[name] for name in ("teacher", "missing_support", "work", "timing_seconds") if name in receipt}


def _native_calls(read):
    return int(read.get("work", {}).get("native_field_calls", 0))


class _ObservedDenseReads:
    """Keep receipts alongside the realized fields passed to the existing rollout."""

    def __init__(self, reader):
        self.reader = reader
        self.receipts = []

    def read_dense(self, *args, **kwargs):
        observation, receipt, _ = self.reader.read_dense(*args, **kwargs)
        self.receipts.append(_read_record(receipt))
        if observation is None:
            shape = (len(self.reader.compiler.positions), len(FIELD_CHANNELS))
            count = len(args[0])
            observation = SimpleNamespace(
                fields=np.zeros(shape),
                valid=np.zeros(shape, dtype=bool),
                shares=np.zeros((shape[0], count)),
                module_mass=np.zeros(shape[0]),
                environment_mass=np.zeros(shape[0]),
            )
        return observation, receipt, None


class ThermalAssessment:
    """A reusable worker with one method, one reader and at most one loaded inverse model."""

    def __init__(
        self,
        data,
        reader,
        method,
        *,
        configuration=None,
        model=None,
        encoder=None,
        direct=None,
        historical=None,
        operational=False,
        include_observations=False,
    ):
        self.data = data
        self.reader = reader
        self.method = method
        self.configuration = configuration or _DISPLAY_NAMES.get(method, method)
        self.model = model
        self.encoder = encoder or ThermalObservations(data.compiler, data.normalization)
        self.direct = direct
        self.historical = {} if historical is None else historical
        self.operational = operational
        self.include_observations = include_observations

    def _score(self, request, members, member_ids, *, organization=False):
        if members is None:
            return _failed_measurement("source_or_generation_failed"), None
        _, failures = thermal_geometry(members, request.count)
        if failures:
            return dict(_failed_measurement("structural_geometry"), geometry_failures=failures), None
        obs, receipt, dense = self.reader.read_dense(
            members,
            request.re,
            requests=(request,),
            member_ids=member_ids,
            organization=organization,
        )
        if obs is None:
            measurement = _failed_measurement("required_support_unavailable")
        elif request.terms:
            measurement = self.encoder.measure(request, obs).to_record()
        else:
            measurement = {"success": False, "measurable": False, "terms": [], "worst_normalized_miss": None}
        return dict(measurement, read=_read_record(receipt)), (obs, dense)

    def _single(self, request, members, member_ids, failure=None):
        measurement, _ = self._score(request, members, member_ids)
        return {
            "terminal_members": None if members is None else _numbers(members),
            "member_ids": list(member_ids),
            "success": measurement["success"],
            "measurement": measurement,
            "calls": _native_calls(measurement.get("read", {})),
            "failure": failure or measurement.get("failure"),
        }

    def _held_input(self, task, seeds, request):
        state = self.data.dev_by_id[task.source_id]
        movement, reverse = held_neighbor(self.encoder.compiler, state, request, (seeds[3], 7))
        return state, movement, reverse

    def _trajectory(self, task, seeds, *, trace=False):
        request = task.public.request
        inputs, extra = {}, {}
        if task.family == "raw_repair":
            inputs["independent"] = True
        if task.family == "local_recovery":
            state, movement, reverse = self._held_input(task, seeds, request)
            extra.update(
                held_source_id=state.case_id,
                held_source_members=_numbers(state.members),
                held_corruption=movement.to_record(),
                held_reverse_projection=reverse.to_record() if reverse is not None else None,
            )
            if movement.members is None:
                return None, [], dict(extra, failure=movement.failure)
            inputs.update(raw_members=movement.members, member_ids=state.member_ids)
        path = attempt(self.encoder.compiler, self.model.spec, request, seeds, **inputs)
        reader = _ObservedDenseReads(self.reader)
        try:
            sample(
                self.model,
                self.encoder,
                reader,
                [path],
                self.configuration,
                dense=True,
                trace=trace,
                operational=self.operational,
            )
        except FloatingPointError:
            path.failure = "nonfinite_policy_action"
        return path, reader.receipts, extra

    def _transport(self, task, seeds):
        path, reads, extra = self._trajectory(task, seeds)
        if path is None:
            return dict(
                extra,
                terminal_members=None,
                member_ids=[],
                success=False,
                measurement=_failed_measurement(extra["failure"]),
                calls=0,
            )
        record = trajectory_record(path, observations=self.include_observations or task.family == "demonstration")
        for state, read in zip(record["states"], reads, strict=True):
            state["read"] = read
        last = path.states[-1] if path.states and path.failure is None else None
        passing = next((state.stage for state in path.states if state.measured.success), None)
        observable = next(
            (
                state.stage
                for state in path.states
                if state.measured.success and (self.configuration != INITIAL or state.stage in (0, len(path.noise)))
            ),
            None,
        )
        if task.family == "raw_repair":
            raw = path.start
            reused = not raw.raw_failures and raw.raw_members is not None and bool(path.states)
            extra["unrestored"] = {
                "geometry_failures": raw.raw_failures,
                "geometry_margins": raw.raw_margins,
                "calls": 0,
                "measurement": path.states[0].measured.to_record() if reused else None,
                "reused_start_read": reused,
            }
        return dict(
            extra,
            terminal_members=_numbers(last.members) if last is not None else None,
            member_ids=list(path.geometry.member_ids),
            measurement=last.measured.to_record() if last is not None else _failed_measurement(path.failure),
            success=path.passed,
            initial_pass=path.initial_pass,
            first_passing_stage=passing,
            first_observable_passing_stage=observable,
            failure=path.failure,
            calls=sum(_native_calls(read) for read in reads),
            scoring_attempts=len(reads),
            trajectory=record,
        )

    def _control(self, task, seeds):
        request = task.public.request
        geometry = TransportGeometry.from_request(self.encoder.compiler, request)
        if self.method == "legal_raw":
            started = perf_counter()
            try:
                members, trials = sample_legal_base(request.count, np.random.default_rng(seeds[0]))
            except BaseSamplingError as error:
                return dict(
                    self._single(request, None, geometry.member_ids, "base_exhausted"),
                    base_trials=vars(error.trials),
                    sampling_seconds=perf_counter() - started,
                )
            sampling_seconds = perf_counter() - started
            return dict(
                self._single(request, members, geometry.member_ids),
                base_trials=vars(trials),
                sampling_seconds=sampling_seconds,
            )
        start = geometry.start(np.random.default_rng(seeds[0]))
        if self.method == "bounded_search":

            def score(members):
                return self._score(request, members, geometry.member_ids)[0]

            result = bounded_search(geometry, start, np.random.default_rng((seeds[3], 13)), score)
            selected = result["score"] or _failed_measurement(result["failure"])
            return {
                "terminal_members": result["members"],
                "member_ids": list(geometry.member_ids),
                "success": selected["success"],
                "measurement": selected,
                "failure": result["failure"],
                "calls": sum(_native_calls((trial["score"] or {}).get("read", {})) for trial in result["trials"]),
                "scoring_attempts": result["score_calls"],
                "search": result,
            }
        if self.method == "matched_direct":
            result = self.direct.draw(request, geometry, start, np.random.default_rng((seeds[3], 29)))
            return dict(self._single(request, result["members"], geometry.member_ids, result["failure"]), direct=result)
        return dict(self._single(request, start.members, geometry.member_ids, start.failure), start=start.to_record())

    def _historical(self, task):
        record = self.historical.get(task.public.request_id)
        request = task.public.request
        ids = TransportGeometry.from_request(self.encoder.compiler, request).member_ids
        if record is None:
            return self._single(request, None, ids, "historical_record_unavailable")
        if self.encoder.compiler.parse(record["request"]) != request:
            raise ValueError("The stored direct design describes a different public request")
        members = record.get("members") if record["status"] == "recorded" else None
        return dict(
            self._single(
                request, members, ids, record.get("failure") or ("historical_failure" if members is None else None)
            ),
            historical_base=record.get("base"),
            historical_draw_index=record["draw_index"],
            historical_seed_entropy=record["seed_entropy"],
            historical_generation_seconds=record.get("generation_seconds"),
        )

    def _factual_lookup(self, task):
        request = task.public.request
        answers = self.data.fit_answers(request)
        if not answers:
            return dict(self._single(request, None, (), "measured_lookup_abstained"), lookup_available=False)
        chosen = answers[0]
        measurement = self.encoder.measure(request, SimpleNamespace(fields=chosen.fields, valid=chosen.valid))
        return {
            "success": measurement.success,
            "measurement": measurement.to_record(),
            "failure": None,
            "calls": 0,
            "terminal_members": _numbers(chosen.members),
            "member_ids": _numbers(chosen.member_ids),
            "lookup_available": True,
            "fit_case_id": chosen.case_id,
            "fit_geometry_groups": len({state.group for state in answers}),
        }

    def _witness(self, task):
        request = task.public.request
        source = self.data.dev_by_id if task.family == "held_witness" else self.data.fit_by_id
        witness = source[task.source_id]
        # Observe the same measured layout even if the mandatory sensor check would abstain.
        observation, receipt, _ = self.reader.read_dense(
            witness.members,
            request.re,
            member_ids=witness.member_ids,
            organization=False,
        )
        result = {
            "terminal_members": _numbers(witness.members),
            "member_ids": _numbers(witness.member_ids),
            "calls": _native_calls(receipt),
            "measurement": None,
            "factual_measurement": None,
            "failure": None,
            "success": False,
            "witness_source_id": witness.case_id,
            "witness_group": witness.group,
            "read": _read_record(receipt),
            "native_fields": np.where(observation.valid, observation.fields, None).tolist(),
            "native_valid": observation.valid.tolist(),
            "factual_fields": np.where(witness.valid, witness.fields, None).tolist(),
            "factual_valid": witness.valid.tolist(),
        }
        checks = []
        for public in task.witness_requests:
            realized = self.encoder.measure(public.request, observation)
            factual = self.encoder.measure(public.request, SimpleNamespace(fields=witness.fields, valid=witness.valid))
            check = {
                "request_id": public.request_id,
                "request": public.request.to_record(),
                "measurement": realized.to_record(),
                "factual_measurement": factual.to_record(),
                "pass_flip": realized.success != factual.success,
                "term_pass_flips": [
                    actual["met"] != original["met"]
                    for actual, original in zip(realized.terms, factual.terms, strict=True)
                ],
            }
            checks.append(check)
            if public.request_id == task.public.request_id:
                result.update(
                    success=realized.success,
                    measurement=check["measurement"],
                    factual_measurement=check["factual_measurement"],
                    pass_flip=check["pass_flip"],
                )
        result["request_checks"] = checks
        result["physical_errors"] = _errors(observation.fields, witness.fields, observation.valid & witness.valid)
        return result

    def _intervene(self, task, seeds):
        path, reads, _ = self._trajectory(task, seeds, trace=True)
        states = {state.stage: (state, receipt) for state, receipt in zip(path.states, reads, strict=True)}
        count = path.request.count
        supports = [
            {
                "term": term,
                "query": self.encoder.compiler.query_ids[index],
                "field": FIELD_CHANNELS[channel],
                "sign": 1 if role == 0 else -1,
            }
            for term, (channel, indices, _) in enumerate(self.encoder.rows(path.request))
            for role, index in enumerate(indices)
        ]

        def exchange_record(layers):
            return [
                {key: _numbers(layer[key]) for key in ("gate", "routes", "service", "signed_messages")}
                for layer in layers
            ]

        costs = sum(_native_calls(read) for read in reads)
        stages = []
        for stage in (0, 2):
            if stage not in states or stage >= len(path.actions):
                stages.append({"stage": stage, "failure": path.failure or "missing_intervention_state"})
                continue
            state, receipt = states[stage]
            old_action = path.actions[stage]
            after, after_read = states.get(stage + 1, (None, None))
            previous = np.zeros_like(state.members) if stage == 0 else path.actions[stage - 1].move.accepted_increment
            visible = VisibleState(
                path.request, state.members, state.observation, state.measured, previous, path.geometry.free, 0
            )
            variants = [
                {
                    "arm": "aligned",
                    "action_mean": _numbers(old_action.mean),
                    "action_sample": _numbers(old_action.sample),
                    "move": old_action.move.to_record(),
                    "exchanges": exchange_record(old_action.exchange),
                    "measurement": after.measured.to_record()
                    if after is not None
                    else _failed_measurement(path.failure),
                    "members": _numbers(old_action.move.members) if old_action.move.members is not None else None,
                    "read": after_read,
                    "reused_read": after is not None,
                    "calls": 0,
                }
            ]
            for arm in ("masked", "permuted"):
                began = perf_counter()
                try:
                    commands, _, layers = sample_actions(
                        self.model,
                        self.encoder,
                        [visible],
                        [path.mode],
                        [path.noise[stage]],
                        stage,
                        self.configuration,
                        intervention=arm,
                        trace=True,
                    )
                except FloatingPointError:
                    variants.append(
                        {
                            "arm": arm,
                            "failure": "nonfinite_policy_action",
                            "members": None,
                            "move": None,
                            "measurement": _failed_measurement("nonfinite_policy_action"),
                            "calls": 0,
                            "elapsed_seconds": perf_counter() - began,
                        }
                    )
                    continue
                mean, value, fractions = commands[:, 0, :count]
                proposal = state.members + fractions * (self.model.spec.ranges[stage] * MEMBER_RANGE)
                move = path.geometry.move(state.members, proposal, step_fraction=self.model.spec.ranges[stage])
                destination, used_read = None, None
                if move.members is not None:
                    if np.array_equal(move.members, state.members):
                        destination, used_read = state, receipt
                    elif after is not None and np.array_equal(move.members, after.members):
                        destination, used_read = after, after_read
                if destination is not None:
                    result = {
                        "measurement": destination.measured.to_record(),
                        "members": _numbers(destination.members),
                        "read": used_read,
                        "reused_read": True,
                        "calls": 0,
                    }
                else:
                    score = self._single(path.request, move.members, path.geometry.member_ids, move.failure)
                    result = {
                        "measurement": score["measurement"],
                        "members": score["terminal_members"],
                        "read": score["measurement"].get("read"),
                        "reused_read": False,
                        "calls": score["calls"],
                    }
                costs += result["calls"]
                variants.append(
                    dict(
                        result,
                        arm=arm,
                        action_mean=_numbers(mean),
                        action_sample=_numbers(value),
                        move=move.to_record(),
                        elapsed_seconds=perf_counter() - began,
                        exchanges=exchange_record(
                            [{key: tensor[0].cpu().numpy() for key, tensor in layer.items()} for layer in layers]
                        ),
                    )
                )
            stages.append(
                {
                    "stage": stage,
                    "source_members": _numbers(state.members),
                    "source_measurement": state.measured.to_record(),
                    "fields": np.where(state.observation.valid, state.observation.fields, None).tolist(),
                    "valid": state.observation.valid.tolist(),
                    "module_mass": _numbers(state.observation.module_mass),
                    "environment_mass": _numbers(state.observation.environment_mass),
                    "shares": _numbers(state.observation.shares),
                    "source_read": receipt,
                    "previous": _numbers(previous),
                    "mode": _numbers(path.mode),
                    "noise": _numbers(path.noise[stage]),
                    "support_rows": supports,
                    "variants": variants,
                }
            )
        aligned = trajectory_record(path)
        for state, read in zip(aligned["states"], reads, strict=True):
            state["read"] = read
        return {
            "terminal_members": _numbers(path.members) if path.failure is None else None,
            "member_ids": list(path.geometry.member_ids),
            "success": path.passed,
            "failure": path.failure,
            "calls": costs,
            "measurement": path.states[-1].measured.to_record()
            if path.failure is None
            else _failed_measurement(path.failure),
            "aligned_path": aligned,
            "interventions": stages,
        }

    @torch.inference_mode()
    def execute(self, task, epoch):
        wall, cpu = perf_counter(), process_time()
        seeds = task.public.stream_seeds(task.draw)
        if self.method == "member_read_intervention":
            result = self._intervene(task, seeds)
        elif self.method in _POLICY:
            result = self._transport(task, seeds)
        elif self.method == "historical_direct":
            result = self._historical(task)
        elif self.method == "factual_lookup":
            result = self._factual_lookup(task)
        elif self.method == "witness":
            result = self._witness(task)
        else:
            result = self._control(task, seeds)
        return dict(
            result,
            family=task.family,
            request_id=task.public.request_id,
            request=task.public.request.to_record(),
            draw=task.draw,
            related_request_id=task.related_request_id,
            count_choice=task.count_choice,
            seed_entropy=task.public.seed_for(task.draw),
            method=self.method,
            configuration=self.configuration,
            epoch=epoch,
            reader="dense_native_full",
            operational=self.operational,
            elapsed_seconds=perf_counter() - wall,
            cpu_seconds=process_time() - cpu,
        )


def _historical_draws(round3_root, configuration):
    location = Path(round3_root) / "assessment" / "epoch_1000" / configuration / "draws.jsonl"
    return {
        row["request_id"]: row
        for row in read_records(location)
        if row["variant"] == "protected" and row["draw_index"] == 0
    }


def _write_rows(output, rows):
    path = output.with_suffix(output.suffix + ".tmp")
    opener = gzip.open if output.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False))
            stream.write("\n")
    path.replace(output)


def run_assessment(
    round1_root,
    round2_support_root,
    round3_root,
    teacher,
    output,
    *,
    method,
    epoch,
    checkpoint=None,
    historical_configuration=None,
    device="cpu",
    shard_index=0,
    shards=1,
    operational=False,
    include_observations=False,
):
    """Stream one independent shard into its own atomic result and process receipt."""
    if not 0 <= shard_index < shards:
        raise ValueError("Assessment shard index must be zero-based and smaller than the shard count")
    if method not in METHODS or epoch not in (100, 500, 1000):
        raise ValueError("Thermal assessment requires a declared review age and method")
    needs_checkpoint = method in (*_POLICY, "matched_direct")
    if needs_checkpoint != (checkpoint is not None):
        raise ValueError("Only policy and matched direct assessment require an inverse checkpoint")
    if method == "historical_direct" and historical_configuration not in DIRECT_CONFIGURATIONS:
        raise ValueError("Select one frozen historical direct record lineage")
    if operational and method != "transport":
        raise ValueError("Operational timing is available only for the initial-field policy")
    started, cpu = perf_counter(), process_time()
    output = Path(output)
    receipt_path = output.with_suffix(".receipt.json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError(f"Assessment already has a result or receipt at {output}")
    data = TransportData(round1_root, round2_support_root, round3_root)
    panels = prepare_panels(data)
    tasks = assessment_tasks(panels, epoch, method=method, data=data, operational=operational)
    local = [task for task in tasks if task.shard(shards) == shard_index]
    compile_seconds = perf_counter() - started
    model = encoder = configuration = direct = historical = reader = None
    if method in _POLICY:
        model, encoder, configuration = restore_policy(checkpoint, round1_root, device, expected_epoch=epoch)
        if method == "member_read_intervention" and configuration != MEMBER:
            raise ValueError("The same-state read intervention requires the refreshed member policy")
        if operational and configuration != INITIAL:
            raise ValueError("Only the initial-field policy can skip intermediate evaluations")
    elif method == "matched_direct":
        direct = load_direct_control(round1_root, checkpoint, device=device)
        configuration = direct.configuration
    elif method == "historical_direct":
        historical = _historical_draws(round3_root, historical_configuration)
        configuration = historical_configuration
    if local and method != "factual_lookup":
        reader = TransportReader(round1_root, teacher, device=device)
        _ = reader.model
    loaded = perf_counter()
    worker = ThermalAssessment(
        data,
        reader,
        method,
        configuration=configuration,
        model=model,
        encoder=encoder,
        direct=direct,
        historical=historical,
        operational=operational,
        include_observations=include_observations,
    )
    outcomes = {"rows": 0, "successes": 0, "failed": 0, "calls": 0}

    def rows():
        for task in local:
            result = worker.execute(task, epoch)
            outcomes["rows"] += 1
            outcomes["successes"] += int(result["success"])
            outcomes["failed"] += int(result["failure"] is not None)
            outcomes["calls"] += result["calls"] + result.get("unrestored", {}).get("calls", 0)
            yield result

    output.parent.mkdir(parents=True, exist_ok=True)
    _write_rows(output, rows())
    accelerator = torch.cuda.get_device_properties(device) if torch.device(device).type == "cuda" else None
    receipt = dict(
        outcomes,
        method=method,
        configuration=worker.configuration,
        epoch=epoch,
        device=str(device),
        runtime_host=gethostname(),
        device_name=accelerator.name if accelerator else processor() or machine(),
        device_uuid=str(accelerator.uuid) if accelerator and getattr(accelerator, "uuid", None) else None,
        cpu_threads=torch.get_num_threads(),
        teacher=reader.identity if reader is not None else None,
        checkpoint=str(Path(checkpoint).resolve()) if checkpoint is not None else None,
        inverse_weights="raw" if checkpoint is not None or method == "historical_direct" else None,
        inverse_epoch=1000
        if method in ("matched_direct", "historical_direct")
        else epoch
        if model is not None
        else None,
        shard_index=shard_index,
        shards=shards,
        total_scheduled=len(tasks),
        shard_scheduled=len(local),
        total_max_dense_calls=max_dense_calls(tasks, method, operational=operational),
        shard_max_dense_calls=max_dense_calls(local, method, operational=operational),
        compile_seconds=compile_seconds,
        model_loading_seconds=loaded - started - compile_seconds,
        execution_seconds=perf_counter() - loaded,
        elapsed_seconds=perf_counter() - started,
        cpu_seconds=process_time() - cpu,
        max_rss_bytes=getrusage(RUSAGE_SELF).ru_maxrss * 1024,
        gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if accelerator else None,
        operational=operational,
    )
    atomic_write_json(receipt_path, receipt)
    return receipt
