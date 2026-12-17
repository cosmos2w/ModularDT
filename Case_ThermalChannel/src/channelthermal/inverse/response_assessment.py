"""Matched, restartable native assessment. Each on-line strategy pays for its own observations."""

import gzip
import json
import os
import resource
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .response_inference import Sensed, direct_attempt, repair_service, response_draw, start_response
from .response_motion import QUERY_VARIANTS
from .transport_geometry import TransportGeometry
from .transport_reader import TransportObservation

BALANCED = "Balanced_Field_Assembly"


def assessment_keys(panels, *, reserved=False):
    if reserved:
        return [(panels.requests[p[side]], "reserved", None) for p in panels.reserved_pairs for side in ("near", "far")]
    keys = [(panels.requests[p[side]], "magnitude", None) for p in panels.magnitude_pairs for side in ("near", "far")]
    keys.extend((panels.requests[key], "broad", None) for key in panels.broad_ids)
    for key in panels.joint_ids:
        keys.append((panels.requests[key], "joint", None))
        keys.extend((item, "counterpart", key) for item in panels.joint_counterparts(key))
    return keys


def _write_bundle(path, rows):
    """A completed trajectory and its shared prefix, when present, are one recoverable unit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=2) as stream:
        json.dump(rows, stream, separators=(",", ":"), allow_nan=False)
    os.replace(temporary, path)


def read_bundle(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _saved_root(model, geometry, primary):
    """Recover the actual paid observation for a shared source after an interrupted schedule."""
    start = primary["start"]
    source = SimpleNamespace(failure=start["failure"], to_record=lambda: start)
    if not primary["states"]:
        return source, None
    item = primary["states"][0]
    if item["measurement"] is None:
        return source, Sensed(None, None, item)
    compiler = model.observations.compiler
    valid = np.asarray(item["valid"], bool)
    obs = TransportObservation(
        np.asarray(item["fields"], float),
        valid,
        valid.any(-1),
        valid.any(-1),
        np.asarray(item["members"]),
        geometry.member_ids,
        compiler.query_ids,
        compiler.cell_indices,
        compiler.positions,
        model.normalization["teacher"],
        item["read_seconds"],
        {"native_field_calls": item["calls"]},
    )
    if model.capture:
        obs = replace(
            obs,
            shares=np.asarray(item["shares"]),
            module_mass=np.asarray(item["module_mass"]),
            environment_mass=np.asarray(item["environment_mass"]),
            organization_available=np.asarray(item["available"], bool),
        )
    return source, Sensed(obs, model.observations.measure(geometry.request, obs), item)


def _prefix(full, count):
    if len(full["actions"]) <= count:
        return dict(full, decisions=count)
    states = full["states"][: count + 1]
    current = states[-1]
    return dict(
        full,
        states=states,
        actions=full["actions"][:count],
        calls=sum(x["calls"] for x in states),
        terminal_members=current["members"],
        measurement=current["measurement"],
        failure=None,
        success=current["measurement"]["success"],
        seconds=current["seconds"],
        decisions=count,
    )


class Assessment:
    def __init__(self, reader, direct, models, covariance, output):
        self.reader = reader
        self.direct = direct
        self.models = models
        self.covariance = covariance
        self.output = Path(output)
        self.observations = models[0].observations
        self.counts = {"trajectories": 0, "calls": 0, "seconds": 0.0, "recovered": 0}

    def run_key(self, item, family, related, small, index, *, technical=False):
        def path_for(name, seed, method, draw):
            return (
                self.output
                / f"{name}_seed_{seed}"
                / f"{family}_{item.request_id}_{related or 'single'}_{method}_{draw}.json.gz"
            )

        def emit(path, name, seed, records):
            rows = []
            for method, draw, record, calls, seconds in records:
                row = dict(
                    record,
                    request_id=item.request_id,
                    seed_entropy=list(item.seed_for(0 if method in ("fixed_mode", "second_path") else draw)),
                    mode_seed=int(item.stream_seeds(draw)[1]),
                    family=family,
                    related_request_id=related,
                    draw=draw,
                    treatment=name,
                    seed=seed,
                    method=method,
                    executed_calls=calls,
                    executed_seconds=seconds,
                    standalone_timing=True,
                )
                rows.append(row)
            _write_bundle(path, rows)
            self.counts["trajectories"] += 1
            self.counts["calls"] += sum(row["executed_calls"] for row in rows)
            self.counts["seconds"] += sum(row["executed_seconds"] for row in rows)

        def done(path):
            if path.is_file():
                self.counts["recovered"] += 1
                return True
            return False

        def control():
            attempts = 20 if small else 9 if family == "magnitude" else 5
            for draw in range(5 if technical else attempts):
                path = path_for(BALANCED, 0, "independent", draw)
                if not done(path):
                    _, _, row = direct_attempt(self.direct, self.reader, self.observations, item, draw)
                    emit(path, BALANCED, 0, [("independent", draw, row, row["calls"], row["seconds"])])

        def candidate(model):
            name, seed = model.network.treatment, model.seed
            extended = seed == 0 and name != "Read_Mass_Response" and family == "magnitude"
            variant = seed == 0 and name != "Read_Mass_Response"
            roots = {}
            for draw in range(4 if small else 1):
                method = "counterpart" if related else "primary"
                path = path_for(name, seed, method, draw)
                if done(path):
                    continue
                began = perf_counter()
                geometry = TransportGeometry.from_request(model.observations.compiler, item.request)
                seeds = item.stream_seeds(draw)
                root = start_response(model, self.reader, geometry, seeds[0])
                elapsed = perf_counter() - began
                roots[draw] = (geometry, root, elapsed)
                full = response_draw(
                    model,
                    self.reader,
                    geometry,
                    seeds,
                    decisions=8 if extended else 4,
                    root=root,
                    initial_seconds=elapsed,
                )
                full.update(root_seconds=elapsed)
                primary = _prefix(full, 4)
                bundle = [(method, draw, primary, primary["calls"], primary["seconds"])]
                if extended:
                    bundle.append(
                        ("extended", draw, full, full["calls"] - primary["calls"], full["seconds"] - primary["seconds"])
                    )
                emit(path, name, seed, bundle)
            if not variant or not (small or extended):
                return
            if 0 in roots:
                geometry, root, elapsed = roots[0]
            else:
                primary = read_bundle(path_for(name, seed, "primary", 0))[0]
                geometry = TransportGeometry.from_request(model.observations.compiler, item.request)
                root = _saved_root(model, geometry, primary)
                elapsed = primary["root_seconds"]
            shared = [("second_path", 1)] if extended else [("fixed_mode", i) for i in (1, 2, 3)] + [("zero_mode", 0)]
            for method, draw in shared:
                path = path_for(name, seed, method, draw)
                if done(path):
                    continue
                seeds = item.stream_seeds(draw)
                row = response_draw(
                    model,
                    self.reader,
                    geometry,
                    seeds,
                    root=root,
                    initial_seconds=elapsed,
                    zero_mode=method == "zero_mode",
                )
                row.update(root_seconds=elapsed)
                calls = row["calls"] - (root[1].record["calls"] if root[1] else 0)
                emit(path, name, seed, [(method, draw, row, calls, row["seconds"] - elapsed)])
            if not extended:
                return
            for method in (*QUERY_VARIANTS[1:], "repair"):
                path = path_for(name, seed, method, 0)
                if done(path):
                    continue
                if method == "repair":
                    row = repair_service(self.direct, model, self.reader, item)
                else:
                    began = perf_counter()
                    geometry = TransportGeometry.from_request(model.observations.compiler, item.request)
                    seeds = item.stream_seeds(0)
                    row = response_draw(
                        model,
                        self.reader,
                        geometry,
                        seeds,
                        variant=method,
                        covariance=self.covariance,
                        initial_seconds=perf_counter() - began,
                    )
                emit(path, name, seed, [(method, 0, row, row["calls"], row["seconds"])])

        methods = [model for model in self.models if model.seed == 0 or family == "magnitude"]
        if family != "counterpart" and any(model.seed == 0 for model in self.models):
            methods.append(None)
        for idx in np.random.default_rng([20261220, index]).permutation(len(methods)):
            current = methods[idx]
            if current is None:
                control()
            else:
                candidate(current)

    def finite_key(self, item, index):
        (proposal,) = [model for model in self.models if not model.network.quadratic and not model.capture]
        if len(self.models) != 4 or any(model.seed != 0 for model in self.models):
            raise ValueError("Expected four matched seed-zero response scorers")
        motions = None
        for slot in np.random.default_rng([20261220, index]).permutation(len(self.models)):
            model = self.models[slot]
            name = ("Finite_Motion_" if model.network.quadratic else "Linear_") + model.network.treatment
            path = self.output / name / f"{item.request_id}.json.gz"
            if path.exists():
                (row,) = read_bundle(path)
                self.counts["recovered"] += 1
            else:
                began = perf_counter()
                geometry = TransportGeometry.from_request(model.observations.compiler, item.request)
                seeds = item.stream_seeds(0)
                row = response_draw(
                    model,
                    self.reader,
                    geometry,
                    seeds,
                    decisions=1,
                    proposal_model=proposal,
                    initial_seconds=perf_counter() - began,
                )
                row.update(treatment=name, request_id=item.request_id)
                _write_bundle(path, [row])
                self.counts["trajectories"] += 1
                self.counts["seconds"] += row["seconds"]
                self.counts["calls"] += row["calls"]
            offered = [row["start"]["members"], [decision["audit"].get("motions") for decision in row["actions"]]]
            if motions is not None and offered != motions:
                raise ArithmeticError("The matched scorers received different physical options")
            motions = offered

    def run(self, panels, *, shard, shards, reserved=False, technical=False, finite=False):
        if not 0 <= shard < shards:
            raise ValueError("Invalid response assessment shard")
        started = perf_counter()
        keys = assessment_keys(panels, reserved=reserved)
        if finite:
            keys = [entry for entry in keys if entry[1] == "magnitude"]
        if technical:
            # The recorded first four independent draws missed this key, exercising a paid repair.
            keys = [entry for entry in keys if entry[0].request_id in ("amplitude_004_near", "amplitude_004_far")]
        # Warm every response model and the direct service on one public state. No future values are reused.
        public = keys[0][0]
        geometry = TransportGeometry.from_request(self.observations.compiler, public.request)
        seeds = public.stream_seeds(0)
        start = geometry.start(np.random.default_rng(seeds[0]))
        from .response_inference import observe
        from .response_motion import response_step

        warm = observe(self.reader, self.observations, geometry, start.members, True)
        for model in self.models:
            coeff = model.predict(warm.observation, public.request.re, geometry.free)
            response_step(
                geometry, start.members, model.observations, warm.observation.fields, warm.observation.valid, coeff[0]
            )
        _, _, direct = direct_attempt(self.direct, self.reader, self.observations, public, 0)
        warm_calls = warm.record["calls"] + direct["calls"]
        warm_seconds = perf_counter() - started
        selected = list(range(shard, len(keys), shards))
        for i, index in enumerate(selected):
            public, family, related = keys[index]
            if finite:
                self.finite_key(public, index)
                continue
            self.run_key(
                public,
                family,
                related,
                public.request_id in panels.small_ids and family == "broad",
                index,
                technical=technical,
            )
            print(f"{i + 1}/{len(selected)} {public.request_id} {self.counts}", flush=True)
        result = dict(
            **self.counts,
            elapsed=perf_counter() - started,
            warm_seconds=warm_seconds,
            warm_calls=warm_calls,
            shard=shard,
            shards=shards,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            device=str(self.reader.device),
            threads=torch.get_num_threads(),
            teacher=self.reader.identity,
        )
        return result
