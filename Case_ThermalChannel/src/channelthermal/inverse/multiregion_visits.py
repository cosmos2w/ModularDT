"""Collect a shared training-only Physical Mass path and its wider probes."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

from .multiregion_bank import SCHEMA, SEED, _motion_stats, _position_directions, _rng, _valid_public_sites
from .multiregion_geometry import geometry_for_state, move, relocation_directions, segment_clearance
from .multiregion_operations import CELLS, XY
from .multiregion_reader import MultiregionReader
from .redesign_bank_plan import input_key, read_json
from .redesign_service import ServiceConfiguration, ServiceRequest, run_services
from .redesign_service_policy import decide, prepare_forecast
from .redesign_service_reading import PaidRead, ReadTicket, _failed_read
from .redesign_train import load_redesign_predictor
from .response_model import load_response
from .rollout_service_assessment import ReadQuotaReached
from .transport_geometry import MEMBER_RANGE, TransportGeometry

VISITED_POLICY = "Path_Physical_Mass"
VISIT_SCENES = 3500
_VISITED_CONFIG = ServiceConfiguration(
    read_limit=9, source_policy="feedback", supplier="response", scorer="response",
    forecast="model", return_policy="first_honf", radius_policy="parent", site_mode="plus_eight",
    early_stop=False, planning_margin=0.10,
)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def _save(path, value):
    temporary = path.with_name(f".{path.name}.tmp")
    stream = gzip.open(temporary, "wt", compresslevel=2) if path.suffix == ".gz" else temporary.open("w")
    with stream:
        json.dump(value, stream, default=_json_value, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    temporary.replace(path)


def _training_requests(plan, compiler):
    for root, role in plan["roles"].items():
        if role != "learning":
            continue
        state = plan["states"][root]
        if root in plan["terminal_ids"] or state["role"] != "learning" or state["split"] != "FIT":
            raise ValueError("Visited collection is restricted to the 265 unmonitored learning inputs")
        choices = plan["tasks_by_root"][root]
        side = ("near", "far", "joint")[_rng(root, "visited_request").integers(3 if "joint" in choices else 2)]
        request = compiler.parse(choices[side])
        if request.count != len(state["member_ids"]) or request.re != state["reynolds"]:
            raise ValueError(f"The legacy controls do not match {root}")
        geometry = TransportGeometry.from_request(
            compiler, request, member_ids=state["member_ids"], free=state["free"],
        )
        start = np.asarray(state["members"], dtype=np.float64)
        seeds = np.random.SeedSequence((SEED, int(root.rsplit("_", 1)[-1]), 701)).generate_state(4, dtype=np.uint64)
        yield ServiceRequest(geometry, tuple(map(int, seeds)), start, start, root, "learning")


def _public_observation(observation):
    columns = (
        "fields", "valid", "fluid", "native_support", "query_ids", "cell_indices", "positions",
        "shares", "module_mass", "environment_mass", "organization_available",
        "module_coefficients", "environment_coefficients",
    )
    return replace(observation, **{key: getattr(observation, key)[:32] for key in columns})


class _VisitedReader:
    """Give the legacy policy its original 32 entries and retain the same read at all R7 sites."""

    def __init__(self, native):
        self.native = native
        self.dispatches = []
        self.observations = {}

    def read_many(self, tickets):
        keys = [ticket.key for ticket in tickets]
        try:
            observations = self.native.read(
                keys, [t.members for t in tickets], [t.request.re for t in tickets], [t.member_ids for t in tickets],
            )
        except ReadQuotaReached:
            raise
        except (ValueError, RuntimeError, FloatingPointError) as error:
            return [_failed_read(error, 0.0) for _ in tickets]
        self.dispatches.append(dict(self.native.native.last_batch_work))
        results = []
        for ticket, observation in zip(tickets, observations, strict=True):
            public = _public_observation(observation)
            required = {support.name for term in ticket.request.terms for support in term.supports}
            missing = [name for name in sorted(required) if not public.native_support[public.query_ids.index(name)]]
            self.observations[ticket.key] = observation
            results.append(PaidRead(
                public, {
                    "work": public.work, "timing_seconds": public.timing_seconds, "missing_support": missing,
                }, "unavailable_required_support" if missing else None,
            ))
        return results

    def save_observations(self, path):
        keys = list(self.observations)
        if not keys:
            return
        rows = [self.observations[key] for key in keys]
        shares = np.zeros((len(rows), len(CELLS), 12), dtype=np.float32)
        for index, row in enumerate(rows):
            shares[index, :, :len(row.members)] = row.shares
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez(
                stream, keys=keys, fields=np.stack([row.fields for row in rows]),
                valid=np.stack([row.valid for row in rows]), shares=shares,
                mass=np.stack([np.stack((row.module_mass, row.environment_mass, row.organization_available), axis=-1)
                               for row in rows]),
            )
        temporary.replace(path)
        self.observations.clear()


def _wider_probes(items, traces, reader, parent, model, batch_size):
    """Branch from the first measured non-source. Retain failed geometry attempts."""
    offered = []
    for item, trace in zip(items, traces, strict=True):
        successful = [row for row in trace["states"] if row["calls"] == 1 and row["failure"] is None]
        trace["wider_probes"], trace["wider_attempts"] = [], []
        if not successful:
            continue
        root = item.request_id
        anchor = successful[min(1, len(successful) - 1)]
        geometry, base = item.geometry, np.asarray(anchor["members"], dtype=np.float64)
        rng = _rng(root, "visited_wider")
        segment = [value for _, _, value in _position_directions(base, rng)]
        static = relocation_directions(geometry, base, rng, attempts=8, position_cap=.20)
        for mode, pool in (("segment", segment), ("relocation", static)):
            eligible = []
            for raw in pool:
                raw = np.where(geometry.free, raw, 0)
                limit = np.abs(raw).max()
                if not limit:
                    continue
                command = raw * min(1, .20 / limit) if mode == "relocation" else raw * (.20 / limit)
                moved = move(geometry, base, command, position_cap=.20, power_cap=0, mode=mode,
                             preserve_subset=True)
                record = {"mode": mode, "anchor_read": anchor["read"], **moved.to_record()}
                trace["wider_attempts"].append(record)
                if moved.members is not None and not moved.zero:
                    record.update(_motion_stats(base, moved.members, moved.motion))
                    if record["position_rms"] > .08 + 1e-10:
                        eligible.append((record, moved.members))
            if not eligible:
                continue
            chosen, members = max(eligible, key=lambda pair: pair[0]["position_rms"])
            key = f"{root}/wide/{mode}"
            offered.append((item, trace, anchor["read"], chosen, ReadTicket(
                members, geometry.request, geometry.member_ids, key,
            )))
    continuation = []
    for offset in range(0, len(offered), batch_size):
        batch = offered[offset:offset + batch_size]
        reads = reader.read_many([row[-1] for row in batch])
        for (item, trace, anchor, chosen, ticket), paid in zip(batch, reads, strict=True):
            edge = dict(chosen, key=ticket.key, members=ticket.members, parent_read=anchor,
                        failure=paid.failure, calls=paid.receipt["work"]["native_field_calls"])
            trace["wider_probes"].append(edge)
            if paid.observation is None or paid.failure:
                continue
            state = prepare_forecast(model, parent, item.geometry, paid.observation,
                                     site_mode=_VISITED_CONFIG.site_mode)
            picked, action = decide(
                state, parent, _VISITED_CONFIG, source=item.expected_start, radius=.03,
                mode_seed=int(item.seeds[1]), depth=1, remaining_reads=1, continue_from_hold=True,
            )
            edge["next_decision"] = action
            if picked is not None and not picked.move.zero:
                continuation.append((item, trace, edge, ReadTicket(
                    picked.members, ticket.request, ticket.member_ids, f"{ticket.key}/continuation",
                )))
    for offset in range(0, len(continuation), batch_size):
        batch = continuation[offset:offset + batch_size]
        reads = reader.read_many([row[-1] for row in batch])
        for (item, trace, previous, ticket), paid in zip(batch, reads, strict=True):
            trace["wider_probes"].append({
                "kind": "recompute_local_after_wide", "mode": "tangent", "key": ticket.key,
                "parent_key": previous["key"], "members": ticket.members, "calls": paid.receipt["work"]["native_field_calls"],
                "failure": paid.failure, "decision": previous["next_decision"],
            })


def collect_visits(plan_path, output, ledger, *, device="cpu", batch_size=4, quota=VISIT_SCENES):
    """Collect new paths under the literal R6 policy and explicitly branched probes."""
    if not 1 <= quota <= VISIT_SCENES or batch_size < 1:
        raise ValueError("Visited collection allows at most 3,500 separate teacher scenes")
    plan = read_json(plan_path)
    if plan["schema"] != SCHEMA:
        raise ValueError("Expected a Round 7 bank plan")
    round6 = Path(plan["round6"])
    parent_checkpoint = Path(plan["round5"]) / "runs/ThermalChannel/Field_Response_seed_0/checkpoints/epoch_1000.pt"
    checkpoint = round6 / "runs/ThermalChannel/Physical_Mass_seed_0/checkpoints/epoch_1000.pt"
    parent = load_response(parent_checkpoint, plan["round1"], device, expected_epoch=1000)
    model = load_redesign_predictor(checkpoint, device, expected_epoch=1000)
    if model.configuration != "Physical_Mass" or model.seed != 0:
        raise ValueError("The shared frozen visit policy must be R6 Physical Mass seed 0")
    if parent.normalization["teacher"] != plan["teacher"] or model.normalization["teacher"] != plan["teacher"]:
        raise ValueError("The legacy controllers and Round 7 use different frozen teachers")
    items = list(_training_requests(plan, parent.observations.compiler))
    reader = _VisitedReader(MultiregionReader(
        plan["round1"], plan["teacher"]["checkpoint"], device=device, ledger=ledger, quota=quota, expected=plan["teacher"],
    ))
    output.mkdir(parents=True, exist_ok=True)
    launch = {
        "policy": VISITED_POLICY,
        "configuration": json.loads(json.dumps(vars(_VISITED_CONFIG))),
        "teacher": plan["teacher"], "checkpoint": str(checkpoint), "parent": str(parent_checkpoint),
        "bank_plan": str(Path(plan_path).resolve()), "ledger": str(Path(ledger).resolve()),
        "roots": [item.request_id for item in items], "batch_size": batch_size, "quota": quota,
    }
    receipt = output / "launch.json"
    if receipt.exists() and read_json(receipt) != launch:
        raise ValueError("The visited path schedule already exists with different inputs")
    if not receipt.exists():
        _save(receipt, launch)
    for offset in range(0, len(items), batch_size):
        trace_file = output / f"traces_{offset:04d}.json.gz"
        if trace_file.exists():
            continue
        group = items[offset:offset + batch_size]
        paths = run_services(parent, reader, group, model=model, configuration=_VISITED_CONFIG, batch_size=batch_size)
        _wider_probes(group, paths, reader, parent, model, batch_size)
        reader.save_observations(output / f"teacher_{offset:04d}.npz")
        _save(trace_file, paths)
    summary = {"new_teacher_attempts": reader.native.counter.dense_attempts, "roots": len(items),
               "chunks": len(list(output.glob("traces_*.json.gz"))), "policy": VISITED_POLICY}
    _save(output / "summary.json", summary)
    return summary


def _visited_edges(trace):
    actions = {action["to_read"]: action for action in trace["actions"] if action["to_read"] is not None}
    root = trace["request_id"]
    for row in trace["states"]:
        read = row["read"]
        if row["calls"] != 1 or row["failure"] is not None:
            continue
        key = f"{root}/{row['branch']}/{read}"
        parent = None if row["parent_read"] is None else f"{root}/{row['branch']}/{row['parent_read']}"
        yield key, parent, row["members"], "tangent", actions.get(read)
    for row in trace["wider_probes"]:
        if row["calls"] != 1 or row["failure"] is not None:
            continue
        parent = row.get("parent_key") or f"{root}/feedback/{row['parent_read']}"
        yield row["key"], parent, row["members"], row["mode"], row.get("decision", row)


def _visit_action(plan, geometry, root, base_id, child_id, mode, selected, key):
    states = plan["states"]
    parent, child = states[base_id], states[child_id]
    base, members = np.asarray(parent["members"]), np.asarray(child["members"])
    motion = (members - base) / MEMBER_RANGE
    if mode == "tangent":
        proposed = np.asarray(selected["geometry"]["proposed_increment"]) / MEMBER_RANGE
        blockers = ()
    else:
        proposed, blockers = selected["proposed_motion"], selected["blockers"]
    action_id = f"{root}:round7:visited_action:{key.rsplit('/', 1)[-1]}:{len(plan['actions']):06d}"
    plan["actions"][action_id] = {
        **_motion_stats(base, members, motion), "action_id": action_id,
        "base_id": base_id, "child_id": child_id, "power_rule": "ordinary", "fixed_total": None,
        "family": "visited", "kind": "r6_policy_action" if mode == "tangent" else f"deliberate_wide_{mode}",
        "geometry": mode, "proposed_motion": np.asarray(proposed).tolist(), "motion": motion.tolist(),
        "member_ids": list(geometry.member_ids), "required_queries": list(geometry.sensor_ids),
        "selection_probability": None, "failure": None, "blockers": blockers, "uses": ["common_training_visit"],
        "read_key": key,
    }
    return action_id


def _write_visited_teacher(transcripts, output, row_mapping, plan):
    if not row_mapping:
        return
    ordered, mapping = {}, {}
    for file in sorted(transcripts.glob("traces_*.json.gz")):
        native = file.with_name(file.name.replace("traces_", "teacher_").replace(".json.gz", ".npz"))
        if not native.exists():
            continue
        with np.load(native, allow_pickle=False) as arrays:
            keep, seen = [], set()
            for i, key in enumerate(arrays["keys"]):
                state = row_mapping.get(key)
                if state is not None and state not in seen and state not in mapping:
                    keep.append(i)
                    seen.add(state)
                    mapping[state] = len(mapping)
            if keep:
                ordered[native] = keep
    with h5py.File(output / "teacher.h5", "w") as h:
        h["cells"], h["positions"] = CELLS, XY
        for field, width, dtype in (("fields", 5, "f4"), ("valid", 5, "?"), ("mass", 3, "f4"), ("shares", 12, "f4")):
            h.create_dataset(field, (len(mapping), len(CELLS), width), dtype=dtype)
        cursor = 0
        for native, keep in ordered.items():
            target = slice(cursor, cursor + len(keep))
            with np.load(native, allow_pickle=False) as arrays:
                for field in ("fields", "valid", "mass", "shares"):
                    h[field][target] = arrays[field][keep]
            cursor = target.stop
        h.attrs["completed"] = cursor
    _save(output / "teacher.json", {
        "count": len(mapping), "state_rows": mapping, "teacher": plan["teacher"],
        "role_counts": {"learning": len(mapping)}, "stage": "full decoder applied coefficients",
        "shares": "conditional on positive module mass", "membership": "original member order padded to 12",
        "mass": ["module", "environment", "available"],
    })


def ingest_visits(plan_path, transcripts, output):
    """Join vetted visited edges to the bank without changing the original plan."""
    if output.exists():
        raise FileExistsError(output)
    plan, launch = read_json(plan_path), read_json(transcripts / "launch.json")
    if plan["schema"] != SCHEMA or launch["policy"] != VISITED_POLICY or launch["teacher"] != plan["teacher"]:
        raise ValueError("Visited transcripts do not match the protected policy and teacher")
    if str(Path(plan_path).resolve()) != launch["bank_plan"]:
        raise ValueError("Visited transcripts were collected on a different bank")
    expected = set(launch["roots"])
    rows, counters, visited_cases, paths = {}, Counter(), [], {}
    identities = defaultdict(dict)
    for key, state in plan["states"].items():
        identities[state["root_id"]][input_key(state["reynolds"], state["members"])] = key
    shared_cases = {input_key(case["re"], case["members"]): case["id"] for case in plan["cases"]}
    forbidden = {input_key(row["re"], row["members"], unordered=True)
                 for row in read_json(Path(plan["round6"]) / "assessment/cases.json")}
    forbidden.update(input_key(row["reynolds"], row["members"], unordered=True)
                     for row in plan["states"].values() if row["role"] != "learning")
    for file in sorted(transcripts.glob("traces_*.json.gz")):
        with gzip.open(file, "rt") as stream:
            chunk = json.load(stream)
        for trace in chunk:
            root = trace["request_id"]
            if (root not in expected or root in paths or plan["roles"][root] != "learning"
                    or trace["data_role"] != "learning" or trace["model_configuration"] != "Physical_Mass"
                    or trace["seed"] != 0 or trace["model_epoch"] != 1000):
                raise ValueError(f"Unrecognized visited path {root}")
            source = plan["states"][root]
            re = source["reynolds"]
            if trace["request"]["re"] != re or trace["member_ids"] != source["member_ids"] or trace["free"] != source["free"]:
                raise ValueError(f"The visited trace changed prescribed controls at {root}")
            required = {site["name"] for term in trace["request"]["terms"] for site in term["supports"]}
            geometry = geometry_for_state(source, plan["positions"], plan["query_ids"], required_queries=required)
            graph_keys, admitted = {}, []
            for key, previous, members, mode, selected in _visited_edges(trace):
                child = np.asarray(members, dtype=np.float64)
                if previous is None:
                    if not np.array_equal(child, source["members"]):
                        raise ValueError(f"Visited observation changed its starting layout at {root}")
                    graph_keys[key] = root
                    rows[key] = root
                    continue
                identity = input_key(re, child)
                if previous not in graph_keys or input_key(re, child, unordered=True) in forbidden:
                    counters["quarantined_or_unavailable_parent"] += 1
                    continue
                base_id = graph_keys[previous]
                base = np.asarray(plan["states"][base_id]["members"])
                if geometry.check(child)[1] or not np.array_equal(child[~geometry.free], base[~geometry.free]):
                    raise ValueError(f"Invalid visited layout at {key}")
                if mode != "relocation" and np.any(segment_clearance(geometry, base, child) < -1e-12):
                    raise ValueError(f"Visited continuous action breaks clearance at {key}")
                child_id = identities[root].get(identity)
                if child_id is None:
                    child_id = f"{root}:round7:visited:{len(admitted):02d}"
                    identities[root][identity] = child_id
                    plan["states"][child_id] = {
                        **{field: source[field] for field in (
                            "root_id", "owner_id", "role", "population", "reynolds", "member_ids", "free", "split",
                        )},
                        "state_id": child_id, "depth": plan["states"][base_id]["depth"] + 1, "members": members,
                        "required_queries": list(geometry.sensor_ids), "physical_id": None, "physical_source": None,
                        "query_fluid": _valid_public_sites(child, np.asarray(plan["positions"])),
                    }
                graph_keys[key] = child_id
                rows[key] = child_id
                if not plan["states"][child_id]["physical_id"]:
                    physical_id = shared_cases.get(identity)
                    if physical_id is None:
                        physical_id = f"round7_visited_{len(visited_cases):06d}"
                        shared_cases[identity] = physical_id
                        visited_cases.append({
                            "id": physical_id, "re": re, "members": members, "role": "learning", "root_id": root,
                        })
                    plan["states"][child_id]["physical_id"] = physical_id
                if base_id != child_id:
                    admitted.append(_visit_action(plan, geometry, root, base_id, child_id, mode, selected, key))
            if len(admitted) > 12:
                raise ValueError(f"Visited path exceeded 12 children at {root}")
            paths[root] = admitted
            counters[f"stop_{trace['termination']}"] += 1
            counters["geometry_rejections"] += sum(row["failure"] is not None for row in trace["wider_attempts"])
            counters["teacher_scenes"] += trace["dense_attempts"] + len(trace["wider_probes"])
    plan["visited"] = paths
    plan["visit_policy"] = launch
    plan["cases"].extend(visited_cases)
    for root, auxiliary in plan["teacher_only"].items():
        plan["teacher_only"][root] = [key for key in auxiliary
                                      if plan["states"][plan["actions"][key]["child_id"]]["physical_id"] is None]
    work = {
        **counters, "roots": len(paths), "missing_roots": sorted(expected - paths.keys()),
        "visited_edges": sum(map(len, paths.values())), "additional_cases": len(visited_cases),
    }
    plan["work"]["visited"] = work
    output.mkdir(parents=True)
    _write_visited_teacher(transcripts, output, rows, plan)
    _save(output / "bank_plan.json", plan)
    _save(output / "cases.json", visited_cases)
    _save(output / "summary.json", work)
    return work
