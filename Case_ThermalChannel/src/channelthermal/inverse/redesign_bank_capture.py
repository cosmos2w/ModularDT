"""Materialize shared HONF observations without opening independent solver labels."""

from __future__ import annotations

import fcntl
import platform
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch

from honf_runtime.run_store import atomic_write_json

from .redesign_bank_plan import SCHEMA as PLAN_SCHEMA
from .redesign_bank_plan import input_key, position_distance, read_json
from .response_bank import FIELD_LABEL_MASK
from .rollout_bank import iter_menus
from .transport_geometry import MEMBER_RANGE

SCHEMA = "thermal_redesign_bank_v1"
OBSERVATION_COLUMNS = (
    "fields", "valid", "fluid", "native_support", "shares", "module_mass", "environment_mass", "organization_available",
)


def file_receipt(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "modified_nanoseconds": stat.st_mtime_ns}


def _archived_rollout(plan):
    """Import the previously used R5 root/visited pairs, excluding their held probes."""
    path = Path(plan["round5"]) / "additional_training/bank"
    archive = read_json(path / "bank.json")
    if (archive["teacher"] != plan["teacher"] or archive["query_ids"] != plan["query_ids"]
            or archive["query_positions"] != plan["positions"] or archive["query_cell_indices"] != plan["cell_indices"]):
        raise ValueError("The historical R5 rollout has a different read protocol")
    states, actions, original_reads, scene_ids = {}, {}, {}, {}
    for menu in iter_menus(path):
        group = menu["response_group"]
        root = menu["base_id"]
        if root not in plan["root_states"] or group not in ("root", "visited"):
            continue
        base_root = plan["states"][plan["root_states"][root]]
        if (menu["partition"] != "FIT" or menu["re"] != base_root["reynolds"]
                or menu["member_ids"] != base_root["member_ids"] or menu["free"] != base_root["free"]):
            raise ValueError(f"The archived rollout for {root} differs from its original FIT inventory")
        root_identity = input_key(menu["re"], base_root["members"])
        scene_ids[root, root_identity] = base_root["state_id"]

        def register(record, depth, *, origin=base_root):
            members = record["members"]
            key = origin["root_id"], input_key(origin["reynolds"], members)
            if key not in scene_ids:
                state_id = f"{origin['root_id']}:inherited_rollout:{len(states):05d}"
                scene_ids[key] = state_id
                states[state_id] = {
                    **origin, "state_id": state_id, "depth": depth, "members": members,
                    "physical_id": None, "source_geometry": None,
                }
                original_reads[state_id] = {"fields": record["fields"], "valid": record["valid"]}
            state_id = scene_ids[key]
            if state_id in states and depth < states[state_id]["depth"]:
                states[state_id]["depth"] = depth
            return state_id

        base_id = register(menu["state"], menu["depth"])
        base = np.asarray(menu["state"]["members"], dtype=float)
        origin = np.asarray(base_root["members"], dtype=float)
        for index, candidate in enumerate(menu["candidates"]):
            matched = candidate["matched"] and not candidate["validation"] and candidate["status"] == "measured"
            if not matched:
                continue
            child_id = register(candidate, menu["depth"] + 1)
            if child_id == base_id:
                continue
            child = np.asarray(candidate["members"], dtype=float)
            action_id = f"{menu['menu_id']}:inherited_rollout:{index:03d}"
            proposed = candidate["proposed_members"]
            actions[action_id] = {
                "action_id": action_id, "base_id": base_id, "child_id": child_id,
                "family": candidate["family"], "kind": candidate["kind"], "comparison": group,
                "provenance": "inherited_r5_trajectory", "motion": ((child - base) / MEMBER_RANGE).tolist(),
                "proposed_motion": None if proposed is None else ((np.asarray(proposed) - base) / MEMBER_RANGE).tolist(),
                "distance": position_distance(origin, child), "response_valid": candidate["response_valid"],
                "operation_valid": candidate["response_operation_valid"],
                "archive_provenance": {"menu_id": menu["menu_id"], "candidate": index, "state": menu["state_provenance"]},
            }
        if group == "visited" and base_id != base_root["state_id"]:
            hold_id = f"{base_id}:inherited_hold"
            motion = np.zeros_like(base).tolist()
            actions[hold_id] = {
                "action_id": hold_id, "base_id": base_id, "child_id": base_id, "family": "hold",
                "kind": "hold", "comparison": "visited", "provenance": "inherited_r5_trajectory",
                "motion": motion, "proposed_motion": motion, "distance": position_distance(origin, base),
                "archive_provenance": {"menu_id": menu["menu_id"], "state": menu["state_provenance"]},
            }
    return states, actions, original_reads


def _atomic_arrays(path, arrays):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        np.savez(pending, **arrays)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _pack_observations(states, values, plan, archived):
    table = {column: [] for column in OBSERVATION_COLUMNS}
    parity = np.zeros(5, dtype=float)
    field_scales = np.asarray(plan["normalization"]["physical"]["field_std"])
    for state, observation in zip(states, values, strict=True):
        key = state["state_id"]
        count = len(state["member_ids"])
        if (observation.member_ids != tuple(state["member_ids"]) or not np.array_equal(observation.members, state["members"])
                or observation.query_ids != tuple(plan["query_ids"]) or not np.array_equal(observation.positions, plan["positions"])
                or not np.array_equal(observation.cell_indices, plan["cell_indices"]) or observation.identity != plan["teacher"]):
            raise ValueError(f"The captured Thermal read does not match the accepted state {key}")
        if key in archived:
            prior = archived[key]
            # Archived targets suppress four held channels. Keep the full
            # current observation for inference and compare shared labels only.
            eligible = observation.valid & FIELD_LABEL_MASK
            if not np.array_equal(eligible, np.asarray(prior["valid"], bool) & FIELD_LABEL_MASK):
                raise ValueError(f"The fresh Thermal reader changed inherited support at {key}")
            error = np.abs(np.asarray(prior["fields"], dtype=float) - observation.fields)
            parity = np.maximum(parity, np.where(eligible, error, 0.).max(axis=0))
        for column in OBSERVATION_COLUMNS:
            value = getattr(observation, column)
            if value is None:
                raise ValueError(f"The fresh Thermal read at {key} omitted {column}")
            if column == "shares":
                value = np.pad(value, ((0, 0), (0, 12 - count)))
            table[column].append(value)
    if not np.isfinite(parity).all() or np.any(parity / field_scales > 1e-4):
        raise ValueError(f"Fresh and inherited Thermal fields differ beyond parity tolerance: {parity}")
    result = {name: np.stack(items) for name, items in table.items()}
    result["state_ids"] = np.asarray([state["state_id"] for state in states])
    return result, parity.tolist()


def capture_bank(plan_path, output, reader, *, physical, batch_size, max_reads, resume=False):
    """Store a recoverable shared table. The physical cache can complete independently."""
    plan_path, output = Path(plan_path).resolve(strict=True), Path(output)
    plan = read_json(plan_path)
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("Unrecognized Round 6 Thermal bank plan")
    if reader.identity != plan["teacher"]:
        raise ValueError("The restored frozen teacher differs from the inherited identity")
    inherited_states, inherited_actions, archived = _archived_rollout(plan)
    states = [record for record in plan["states"].values() if record["depth"] > 0]
    states.extend(inherited_states.values())
    states.sort(key=lambda state: (len(state["member_ids"]), state["state_id"]))
    if len(states) > max_reads:
        raise ValueError(f"{len(states)} fresh teacher reads exceed the declared budget of {max_reads}")
    output.mkdir(parents=True, exist_ok=resume)
    with (output / "capture.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _capture(plan_path, output, reader, plan, states, inherited_states, inherited_actions, archived,
                        physical=physical, batch_size=batch_size, max_reads=max_reads)


def _capture(plan_path, output, reader, plan, states, inherited_states, inherited_actions, archived,
             *, physical, batch_size, max_reads):
    if (output / "bank.json").exists():
        raise ValueError(f"The readable bank is already finalized at {output}")
    chunks = output / "capture_chunks"
    chunks.mkdir(exist_ok=True)
    config = {"plan": str(plan_path), "plan_receipt": file_receipt(plan_path), "max_reads": max_reads,
              "physical": None if physical is None else str(Path(physical).resolve())}
    if (output / "capture_config.json").exists():
        if read_json(output / "capture_config.json") != config:
            raise ValueError("Resume must use the same bank plan, reference cache and total teacher budget")
    else:
        atomic_write_json(output / "capture_config.json", config)
    attempts = [read_json(path) for path in sorted(chunks.glob("attempt_*.json"))]
    parts = sorted(chunks.glob("states_*.npz"))
    work, timing = Counter(), Counter()
    charged = sum(row["scheduled_reads"] for row in attempts)
    finished = 0
    for part in parts:
        with np.load(part, allow_pickle=False) as saved:
            ids = saved["state_ids"].tolist()
        if ids != [state["state_id"] for state in states[finished:finished + len(ids)]]:
            raise ValueError(f"Saved capture rows do not match their frozen order in {part}")
        finished += len(ids)
    if charged + len(states) - finished > max_reads:
        raise ValueError("The remaining new reads plus charged attempts exceed the teacher allocation")
    for offset in range(finished, len(states), batch_size):
        chunk = states[offset:offset + batch_size]
        charge_path = chunks / f"attempt_{len(attempts):06d}.json"
        record = {"offset": offset, "scheduled_reads": len(chunk), "device": str(reader.device),
                  "device_name": torch.cuda.get_device_name(reader.device) if reader.device.type == "cuda" else platform.processor(),
                  "torch": str(torch.__version__), "cuda": torch.version.cuda, "status": "attempted"}
        atomic_write_json(charge_path, record)
        began = perf_counter()
        current = reader.read_batch([state["members"] for state in chunk], [state["reynolds"] for state in chunk],
                                    member_ids=[state["member_ids"] for state in chunk],
                                    case_keys=[f"round6:{state['state_id']}" for state in chunk], organization=True)
        arrays, parity = _pack_observations(chunk, current, plan, archived)
        record.update(status="measured", timing=dict(reader.last_batch_timing), work=dict(reader.last_batch_work),
                      seconds=perf_counter() - began, inherited_field_max_errors=parity)
        part = chunks / f"states_{offset:06d}.npz"
        atomic_write_json(charge_path, record)
        _atomic_arrays(part, arrays)
        attempts.append(record)
        parts.append(part)
        if len(attempts) % 25 == 0 or offset + len(chunk) == len(states):
            print(f"{offset + len(chunk)}/{len(states)} captured Thermal scenes", flush=True)
    for record in attempts:
        work.update(record.get("work", {}))
        timing.update(record.get("timing", {}))
    saved_arrays = []
    for part in parts:
        with np.load(part, allow_pickle=False) as saved:
            saved_arrays.append(dict(saved))
    if not saved_arrays:
        raise ValueError("A captured Round 6 bank needs at least one newly observed state")
    arrays = {key: np.concatenate([part[key] for part in saved_arrays]) for key in saved_arrays[0]}
    _atomic_arrays(output / "observations.npz", arrays)
    atomic_write_json(output / "inherited_rollout.json", {"states": inherited_states, "actions": inherited_actions})
    observations_receipt = file_receipt(output / "observations.npz")
    result = {
        "schema": SCHEMA, **config, "bank_id": f"{output.resolve()}:{observations_receipt['modified_nanoseconds']}",
        "observations_receipt": observations_receipt,
        "inherited_rollout_receipt": file_receipt(output / "inherited_rollout.json"),
        "fresh_scenes": len(states), "charged_teacher_reads": sum(row["scheduled_reads"] for row in attempts),
        "fresh_observation_rows": len(states) * len(plan["query_ids"]),
        "archived_rollout_rereads": len(inherited_states), "archived_rollout_actions": len(inherited_actions),
        "inherited_membership": plan["work"]["inherited_roles"], "requested_physical_inputs": len(plan["cases"]),
        "work": dict(work), "timing_seconds": dict(timing),
        "attempt_process_seconds": sum(row.get("seconds", 0.) for row in attempts),
        "inherited_field_max_errors": np.asarray([row.get("inherited_field_max_errors", [0.] * 5)
                                                    for row in attempts]).max(axis=0).tolist(),
    }
    atomic_write_json(output / "bank.json", result)
    return result
