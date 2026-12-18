"""Shared Round 7 teacher evidence, strictly separate from independent solutions."""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

from .multiregion_operations import CELLS, XY
from .multiregion_reader import MultiregionReader
from .redesign_bank_plan import input_key


def fit_states(plan):
    """Only direct, teacher-only and common visited training edges and internal probes."""
    active = set()
    for root, role in plan["roles"].items():
        if role not in ("learning", "internal"):
            continue
        active.add(root)
        for key in ("direct", "teacher_only"):
            for aid in plan[key].get(root, ()):
                active.add(plan["actions"][aid]["child_id"])
        rectangle = plan["rectangles"].get(root, {})
        for aid in rectangle.get("actions", ()):
            active.add(plan["actions"][aid]["child_id"])
        for block in plan["continuations"].get(root, ()):
            for aid in block["children"]:
                active.add(plan["actions"][aid]["child_id"])
    for key, state in plan["states"].items():
        if state["role"] == "learning" and (state["depth"] > 1 or "visited" in key):
            active.add(key)
    return [key for key in sorted(active - {None}) if "quarantine" not in plan["states"][key]]


def capture_states(plan, keys, output, *, device, ledger, quota, batch_size=32):
    """Materialize each distinct accepted input once, preserving FP32 access evidence."""
    states = plan["states"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seen, rows, mapping = {}, [], {}
    for key in sorted(keys, key=lambda x: len(states[x]["members"])):
        state = states[key]
        if state["role"] not in ("internal", "learning") or state["root_id"] in plan["terminal_ids"]:
            raise ValueError("An offline capture must not extend exposure on protected evaluation roots")
        identity = (input_key(state["reynolds"], state["members"]), tuple(state["member_ids"]))
        if identity not in seen:
            seen[identity] = len(rows)
            rows.append(key)
        mapping[key] = seen[identity]
    reader = MultiregionReader(
        plan["round1"], plan["teacher"]["checkpoint"], device=device, ledger=ledger, quota=quota,
        expected=plan["teacher"],
    )
    stage = dict(
        count=len(rows), state_rows=mapping, teacher=reader.native.identity, role_counts=dict(Counter(
            states[key]["role"] for key in rows
        )), stage="full decoder applied coefficients", shares="conditional on positive module mass",
        membership="original member order padded to 12", mass=["module", "environment", "available"],
    )
    path = output / "teacher.json"
    if path.exists() and json.loads(path.read_text()) != stage:
        raise ValueError("Cannot append observations to a different input schedule")
    if not path.exists():
        path.write_text(json.dumps(stage))
    t0 = perf_counter()
    with h5py.File(output / "teacher.h5", "a") as h:
        if "completed" not in h.attrs:
            h["cells"] = CELLS
            h["positions"] = XY
            for key, width, dtype in (("fields", 5, "f4"), ("valid", 5, "?"), ("mass", 3, "f4"), ("shares", 12, "f4")):
                h.create_dataset(key, (len(rows), len(CELLS), width), dtype=dtype)
            h.attrs.update(completed=0)
        if not np.array_equal(h["cells"][:], CELLS):
            raise ValueError("Invalid native ordering in saved observations")
        first = int(h.attrs["completed"])
        for offset in range(first, len(rows), batch_size):
            group = rows[offset:offset + batch_size]
            batch = [states[key] for key in group]
            reads = reader.read(group, [a["members"] for a in batch], [a["reynolds"] for a in batch],
                                [a["member_ids"] for a in batch])
            sl = slice(offset, offset + len(group))
            h["fields"][sl] = np.stack([obs.fields for obs in reads])
            h["valid"][sl] = np.stack([obs.valid for obs in reads])
            h["mass"][sl] = np.stack([
                np.stack((obs.module_mass, obs.environment_mass, obs.organization_available), -1) for obs in reads
            ])
            shares = np.zeros((len(group), len(CELLS), 12), dtype=np.float32)
            for i, (state, obs) in enumerate(zip(batch, reads, strict=True)):
                if not np.array_equal(obs.members, state["members"]) or tuple(state["member_ids"]) != obs.member_ids:
                    raise ValueError("Original member identities changed during execution")
                shares[i, :, :len(obs.members)] = obs.shares
            h["shares"][sl] = shares
            h.attrs.modify("completed", sl.stop)
            if (offset - first) % (batch_size * 10) == 0 or sl.stop == len(rows):
                h.flush()
                print(sl.stop, len(rows), round(perf_counter() - t0, 3), flush=True)
    stats = dict(new_attempts=reader.counter.dense_attempts, completed=len(rows), elapsed=perf_counter() - t0,
                 roles=stage["role_counts"], previous=first, final_batch=reader.native.last_batch_work,
                 peak_memory=torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else 0)
    (output / "capture.json").write_text(json.dumps(stats, indent=2))
    return stats
