"""One private physical join and a disjoint public FIT service schedule."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .multiregion_operations import CELLS, NAMES, OPERATION_SUPPORTS, evaluate, extract
from .multiregion_requests import FAMILIES, construct_panels, normalization
from .redesign_metrics import layout_distances


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w") as out:
        json.dump(data, out, allow_nan=False, default=lambda x: x.tolist())
    tmp.replace(path)


def read_json(path):
    with Path(path).open() as file:
        return json.load(file)


def extract_levels(plan, archive, *, roles):
    # Validate members and conditions before indexing a simulator output.
    values, cases = {}, {}
    with h5py.File(archive, "r") as h:
        for k, state in plan["states"].items():
            case = state.get("physical_id")
            if not case or state["role"] not in roles:
                continue
            if case not in cases:
                group = h["cases"].get(case)
                if group is None:
                    cases[case] = np.full(len(NAMES), np.nan)
                else:
                    if group.attrs["reynolds"] != state["reynolds"] or not np.array_equal(
                        group["members"][:], state["members"]
                    ):
                        raise ValueError(f"Physical identity mismatch for {case}")
                    cases[case] = evaluate(*extract(group))
            values[k] = cases[case]
    return values


def _legacy_witnesses(plan, levels, norm, requests, hidden):
    """Check strict redesign on compatible independently solved end states only."""
    by_root = defaultdict(list)
    for req in requests:
        if hidden[req.request_id]["family"] == "requested_historical":
            by_root[req.base_id].append(req)
    archive = Path(plan["round6"]) / "assessment/simulation"
    cases = defaultdict(list)
    for key, state in plan["states"].items():
        if state["role"] == "terminal" and key in levels:
            cases[state["root_id"]].append((state["physical_id"], state["members"], levels[key]))
    old = defaultdict(list)
    for job in read_json(archive / "cases.json"):
        old[job["root_id"]].append(job)
    with h5py.File(archive / "physical.h5") as h:
        for root, group in by_root.items():
            req = group[0]
            for job in old[root]:
                if req.re != job["re"] or len(req.start) != len(job["members"]):
                    continue
                solution = h["cases"].get(job["id"])
                if solution is None:
                    continue
                fields = solution["query_fields"][:].astype(float)
                fields[~solution["query_fluid"][:].astype(bool)] = np.nan
                values = np.full(len(NAMES), np.nan)
                values[10:] = [fields[i, c] - fields[j, c] for i, j, c in OPERATION_SUPPORTS]
                cases[root].append((job["id"], job["members"], values))
            ids, members, values = zip(*cases[root], strict=True)
            distances = layout_distances(np.asarray(req.start), np.asarray(members))[:, 0]
            for demand in group:
                passed = demand.score(np.stack(values), norm["level"], distances)[0]
                witness = next((i for i in np.flatnonzero(passed)
                                if demand.verify(members[i], values[i], norm["level"])), None)
                hidden[demand.request_id].update(witness=None if witness is None else ids[witness],
                                                certified=witness is not None)


def create_ledgers(geometry, physical, public, private):
    plan = read_json(geometry)
    levels = extract_levels(plan, physical, roles={"learning", "internal", "terminal"})
    norm = normalization(plan, levels)
    panels, hidden, summary = construct_panels(plan, levels, norm)
    _legacy_witnesses(plan, levels, norm, panels["terminal"], hidden)
    # The dispatcher can assign requests to service blocks, but the model receives
    # only Request records. In particular the random keys never encode a tier.
    blocks = defaultdict(list)
    for req in panels["terminal"]:
        key = req.request_id
        info = hidden[key]
        if info["family"] in FAMILIES:
            blocks["main"].append(key)
            if info["difficulty"] == "difficult":
                blocks["hard"].append(key)
            if info.get("preassigned"):
                blocks["diagnostic"].append(key)
        elif info["family"] == "historical":
            blocks["historical"].append(key)
        else:
            blocks["redesign"].append(key)
    if len(blocks["main"]) > 492 or len(blocks["historical"]) != 90 or len(blocks["redesign"]) > 328:
        raise ValueError("Invalid protected service coverage")
    summary["blocks"] = {name: len(rows) for name, rows in blocks.items()}
    save_json(private / "witnesses.json", hidden)
    save_json(private / "task_summary.json", summary)
    save_json(public / "normalization.json", norm)
    save_json(public / "schedule.json", blocks)
    for role, requests in panels.items():
        rows = [r.record() for r in requests]
        save_json(public / f"{role}.json", rows)
    inputs = [geometry, *(public / f"{k}.json" for k in ("normalization", "schedule", *panels.keys()))]
    save_json(private / "task_manifest.json", {
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "roles": plan["roles"], "monitor_ids": plan["monitor_ids"], "solver": str(physical),
        "teacher": plan["teacher"], "support_cells": CELLS.tolist(), "summary": summary,
    })
    return summary
