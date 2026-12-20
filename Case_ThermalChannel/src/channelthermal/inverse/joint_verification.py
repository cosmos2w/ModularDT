"""Seal matched generator decisions, then score their exact physical inputs offline."""

from collections import Counter
from hashlib import file_digest
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

from honf_inverse_core.assembly.spatial_conditions import condition_values, passes

from .inventory_bank import read_rows, write_json, write_rows
from .inventory_geometry import POWER_ATOL, separation, static_failures
from .inventory_solver import SolveInput, physical_identity
from .joint_panels import CONSERVED, goal, paired_seed
from .spatial_conditions import XY
from .spatial_goals import assess
from .spatial_verification import _local_step, _physical

STAGES = ("initial", "corrected", "realized")


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _stages(record):
    return ("realized",) if record["strategy"] or record["panel"] == "moving_window" else STAGES


def _read(path):
    with gzip.open(path, "rt") as stream:
        yield from map(json.loads, stream)


def checked_input(source, stage, fixed, sites, *, keep_inventory=True):
    """Check the entire serialized state independently of the generator's legal flag."""
    members = np.asarray(stage["members"], np.float64)
    ids = stage["member_ids"]
    original = np.asarray(source["members"], np.float64)
    total = float(original[:, 2].sum()) if fixed else None
    issues = static_failures(members, allowed_counts=source["allowed_counts"], fixed_total=total,
                             required_xy=XY[list(sites)])
    low, high = source["power_bounds"]
    if issues or not low - POWER_ATOL <= members[:, 2].sum() <= high + POWER_ATOL:
        raise ValueError(f"Candidate violates the original physical limits {issues}")
    if len(ids) != len(members) or len(set(ids)) != len(ids):
        raise ValueError("Repeated or absent persistent member identities")
    if keep_inventory and set(ids) != set(source["member_ids"]):
        raise ValueError("Unrequested inventory change")
    for j, name in enumerate(source["member_ids"]):
        if name not in ids:
            if source["locked_survival"][j]:
                raise ValueError("Removed a protected member")
            continue
        locked = np.asarray(source["locked_axes"][j], bool)
        if not np.array_equal(original[j, locked], members[ids.index(name), locked]):
            raise ValueError("Moved a locked physical coordinate")
    if physical_identity(members, source["reynolds"]) != stage["physical_id"]:
        raise ValueError("Serialized layout no longer matches its physical identity")
    return members


def _jobs(entries, private):
    for entry in entries:
        s = entry["source"]
        yield SolveInput(s["members"], s["reynolds"], family_id=s["family_id"], role="start")
    for name in ("references", "teacher"):
        for item in read_rows(private / f"{name}.jsonl"):
            if "members" not in item:
                continue
            entry = entries[item["ordinal"]]
            source = entry["source"]
            total = float(np.asarray(source["members"])[:, 2].sum()) if item["mode"] == "fixed" else None
            job = SolveInput(item["members"], source["reynolds"], total, source["family_id"], name)
            if job.physical_id != item.get("solve_id", item["physical_id"]):
                raise ValueError("Reference input identity mismatch")
            sites = entry["support"]["sites"]
            required = XY[np.ravel(sites)] if sites else ()
            if static_failures(job.members, fixed_total=total, required_xy=required):
                raise ValueError("Invalid assessment reference")
            yield job


def _validate_stream(record, entry, scales, seen):
    family = record["panel"].removeprefix("episode_")
    request = goal(family, record["orientation"], entry["support"], scales)
    s = entry["source"]
    fixed = family in CONSERVED
    key = entry["ordinal"], record["orientation"]
    if (key in seen or record["family_id"] != s["family_id"]
            or record["initial"]["physical_id"] != s["physical_id"]
            or record["seed"] != paired_seed(entry["ordinal"], family, record["model_seed"])):
        raise ValueError("Unmatched task, source, orientation or random stream")
    seen.add(key)
    if request is None:
        if record["rounds"] or record.get("failure") != "unavailable_support":
            raise ValueError("Unavailable support was not preserved")
        return
    draws = [d for batch in record["rounds"] for d in batch["draws"]]
    if [d["index"] for d in draws] != list(range(8)):
        raise ValueError("A scheduled proposal slot is missing")
    for draw in draws:
        if draw["corrected"] and draw["corrected"]["legal"]:
            if draw["corrected"]["physical_id"] != draw["realized"]["physical_id"]:
                raise ValueError("A legal correction changed during geometric realization")
        for name in _stages(record):
            stage = draw[name]
            if not stage["legal"]:
                continue
            members = checked_input(s, stage, fixed, request.physical.required_sites,
                                    keep_inventory=record["keep_inventory"])
            if name == "corrected":
                continue  # exact physical identity is checked above
            total = float(np.asarray(s["members"])[:, 2].sum()) if fixed else None
            yield SolveInput(members, s["reynolds"], total, s["family_id"], name)


def seal(assessment, scales, files):
    """Write a solver-only manifest. Capture every slot before resolving any unknown field."""
    assessment = Path(assessment)
    private = assessment / "private"
    entries = read_rows(assessment / "fresh.jsonl")
    jobs, roles = {}, Counter()

    def take(job):
        roles[job.role] += 1
        jobs.setdefault(job.physical_id, job)

    for job in _jobs(entries, private):
        take(job)
    receipts = {}
    for path in files:
        receipt = json.loads(path.with_suffix("").with_suffix(".receipt.json").read_text())
        if receipt["artifact_sha256"] != _digest(path):
            raise ValueError("Issued records changed after generation")
        seen = set()
        for record in _read(path):
            if any(record[k] != receipt[k] for k in ("panel", "configuration", "strategy", "epoch")) or (
                    record["model_seed"] != receipt["seed"]):
                raise ValueError("Incorrect strategy or model identity")
            for item in _validate_stream(record, entries[record["ordinal"]], scales, seen):
                take(item)
        if len(seen) != len(entries) * (1 if receipt["strategy"] else 2):
            raise ValueError("Incomplete matched request panel")
        receipts[path.name] = receipt["artifact_sha256"]
    target = private / "layouts.jsonl"
    write_rows(target, (dict(members=np.asarray(j.members).tolist(), reynolds=j.reynolds,
                             total_power=j.total_power, family_id=j.family_id, role=j.role)
                        for j in jobs.values()))
    summary = dict(logical=dict(roles), distinct=len(jobs), issued=receipts, solver_inputs=_digest(target),
                   sources=_digest(assessment / "fresh.jsonl"))
    write_json(private / "sealed.json", summary)
    return summary


def sealed_jobs(private):
    path = private / "layouts.jsonl"
    if _digest(path) != json.loads((private / "sealed.json").read_text())["solver_inputs"]:
        raise ValueError("Sealed solver inputs changed")
    with path.open() as stream:
        for line in stream:
            yield SolveInput(**json.loads(line))


def _score(request, base, current, source, members):
    if base is None or current is None:
        return dict(available=False, passed=False, reason="unverified")
    return assess(request, base[0], current[0], source["members"], members,
                  initial_valid=base[1], valid=current[1])


def _results(record, entry, scales, archive):
    source = entry["source"]
    family = record["panel"].removeprefix("episode_")
    own = goal(family, record["orientation"], entry["support"], scales)
    if own is None:
        return []
    alternate = None if record["strategy"] else goal(family, 1 - record["orientation"], entry["support"], scales)
    initial = _physical(archive, source["physical_id"], source["members"], source["reynolds"])
    fields = {-1: initial}
    result = []
    charged = {name: {source["physical_id"]} for name in STAGES}
    for batch in record["rounds"]:
        step = _local_step(batch) if record["strategy"] else None
        for draw in batch["draws"]:
            slot, previous = draw["index"], {}
            for name in _stages(record):
                stage = draw[name]
                row = dict(slot=slot, stage=name, legal=stage["legal"], passed=False, cross=False,
                           reason=stage.get("reason"), solver_call=False)
                result.append(row)
                if not stage["legal"]:
                    continue
                key, members = stage["physical_id"], stage["members"]
                if key not in previous:
                    previous[key] = (initial if key == source["physical_id"] else
                                     _physical(archive, key, members, source["reynolds"]))
                current = previous[key]
                verdict = _score(own, initial, current, source, members)
                distance = separation(source["members"], members, left_ids=source["member_ids"],
                                      right_ids=stage["member_ids"])
                row.update(physical_id=key, solver_call=key not in charged[name], distance=distance, verdict=verdict,
                           passed=bool(verdict["passed"] and not distance["duplicate"]), reason=verdict.get("reason"))
                charged[name].add(key)
                if alternate is not None:
                    other = _score(alternate, initial, current, source, members)
                    row.update(cross=bool(other["passed"] and not distance["duplicate"]), alternate=other)
                if step is not None:
                    fields[slot] = current
                    parent = fields[batch["parent"]]
                    if parent is not None and current is not None:
                        values = condition_values(step, current[0], current[1], initial=parent[0], initial_valid=parent[1])
                        if np.isfinite(values).all():
                            row.update(step_pass=bool(passes(step, values)), physical_step=values.tolist())
    return result


def score(assessment, scales, path):
    private = assessment / "private"
    receipt = json.loads((private / "sealed.json").read_text())
    if _digest(path) != receipt["issued"][path.name] or receipt["sources"] != _digest(assessment / "fresh.jsonl"):
        raise ValueError("Scoring requires the original sealed action and source records")
    entries = read_rows(assessment / "fresh.jsonl")
    with h5py.File(private / "simulation/physical.h5") as archive:
        for record in _read(path):
            yield dict(ordinal=record["ordinal"], orientation=record["orientation"],
                       results=_results(record, entries[record["ordinal"]], scales, archive))
