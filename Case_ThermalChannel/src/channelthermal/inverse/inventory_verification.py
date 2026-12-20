"""Independently score a complete, sealed ledger of Thermal inventory draws."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from .inventory_bank import _open_archive, native_observations, read_physical, write_json, write_rows
from .inventory_forward_train import read_native_observations
from .inventory_geometry import POWER_ATOL, static_failures
from .inventory_packets import OPERATIONS, check_packet, transport_covariance
from .inventory_solver import SolveInput, physical_identity, solve_layouts
from .multiregion_operations import DY, SECTION, XY


def field_scores(rows, source_field, source_valid, child_field, child_valid):
    """Test all declared factors and interval ends using paired native physical fields."""
    check_packet(rows)
    changes, margins = {}, {}
    for row in rows:
        operation = OPERATIONS[row["op"]]
        previous = float(operation.values(source_field, source_valid))
        current = float(operation.values(child_field, child_valid))
        before_valid, after_valid = np.isfinite(previous), np.isfinite(current)
        valid = bool(before_valid and after_valid)
        change = current - previous if valid else None
        lo, hi = row["low"], row["high"]
        lower = None if lo is None or not valid else change - lo
        upper = None if hi is None or not valid else hi - change
        lower_pass = lower is None or (lower >= 0. if row["low_closed"] else lower > 0.)
        upper_pass = upper is None or (upper >= 0. if row["high_closed"] else upper > 0.)
        side_margins = [margin for margin in (lower, upper) if margin is not None]
        changes[operation.name] = change
        margins[operation.name] = {
            "valid": valid, "source_valid": bool(before_valid), "child_valid": bool(after_valid),
            "source": previous if before_valid else None, "child": current if after_valid else None,
            "lower": lower, "upper": upper, "margin": min(side_margins) if side_margins else None,
            "pass": valid and lower_pass and upper_pass,
        }
    covariance = {}
    source_covariance = transport_covariance(source_field, source_valid)
    child_covariance = transport_covariance(child_field, child_valid)
    for name in ("lower", "upper"):
        before, after = (float(level[name]) if np.isfinite(level[name]) else None for level in (source_covariance, child_covariance))
        change = after - before if before is not None and after is not None else None
        covariance[name] = {
            "source": before, "child": after, "change": change,
            "line_integral_change": None if change is None else DY * (len(SECTION) // 2) * change,
        }
    return {
        "pass": all(row["pass"] for row in margins.values()), "physical_changes": changes,
        "physical_margins": margins, "transport_covariance": covariance,
    }


@dataclass(frozen=True)
class _Draw:
    job: SolveInput | None = None
    reference: tuple | None = None
    status: str | None = None
    reason: str | None = None
    held: bool = False


def _rows(path):
    with path.open() as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def _same_source(source, first, second):
    """A shared historical start may have one independent solution in each source bank."""
    def checked(ref):
        path, case = ref
        archive = _open_archive(path)
        group = archive["cases"][case]
        fields, mask, members = read_physical(ref, archive=archive)
        if (group.attrs["reynolds"] != source["reynolds"]
                or group.attrs.get("root_id", source["family_id"]) != source["family_id"]
                or not np.array_equal(members, source["members"])):
            raise ValueError("Different source controls, owner or ordered layout in historical archives")
        return fields, mask

    left, right = checked(first), checked(second)
    return all(np.array_equal(a, b) for a, b in zip(left, right, strict=True))


def _references(bank, records):
    """Read only the bank roles and exact source identities requested by the sealed ledger."""
    requested = {}
    for packet in records:
        role = packet.get("bank_role", packet["panel"])
        if Path(role).name != role:
            raise ValueError("A bank role must identify one subdirectory")
        requested.setdefault(role, set()).add(packet["source_id"])
    sources, baselines, known = {}, {}, {}
    matched = set()
    for role, ids in requested.items():
        path = bank / role
        for row in _rows(path / "sources.jsonl"):
            if row["source_id"] in ids:
                key = role, row["source_id"]
                if key in sources:
                    raise ValueError(f"Ambiguous source {key}")
                sources[key] = row
        edits_path = path / "private" / "edits.jsonl"
        if not edits_path.is_file():
            edits_path = path / "edits.jsonl"
        for edit in _rows(edits_path):
            key = role, edit["source_id"]
            if key not in sources:
                continue
            if edit["source_reference"] is not None:
                ref = _resolve_reference(path, edit["source_reference"])
                previous = baselines.setdefault(key, ref)
                if previous != ref and (key, ref) not in matched:
                    if not _same_source(sources[key], previous, ref):
                        raise ValueError(f"Ambiguous independent source reference for {key}")
                    matched.add((key, ref))
            if edit["child_reference"] is not None:
                source = sources[key]
                identity = physical_identity(
                    edit["members"], source["reynolds"], unordered=source["power_mode"] == "socket",
                )
                ref = _resolve_reference(path, edit["child_reference"])
                known.setdefault(key, {}).setdefault(identity, ref)
    return sources, baselines, known


def _resolve_reference(folder, reference):
    archive, case = reference
    archive = Path(archive)
    return ((folder / archive).resolve() if not archive.is_absolute() else archive.resolve(), str(case))


def _plan_draw(source, draw, required, baseline, known):
    if not draw.get("legal", False) or draw.get("members") is None:
        return _Draw(status="rejected_proposal", reason=draw.get("reason") or draw.get("kind") or "missing_layout")
    members = np.asarray(draw["members"], dtype=np.float64)
    source_members = np.asarray(source["members"], dtype=np.float64)
    total = None if source["power_mode"] == "bounded" else float(source["power_bounds"][0])
    re = float(source["reynolds"])
    failures = static_failures(members, allowed_counts=source["allowed_counts"], fixed_total=total, required_xy=required)
    if failures:
        return _Draw(status="invalid_serialized_edit", reason=failures[0])
    summed_power = members[:, 2].sum()
    low, high = source["power_bounds"]
    if not low - POWER_ATOL <= summed_power <= high + POWER_ATOL:
        return _Draw(status="invalid_serialized_edit", reason="power_bounds")
    job = SolveInput(members, re, total, source["family_id"], source["role"])
    if draw.get("physical_id") != job.physical_id:
        return _Draw(status="invalid_serialized_edit", reason="physical_identity")
    start_ids, final_ids = source["member_ids"], draw["member_ids"]
    if len(final_ids) != len(members) or len(set(final_ids)) != len(final_ids):
        return _Draw(status="invalid_serialized_edit", reason="member_identity")
    current = {member: i for i, member in enumerate(final_ids)}
    kept = [(i, current[ident]) for i, ident in enumerate(start_ids) if ident in current]
    removed = [i for i, ident in enumerate(start_ids) if ident not in current]
    locks = np.asarray(source["locked_axes"], dtype=bool)
    if np.any(np.asarray(source["locked_survival"], dtype=bool)[removed]):
        return _Draw(status="invalid_serialized_edit", reason="locked_deletion")
    if any(not np.array_equal(members[j, locks[i]], source_members[i, locks[i]]) for i, j in kept):
        return _Draw(status="invalid_serialized_edit", reason="locked_axis")
    unordered = physical_identity(members, re, unordered=True)
    held = unordered == physical_identity(source_members, re, unordered=True)
    if draw.get("kind") == "hold" and not held:
        return _Draw(status="invalid_serialized_edit", reason="hold_changed_layout")
    if source["power_mode"] == "socket":
        sites = np.asarray(source["socket_sites"], dtype=np.float64)
        occupied = draw["occupancy"]
        if (
            len(occupied) != len(members) or len(set(occupied)) != len(occupied)
            or any(slot < 0 or slot >= len(sites) for slot in occupied)
            or not np.array_equal(sites[occupied], members[:, :2])
            or not np.array_equal(members[:, 2], np.full(len(members), total / len(members)))
            or any(source["source_occupancy"][i] != occupied[j] for i, j in kept)
        ):
            return _Draw(status="invalid_serialized_edit", reason="socket_occupation")
        ref = baseline if held else known.get(unordered)
        if ref is None:
            return _Draw(status="unresolved_finite_pattern", reason="missing_enumerated_reference", held=held)
        return _Draw(job, ref, held=held)
    if len(removed) > 1 or len(members) - len(kept) > 1:
        return _Draw(status="invalid_serialized_edit", reason="continuous_inventory_limit")
    if "active" in draw:
        activity = np.asarray(draw["active"], dtype=bool)
        if activity.ndim != 2 or activity.shape[1] != 3 or len(activity) < len(start_ids):
            return _Draw(status="invalid_serialized_edit", reason="invalid_activity_shape")
        if any(not np.array_equal(members[j, ~activity[i]], source_members[i, ~activity[i]]) for i, j in kept):
            return _Draw(status="invalid_serialized_edit", reason="inactive_axis")
    return _Draw(job, baseline if held else known.get(job.physical_id), held=held)


def _required_coordinates(source, rows):
    supports = [OPERATIONS[row["op"]].support for row in rows]
    archived = [(int(str(query).lstrip("q"))) for query in source.get("required_public", ())]
    return XY[np.unique(np.concatenate([*supports, np.asarray(archived, dtype=int)]))]


@lru_cache(maxsize=128)
def _native(ref):
    archive_path, key = ref
    if Path(archive_path).name == "packed_dataset.h5":
        if len(key) != 4 or not key.isascii() or not key.isdigit():
            raise ValueError("Packed native references require a literal four-digit TRAIN case ID")
        with h5py.File(archive_path, "r") as archive:
            observations, valid, members, reynolds = read_native_observations(archive, key)
            runtime = json.loads(archive["cases"][key]["case_config_json"][()])["runtime"]
            if runtime["converged_step"] != runtime["final_step"]:
                raise ValueError(f"Packed TRAIN case {key} does not identify a converged final frame")
            receipt = {
                "archive": str(archive_path), "case_id": key, "settings": archive.attrs.get("settings"),
                "actual_archive": str(Path(archive_path).resolve()), "source_format": "native_forward_train",
                "step": runtime["final_step"], "final_time": runtime["final_time"], "worker_seconds": 0., "attempt": None,
            }
        return observations, valid, members, reynolds, receipt
    archive = _open_archive(archive_path)
    field, module, members = read_physical(ref, archive=archive)
    observations, valid = native_observations(field, module, members)
    group = archive["cases"][key]
    runtime = json.loads(group.attrs["runtime"])["runtime"]
    receipt = {
        "archive": str(archive_path), "case_id": key, "settings": archive.attrs.get("settings"),
        "actual_archive": str(Path(group.file.filename).resolve()),
        "step": runtime["final_step"], "final_time": runtime["final_time"],
        "worker_seconds": float(group.attrs.get("worker_seconds", 0.)),
        "attempt": int(group.attrs["attempt"]) if "attempt" in group.attrs else None,
    }
    return observations, valid, members, float(group.attrs["reynolds"]), receipt


def _support_failure(rows, reason):
    return {
        "pass": False, "verification_status": reason,
        "physical_changes": {row.get("op"): None for row in rows},
        "physical_margins": {}, "transport_covariance": None, "solver": None,
    }


def _join(source, packet, draw, planned, baseline, generated_archive, attempts):
    rows = packet["rows"]
    if planned.status:
        return {**draw, **_support_failure(rows, planned.status), "verification_reason": planned.reason}
    before, before_valid, start, re, initial = _native(baseline)
    if re != source["reynolds"] or not np.array_equal(start, source["members"]):
        raise ValueError("Independent source reference has different physical inputs")
    job = planned.job
    ref = planned.reference or (generated_archive, job.physical_id)
    try:
        after, after_valid, members, re, final = _native(ref)
    except KeyError:
        return {
            **draw, **_support_failure(rows, "unverified_solver"),
            "verification_reason": "no_converged_final_field",
            "solver": {
                "archive": str(ref[0]), "case_id": ref[1], "status": "unverified",
                "attempts": attempts.get(job.physical_id, []),
            },
        }
    matched = np.array_equal(members, job.members)
    if re != job.reynolds or (
        not matched and not (planned.held or source["power_mode"] == "socket")
    ) or (
        not matched and physical_identity(members, re, unordered=True) != physical_identity(job.members, re, unordered=True)
    ):
        raise ValueError("Independent returned-layout reference has different physical inputs")
    scores = field_scores(rows, before, before_valid, after, after_valid)
    known = all(row["valid"] for row in scores["physical_margins"].values())
    status = "passed" if scores["pass"] else "physical_rejection" if known else "unsupported_support"
    if planned.held:
        status = "held"
    reused = planned.reference is not None or final.get("actual_archive", str(ref[0])) != str(ref[0])
    recording = {**final, "source": initial, "status": "reused" if reused else "converged", "reordered_members": not matched}
    if not planned.reference:
        recording["attempts"] = attempts.get(job.physical_id, [])
    if not matched:
        recording["serialized_members"] = members.tolist()
    return {**draw, **scores, "verification_status": status, "physical_hold": planned.held, "solver": recording}


def submit(proposals, bank, output, *, demo, parity, max_new_attempts, workers=22, cache_paths=()):
    """Bind a complete proposal ledger, solve eligible unique edits, then join every recorded draw."""
    proposals, bank, output = Path(proposals).resolve(), Path(bank).resolve(), Path(output).resolve()
    payload = proposals.read_bytes()
    records = [json.loads(line) for line in payload.splitlines() if line.strip()]
    if not records:
        raise ValueError("Independent scoring requires a nonempty sealed proposal ledger")
    seal = {
        "proposals": str(proposals), "sha256": sha256(payload).hexdigest(),
        "packets": len(records), "draws": sum(len(packet["draws"]) for packet in records),
    }
    seal_path = output / "proposal_seal.json"
    if seal_path.exists() and json.loads(seal_path.read_text()) != seal:
        raise ValueError("Proposal ledger differs from the previous independent scoring run")
    write_json(seal_path, seal)

    sources, baselines, known = _references(bank, records)
    # Occupancy enumeration can resolve a complete ledger without dispatching the solver.
    # Check its archived recipe even in that case.
    if any(s["power_mode"] == "socket" for s in sources.values()):
        qualification = json.loads(Path(parity).read_text())
        if qualification["status"] != "converged" or qualification["step"] != 9900:
            raise ValueError("Missing native parity for the socket table")
        socket_tables = {ref[0] for key, source in sources.items() if source["power_mode"] == "socket"
                         for ref in [baselines.get(key), *known.get(key, {}).values()] if ref}
        if any(_open_archive(path).attrs["settings"] != qualification["settings"] for path in socket_tables):
            raise ValueError("Socket table and native parity use different solver recipes")
    work, decisions = [], []
    for packet in records:
        key = packet.get("bank_role", packet["panel"]), packet["source_id"]
        source = sources.get(key)
        before = baselines.get(key)
        unsupported = False
        try:
            check_packet(packet["rows"])
        except (ValueError, KeyError):
            unsupported = True
        if unsupported:
            decisions.append([_Draw(status="unsupported_packet") for _ in packet["draws"]])
        elif source is None or before is None:
            decisions.append([_Draw(status="unresolved_source") for _ in packet["draws"]])
        else:
            if source["family_id"] != packet["family_id"]:
                raise ValueError(f"Proposal family differs from the recorded source for {packet['packet_id']}")
            required = _required_coordinates(source, packet["rows"])
            planned = [_plan_draw(source, draw, required, before, known.get(key, {})) for draw in packet["draws"]]
            decisions.append(planned)
            work.extend(plan.job for plan in planned if plan.status is None and plan.reference is None)
    generated_archive = output / "simulation" / "physical.h5"
    simulation = None
    attempts = {}
    if work:
        construction_cache = Path(parity).resolve().parent / "simulation" / "physical.h5"
        caches = list(dict.fromkeys(Path(path).resolve() for path in cache_paths))
        if construction_cache.is_file() and construction_cache != generated_archive and construction_cache not in caches:
            caches.append(construction_cache)
        simulation = solve_layouts(
            work, generated_archive.parent, demo=demo, parity=parity, workers=workers,
            max_new_attempts=max_new_attempts, cache_paths=caches,
        )
        for attempt in _rows(generated_archive.parent / "attempts.jsonl"):
            attempts.setdefault(attempt["physical_id"], []).append(attempt)

    counts = Counter()
    passing = 0

    def joined_records():
        nonlocal passing
        for packet, planned in zip(records, decisions, strict=True):
            key = packet.get("bank_role", packet["panel"]), packet["source_id"]
            scored = [
                _join(sources.get(key), packet, draw, plan, baselines.get(key), generated_archive, attempts)
                for draw, plan in zip(packet["draws"], planned, strict=True)
            ]
            counts.update(draw["verification_status"] for draw in scored)
            passing += sum(draw["pass"] for draw in scored)
            yield {**packet, "draws": scored}

    write_rows(output / "scored.jsonl", joined_records())
    summary = {
        **seal, "draw_status": dict(counts), "passing_draws": passing,
        "packets_without_draws": sum(not packet["draws"] for packet in records), "simulation": simulation,
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposals", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--demo", type=Path, default=Path("../1_Demo_ChannelThermal"))
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--max-new-attempts", type=int, required=True)
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--cache", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(submit(
        args.proposals, args.bank, args.output, demo=args.demo, parity=args.parity,
        max_new_attempts=args.max_new_attempts, workers=args.workers, cache_paths=args.cache,
    ), flush=True)


if __name__ == "__main__":
    main()
