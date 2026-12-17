"""Plan, measure and publish the matched FIT source and visited-state probes."""

from __future__ import annotations

import gzip
import io
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from tqdm import tqdm

from honf_runtime.run_store import atomic_write_json

from .local_assembly_assessment import _numbers
from .response_bank import FIELD_LABEL_MASK, response_labels
from .response_bank_probes import _accept_ray, _ray
from .rollout_bank import MENUS, METHODS, SCHEMA, candidate, observation_arrays, scene_key
from .transport_geometry import MEMBER_RANGE

PROBE_SEED = 20261226
DEPTHS = (1, 3, 5, 7)
# The withheld radius is fixed before any new field is measured.
RADII = (
    ("half", 0.015, False),
    ("full", 0.03, False),
    ("wider", 0.045, False),
    ("diagnostic", 0.0225, True),
)
MIN_RADIUS = 1e-4


def _candidate_directions(count, free, rng):
    directions = defaultdict(list)
    for slot, axis in zip(*np.nonzero(free), strict=True):
        vector = np.zeros((count, 3))
        vector[slot, axis] = MEMBER_RANGE[axis]
        family = "power" if axis == 2 else "position"
        directions[family].append((vector, ("x", "y", "power")[axis]))
    for left, right in combinations(range(count), 2):
        slots = [left, right]
        if free[slots, 2].all():
            vector = np.zeros((count, 3))
            vector[slots, 2] = (-MEMBER_RANGE[2], MEMBER_RANGE[2])
            directions["exchange"].append((vector, None))
        if free[slots].any(axis=1).all() and free[slots, :2].any() and free[slots, 2].any():
            vector = np.zeros((count, 3))
            sign = rng.choice((-1, 1))
            axes = np.asarray([[1.0, -0.5, sign * 0.5], [-0.5, 1.0, -sign * 0.5]])
            axes = np.where(free[slots], axes, 0.0)
            vector[slots] = axes * MEMBER_RANGE / np.abs(axes).max()
            directions["mixed"].append((vector, None))
    return directions


def _plan_probes(menus, geometry, rng, *, matched):
    layouts = [np.asarray(menu["state"]["members"], dtype=np.float64) for menu in menus]
    planes = [geometry.current_planes(layout) for layout in layouts]
    directions = _candidate_directions(geometry.request.count, geometry.free, rng)
    for family, options in directions.items():
        # Prefer a direction with overlap in both signs and states using physical constraints only.
        selected = None
        best = None
        for index in rng.permutation(len(options)):
            vector, axis = options[index]
            limits = np.asarray([[_ray(rows, sign * vector) for sign in (-1, 1)] for rows in planes])
            legal = np.clip(limits - 1e-8, 0.0, RADII[2][1])
            coverage = (float(legal.min()), int((legal >= MIN_RADIUS).sum()), float(legal.sum()))
            if best is None or coverage > best:
                best, selected = coverage, (vector, axis, legal)
        vector, axis, legal = selected
        shared = float(legal.min())
        for kind, radius, validation in RADII if matched else (RADII[1],):
            for state_index, (menu, layout) in enumerate(zip(menus, layouts, strict=True)):
                for direction_index, sign in enumerate((-1, 1)):
                    bound = shared if shared >= MIN_RADIUS else legal[state_index, direction_index]
                    amount = radius * bound / RADII[2][1]
                    if amount < MIN_RADIUS:
                        amount = 0.0
                    direction = sign * vector
                    proposed = layout + radius * direction
                    if family == "mixed" and amount >= MIN_RADIUS:
                        movement = geometry.move(layout, layout + amount * direction, step_fraction=amount)
                    else:
                        movement = _accept_ray(geometry, layout, direction, amount, exchange=family == "exchange")
                    probe = candidate(
                        menu,
                        kind=f"probe_{kind}",
                        radius=radius,
                        members=movement.members,
                        family=family,
                        sign=sign,
                        proposed=proposed,
                        failure=movement.failure,
                        validation=validation,
                    )
                    probe.update(axis=axis, command_radius=amount, geometry=movement.to_record())
                    if matched:
                        probe["probe_pair_id"] = f"{menu['base_id']}:{family}:{kind}:{sign:+d}"
                    menu["candidates"].append(probe)


def plan_probes(archive):
    """Freeze one source and visited-state comparison per root before collecting new fields."""
    choices, strata = [], Counter()
    for rank, pair in enumerate(archive.pairs):
        base_id = pair["base_id"]
        geometry = archive.geometries[base_id]
        group = list(archive.menu_by_root[base_id].values())
        root = next(menu for menu in group if menu["depth"] == 0)
        stratum = (pair["stencil"], pair["count"])
        occurrence = strata[stratum]
        strata[stratum] += 1
        target_depth = DEPTHS[(sum(stratum) + occurrence) % len(DEPTHS)]
        offset = (rank + occurrence) % len(METHODS)
        method_order = METHODS[offset:] + METHODS[:offset]
        request_order = list(archive.root_requests[base_id])
        if (rank + pair["stencil"]) % 2:
            request_order[:2] = reversed(request_order[:2])
        visited = {}
        for method in method_order:
            for key in request_order:
                for depth, menu in enumerate(archive.trajectories[method, key][1:], start=1):
                    if menu is not None and menu is not root:
                        visited.setdefault(menu["menu_id"], (menu, depth, method, key))
        ranked = sorted(visited.values(), key=lambda row: abs(row[1] - target_depth))
        seed = np.random.default_rng((PROBE_SEED, rank, *stratum))
        choice = {
            "base_id": base_id,
            "count": pair["count"],
            "stencil": pair["stencil"],
            "target_depth": target_depth,
            "root_menu": root["menu_id"],
            "visited_menu": None,
            "other_visited_menu": None,
        }
        if ranked:
            chosen, depth, method, key = ranked[0]
            root.update(response_group="root")
            chosen.update(response_group="visited", response_depth=depth)
            choice.update(visited_menu=chosen["menu_id"], visited_depth=depth, method=method, request_id=key)
            _plan_probes((root, chosen), geometry, seed, matched=True)
            if len(ranked) > 1:
                extra = max(ranked[1:], key=lambda row: abs(row[1] - depth))[0]
                choice["other_visited_menu"] = extra["menu_id"]
                _plan_probes((extra,), geometry, seed, matched=False)
        else:
            _plan_probes((root,), geometry, seed, matched=False)
        for menu in group:
            _complete_archived_signs(menu, geometry)
            menu["candidates"].insert(
                0, candidate(menu, kind="hold", family="hold", radius=0.0, members=menu["state"]["members"])
            )
        choices.append(choice)
    return choices


def _complete_archived_signs(menu, geometry):
    moves = [row for row in menu["candidates"] if row["kind"] == "archived_move" and row["members"] is not None]
    if not moves:
        return
    source = np.asarray(menu["state"]["members"])
    planes = geometry.current_planes(source)
    seen = set()
    for forward in moves:
        layout = np.asarray(forward["members"])
        key = scene_key(menu, layout)
        radius = forward["accepted_radius"]
        if key in seen or radius < MIN_RADIUS:
            continue
        seen.add(key)
        reverse = (source - layout) / radius
        limit = max(0.0, _ray(planes, reverse) - 1e-8)
        amount = min(radius, limit)
        probe = _accept_ray(geometry, source, reverse, amount, exchange=forward["family"] == "exchange")
        forward["sign"] = 1
        menu["candidates"].append(
            candidate(
                menu,
                kind="archived_move_reverse",
                radius=radius,
                members=probe.members,
                family=forward["family"],
                sign=-1,
                proposed=source + radius * reverse,
                failure=probe.failure,
                provenance=forward["provenance"],
            )
        )


def _missing_labels(archive):
    missing = {}
    for menu in archive.menus:
        for row in menu["candidates"]:
            if row["members"] is None or row.get("reuse_missing"):
                continue
            key = scene_key(menu, row["members"])
            if key not in archive.source_by_scene:
                missing.setdefault(key, (menu, row))
    return missing


def _physical_key(reynolds, members):
    members = np.asarray(members, dtype=np.float64)
    return reynolds, members[np.lexsort(members.T[::-1])].tobytes()


def _validation_keys(archive):
    return {
        _physical_key(menu["re"], row["members"])
        for menu in archive.menus
        for row in menu["candidates"]
        if row["validation"] and row["members"] is not None
    }


def _reuse_inherited_labels(archive, missing, validators):
    original_bases = archive.original_fit_bases
    original_validation_overlap = {
        _physical_key(row["reynolds"], row["members"])
        for row in original_bases.values()
        if _physical_key(row["reynolds"], row["members"]) in validators
    }
    selected_rows = []
    with (archive.original_bank / "usable_edits.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["base_id"] in original_bases:
                selected_rows.append(row)
    visits = {}
    with np.load(archive.original_bank / "edit_labels.npz", allow_pickle=False) as arrays:
        members = arrays["members"]
        for row in selected_rows:
            base = original_bases[row["base_id"]]
            index = row["label_row"]
            layout = members[index, : base["count"]]
            physical = _physical_key(base["reynolds"], layout)
            if physical in validators:
                original_validation_overlap.add(physical)
            if row["base_id"] in archive.roots:
                key = scene_key({"re": base["reynolds"], "member_ids": base["member_ids"]}, layout)
                if key in missing:
                    visits.setdefault(key, row)
        if visits:
            fields, valid = arrays["fields"], arrays["valid"]
            for key, row in visits.items():
                index = row["label_row"]
                # Historical labels explicitly mask excluded field/channel combinations.
                values = fields[index]
                mask = valid[index] & np.isfinite(values)
                archive.source_by_scene[key] = {
                    "fields": _numbers(values),
                    "valid": mask.tolist(),
                    "native_verified": False,
                    "observation_source": f"original_response_bank:{row['edit_id']}",
                }
                del missing[key]
    archive.work["reused_inherited_labels"] = len(visits)
    return original_validation_overlap


def prepare_collection(archive):
    archive.import_trajectories()
    choices = plan_probes(archive)
    missing = _missing_labels(archive)
    validators = _validation_keys(archive)
    original_overlap = _reuse_inherited_labels(archive, missing, validators)
    eligible_overlap = {
        _physical_key(menu["re"], row["members"])
        for menu in archive.menus
        for row in menu["candidates"]
        if not row["validation"]
        and row["members"] is not None
        and _physical_key(menu["re"], row["members"]) in validators
    }
    validation_audit = {
        "diagnostic_endpoints": len(validators),
        "original_fit_bank_endpoint_overlap": len(original_overlap),
        "would_be_added_training_endpoint_overlap": len(eligible_overlap),
    }
    if original_overlap:
        raise ValueError(f"The predefined validation geometry appeared in original FIT labels: {validation_audit}")
    return choices, missing, validation_audit


def _collect_missing(archive, reader, missing, *, batch_size, progress):
    if (
        reader.identity != archive.teacher
        or reader.compiler.query_ids != archive.compiler.query_ids
        or not np.array_equal(reader.compiler.positions, archive.compiler.positions)
        or not np.array_equal(reader.compiler.cell_indices, archive.compiler.cell_indices)
    ):
        raise ValueError("The fresh batched Thermal reader differs from the archived dense reader")
    work, timing = Counter(), Counter()
    tasks = list(missing.items())
    for start in tqdm(
        range(0, len(tasks), batch_size), desc="Additional FIT scene measurements", unit="batch", disable=not progress
    ):
        batch = tasks[start : start + batch_size]
        observations = reader.read_batch(
            [row["members"] for _, (_, row) in batch],
            [menu["re"] for _, (menu, _) in batch],
            member_ids=[menu["member_ids"] for _, (menu, _) in batch],
            case_keys=[f"fit_rollout:{menu['menu_id']}:{start + index}" for index, (_, (menu, _)) in enumerate(batch)],
            organization=False,
        )
        timing.update(reader.last_batch_timing)
        work.update(reader.last_batch_work)
        work.update(new_batched_reads=len(batch), read_batches=1)
        for (key, (menu, row)), observation in zip(batch, observations, strict=True):
            if (
                observation.identity != archive.teacher
                or observation.query_ids != archive.compiler.query_ids
                or not np.array_equal(observation.positions, archive.compiler.positions)
                or not np.array_equal(observation.cell_indices, archive.compiler.cell_indices)
                or scene_key(menu, observation.members) != key
                or observation.member_ids != tuple(menu["member_ids"])
            ):
                raise ValueError(f"Public batched labels differ from the accepted state for {menu['menu_id']}")
            archive.source_by_scene[key] = {
                "fields": _numbers(observation.fields),
                "valid": observation.valid.tolist(),
                "native_verified": False,
                "fluid": observation.fluid.tolist(),
                "native_support": observation.native_support.tolist(),
                "observation_source": "additional_batched_teacher",
            }
    return dict(work), dict(timing)


def _merge_continuation(primary, incoming):
    for request, label in incoming.items():
        old = primary.get(request)
        if old is None or (label["hit"] and (not old["hit"] or label["remaining"] < old["remaining"])):
            primary[request] = label


def _finalize_candidates(archive):
    validation = _validation_keys(archive)
    counts = Counter()
    matches = defaultdict(list)
    for menu in archive.menus:
        distinct, output = {}, []
        rows = sorted(menu["candidates"], key=lambda row: (row["kind"] != "hold", "probe_pair_id" not in row))
        for row in rows:
            if row["members"] is None or row.get("reuse_missing"):
                counts[row["status"]] += 1
                output.append(row)
                if "probe_pair_id" in row:
                    matches[row["probe_pair_id"]].append((menu, row))
                continue
            key = scene_key(menu, row["members"])
            row["validation"] |= _physical_key(menu["re"], row["members"]) in validation
            if key in distinct:
                first = distinct[key]
                _merge_continuation(first["continuation"], row["continuation"])
                first["duplicate_attempts"].append(
                    {name: row[name] for name in ("kind", "family", "radius", "sign", "provenance", "validation")}
                )
                counts["duplicate_attempts"] += 1
                continue
            measured = menu["state"] if row["kind"] == "hold" else archive.source_by_scene[key]
            row.update({name: measured[name] for name in ("fields", "valid", "native_verified")})
            row["observation_source"] = measured.get("observation_source", "archived_dense_teacher")
            row["measurements"] = {key: archive.measure(key, row) for key in menu["requests"]}
            row["status"] = (
                "measured" if any(m["measurable"] for m in row["measurements"].values()) else "required_support_missing"
            )
            row["duplicate_attempts"] = []
            if row["native_verified"]:
                for request, score in row["measurements"].items():
                    if score["success"]:
                        row["continuation"][request] = {"hit": True, "remaining": 0}
            distinct[key] = row
            counts[row["status"]] += 1
            counts[f"observation:{row['observation_source'].split(':')[0]}"] += 1
            output.append(row)
            if "probe_pair_id" in row:
                matches[row["probe_pair_id"]].append((menu, row))
        for index, row in enumerate(output):
            row["candidate_id"] = f"{menu['menu_id']}:candidate:{index:03d}"
        menu["candidates"] = output
    return counts, matches


def _match_response(matches):
    strata, unmatched = Counter(), []
    for pair_id, entries in matches.items():
        reason = None
        if len(entries) != 2:
            reason = "duplicate_or_unavailable_counterpart"
        elif not all(row["status"] == "measured" for _, row in entries):
            reason = "geometry_or_support_unavailable"
        elif any(row["accepted_radius"] < MIN_RADIUS for _, row in entries):
            reason = "zero_realized_move"
        elif entries[0][1]["validation"] != entries[1][1]["validation"]:
            reason = "validation_duplicate_quarantine"
        elif not np.isclose(entries[0][1]["accepted_radius"], entries[1][1]["accepted_radius"], rtol=0.0, atol=2e-8):
            reason = "different_realized_radius"
        if reason is None:
            support = [
                response_labels(observation_arrays(menu["state"]), observation_arrays(row)) for menu, row in entries
            ]
            fields = support[0][1] & support[1][1] & FIELD_LABEL_MASK
            operations = support[0][3] & support[1][3]
            if not fields.any():
                reason = "no_shared_fields"
        if reason is not None:
            unmatched.append(
                {
                    "probe_pair_id": pair_id,
                    "reason": reason,
                    "candidates": [row["candidate_id"] for _, row in entries],
                    "accepted_radii": [row["accepted_radius"] for _, row in entries],
                }
            )
            continue
        for menu, row in entries:
            row.update(matched=True, response_valid=fields.tolist(), response_operation_valid=operations.tolist())
            split = "validation" if row["validation"] else "fit"
            strata[f"{split}/{menu['count']}/{row['family']}/{row['kind']}/{row['sign']}"] += 1
    return dict(strata), unmatched


def build_rollout_bank(
    archive, choices, missing, reader, output, *, max_reads, batch_size, progress, runtime, validation_audit
):
    """Publish one immutable label set after all bounded public reads succeed."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if len(missing) > max_reads:
        raise ValueError(f"The frozen FIT collection requires {len(missing)} reads, exceeding {max_reads}")
    started = perf_counter()
    work, timing = _collect_missing(archive, reader, missing, batch_size=batch_size, progress=progress)
    candidate_counts, matches = _finalize_candidates(archive)
    strata, unmatched = _match_response(matches)
    summary = {
        "schema": SCHEMA,
        "partition": "FIT",
        "teacher": archive.teacher,
        "source_panel": str(archive.followup / "panel.json"),
        "original_response_bank": str(archive.original_bank),
        "archive_teacher_receipts": archive.receipts,
        "archive_methods": METHODS,
        "archive_draw": 0,
        "query_ids": archive.compiler.query_ids,
        "query_positions": archive.compiler.positions.tolist(),
        "query_cell_indices": archive.compiler.cell_indices.tolist(),
        "field_channels": archive.inherited["field_channels"],
        "field_units": archive.inherited["field_units"],
        "field_scales": archive.inherited["field_scales"],
        "operation_scales": archive.inherited["operation_scales"],
        "operation_supports": archive.inherited["operation_supports"],
        "pairs": archive.pairs,
        "joints": archive.joints,
        "probe_seed": PROBE_SEED,
        "probe_radii": RADII,
        "probe_choices": choices,
        "matched_strata": strata,
        "unmatched_probes": unmatched,
        "validation_audit": validation_audit,
        "candidate_counts": dict(candidate_counts),
        "menus": len(archive.menus),
        "max_candidates": max(len(menu["candidates"]) for menu in archive.menus),
        "max_members": max(menu["count"] for menu in archive.menus),
        "work": {**archive.work, **work},
        "timing_seconds": timing,
        "read_cap": max_reads,
        "runtime": runtime,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".thermal-fit-rollout-", dir=output.parent) as temp:
        staged = Path(temp) / "bank"
        staged.mkdir()
        with (
            (staged / MENUS).open("wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
            io.TextIOWrapper(compressed, encoding="utf-8") as stream,
        ):
            for menu in archive.menus:
                stream.write(json.dumps(menu, separators=(",", ":"), allow_nan=False) + "\n")
        summary.update(elapsed_seconds=perf_counter() - started, menu_bytes=(staged / MENUS).stat().st_size)
        atomic_write_json(staged / "bank.json", summary)
        staged.rename(output)
    return summary
