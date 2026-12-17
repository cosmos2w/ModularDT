"""Materialize accepted Thermal probes once and record every attempted change."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm

from honf_runtime.run_store import atomic_write_json

from ..native_design import _disk_contains
from ..native_observations import native_cell_center_stencil
from .assembly_bank import DOMAIN, FIELD_CHANNELS
from .local_assembly import FIELD_UNITS, LOCAL_COUNTS, conditions
from .local_assembly_assessment import read_records, write_records
from .response_bank import FIELD_LABEL_MASK, OPERATION_SUPPORTS, SCHEMA, response_labels, response_scales
from .response_bank_probes import PROBE_SEED, plan_probe_bases, plan_probes, required_rows, start_probe
from .transport_geometry import MEMBER_RANGE, TransportGeometry
from .transport_reader import TransportObservation

_OBSERVED = ("fields", "valid", "fluid", "native_support")
_DELTAS = ("field_delta", "label_valid", "operation_delta", "operation_valid")
_MAX_MEMBERS = max(LOCAL_COUNTS)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_round4_sources(data, panels, support):
    """Identify the literal inherited membership, task bounds and frozen teacher."""
    support = Path(support)
    fit_ids = tuple(_json(support / "fit_audit.json")["diagnostic_ids"])
    if fit_ids != tuple(state.case_id for state in data.diagnostic_states):
        raise ValueError("The FIT diagnostic membership differs from the Round-4 receipt")
    if _json(support / "normalization.json") != data.normalization:
        raise ValueError("The FIT physical and operation scales differ from the Round-4 receipt")
    expected = [(near.key, far.key) for near, far in data.magnitude_pairs]
    if [(row["near"], row["far"]) for row in read_records(support / "fit_magnitude_pairs.jsonl")] != expected:
        raise ValueError("FIT magnitude-pair order differs from Round 4")
    fit = {entry.key: entry.request.to_record() for family in data.fit_requests.values() for entry in family}
    saved_fit = {row["request_id"]: row["request"] for row in read_records(support / "fit_public_requests.jsonl")}
    if fit != saved_fit:
        raise ValueError("FIT support or interval closure differs from Round 4")
    assessment = support / "assessment"
    private = _json(assessment / "private_panel.json")
    for key, rows in (
        ("magnitudes", list(panels.magnitude_pairs)),
        ("joint_ids", list(panels.joint_ids)),
        ("small_ids", list(panels.small_ids)),
    ):
        saved = private[key]
        if key == "magnitudes":
            saved = [pair for pair in saved if pair["family"] == "magnitude"]
        if json.dumps(saved, sort_keys=True) != json.dumps(rows, sort_keys=True):
            raise ValueError(f"DEV {key} order differs from Round 4")
    saved_requests = {row["request_id"]: row for row in read_records(assessment / "public_requests.jsonl")}
    for key, item in panels.requests.items():
        if saved_requests[key] != {**item.to_record(), "seed_entropy": list(item.seed_entropy)}:
            raise ValueError(f"DEV {key} controls, interval or seed differs from Round 4")
    return _json(support / "preparation.json")["teacher"]


def _compatible(observation, base, geometry, members, compiler, identity):
    if (
        observation is None
        or observation.identity != identity
        or observation.member_ids != geometry.member_ids
        or not np.array_equal(observation.members, members)
        or observation.query_ids != compiler.query_ids
        or not np.array_equal(observation.cell_indices, compiler.cell_indices)
        or not np.array_equal(observation.positions, compiler.positions)
    ):
        raise ValueError(f"Response observation disagrees with the accepted scene and member order for {base.base_id}")


def missing_required(base, observation):
    return [
        [observation.query_ids[query], FIELD_CHANNELS[channel]]
        for query, channel in base.required_rows
        if not observation.valid[query, channel]
    ]


def _batch(reader, scenes, compiler, identity, totals, *, organization):
    results = reader.read_batch(
        [row[2] for row in scenes],
        [row[0].reynolds for row in scenes],
        member_ids=[row[1].member_ids for row in scenes],
        case_keys=[row[3] for row in scenes],
        organization=organization,
    )
    totals["timing"].update(reader.last_batch_timing)
    totals["work"].update(reader.last_batch_work)
    totals["work"].update(submitted_scenes=len(scenes), read_batches=1)
    for (base, geometry, members, _), observation in zip(scenes, results, strict=True):
        _compatible(observation, base, geometry, members, compiler, identity)
    return results


def _base_records(plan, compiler, reader, identity, totals, batch_size, progress):
    records, scenes, current, contexts = [], [], {}, {}
    for base in tqdm(plan.bases, desc="Thermal response starts", unit="base", disable=not progress):
        geometry = base.geometry(compiler)
        members, trace = start_probe(base, geometry)
        contexts[base.base_id] = (base, geometry)
        record = {
            "base_id": base.base_id,
            "partition": base.partition,
            "population": base.population,
            "source_row": base.source_row,
            "geometry_group": base.geometry_group,
            "count": base.count,
            "reynolds": base.reynolds,
            "controls": conditions(base.reynolds),
            "seed": base.seed,
            "member_ids": geometry.member_ids,
            "free": geometry.free.tolist(),
            "required_queries": base.required_queries,
            "required_rows": base.required_rows,
            "request_ids": base.request_ids,
            "axial_radii": base.axial_radii,
            "members": None if members is None else members.tolist(),
            "geometry": trace,
            "status": "geometry_failed" if members is None else "pending",
            "observation_row": None,
        }
        if members is not None:
            scenes.append((base, geometry, members, f"round5:{base.base_id}"))
        records.append(record)
    by_id = {record["base_id"]: record for record in records}
    for start in tqdm(
        range(0, len(scenes), batch_size), desc="Thermal response reads of starts", unit="batch", disable=not progress
    ):
        selection = scenes[start : start + batch_size]
        observations = _batch(reader, selection, compiler, identity, totals, organization=True)
        for (base, _, _, _), observation in zip(selection, observations, strict=True):
            record = by_id[base.base_id]
            missing = missing_required(base, observation)
            record.update(
                observation_row=len(current),
                missing_required=missing,
                status="required_support_missing" if missing else "measured",
            )
            current[base.base_id] = observation
    return records, contexts, current


def _save_label(record, base, origin, child, labels, *, allow_missing=False):
    field_delta, field_valid, operation_delta, operation_valid = response_labels(origin, child)
    record["label_row"] = len(labels)
    labels.append(
        (
            child,
            (child.members - origin.members) / MEMBER_RANGE,
            field_delta,
            field_valid,
            operation_delta,
            operation_valid,
        )
    )
    missing = [] if allow_missing else missing_required(base, child)
    if missing:
        record.update(status="required_support_missing", missing_required=missing)
    record.update(
        ownership_changed=int(np.count_nonzero(origin.fluid != child.fluid)),
        channels_lost=(origin.valid & ~child.valid).sum(axis=0).tolist(),
        channels_gained=(~origin.valid & child.valid).sum(axis=0).tolist(),
        field_support_counts=field_valid.sum(axis=0).tolist(),
        operation_support=operation_valid.tolist(),
    )


def _edit_records(records, contexts, current, compiler, reader, identity, totals, batch_size, progress):
    edits, labels, queued = [], [], []

    def flush():
        if not queued:
            return
        scenes, incidence = zip(*queued, strict=True)
        observations = _batch(reader, scenes, compiler, identity, totals, organization=False)
        for (base, _, _, _), row, child in zip(scenes, incidence, observations, strict=True):
            _save_label(row, base, current[base.base_id], child, labels)
        queued.clear()

    for record in tqdm(records, desc="Thermal finite edits", unit="base", disable=not progress):
        base_id = record["base_id"]
        if record["status"] != "measured":
            continue
        base, geometry = contexts[base_id]
        origin = current[base_id]
        hold = {
            "edit_id": f"{base_id}:hold",
            "base_id": base_id,
            "family": "hold",
            "axis": None,
            "pair_id": None,
            "radius": 0.0,
            "sign": 0,
            "status": "hold",
        }
        edits.append(hold)
        _save_label(hold, base, origin, origin, labels)
        endpoints = {origin.members.tobytes(): hold["edit_id"]}
        for probe in plan_probes(base, geometry, origin.members):
            info = {**probe.to_record(), "base_id": base_id, "status": "measured", "label_row": None}
            edits.append(info)
            next_members = probe.movement.members
            if next_members is None:
                info["status"] = "geometry_failed"
            elif next_members.tobytes() in endpoints or probe.movement.zero:
                info.update(
                    status="duplicate_or_zero", duplicate_of=endpoints.get(next_members.tobytes(), hold["edit_id"])
                )
            else:
                endpoints[next_members.tobytes()] = probe.edit_id
                queued.append(((base, geometry, next_members, f"round5:{probe.edit_id}"), info))
                if len(queued) == batch_size:
                    flush()
    flush()
    by_id = {row["edit_id"]: row for row in edits}
    for row in edits:
        if row["status"] == "duplicate_or_zero":
            row["duplicate_outcome"] = by_id[row["duplicate_of"]]["status"]
    return edits, labels


def _read_reuse_archive(support, data, identity):
    audit_path = support / "local_neighbor_audit.json"
    records_path = support / "local_neighbor_private.jsonl"
    arrays_path = support / "local_neighbor_observations.npz"
    if not records_path.is_file():
        return (), None, "records_unavailable"
    rows = read_records(records_path)
    if not audit_path.is_file() or not arrays_path.is_file():
        return rows, None, "archive_unavailable"
    audit = _json(audit_path)
    if audit["teacher"] != identity or tuple(audit["fit_case_ids"]) != data.fit_ids:
        return rows, None, "archive_provenance_mismatch"
    with np.load(arrays_path, allow_pickle=False) as source:
        names = (*_OBSERVED, "members", "member_offsets", "query_ids", "cell_indices", "positions")
        if not set(names).issubset(source.files):
            return rows, None, "archive_arrays_missing"
        arrays = {name: source[name] for name in names}
    compiler = data.compiler
    if (
        tuple(arrays["query_ids"]) != compiler.query_ids
        or not np.array_equal(arrays["cell_indices"], compiler.cell_indices)
        or not np.array_equal(arrays["positions"], compiler.positions)
    ):
        return rows, None, "archive_coordinates_mismatch"
    return rows, arrays, None


def _reused_observation(row, *, arrays, compiler, identity, state, valid_stencil):
    """Verify both accepted endpoints and native ownership before using old changed fields."""
    if row.get("observation_row") is None or row["forward_geometry"]["accepted_increment"] is None:
        return None, "changed_observation_unavailable"
    if (row["parent_source_row"], row["parent_geometry"], tuple(row["member_ids"])) != (
        state.source_row,
        state.group,
        tuple(state.member_ids),
    ):
        return None, "parent_or_member_ids_mismatch"
    original = row["request"]
    if (
        original["re"] != state.re
        or original["count"] != state.count
        or original["conditions"] != conditions(state.re)
        or any(original["domain"].get(name) != value for name, value in DOMAIN.items())
    ):
        return None, "controls_or_domain_mismatch"
    index = row["observation_row"]
    if not isinstance(index, int) or not 0 <= index < len(arrays["fields"]):
        return None, "changed_observation_index_mismatch"
    offsets = slice(*arrays["member_offsets"][index : index + 2])
    members = arrays["members"][offsets]
    if (
        members.shape != state.members.shape
        or not np.isfinite(members).all()
        or not np.array_equal(members - state.members, row["forward_geometry"]["accepted_increment"])
    ):
        return None, "accepted_endpoint_mismatch"
    request = compiler.parse(original)
    geometry = TransportGeometry.from_request(compiler, request, member_ids=state.member_ids)
    if geometry.check(state.members)[1] or geometry.check(members)[1]:
        return None, "old_required_geometry_mismatch"
    x, y = compiler.positions.T
    cx, cy = members[:, :2].T
    fluid = ~_disk_contains(x[:, None], y[:, None], cx, cy, DOMAIN["module_radius"]).any(axis=1)
    supported = fluid & valid_stencil
    fields = arrays["fields"][index]
    valid = supported[:, None] & np.isfinite(fields)
    if (
        not np.array_equal(arrays["fluid"][index], fluid)
        or not np.array_equal(arrays["native_support"][index], supported)
        or not np.array_equal(arrays["valid"][index], valid)
        or any(not valid[query, channel] for query, channel in required_rows(request))
    ):
        return None, "changed_support_mismatch"
    return TransportObservation(
        fields,
        valid,
        fluid,
        supported,
        members,
        tuple(row["member_ids"]),
        compiler.query_ids,
        compiler.cell_indices,
        compiler.positions,
        identity,
        {},
        {},
    ), None


def _append_reused(support, data, identity, contexts, bases, edits, labels, *, current):
    if support is None:
        return {"archive_unrequested": 1}
    records, arrays, archive_failure = _read_reuse_archive(Path(support), data, identity)
    counts = Counter(archive_rows=len(records))
    if archive_failure:
        counts[archive_failure] = len(records) if records else 1
        return dict(counts)
    accepted = {record["base_id"] for record in bases if record["status"] == "measured"}
    compiler = data.compiler
    xy = torch.as_tensor(compiler.positions, dtype=torch.float32)[None]
    lengths = xy.new_tensor([[DOMAIN["lx"], DOMAIN["ly"]]])
    stencil = native_cell_center_stencil(xy, lengths, nx=DOMAIN["nx"], ny=DOMAIN["ny"])
    valid_stencil = stencil.valid[0].numpy()
    for row in records:
        parent = row["parent_id"]
        if parent not in accepted or contexts[parent][0].population != "fit_factual":
            counts["parent_not_measured"] += 1
            continue
        base, _ = contexts[parent]
        origin = current[parent]
        child, failure = _reused_observation(
            row,
            arrays=arrays,
            compiler=compiler,
            identity=identity,
            state=data.fit_by_id[parent],
            valid_stencil=valid_stencil,
        )
        if failure:
            counts[failure] += 1
            continue
        record = {
            "edit_id": f"{parent}:round4:{row['neighbor_id']}",
            "base_id": parent,
            "family": "reused_mixed",
            "source_edit_id": row["neighbor_id"],
            "axis": None,
            "pair_id": None,
            "sign": 0,
            "radius": row["corruption_fraction"],
            "status": "reused",
            "geometry": row["forward_geometry"],
        }
        _save_label(record, base, origin, child, labels, allow_missing=True)
        edits.append(record)
        counts["reused"] += 1
        counts[f"radius_{record['radius']:.2f}"] += 1
    return dict(counts)


def _padded(array, length, axis=0):
    widths = [(0, 0)] * array.ndim
    widths[axis] = (0, length - array.shape[axis])
    return np.pad(array, widths)


def _stack(items, shape, dtype):
    return np.asarray(items, dtype=dtype) if items else np.empty((0, *shape), dtype=dtype)


def _pack_current(out, compiler, current, contexts):
    count, fields = FIELD_LABEL_MASK.shape
    observations = list(current.values())
    arrays = {
        name: _stack([getattr(value, name) for value in observations], shape, dtype)
        for name, shape, dtype in (
            ("fields", (count, fields), np.float32),
            ("valid", (count, fields), bool),
            ("fluid", (count,), bool),
            ("native_support", (count,), bool),
            ("module_mass", (count,), np.float32),
            ("environment_mass", (count,), np.float32),
            ("organization_available", (count,), bool),
        )
    }
    arrays.update(
        free=_stack([_padded(contexts[key][1].free, _MAX_MEMBERS) for key in current], (_MAX_MEMBERS, 3), bool),
        members=_stack([_padded(value.members, _MAX_MEMBERS) for value in observations], (_MAX_MEMBERS, 3), np.float64),
        shares=_stack(
            [_padded(value.shares, _MAX_MEMBERS, axis=1) for value in observations], (count, _MAX_MEMBERS), np.float32
        ),
        positions=compiler.positions,
        cell_indices=compiler.cell_indices,
    )
    np.savez(out / "current_observations.npz", **arrays)


def _pack_labels(out, labels, field_scales, operation_scales):
    count, fields = FIELD_LABEL_MASK.shape
    observations = [row[0] for row in labels]
    arrays = {
        name: _stack([getattr(value, name) for value in observations], shape, dtype)
        for name, shape, dtype in (
            ("fields", (count, fields), np.float32),
            ("valid", (count, fields), bool),
            ("fluid", (count,), bool),
            ("native_support", (count,), bool),
        )
    }
    arrays["valid"] &= FIELD_LABEL_MASK
    arrays["fields"][:, ~FIELD_LABEL_MASK] = np.nan
    arrays.update(
        members=_stack([_padded(value.members, _MAX_MEMBERS) for value in observations], (_MAX_MEMBERS, 3), np.float64),
        normalized_motion=_stack([_padded(row[1], _MAX_MEMBERS) for row in labels], (_MAX_MEMBERS, 3), np.float64),
    )
    for index, (name, shape, dtype) in enumerate(
        zip(
            _DELTAS,
            ((count, fields), (count, fields), (len(OPERATION_SUPPORTS),), (len(OPERATION_SUPPORTS),)),
            (np.float64, bool, np.float64, bool),
            strict=True,
        ),
        start=2,
    ):
        arrays[name] = _stack([row[index] for row in labels], shape, dtype)
    arrays["scaled_field_delta"] = (arrays["field_delta"] / field_scales).astype(np.float32)
    arrays["scaled_operation_delta"] = (arrays["operation_delta"] / operation_scales).astype(np.float32)
    np.savez(out / "edit_labels.npz", **arrays)


def prepare_response_bank(
    data,
    panels,
    reader,
    output,
    *,
    round4_support=None,
    batch_size=32,
    technical_bases=None,
    progress=True,
    runtime=None,
):
    """Write a single immutable bank from the declared factual and protected bases."""
    from .response_bank_diagnostics import preparation_diagnostics

    started = perf_counter()
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if batch_size < 1 or (technical_bases is not None and technical_bases < 1):
        raise ValueError("Positive batch and technical subset limits are required")
    output.parent.mkdir(parents=True, exist_ok=True)
    if round4_support is not None:
        expected_teacher = check_round4_sources(data, panels, round4_support)
    identity = reader.identity
    if round4_support is not None and identity != expected_teacher:
        raise ValueError("The restored teacher differs from the frozen Round-4 identity")
    plan = plan_probe_bases(data, panels, limit=technical_bases)
    totals = {key: Counter() for key in ("timing", "work")}
    records, contexts, current = _base_records(plan, data.compiler, reader, identity, totals, batch_size, progress)
    edits, labels = _edit_records(
        records, contexts, current, data.compiler, reader, identity, totals, batch_size, progress
    )
    reuse = _append_reused(round4_support, data, identity, contexts, records, edits, labels, current=current)
    field_scales, operation_scales, scale_receipt = response_scales(data.normalization)
    diagnostic_ids = tuple(state.case_id for state in data.diagnostic_states)
    rank, support = preparation_diagnostics(records, edits, labels, diagnostic_ids, field_scales)
    metadata = {
        "schema": SCHEMA,
        "teacher": identity,
        "physical_normalization": data.normalization["physical"],
        "field_scales": field_scales.tolist(),
        "operation_scales": operation_scales.tolist(),
        "scales": scale_receipt,
        "fit_diagnostic_ids": diagnostic_ids,
        "fit_pairs": plan.fit_pairs,
        "dev_pairs": plan.dev_pairs,
        "dev_joints": plan.dev_joints,
        "probe_seed": PROBE_SEED,
        "technical_bases": technical_bases,
        "query_ids": data.compiler.query_ids,
        "query_area": DOMAIN["lx"] * DOMAIN["ly"] / len(data.compiler.query_ids),
        "operation_supports": OPERATION_SUPPORTS,
        "field_label_mask": FIELD_LABEL_MASK.tolist(),
        "field_channels": FIELD_CHANNELS,
        "field_units": FIELD_UNITS,
        "domain": DOMAIN,
        "member_range": MEMBER_RANGE.tolist(),
        "member_units": ["dataset length", "dataset length", "dataset power"],
        "round4_support": None if round4_support is None else str(Path(round4_support).resolve()),
    }
    receipt = {
        "teacher": identity,
        "support": support,
        "round4_reuse": reuse,
        "work": totals["work"],
        "timing_seconds": totals["timing"],
        "test_payload_reads": 0,
        "canonical_validation_payload_reads": 0,
        "batch_size": batch_size,
        "runtime": runtime or {},
        "technical_bases": technical_bases,
    }
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "bank"
        stage.mkdir()
        _pack_current(stage, data.compiler, current, contexts)
        _pack_labels(stage, labels, field_scales, operation_scales)
        write_records(stage / "base_attempts.jsonl", records)
        write_records(stage / "edit_attempts.jsonl", edits)
        edit_metadata = ("edit_id", "base_id", "family", "radius", "sign", "axis", "pair_id", "label_row")
        write_records(
            stage / "usable_edits.jsonl",
            (
                {name: row[name] for name in edit_metadata}
                for row in edits
                if row["status"] in ("measured", "hold", "reused")
            ),
        )
        write_records(stage / "rank_by_base.jsonl", rank)
        write_records(
            stage / "public_requests.jsonl",
            ({"request_id": key, "request": request.to_record()} for key, request in plan.requests.items()),
        )
        atomic_write_json(stage / "bank.json", metadata)
        receipt.update(
            elapsed_seconds=perf_counter() - started, bank_bytes=sum(path.stat().st_size for path in stage.iterdir())
        )
        atomic_write_json(stage / "preparation.json", receipt)
        stage.rename(output)
    return receipt
