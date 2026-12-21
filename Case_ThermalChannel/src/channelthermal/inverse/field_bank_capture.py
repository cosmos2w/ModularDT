"""Stage paid full-native frozen observations for Round 11 TRAIN intervention slots."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_interventions import InterventionSlot

from .field_interventions import intervention_record, intervention_supports, thermal_balanced_slots, thermal_targeted_slot
from .inventory_bank import read_rows, write_json, write_rows
from .inventory_capture import _append_receipt
from .inventory_solver import physical_identity
from .joint_bank_teacher import JointTeacherReader
from .spatial_bank import family_scale, load_authority
from .spatial_conditions import FACTOR_MASK, XY
from .spatial_response_pairs import _window_pool

PER_SOURCE_LIMIT = 64


@dataclass(frozen=True, slots=True)
class ThermalAuthority:
    r9: Path
    inventory: dict
    scales: dict
    membership: dict
    sources: tuple
    edits: tuple
    begin: np.ndarray
    end: np.ndarray
    outgoing: dict

    @property
    def monitor(self):
        return tuple(index for index, source in enumerate(self.sources) if source["monitor"])


def thermal_authority(r9):
    r9 = Path(r9).resolve()
    inventory = json.loads((r9 / "bank/inventory.json").read_text())
    scales = json.loads((r9 / "bank/scales.json").read_text())
    membership, sources, edits, begin, end, outgoing = load_authority(inventory["authority"])
    return ThermalAuthority(r9, inventory, scales, membership, tuple(sources), tuple(edits), begin, end, outgoing)


def _charged(path):
    return read_rows(path) if path.is_file() else []


def child_fields(path, *, ids=None):
    result = {}
    for shard in sorted(Path(path).glob("children_*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            saved_ids = data["ids"].tolist()
            indices = [index for index, ident in enumerate(saved_ids) if ids is None or ident in ids]
            if not indices:
                continue
            fields = data["fields"]
            valid = np.unpackbits(data["valid_bits"], axis=1, count=fields.shape[1] * fields.shape[2],
                                  bitorder="little").reshape(fields.shape).astype(bool)
            for index in indices:
                ident = saved_ids[index]
                if ident in result:
                    raise ValueError(f"Repeated child field {ident}")
                result[ident] = (fields[index], valid[index])
    return result


def _saved_ids(path):
    seen = set()
    for shard in sorted(Path(path).glob("children_*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            identities = data["ids"].tolist()
            if len(set(identities)) != len(identities) or seen.intersection(identities):
                raise ValueError("A saved intervention name has multiple child fields")
            seen.update(identities)
    return seen


def _write_shard(path, rows, observations):
    fields = np.stack([item[0] for item in observations])
    valid = np.stack([item[1] for item in observations])
    if fields.shape != (len(rows), *FACTOR_MASK.shape) or valid.shape != fields.shape:
        raise ValueError("Full native observations must align with every issued geometry")
    if np.any(valid & ~FACTOR_MASK) or not np.isfinite(fields[valid]).all():
        raise ValueError("Native field validity changed during a paid child read")
    pending = path.with_suffix(".part")
    with pending.open("wb") as stream:
        np.savez(stream, ids=np.array([row["attempt_id"] for row in rows]), fields=fields,
                 valid_bits=np.packbits(valid.reshape(len(rows), -1), axis=1, bitorder="little"))
    pending.replace(path)
    return int(valid.sum()), int(np.count_nonzero(~valid & FACTOR_MASK))


def capture_children(round1, output, settings, rows, all_attempts, *, device, batch, limits, publication=None,
                     reader=None, saved_ids=None):
    """Use one existing native read path. A failed or interrupted dispatch still consumes its slot."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ledger = output / "honf_attempts.jsonl"
    receipts = output / "batches.jsonl"
    sources_by_id = {row["attempt_id"]: row["source_index"] for row in all_attempts}
    saved = _saved_ids(output) if saved_ids is None else saved_ids
    initial_saved = len(saved)
    paid = _charged(ledger)
    used_keys = {record["task"] for record in paid}
    if not saved <= used_keys <= sources_by_id.keys():
        raise ValueError("Saved native fields and charged child inputs do not match the committed slot plans")
    used = Counter(sources_by_id[record["task"]] for record in paid)
    pending = sorted((row for row in rows if row["legal"] and row["attempt_id"] not in used_keys),
                     key=lambda row: (len(row["members"]), row["source_index"], row["slot"]))
    remaining = Counter(row["source_index"] for row in pending)
    if any(used[index] + remaining[index] > limits[index] for index in used.keys() | remaining.keys()):
        raise ValueError("The requested native child reads exceed a source's charged-slot allocation")
    if not pending:
        return {"new_reads": 0, "charged": len(paid), "saved": len(saved), "seconds": 0.}
    if reader is None:
        torch.use_deterministic_algorithms(True)
        reader = JointTeacherReader(round1, settings["checkpoint"], device=device, expected=settings,
                                    ledger=ledger, quota=sum(limits.values()))
    hardware = dict(device=str(reader.native.device), torch=str(torch.__version__), cuda=torch.version.cuda)
    if reader.native.device.type == "cuda":
        properties = torch.cuda.get_device_properties(reader.native.device)
        hardware.update(name=properties.name, uuid=str(properties.uuid))
    started = perf_counter()
    successful, available, unavailable = 0, 0, 0
    for offset in range(0, len(pending), batch):
        group = pending[offset:offset + batch]
        path = output / f"children_{len(paid) + offset:06d}.npz"
        began = perf_counter()
        keys = [row["attempt_id"] for row in group]
        before = reader.counter.dense_attempts
        try:
            observations = reader.observe(group)
            current_available, current_unavailable = _write_shard(path, group, observations)
        except Exception as exc:
            _append_receipt(receipts, {"status": "failed", "inputs": keys, "error": str(exc),
                                       "charged": reader.counter.dense_attempts - before,
                                       "seconds": perf_counter() - began, **hardware})
            raise
        available += current_available
        unavailable += current_unavailable
        successful += len(group)
        _append_receipt(receipts, {"status": "saved", "inputs": keys, "shard": path.name,
                                   "charged": len(group), "available_values": current_available,
                                   "unavailable_permitted_values": current_unavailable,
                                   "native_work": reader.native.last_batch_work, "native_timing": reader.native.last_batch_timing,
                                   "seconds": perf_counter() - began, **hardware})
        if publication is not None:
            publication(group, observations)
        if offset == 0 or offset % (batch * 32) == 0 or successful == len(pending):
            print(f"Round 11 frozen children {successful}/{len(pending)} in {perf_counter() - started:.1f}s", flush=True)
    return {"new_reads": successful, "charged": len(paid) + successful, "saved": initial_saved + successful,
            "available_values": available, "unavailable_permitted_values": unavailable,
            "reader": reader.native.identity, "device": hardware, "seconds": perf_counter() - started}


def _plan_balanced(authority, indices, first_slot, slots, excluded):
    seen = set(excluded)
    result = []
    for ordinal in indices:
        source = authority.sources[ordinal]
        rows = thermal_balanced_slots(source, ordinal, first_slot=first_slot, count=slots, excluded=seen)
        for proposal, sites in rows:
            if proposal.identity is not None:
                seen.add(proposal.identity)
            result.append(intervention_record(source, ordinal, proposal, sites))
    return result


def source_fields(authority, indices, capture=None):
    """Reuse aligned frozen source fields without touching private routes or recapturing parents."""
    wanted = {authority.sources[index]["capture_id"]: index for index in indices}
    result = {}
    for shard in sorted(Path(capture or authority.r9 / "capture").glob("sources_*.npz")):
        with np.load(shard, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            if metadata["teacher"] != authority.inventory["frozen_reader"]:
                raise ValueError("The saved parent uses a different frozen field observer")
            if not any(row["capture_id"] in wanted for row in metadata["rows"]):
                continue
            fields, valid = data["fields"], data["valid"]
            for idx, row in enumerate(metadata["rows"]):
                ordinal = wanted.get(row["capture_id"])
                if ordinal is None:
                    continue
                expected = authority.sources[ordinal]
                if ordinal in result or any(row[key] != expected[key] for key in ("members", "member_ids", "reynolds")):
                    raise ValueError("A previous Thermal source capture changed physical coordinates or controls")
                if np.any(valid[idx] & ~FACTOR_MASK) or fields[idx].shape != FACTOR_MASK.shape:
                    raise ValueError("The saved Thermal parent lacks the common native factors")
                result[ordinal] = (fields[idx], valid[idx])
    if result.keys() != set(indices):
        raise ValueError("Missing original frozen fields on requested Forward TRAIN parents")
    return result


def _restore_intervention(row):
    return InterventionSlot(row["slot"], row["family"], row["resource_law"], row["intended_size_regime"], row["sign"],
                            np.asarray(row["members"], float), row["physical_id"],
                            np.asarray(row["nominal_normalized_motion"], float), row["static_attempts"],
                            row["geometry_repaired"], row["rejections"], row["read_strategy"], row["targeted_search"])


def child_slots(output):
    rows = [row for path in sorted(Path(output).glob("slots_*.jsonl")) for row in read_rows(path)]
    if len({row["attempt_id"] for row in rows}) != len(rows):
        raise ValueError("Two saved plans assign different work to the same child slot")
    return rows


def _capture_stage(authority, round1, output, indices, first_slot, slots, *, device, batch, plan_only, prefix=""):
    path = output / f"slots_{prefix}{first_slot:02d}_{first_slot + slots - 1:02d}.jsonl"
    all_attempts = child_slots(output)
    if path.is_file():
        rows = read_rows(path)
    else:
        seen = {physical_identity(row["members"], row["reynolds"], unordered=True) for row in authority.sources}
        seen.update(row["physical_id"] for row in all_attempts if row["legal"])
        rows = _plan_balanced(authority, indices, first_slot, slots, seen)
        write_rows(path, rows)
        all_attempts.extend(rows)
    expected = [(idx, slot) for idx in indices for slot in range(first_slot, first_slot + slots)]
    if [(row["source_index"], row["slot"]) for row in rows] != expected:
        raise ValueError("The saved intervention plan does not match the exposed sources and slot bounds")
    summary = _inventory(rows)
    if not plan_only:
        limits = dict.fromkeys((row["source_index"] for row in all_attempts), PER_SOURCE_LIMIT)
        limits.update(dict.fromkeys(indices, first_slot + slots))
        receipt = capture_children(round1, output, authority.inventory["frozen_reader"], rows, all_attempts,
                                   device=device, batch=batch, limits=limits)
        summary.update(receipt)
    write_json(output / f"{path.stem}_{'plan' if plan_only else 'receipt'}.json", summary)
    return summary


def _inventory(rows):
    diagnostics = Counter()
    rejection = Counter()
    for row in rows:
        diagnostics["slots"] += 1
        diagnostics["static_constructions"] += row["static_attempts"]
        diagnostics.update({f"planned_{row['family']}": 1, f"planned_{row['resource_law']}": 1})
        rejection.update(row["rejections"])
        if not row["legal"]:
            diagnostics["statically_blocked"] += 1
            continue
        distance = row["executed_spatial_distance"]
        diagnostics.update({f"legal_{row['family']}": 1, f"legal_{row['resource_law']}": 1})
        diagnostics["legal"] += 1
        diagnostics["geometry_repaired"] += row["geometry_repaired"]
        diagnostics["actual_exact_total"] += row["exactly_conserved"]
        diagnostics["actual_wide"] += distance > .10
        diagnostics["actual_medium"] += .04 <= distance <= .10
    return {**diagnostics, "rejections": dict(rejection), "sources": len({row["source_id"] for row in rows})}


def first_stage(authority, round1, output, *, device, batch, plan_only=False):
    """Stop at the immutable 35 exposed FIT sources' first 32 intervention slots."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "capture.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _capture_stage(authority, round1, output, authority.monitor, 0, 32,
                              device=device, batch=batch, plan_only=plan_only)


def _target_observables(authority, ordinal, parent, margins):
    """Use selected native footprints and confidence bounds to summarize earlier reads."""
    _, valid = parent
    owner = tuple(sorted(tuple(member[:2]) for member in authority.sources[ordinal]["members"]))
    windows = _window_pool()[0]
    rng = np.random.default_rng([20261221, ordinal, 117])
    records, spatial = [], []
    for factor, dimension in ((0, "velocity"), (4, "temperature")):
        available = windows[valid[windows, factor].all(1)]
        scale = family_scale(authority.scales, dimension, 8, 8)
        for sites in available[rng.permutation(len(available))[:12]]:
            uniform = np.full(len(sites), 1. / len(sites))
            radial = np.square(XY[sites] - XY[sites].mean(0)).sum(1)
            directions = [*XY[sites].T, radial > np.median(radial)]
            records.append((sites, factor, uniform, scale, margins.component(sites, factor, uniform, (owner,))))
            for axis in directions:
                centered = axis - np.mean(axis)
                norm = float(np.sqrt(np.mean(np.square(centered))))
                if norm:
                    weights = uniform * centered / norm
                    spatial.append(len(records))
                    records.append((sites, factor, weights, scale, margins.component(sites, factor, weights, (owner,))))
    return tuple(records), tuple(spatial)


def _summarize_child(parent, child, operators):
    after, available = child
    before, _ = parent
    result = []
    for sites, factor, weights, scale, error in operators:
        if not available[sites, factor].all() or not np.isfinite(error):
            result.append(np.nan)
            continue
        delta = float((after[sites, factor].astype(float) - before[sites, factor]) @ weights)
        result.append(np.sign(delta) * max(0., abs(delta) - error) / scale)
    return np.asarray(result)


def _targeted_stage(authority, round1, output, capture, indices, *, device, batch, prefix=""):
    from .field_bank_diagnostics import training_margins

    observers = source_fields(authority, indices, capture)
    calibration = training_margins(authority, capture)
    all_attempts = child_slots(output)
    relevant_ids = {row["attempt_id"] for row in all_attempts if row["source_index"] in indices and row["legal"]}
    paid_children = child_fields(output, ids=relevant_ids)
    all_saved_ids = _saved_ids(output)
    history = {index: [] for index in indices}
    summaries = {index: [] for index in indices}
    observed = {index: _target_observables(authority, index, observers[index], calibration) for index in indices}
    supports = {idx: intervention_supports(authority.sources[idx], idx) for idx in indices}

    def update_history(rows, results):
        for row, result in zip(rows, results, strict=True):
            idx = row["source_index"]
            history[idx].append(_restore_intervention(row))
            summaries[idx].append(_summarize_child(observers[idx], result, observed[idx][0]))
            all_saved_ids.add(row["attempt_id"])

    baseline = [row for row in all_attempts if row["slot"] < 48 and row["attempt_id"] in paid_children]
    update_history(baseline, (paid_children[row["attempt_id"]] for row in baseline))
    seen = {physical_identity(row["members"], row["reynolds"], unordered=True) for row in authority.sources}
    seen.update(row["physical_id"] for row in all_attempts if row["legal"])
    limits = {idx: PER_SOURCE_LIMIT for idx in {row["source_index"] for row in all_attempts} | set(indices)}
    reader = None
    inventory, receipts = [], []
    for slot in range(48, 64):
        path = output / f"slots_{prefix}{slot:02d}_{slot:02d}.jsonl"
        if path.is_file():
            rows = read_rows(path)
        else:
            rows = []
            for idx in indices:
                proposal, sites = thermal_targeted_slot(authority.sources[idx], idx, slot, history[idx], summaries[idx],
                                                       spatial_components=observed[idx][1], supports=supports[idx],
                                                       excluded=seen)
                if proposal.identity is not None:
                    seen.add(proposal.identity)
                rows.append(intervention_record(authority.sources[idx], idx, proposal, sites))
            write_rows(path, rows)
            all_attempts.extend(rows)
        if [row["source_index"] for row in rows] != list(indices) or any(row["slot"] != slot for row in rows):
            raise ValueError("Saved targeted instructions differ from the admitted source and slot order")
        existing = [row for row in rows if row["attempt_id"] in paid_children]
        update_history(existing, (paid_children[row["attempt_id"]] for row in existing))
        if reader is None and any(row["legal"] and row["attempt_id"] not in all_saved_ids for row in rows):
            torch.use_deterministic_algorithms(True)
            settings = authority.inventory["frozen_reader"]
            reader = JointTeacherReader(round1, settings["checkpoint"], device=device, expected=settings,
                                        ledger=output / "honf_attempts.jsonl", quota=sum(limits.values()))
        receipt = capture_children(round1, output, authority.inventory["frozen_reader"], rows, all_attempts,
                                   device=device, batch=batch, limits=limits, publication=update_history,
                                   reader=reader, saved_ids=all_saved_ids)
        receipts.append(receipt)
        inventory.extend(rows)
    summary = {**_inventory(inventory), "new_reads": sum(row["new_reads"] for row in receipts),
               "charged_all_stages": receipts[-1]["charged"], "saved_all_stages": receipts[-1]["saved"],
               "seconds_native_dispatch": sum(row["seconds"] for row in receipts)}
    write_json(output / f"{prefix}targeted_slots_receipt.json", summary)
    return summary


def finish_exposed(authority, round1, output, capture, *, device, batch):
    """Add the two matched late tranches after the exposed first-32 review."""
    output = Path(output)
    with (output / "capture.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        balanced = _capture_stage(authority, round1, output, authority.monitor, 32, 16,
                                  device=device, batch=batch, plan_only=False)
        targeted = _targeted_stage(authority, round1, output, capture, authority.monitor, device=device, batch=batch)
        return {"balanced": balanced, "targeted": targeted}


def finish_training(authority, round1, output, capture, *, device, batch):
    """Extend the same reader ledger and shards to the remaining original FIT sources."""
    output = Path(output)
    indices = tuple(i for i in range(len(authority.sources)) if i not in authority.monitor)
    with (output / "capture.lock").open("a+b") as lock:
        exposed = {(row["source_index"], row["slot"]) for row in child_slots(output)
                   if row["source_index"] in authority.monitor}
        if exposed != {(i, slot) for i in authority.monitor for slot in range(PER_SOURCE_LIMIT)}:
            raise ValueError("Exposed source inventory is incomplete")
        options = dict(device=device, batch=batch, prefix="remaining_")
        balanced = _capture_stage(authority, round1, output, indices, 0, 48, plan_only=False, **options)
        targeted = _targeted_stage(authority, round1, output, capture, indices, **options)
        return {"balanced": balanced, "targeted": targeted}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--round1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--plan-only", action="store_true")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--finish-exposed", action="store_true")
    phase.add_argument("--finish-training", action="store_true")
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    authority = thermal_authority(args.r9)
    if args.finish_exposed or args.finish_training:
        if args.capture is None or args.plan_only:
            parser.error("Finishing a tranche requires --capture and performs paid observations")
        finish = finish_exposed if args.finish_exposed else finish_training
        result = finish(authority, args.round1, args.output, args.capture, device=args.device, batch=args.batch)
    else:
        result = first_stage(authority, args.round1, args.output, device=args.device, batch=args.batch,
                             plan_only=args.plan_only)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
