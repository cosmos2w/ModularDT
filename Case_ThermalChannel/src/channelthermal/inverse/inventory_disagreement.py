"""Compare the frozen teacher with independent fields on each primary first legal draw."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from honf_inverse_core.assembly.inventory_network import CONFIGURATIONS

from .inventory_assessment import MAIN
from .inventory_bank import read_rows, write_json, write_rows
from .inventory_capture import InventoryCapture, _append_receipt
from .inventory_packets import check_packet
from .inventory_solver import physical_identity
from .inventory_verification import field_scores
from .multiregion_reader import MultiregionReader


SOLVER_EVALUATED = ("held", "passed", "physical_rejection")
LEGAL_SERIALIZED = (*SOLVER_EVALUATED, "unverified_solver", "unsupported_support")


@dataclass(frozen=True)
class FirstLegal:
    packet: dict
    source: dict
    draw: dict | None

    @property
    def identity(self):
        p = self.packet
        return (p["panel"], p["configuration"], p["model_seed"], p["packet_id"])

    @property
    def read_identity(self):
        draw = self.draw
        return dict(comparison=self.identity, draw_index=draw["index"], physical_id=draw["physical_id"],
                    member_ids=draw["member_ids"])


def _first_legal(draws):
    if [draw["index"] for draw in draws] != list(range(8)):
        raise ValueError("Each primary packet must preserve the original eight draw indices.")
    for draw in draws:
        if draw["legal"] and draw["verification_status"] in LEGAL_SERIALIZED:
            return draw
    return None


def _select_primary(scored, bank, *, panels=MAIN, configurations=tuple(CONFIGURATIONS), seeds=(0, 1, 2)):
    sources, packets = {}, {}
    for panel in panels:
        path = bank / panel
        for source in read_rows(path / "sources.jsonl"):
            sources[(panel, source["source_id"])] = source
        for packet in read_rows(path / "packets.jsonl"):
            packets[(panel, packet["packet_id"])] = packet
    wanted = {(panel, config, seed, packet) for panel, packet in packets for config in configurations for seed in seeds}
    records = []
    seen = set()
    with Path(scored).open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["assay"] != "autonomous" or record["panel"] not in panels:
                continue
            if record["configuration"] not in configurations or record["model_seed"] not in seeds:
                continue
            panel = record["panel"]
            source = sources[(panel, record["source_id"])]
            packet = packets[(panel, record["packet_id"])]
            if (record["epoch"] != 1000 or record.get("keep_inventory", False)
                    or record["family_id"] != source["family_id"]
                    or any(record[k] != packet[k] for k in ("rows", "stratum", "source_id"))):
                raise ValueError(f"Source or packet differs from the original primary design: {record['packet_id']}.")
            check_packet(packet["rows"])
            draw = _first_legal(record["draws"])
            if draw is not None:
                if draw.get("diagnostic_record", False) or draw.get("zero_noise", False):
                    raise ValueError(f"Privileged draw found in autonomous packet {packet['packet_id']}.")
                identity = physical_identity(draw["members"], source["reynolds"])
                if identity != draw["physical_id"] or len(draw["member_ids"]) != len(draw["members"]):
                    raise ValueError(f"First legal geometry differs from its recorded identity: {identity}.")
            first = FirstLegal({k: v for k, v in record.items() if k != "draws"}, source, draw)
            if first.identity in seen:
                raise ValueError(f"Repeated autonomous comparison {first.identity}.")
            seen.add(first.identity)
            records.append(first)
    if wanted != seen:
        raise ValueError(f"Primary scored ledger is incomplete: {len(wanted - seen)} missing, {len(seen - wanted)} extra.")
    return records


def _save_fields(path, cases, observations):
    identities = [case.read_identity for case in cases]
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez(stream, identities=np.asarray(json.dumps(identities, separators=(",", ":"))),
                 fields=np.stack([item.fields for item in observations]), valid=np.stack([item.valid for item in observations]))
    pending.replace(path)


def _read_children(cases, output, reader, batch_size):
    """Each cached result binds the exact first legal edit, even after an interrupted batch."""
    folder = output / "fields"
    folder.mkdir(parents=True, exist_ok=True)
    parts = sorted(folder.glob("children_*.npz"))
    before = 0
    for part in parts:
        with np.load(part, allow_pickle=False) as data:
            observed = json.loads(data["identities"].item())
        expected = [case.read_identity for case in cases[before:before + len(observed)]]
        if observed != json.loads(json.dumps(expected)):
            raise ValueError(f"Readout already binds a different ordered set of exact final layouts in {part}.")
        before += len(observed)
    for offset in range(before, len(cases), batch_size):
        batch = cases[offset:offset + batch_size]
        keys = ["/".join(map(str, case.identity)) + f"/{case.draw['index']}" for case in batch]
        part = folder / f"children_{offset:05d}.npz"
        members = [case.draw["members"] for case in batch]
        member_ids = [case.draw["member_ids"] for case in batch]
        t0, charged = perf_counter(), reader.counter.dense_attempts
        record = dict(shard=part.name, reads=len(batch), first=offset)
        try:
            observations = reader.read(keys, members, [case.source["reynolds"] for case in batch], member_ids,
                                       organization=False)
            if any(tuple(ids) != observed.member_ids or not np.array_equal(layout, observed.members)
                   for ids, layout, observed in zip(member_ids, members, observations, strict=True)):
                raise ValueError("The frozen reader returned different original member records.")
            _save_fields(part, batch, observations)
        except Exception as error:
            _append_receipt(output / "dispatches.jsonl", dict(
                record, status="failed", seconds=perf_counter() - t0,
                layout_attempts=reader.counter.dense_attempts - charged, message=str(error)))
            raise
        _append_receipt(output / "dispatches.jsonl", dict(
            record, status="saved", seconds=perf_counter() - t0, layout_attempts=reader.counter.dense_attempts - charged,
            timings=reader.native.last_batch_timing, work=reader.native.last_batch_work))
        parts.append(part)
    return parts


def _join_case(case, field_source=None, child=None):
    packet, source, draw = case.packet, case.source, case.draw
    row = {k: packet[k] for k in ("panel", "stratum", "packet_id", "source_id", "family_id",
                                 "configuration", "model_seed", "epoch", "rows")}
    row["source_count"] = len(source["members"])
    row["capture_id"] = source["capture_id"]
    if draw is None:
        return dict(row, disposition="no_legal_draw", first_legal_index=None)
    child_field, child_valid = child
    teacher = field_scores(packet["rows"], np.asarray(field_source.fields, dtype=np.float64), field_source.valid,
                           np.asarray(child_field, dtype=np.float64), child_valid)
    physical_status = draw["verification_status"]
    evaluated = physical_status in SOLVER_EVALUATED
    physical = draw["pass"] if evaluated else None
    held = bool(draw.get("physical_hold", draw["kind"] == "hold"))
    agreement = {
        (True, True): "matched_field_pass",
        (False, False): "matched_field_fail",
        (True, False): "teacher_pass_physical_fail",
        (False, True): "teacher_fail_physical_pass",
    }
    if physical_status == "unsupported_support":
        disposition = "unsupported_physical"
    elif not evaluated:
        disposition = "unresolved_physical"
    elif not all(term["valid"] for term in teacher["physical_margins"].values()):
        disposition = "unsupported_teacher"
    else:
        disposition = agreement[teacher["pass"], physical]
    return dict(row, first_legal_index=draw["index"], final_count=len(draw["members"]), mechanism=draw["kind"],
                physical_id=draw["physical_id"], child_members=draw["members"], child_member_ids=draw["member_ids"],
                held=held, disposition=disposition,
                teacher_field_test=teacher, physical_field_pass=physical, physical_status=physical_status,
                physical_changes=draw["physical_changes"], physical_margins=draw["physical_margins"], solver=draw["solver"])


def _join(records, parts, sources):
    def frozen_children():
        for path in parts:
            with np.load(path, allow_pickle=False) as batch:
                yield from zip(batch["fields"], batch["valid"], strict=True)

    children = frozen_children()
    for case in records:
        if case.draw is None:
            yield _join_case(case)
        else:
            yield _join_case(case, sources[case.source["capture_id"]], next(children))
    if next(children, None) is not None:
        raise ValueError("Extra frozen field predictions after all first legal draws were consumed.")


def _count(rows):
    summary = defaultdict(Counter)
    for row in rows:
        count = row.get("final_count")
        delta = "no_legal_draw" if count is None else str(count - row["source_count"])
        keys = [("all",), (row["panel"],), (row["panel"], row["stratum"]),
                (row["panel"], row["stratum"], delta), (row["panel"], row["stratum"], "count", str(count))]
        if count is not None:
            keys.append((row["panel"], "mechanism", row["mechanism"]))
            if row["held"]:
                keys.append((row["panel"], "holds"))
        for key in keys:
            summary["/".join(key)][row["disposition"]] += 1
    return {key: dict(value) for key, value in summary.items()}


def assess(round_root, scored, output, read_settings, *, device, batch_size=16, quota=30_000, panels=MAIN):
    """Charge every full child read and preserve field and solver outcomes separately."""
    started, cpu = perf_counter(), process_time()
    root, output = Path(round_root), Path(output)
    records = _select_primary(scored, root / "bank", panels=panels)
    cases = [case for case in records if case.draw is not None]
    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")
    output.mkdir(parents=True, exist_ok=True)
    settings = json.loads(Path(read_settings).read_text())
    capture = InventoryCapture(root / "capture")
    starts = {}
    for case in cases:
        source = case.source
        key = source["capture_id"]
        frozen = starts.get(key)
        if frozen is None:
            frozen = starts[key] = capture[key].field
        if (tuple(source["member_ids"]) != frozen.member_ids or not np.array_equal(source["members"], frozen.members)
                or capture.rows[key]["reynolds"] != source["reynolds"] or frozen.identity != settings["teacher"]):
            raise ValueError(f"Cached frozen source {key} has different identities or teacher settings.")
    ledger = output / "honf_attempts.jsonl"
    reader = MultiregionReader(settings["round1"], settings["teacher"]["checkpoint"], device=device,
                              ledger=ledger, quota=quota, expected=settings["teacher"])
    parts = _read_children(cases, output, reader, batch_size)
    rows = list(_join(records, parts, starts))
    write_rows(output / "comparisons.jsonl", rows)
    attempts = read_rows(ledger) if ledger.exists() else []
    work = read_rows(output / "dispatches.jsonl") if (output / "dispatches.jsonl").exists() else []
    runtime = dict(device=str(device), torch=str(torch.__version__), cuda=torch.version.cuda)
    if reader.native.device.type == "cuda":
        properties = torch.cuda.get_device_properties(reader.native.device)
        runtime.update(device_name=properties.name, device_uuid=str(getattr(properties, "uuid", "")))
    receipt = dict(scored=str(Path(scored).resolve()), **runtime, teacher=reader.native.identity,
                   requested_comparisons=len(records), legal_child_reads=len(cases),
                   charged_attempts=attempts[-1]["charged"] if attempts else 0,
                   current_process_attempts=reader.counter.dense_attempts,
                   full_native_queries=sum(entry["work"]["native_fluid_queries"] for entry in work if entry["status"] == "saved"),
                   read_seconds=sum(entry["seconds"] for entry in work),
                   elapsed_seconds=perf_counter() - started, cpu_seconds=process_time() - cpu, counts=_count(rows))
    write_json(output / "summary.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--read-settings", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--quota", type=int, default=30_000)
    parser.add_argument("--panels", choices=MAIN, nargs="+", default=MAIN)
    args = parser.parse_args()
    result = assess(args.round_root, args.scored, args.output, args.read_settings, device=args.device,
                    batch_size=args.batch_size, quota=args.quota, panels=args.panels)
    print(json.dumps({key: result[key] for key in ("legal_child_reads", "charged_attempts", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
