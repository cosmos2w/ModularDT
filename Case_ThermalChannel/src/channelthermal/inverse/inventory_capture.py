"""Charge native source reads and save their sparse Round 8 observations."""

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .inventory_reader import InventoryObservation, InventoryReader
from .multiregion_operations import CELLS, XY
from .transport_reader import TransportObservation


def _append_receipt(path, payload):
    with path.open("a") as stream:
        stream.write(json.dumps(payload, separators=(",", ":")) + "\n")


def _save_batch(path, rows, observations, reader):
    fields = [item.field for item in observations]
    metadata = dict(rows=rows, query_ids=fields[0].query_ids,
                    stages=[item.stages for item in observations], audit=[item.audit for item in observations],
                    timing=reader.native.last_batch_timing, work=reader.native.last_batch_work,
                    teacher=reader.native.identity)
    arrays = {key: np.stack([getattr(field, key) for field in fields])
              for key in ("fields", "valid", "fluid", "native_support")}
    arrays.update({key: np.stack([getattr(item, key) for item in observations])
                   for key in ("environment_ids", "environment_positions", "environment_measure")})
    path_counts = [len(item.coefficients) for item in observations]
    arrays.update(metadata=np.asarray(json.dumps(metadata, separators=(",", ":"))),
                  offsets=np.insert(np.cumsum(path_counts), 0, 0),
                  indices=np.concatenate([item.indices for item in observations]),
                  coefficients=np.concatenate([item.coefficients for item in observations]),
                  module_numeric_ids=np.concatenate([item.module_numeric_ids for item in observations]))
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, **arrays)
    temp.replace(path)
    return path.stat().st_size


def _source_identity(row):
    return row["reynolds"], row["members"], row["member_ids"]


class InventoryCapture:
    """Open one immutable saved observation by capture ID; load arrays shardwise."""

    cells, positions = CELLS, XY

    def __init__(self, root):
        self.path = Path(root)
        self.rows = {}
        self.locations = {}
        self.shards = sorted(self.path.glob("sources_*.npz"))
        self.teacher = None
        for shard in self.shards:
            with np.load(shard, allow_pickle=False) as src:
                metadata = json.loads(src["metadata"].item())
            if self.teacher is not None and self.teacher != metadata["teacher"]:
                raise ValueError(f"Different frozen reader identities in {shard}.")
            self.teacher = metadata["teacher"]
            for index, row in enumerate(metadata["rows"]):
                source_id = row["capture_id"]
                if source_id in self.rows:
                    raise ValueError(f"Repeated capture ID {source_id} in {shard}.")
                self.locations[source_id] = (shard, index)
                self.rows[source_id] = row
        self._load = lru_cache(maxsize=2)(self._read_shard)

    @staticmethod
    def _read_shard(shard):
        with np.load(shard, allow_pickle=False) as source:
            data = dict(source)
        data["metadata"] = json.loads(data["metadata"].item())
        data["module_offsets"] = np.insert(np.cumsum([len(row["member_ids"]) for row in data["metadata"]["rows"]]), 0, 0)
        return data

    def __getitem__(self, source_id):
        shard, index = self.locations[source_id]
        saved = self._load(shard)
        metadata = saved["metadata"]
        record = metadata["rows"][index]
        members = np.asarray(record["members"], dtype=np.float64)
        slots = len(members)
        env_ids = saved["environment_ids"][index]
        donors = slots + len(env_ids)
        selected = slice(*saved["offsets"][index:index + 2])
        indices, coefficients = saved["indices"][selected], saved["coefficients"][selected]
        flat = indices[:, 0].astype(np.int64) * donors + indices[:, 2]
        all_coefficients = np.bincount(flat, weights=coefficients, minlength=len(self.cells) * donors)
        all_coefficients = all_coefficients.reshape(len(self.cells), donors).astype(np.float32)
        member, environment = all_coefficients[:, :slots], all_coefficients[:, slots:]
        module_mass = member.sum(-1, dtype=np.float64).astype(np.float32)
        environment_mass = environment.sum(-1, dtype=np.float64).astype(np.float32)
        valid = saved["valid"][index]
        available = valid.any(-1) & (module_mass > 0)
        shares = np.divide(member, module_mass[:, None], out=np.zeros_like(member), where=available[:, None])
        field = TransportObservation(
            fields=saved["fields"][index], valid=valid, fluid=saved["fluid"][index],
            native_support=saved["native_support"][index], members=members, member_ids=tuple(record["member_ids"]),
            query_ids=tuple(metadata["query_ids"]), cell_indices=self.cells, positions=self.positions, identity=metadata["teacher"],
            timing_seconds=metadata["timing"], work=metadata["work"], shares=shares, module_mass=module_mass,
            environment_mass=environment_mass, organization_available=available, module_coefficients=member,
            environment_coefficients=environment, environment_ids=env_ids,
        )
        module_rows = slice(*saved["module_offsets"][index:index + 2])
        return InventoryObservation(
            field, indices, coefficients, saved["module_numeric_ids"][module_rows], env_ids,
            saved["environment_positions"][index], saved["environment_measure"][index], metadata["stages"][index],
            metadata["audit"][index],
        )


@dataclass(frozen=True)
class CaptureSettings:
    round1: Path
    checkpoint: Path
    expected: dict | None = None


def capture_sources(rows, output, settings, *, device, batch_size=16, quota=30_000, ledger=None,
                    reader_type=InventoryReader, capture_type=InventoryCapture):
    """Read each admitted current input once and preserve attempts across restarts."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    inventory = capture_type(output)
    pending = {}
    for source in rows:
        row = {**source, "capture_id": source.get("capture_id", source["source_id"])}
        key = row["capture_id"]
        previous = inventory.rows.get(key, pending.get(key))
        if previous is None:
            pending[key] = row
        elif _source_identity(previous) != _source_identity(row):
            raise ValueError(f"Capture ID {key} refers to different layouts or ordered IDs.")
    if not pending:
        return {"new_sources": 0, "saved_sources": len(inventory.rows)}
    if batch_size < 1:
        raise ValueError("Native capture batch size must be positive.")
    reader = reader_type(settings.round1, settings.checkpoint, device=device,
                             ledger=ledger or output / "honf_attempts.jsonl", quota=quota,
                             expected=settings.expected or inventory.teacher)
    device_info = dict(device=str(reader.native.device), torch=str(torch.__version__), cuda=torch.version.cuda)
    if reader.native.device.type == "cuda":
        properties = torch.cuda.get_device_properties(reader.native.device)
        device_info.update(name=properties.name, uuid=str(getattr(properties, "uuid", "")))
    ordered = sorted(pending.values(), key=lambda row: (len(row["members"]), row["capture_id"]))
    t0 = perf_counter()
    receipts = output / "batches.jsonl"
    for offset in range(0, len(ordered), batch_size):
        rows = ordered[offset:offset + batch_size]
        keys = [row["capture_id"] for row in rows]
        shard = output / f"sources_{len(inventory.shards) + offset // batch_size:05d}.npz"
        before, began = reader.counter.dense_attempts, perf_counter()
        dispatch = dict(shard=shard.name, capture_ids=keys, **device_info)
        try:
            observations = reader.read(keys, [row["members"] for row in rows], [row["reynolds"] for row in rows],
                                       [row["member_ids"] for row in rows])
            saved_bytes = _save_batch(shard, rows, observations, reader)
        except Exception as exc:
            _append_receipt(receipts, dict(dispatch, status="failed", message=str(exc), seconds=perf_counter() - began,
                                          charged=reader.counter.dense_attempts - before))
            raise
        _append_receipt(receipts, dict(dispatch, status="saved", seconds=perf_counter() - began, bytes=saved_bytes,
                                      charged=reader.counter.dense_attempts - before, work=reader.native.last_batch_work,
                                      timing=reader.native.last_batch_timing))
        complete = offset + len(rows)
        if offset == 0 or offset % (batch_size * 20) == 0 or complete == len(ordered):
            print(f"Captured {complete}/{len(ordered)} Thermal sources in {perf_counter() - t0:.1f} seconds", flush=True)
    return dict(new_sources=len(ordered), saved_sources=len(inventory.rows) + len(ordered), seconds=perf_counter() - t0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--read-settings", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--quota", type=int, default=30_000)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    settings = json.loads(args.read_settings.read_text())
    config = CaptureSettings(Path(settings["round1"]), Path(settings["teacher"]["checkpoint"]), settings["teacher"])
    rows = [json.loads(line) for source in args.sources for line in source.read_text().splitlines() if line.strip()]
    print(json.dumps(capture_sources(rows, args.output, config, device=args.device,
                                     batch_size=args.batch_size, quota=args.quota, ledger=args.ledger)))


if __name__ == "__main__":
    main()
