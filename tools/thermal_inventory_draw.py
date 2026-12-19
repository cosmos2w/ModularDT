"""Read one Thermal source and return all eight conditional edits without search."""

import argparse
import json
from pathlib import Path

from channelthermal.inverse.inventory_reader import InventoryReader
from channelthermal.inverse.inventory_service import FieldPacket, InventoryGenerator, read_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("read_settings", type=Path, help="R7 frozen source reader settings")
    parser.add_argument("request", type=Path, help="JSON containing source and rows")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", default=[20261219], help="One seed or a saved entropy sequence")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    model = InventoryGenerator.load(args.checkpoint, args.device)
    settings = json.loads(args.read_settings.read_text())
    request = json.loads(args.request.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    reader = InventoryReader(settings["round1"], settings["teacher"]["checkpoint"], device=args.device,
                             ledger=args.output / "honf_attempts.jsonl", quota=1, expected=settings["teacher"])
    snapshot = read_source(reader, request["source"])
    packet = FieldPacket(tuple(request["rows"]))
    batch = model.draw(snapshot, packet, seed=args.seed, trace=True)
    batch["packet_id"] = request["packet_id"]
    batch["panel"] = request["panel"]
    batch["assay"] = "public"
    with (args.output / "draws.jsonl").open("x") as stream:
        print(json.dumps(batch, allow_nan=False), file=stream)
    designs = {d["physical_id"]: sorted(d["members"]) for d in batch["draws"] if d["legal"]}
    (args.output / "unordered_designs.json").write_text(json.dumps(designs, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
