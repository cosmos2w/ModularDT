"""Collect or replay input-only Thermal movements with one frozen field provider."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import pickle
from time import perf_counter, time_ns

import numpy as np
import torch

from channelthermal.inverse.editing import ThermalReservations, make_observer, thermal_limits, thermal_scene
from channelthermal.inverse.frozen_design import FrozenThermalReader
from honf_inverse_core.assembly.field_collection import collect_menu, legal_pool, next_state
from honf_inverse_core.assembly.field_editor import FieldEditor


def read_json(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_suffix(".pending")
    if path.exists():
        raise FileExistsError(path)
    with temp.open("wb") as stream:
        pickle.dump(data, stream, protocol=5)
    temp.replace(path)


class ForecastMenu:
    """Own one fixed input and read incremental moves relative to its current state."""

    def __init__(self, reader, case, reserved):
        self.observer = make_observer(reader, case)
        self.case = case
        self.conflict = reserved.for_owner(case)
        self.base = np.zeros_like(case["xy"], dtype=float)
        self.refused = 0

    def legal(self, motion):
        cumulative = self.base + motion
        if not self.observer.legal(cumulative):
            return False
        if self.conflict(cumulative):
            self.refused += 1
            return False
        return True

    def identify(self, motion):
        return self.observer.physical_id(self.base + motion)

    def capture(self):
        if self.conflict(self.base) or not self.observer.legal(self.base):
            raise ValueError(f"Illegal or reserved origin {self.case['id']}")
        observation, = self.observer.read([self.base], paths=True)
        return thermal_scene(self.case, observation, self.base)

    def read(self, motions):
        if not all(self.legal(move) for move in motions):
            raise ValueError("Inadmissible action in a fixed menu")
        layouts = self.base + motions
        rows = []
        for offset in range(0, len(layouts), 64):
            rows.extend(self.observer.read(layouts[offset:offset + 64]))
        values = np.stack([r["values"] for r in rows])
        if not np.isfinite(values).all() or len(values) != len(motions):
            raise ValueError("Incomplete field forecasts")
        return values


def coverage(observer, ordinal, monitor, reference=None):
    """A fixed later state per diagnostic owner. These rows are never optimized."""
    allowed = np.isin(np.arange(len(observer.base)), observer.case["available"])
    scene = observer.capture()
    moves = np.stack(legal_pool(allowed, observer.legal, observer.identify,
                                np.random.default_rng([0, ordinal, 23]), count=120))
    if reference is not None:
        verify_coverage_actions(reference[0], observer, ordinal, -1, scene, moves)
    values = observer.read(moves)
    yield dict(scene=scene, moves=moves, values=values, base=observer.base, depth=-1)
    if monitor:
        observer.base = moves[0]
        scene = observer.capture()
        moves = np.stack(legal_pool(allowed, observer.legal, observer.identify,
                                    np.random.default_rng([0, ordinal, 29]), count=15))
        if reference is not None:
            verify_coverage_actions(reference[1], observer, ordinal, -2, scene, moves)
        yield dict(scene=scene, moves=moves, values=observer.read(moves), base=observer.base, depth=-2)


def verify_coverage_actions(expected, observer, ordinal, depth, scene, moves):
    """Verify archived owner, physical state and movement order independently of forecast values."""
    if ((expected["owner"], expected["ordinal"], expected["depth"], expected["split"])
            != (observer.case["id"], ordinal, depth, observer.case["split"])
            or not np.array_equal(expected["base"], observer.base)
            or not np.array_equal(expected["moves"], moves)
            or not np.array_equal(expected["xy"], scene.xy)
            or not np.array_equal(expected["allowed"], scene.allowed)):
        raise ValueError(f"Archived broad movements changed for {observer.case['id']} at depth {depth}")


def active(observer, ordinal, editor, allocation):
    visited, seen = set(), Counter()
    for depth in range(4):
        visited.add(observer.identify(np.zeros_like(observer.base)))
        scene = observer.capture()
        priority = ("lower", "upper")[(ordinal + depth) % 2]
        limits = thermal_limits(priority)
        menu = collect_menu(editor, scene, limits, observer.legal, observer.identify, observer.read,
                            np.random.default_rng([0, ordinal, depth, 31]), seen=seen, allocation=allocation)
        menu.update(scene=scene, base=observer.base, depth=depth, priority=priority)
        mode, choice = next_state(menu, limits, observer.identify, visited)
        yield dict(menu, transition=mode, follow=choice)
        if choice >= 0:
            observer.base = observer.base + menu["moves"][choice]


def replay(observer, records):
    """Acquire fresh observations from a field-free list of fixed states and actions."""
    if [row["depth"] for row in records] != list(range(4)):
        raise ValueError("Expected the four original FIT states in order")
    for menu in records:
        if set(menu) != {"base", "moves", "depth", "priority", "adjustments", "common"}:
            raise ValueError("Only input actions and group correspondence may be replayed")
        observer.base = np.asarray(menu["base"], float)
        moves = np.asarray(menu["moves"], float)
        if (not 0 < len(moves) <= 23 or moves.shape[1:] != observer.base.shape
                or np.any(np.linalg.norm(moves, axis=-1) > 1. + 1.e-12)
                or np.any(moves.any(-1).sum(-1) > 2)):
            raise ValueError("Invalid replay actions")
        yield dict(menu, base=observer.base, moves=moves, scene=observer.capture(), values=observer.read(moves))


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panels, cases = map(read_json, (args.panels, args.fit))
    fixed_reservation = read_json(args.fixed_reservation) if args.fixed_reservation else None
    reserved = ThermalReservations(read_json(args.reserved), read_json(args.neutral), fixed=fixed_reservation)
    if (len(cases) != 96 or len({c["id"] for c in cases}) != 96
            or any(c["split"] != "fit" for c in cases) or not set(panels["fit"]) <= {c["id"] for c in cases}):
        raise ValueError("Expected the full 96-owner FIT input list, diagnostic panel and site reservations")
    archive_actions = None
    if args.stage == "coverage":
        monitor = [c for c in read_json(args.monitor) if c["id"] in panels["monitor"]]
        if [c["id"] for c in monitor] != panels["monitor"] or len(monitor) != 1 or monitor[0]["split"] != "development":
            raise ValueError("Missing independent monitor owner")
        cases += monitor
        if args.coverage_source:
            archived = read_json(args.coverage_source)
            if (archived["stage"] != "coverage" or archived["cases"] != [c["id"] for c in cases]
                    or archived["diagnostics"] != panels["fit"] or set(archived["actions"]) != set(archived["cases"])):
                raise ValueError("Archived broad owner and diagnostic order do not match")
            archive_actions = archived["actions"]
    editor = FieldEditor.load(args.editor, args.device) if args.stage == "collect" else None
    if args.stage == "replay":
        transfer = read_json(args.source)
        if (transfer["allocation"] != args.allocation
                or set(transfer["actions"]) != {c["id"] for c in cases}):
            raise ValueError("Replayed menus must match the original FIT owners and allocation")
    directory = args.output / {"coverage": "coverage", "collect": "collection", "replay": "collection"}[args.stage]
    if args.renewal:
        directory = args.output / "renewal"
    directory.mkdir(parents=True, exist_ok=True)
    slots = 32 if args.allocation == "both" else 24
    quota = 96 * 121 + 121 + 11 * 16 if args.stage == "coverage" else 96 * 4 * slots
    identity = dict(checkpoint=str(args.checkpoint.resolve()), stage=args.stage,
                    editor=str(args.editor.resolve()) if args.editor else None, provider=args.provider,
                    allocation=args.allocation, reserved=str(args.reserved.resolve()), neutral=str(args.neutral.resolve()),
                    reserved_layouts=len(reserved.history.required), source=str(args.source.resolve()) if args.source else None,
                    cases=[c["id"] for c in cases], diagnostics=panels["fit"], quota=quota)
    if args.provider_epoch is not None:
        identity.update(provider_epoch=args.provider_epoch, provider_weights=args.provider_weights)
    if args.coverage_source:
        identity["coverage_source"] = str(args.coverage_source.resolve())
    if args.fixed_reservation:
        identity["fixed_reservation"] = str(args.fixed_reservation.resolve())
    config = directory / "source.json"
    if config.exists():
        if read_json(config) != identity:
            raise ValueError("Cannot resume a different forecast collection")
    else:
        config.write_text(json.dumps(identity, indent=2) + "\n")
    ledger = directory / "reads.jsonl"
    if args.interrupted_reads:
        with (directory / "progress.jsonl").open() as log:
            committed = sum(row["training_reads"] + row["diagnostic_reads"] for row in map(json.loads, log))
        with ledger.open() as log:
            interrupted = sum(1 for _ in log) - committed
        if interrupted != args.interrupted_reads:
            raise ValueError(f"Expected {args.interrupted_reads} previously billed interrupted reads, found {interrupted}")
    options = dict(device=args.device, ledger=ledger, quota=quota + args.interrupted_reads, mode="dense", batch_size=64)
    if args.provider or args.provider_epoch is not None:
        reader = FrozenThermalReader.from_provider(args.checkpoint, **options,
                                                   weights=args.provider_weights, epoch=args.provider_epoch or 1000)
    else:
        reader = FrozenThermalReader(args.checkpoint, **options)
    for ordinal, case in enumerate(cases):
        uid = case["id"]
        output = directory / (uid + ".pkl")
        if output.exists():
            continue
        began = perf_counter()
        observer = ForecastMenu(reader, case, reserved)
        if args.stage == "coverage":
            diagnostic = uid in panels["fit"] + panels["monitor"]
            reference = None
            if archive_actions is not None:
                reference = archive_actions[uid]
                if len(reference) != 1 + diagnostic:
                    raise ValueError(f"Archived broad state count changed for {uid}")
            stream = coverage(observer, ordinal, diagnostic, reference)
        elif args.stage == "collect":
            stream = active(observer, ordinal, editor, args.allocation)
        else:
            stream = replay(observer, transfer["actions"][uid])
        rows = [dict(row, owner=uid, ordinal=ordinal, split=case["split"], reserved_rejections=observer.refused)
                for row in stream]
        save(output, rows)
        log = dict(owner=uid, stage=args.stage, ordinal=ordinal, states=len(rows),
                   training_reads=sum(1 + len(r["moves"]) for r in rows if r["depth"] >= -1 and r["split"] == "fit"),
                   diagnostic_reads=sum(1 + len(r["moves"]) for r in rows if r["depth"] == -2 or r["split"] != "fit"),
                   slots=[len(r["moves"]) + 1 for r in rows], reserved_rejections=observer.refused,
                   seconds=perf_counter() - began, elapsed=perf_counter() - start,
                   unix_ns=time_ns(), pid=os.getpid(), device=args.device)
        with (directory / "progress.jsonl").open("a") as handle:
            print(json.dumps(log), file=handle)
        print(json.dumps(log), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["coverage", "collect", "replay"])
    for name in ("checkpoint", "fit", "panels", "reserved", "neutral", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--monitor", type=Path)
    parser.add_argument("--editor", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--provider", action="store_true", help="Use a development Forward at epoch 1000")
    parser.add_argument("--provider-epoch", type=int, help="Explicit epoch of the frozen Forward checkpoint")
    parser.add_argument("--provider-weights", choices=("averaged", "raw"), default="averaged")
    parser.add_argument("--coverage-source", type=Path, help="Input-only archived broad actions to verify before replay")
    parser.add_argument("--fixed-reservation", type=Path, help="Reserved input-only control movements")
    parser.add_argument("--interrupted-reads", type=int, default=0,
                        help="Previously billed reads outside completed menus, counted separately on recovery")
    parser.add_argument("--renewal", action="store_true")
    parser.add_argument("--device", required=True)
    parser.add_argument("--allocation", choices=["uniform", "targeted", "both"], default="both")
    args = parser.parse_args()
    if ((args.stage == "coverage" and not args.monitor) or (args.stage == "collect" and not args.editor)
            or (args.stage == "replay" and (not args.source or args.allocation == "both"))
            or (args.renewal and (args.stage != "collect" or args.allocation == "both"))):
        parser.error("Supply the monitor for coverage, seed editor for collection, or source and one replay allocation")
    if (args.provider_epoch is not None and (args.provider_epoch < 1 or args.provider)
            or args.provider_weights != "averaged" and args.provider_epoch is None
            or args.coverage_source and args.stage != "coverage" or args.interrupted_reads < 0):
        parser.error("Select one positive provider epoch for explicit weights; archived broad menus apply to coverage")
    run(args)
