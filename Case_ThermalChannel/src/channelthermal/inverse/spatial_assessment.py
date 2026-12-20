"""Issue spatial ensembles and feedback decisions without access to independent outcomes."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from time import perf_counter, process_time

import torch

from .inventory_assessment import _seeds
from .inventory_bank import read_rows, write_json
from .inventory_encoding import SourceSnapshot
from .spatial_conditions import compile_condition, legacy_row
from .spatial_errors import error_vector
from .spatial_goals import Goal
from .spatial_loop import Episode, REVISE, STRATEGIES, run_episodes
from .spatial_panels import EPISODES, INNER, panel_goal
from .spatial_population import policy_source
from .spatial_reader import SpatialCapture, SpatialReader
from .spatial_routes import CONFIGURATIONS, FROZEN_MOMENTS, SPATIAL_MEMBER, SPATIAL_ROUTED
from .spatial_service import SpatialGenerator


def read_panel(root, name, scales):
    panel = root / "assessment"
    exposed = name == "exposed"
    capture = SpatialCapture((root if exposed else panel) / "capture")
    if name == "historical":
        sources = {r["source_id"]: r for r in read_rows(panel / "historical.jsonl")}
        snapshots = {}
        for packet in read_rows(panel / "historical_packets.jsonl"):
            source = sources[packet["source_id"]]
            key = source["capture_id"]
            if key not in snapshots:
                snapshots[key] = (len(snapshots), SourceSnapshot(source, capture[key]))
            ordinal, snapshot = snapshots[key]
            goal = Goal(compile_condition([legacy_row(row) for row in packet["rows"]]))
            yield ordinal, snapshot, packet["stratum"], goal
        return
    bands = {r["family_id"]: r["band"] for r in read_rows(panel / "bands.jsonl")} if name == "fresh" else {}
    for entry in read_rows(panel / ("exposed.jsonl" if exposed else "fresh.jsonl")):
        source = entry["source"]
        obs = capture[source["capture_id"]]
        snapshot = SourceSnapshot(source, obs)
        tasks = EPISODES if name == "episodes" else INNER[:2] if exposed else INNER
        for task in tasks:
            goal = panel_goal(task, entry["supports"], scales, bands.get(source["family_id"], 0))
            current = snapshot
            if task == "structural_redesign":
                current = SourceSnapshot(policy_source(source, "fixed"), obs)
            yield entry["ordinal"], current, task, goal


def draw_seed(panel, ordinal, task, seed):
    if panel == "historical":
        return _seeds("fresh_continuous", ordinal, task, seed)
    if panel == "episodes":
        return [20261219, 92, ordinal, EPISODES.index(task), seed]
    return [20261219, 91 if panel == "fresh" else 93, ordinal, (0, 0, 1, 1, 2, 3)[INNER.index(task)], seed]


def worklist(configuration, epoch):
    if epoch in (1500, 2000):
        if configuration not in (SPATIAL_ROUTED, SPATIAL_MEMBER):
            raise ValueError("No age comparison for this configuration")
        return [("fresh", None, False)]
    if epoch != 1000:
        raise ValueError("The primary comparison uses raw epoch 1000")
    work = [("fresh", None, False)]
    if configuration == FROZEN_MOMENTS:
        return work
    work.append(("exposed", None, False))
    if configuration in (SPATIAL_ROUTED, SPATIAL_MEMBER):
        work.append(("historical", None, False))
    if configuration == SPATIAL_ROUTED:
        work.extend(("episodes", strategy, False) for strategy in STRATEGIES)
        work.append(("episodes", REVISE, True))
    elif configuration in ("Spatial_Marginal_Flow", "Spatial_Reassigned_Flow", SPATIAL_MEMBER):
        work.append(("episodes", REVISE, False))
    return work


def issue(root, scales, generator, reader):
    errors = json.loads((root / "technical/uncertainty.json").read_text())
    std = scales["field_std"]
    factor_errors = [errors[str(i)]["paired"]["value"] / std[i] if i != 3 else 0. for i in range(5)]
    for panel, strategy, fixed in worklist(generator.configuration, generator.epoch):
        episodes, seeds, records = [], [], []
        for ordinal, snapshot, task, goal in read_panel(root, panel, scales):
            if generator.epoch > 1000 and task not in (*INNER[2:4], INNER[5]):
                continue
            if fixed and task not in (EPISODES[1], EPISODES[3]):
                continue
            seed = draw_seed(panel, ordinal, task, generator.seed)
            record = dict(panel=panel, task=task, ordinal=ordinal, family_id=snapshot.source["family_id"],
                          configuration=generator.configuration, epoch=generator.epoch, model_seed=generator.seed,
                          strategy=strategy, keep_inventory=fixed, seed=seed)
            if goal is None:
                yield {**record, "failure": "unavailable_support", "rounds": []}
            elif not strategy:
                batch = generator.draw(snapshot, goal.physical, seed=seed, count=8, trace=True)
                yield {**record, "rounds": [batch]}
            else:
                try:
                    episode = Episode(snapshot, goal, strategy, std, error_vector(goal, errors, scales), factor_errors,
                                      keep_inventory=fixed)
                except ValueError as exc:
                    if "does not support" not in str(exc):
                        raise
                    yield {**record, "failure": str(exc), "rounds": []}
                    continue
                episodes.append(episode)
                seeds.append(seed)
                records.append(record)
                if len(episodes) == 16:
                    yield from _batch(episodes, seeds, records, generator, reader)
                    episodes, seeds, records = [], [], []
        if episodes:
            yield from _batch(episodes, seeds, records, generator, reader)


def _batch(episodes, seeds, records, generator, reader):
    run_episodes(episodes, generator, reader, seeds)
    for record, episode in zip(records, episodes, strict=True):
        yield {**record, "initial": episode.initial.score, "rounds": episode.rounds}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--configuration", required=True, choices=(*CONFIGURATIONS, FROZEN_MOMENTS))
    parser.add_argument("--seed", type=int, required=True, choices=range(3))
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    start, cpu = perf_counter(), process_time()
    root = args.root
    scales = json.loads((root / "bank/scales.json").read_text())
    stem = f"{args.configuration}_seed_{args.seed}_epoch_{args.epoch}"
    dest = root / "assessment" / "issued"
    dest.mkdir(exist_ok=True)
    final = dest / f"{stem}.jsonl.gz"
    if final.exists():
        raise FileExistsError(final)
    generator = SpatialGenerator.load(args.checkpoint, device=args.device, frozen=args.configuration == FROZEN_MOMENTS)
    if (generator.configuration, generator.seed, generator.epoch) != (args.configuration, args.seed, args.epoch):
        raise ValueError("Checkpoint identity differs from requested comparison")
    teacher = SpatialCapture(root / "assessment/capture").teacher
    reader = SpatialReader(args.original, teacher["checkpoint"], device=args.device, ledger=root / "honf_attempts.jsonl",
                           quota=130000, expected=teacher)
    temporary = final.with_suffix(".partial")
    count = valid = slots = 0
    with gzip.open(temporary, "wt", compresslevel=2) as stream:
        for row in issue(root, scales, generator, reader):
            draws = [d for r in row["rounds"] for d in r["draws"]]
            if [d["index"] for d in draws] != list(range(8)) and "failure" not in row:
                raise ValueError("Incomplete proposal stream")
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            count += 1
            slots += len(draws)
            valid += sum(int(d["legal"]) for d in draws)
    temporary.replace(final)
    receipt = dict(checkpoint=str(args.checkpoint.resolve()), records=count, slots=8 * count, generated=slots,
                   legal=valid, reads=reader.counter.dense_attempts, seconds=perf_counter() - start,
                   cpu_seconds=process_time() - cpu, device=args.device,
                   peak_bytes=torch.cuda.max_memory_allocated() if generator.device.type == "cuda" else None)
    write_json(dest / f"{stem}.json", receipt)
    print(stem, receipt, flush=True)


if __name__ == "__main__":
    main()
