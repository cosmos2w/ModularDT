"""Record the matched Round 10 choices before independent simulation."""

from argparse import ArgumentParser
from hashlib import file_digest
import gzip
import json
from pathlib import Path
from time import perf_counter

import torch

from honf_inverse_core.assembly.joint_fit import CONFIGURATIONS, SEEDS
from honf_inverse_core.assembly.joint_objective import CLEARANCE

from .inventory_bank import read_rows, write_json
from .inventory_encoding import SourceSnapshot
from .inventory_solver import physical_identity
from .joint_controls import LINEAR, REPLAY, SHORTENED
from .joint_loop import joint_episode, rank_same_tree, run_joint_episodes
from .joint_panels import CONSERVED, EPISODES, PAIRS, PRIMARY, goal, paired_seed
from .joint_service import JointGenerator
from .spatial_errors import error_vector
from .spatial_loop import NO_HINT, REPEAT
from .spatial_population import policy_source
from .spatial_reader import SpatialCapture, SpatialReader

GUARDED = "Routed_Guarded_Augmentation"
GEOMETRY = "Geometry_Guarded_Augmentation"
EPISODE_PANELS = tuple(f"episode_{family}" for family in EPISODES)


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _case(panel, configuration, strategy):
    if panel in EPISODE_PANELS:
        if (configuration, strategy) not in ((GUARDED, REPEAT), (GUARDED, NO_HINT), (GEOMETRY, NO_HINT)):
            raise ValueError("Expected a prespecified model and feedback strategy for this panel")
        return panel.removeprefix("episode_"), True
    if strategy is not None:
        raise ValueError("Only episode panels use a feedback strategy")
    methods = {
        **{name: (*CONFIGURATIONS, CLEARANCE, SHORTENED, LINEAR) for name in PRIMARY},
        "conservation": (GUARDED, "Routed_Ordered_Flow", "Routed_Nominal_Augmentation", SHORTENED),
        "opposed_temperature": (GUARDED, SHORTENED),
        "voluntary_inventory": (GUARDED,),
        "moving_window": (GUARDED, REPLAY),
    }
    if configuration not in methods[panel]:
        raise ValueError("No prespecified comparison for that method and panel")
    return panel, False


def _legacy_stages(batch):
    for draw in batch["draws"]:
        keys = ("legal", "members", "member_ids", "physical_id", "reason", "raw_members", "raw_legal",
                "raw_failures", "repair_steps")
        draw.update(initial=None, corrected=None, realized={key: draw[key] for key in keys})


def issue(entries, capture, scales, errors, generator, configuration, panel, strategy=None,
          *, reader=None, batch_size=8):
    """Issue predeclared tasks from input and frozen observations only."""
    family, sequential = _case(panel, configuration, strategy)
    if sequential and reader is None:
        raise ValueError("A live frozen reader is required for episodes")
    std = scales["field_std"]
    factor_errors = [errors[str(i)]["paired"]["value"] / std[i] if i != 3 else 0. for i in range(5)]
    for offset in range(0, len(entries), batch_size):
        group = []
        episodes, seeds = [], []
        for entry in entries[offset:offset + batch_size]:
            ordinal = entry["ordinal"]
            source = policy_source(entry["source"], "fixed" if family in CONSERVED else "bounded")
            snapshot = SourceSnapshot(source, capture[source["capture_id"]])
            seed = paired_seed(ordinal, family, generator.seed)
            orientation = ordinal % 2 if family in ("mixed_fields", "conservation") else 0
            for orientation in (orientation,) if sequential else (0, 1):
                requested = goal(family, orientation, entry["support"], scales)
                start = dict(ordinal=ordinal, family_id=source["family_id"], panel=panel, orientation=orientation,
                             configuration=configuration, model_seed=generator.seed, epoch=generator.epoch,
                             strategy=strategy, seed=seed, rounds=[], source_id=source["source_id"], initial=dict(
                                 members=source["members"], member_ids=source["member_ids"],
                                 reynolds=source["reynolds"], power_mode=source["power_mode"],
                                 power_bounds=source["power_bounds"], allowed_counts=source["allowed_counts"],
                                 physical_id=physical_identity(source["members"], source["reynolds"])))
                group.append(start)
                if requested is None:
                    start["failure"] = "unavailable_support"
                    continue
                if sequential:
                    episode = joint_episode(snapshot, requested, strategy, std,
                                            error_vector(requested, errors, scales), factor_errors)
                    start["initial"]["observed_score"] = episode.initial.score
                    episodes.append((start, episode))
                    seeds.append(seed)
                else:
                    keep_inventory = family not in ("voluntary_inventory", "moving_window")
                    batch = generator.draw(snapshot, requested.physical, seed=seed, count=8, trace=True,
                                           keep_inventory=keep_inventory)
                    if configuration == REPLAY:
                        _legacy_stages(batch)
                    start.update(keep_inventory=keep_inventory, rounds=[batch])
        if episodes:
            run_joint_episodes([episode for _, episode in episodes], generator, reader, seeds, batch_size=batch_size)
            for record, episode in episodes:
                slots = [draw for batch in episode.rounds for draw in batch["draws"]]
                record.update(keep_inventory=True, rounds=episode.rounds,
                              return_slot=None if episode.best is None else episode.best.slot,
                              prefix_returns={prefix: slots[prefix - 1]["return_slot"] for prefix in (1, 2, 4, 8)},
                              alternative_ranking=rank_same_tree(episode, generator.guidance))
        yield from group


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("r9", type=Path)
    parser.add_argument("r1", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--configuration", required=True, choices=(*CONFIGURATIONS, CLEARANCE, SHORTENED, LINEAR, REPLAY))
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--panel", required=True, choices=(*PAIRS, *EPISODE_PANELS))
    parser.add_argument("--strategy", choices=(REPEAT, NO_HINT))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    _, sequential = _case(args.panel, args.configuration, args.strategy)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.use_deterministic_algorithms(True)
    settings = [args.panel, args.configuration]
    if args.strategy is not None:
        settings.append(args.strategy)
    settings.append(f"seed_{args.seed}")
    assessment = args.root / "assessment"
    destination = assessment / "issued" / ("--".join(settings) + ".jsonl.gz")
    pending = destination.with_suffix(".partial")
    if destination.exists() or pending.exists():
        raise FileExistsError(destination if destination.exists() else pending)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    response = (args.r9 / "Spatial_Edit_Response/runs/ThermalChannel"
                / f"Paired_Field_Contrast_seed_{args.seed}/checkpoints/epoch_1000.pt").resolve(strict=True)
    generator = JointGenerator.load(checkpoint, response, args.device, configuration=args.configuration)
    if generator.seed != args.seed or generator.epoch != 1000:
        raise ValueError("Expected the named raw model seed at epoch 1000")
    capture = SpatialCapture(assessment / "capture")
    inventory = assessment / "fresh.jsonl"
    entries = list(read_rows(inventory))
    if len(entries) != 30 or set(entry["ordinal"] for entry in entries) != set(range(30)):
        raise ValueError("Expected the sealed sample of 30 independent starts")
    scales_path, errors_path = args.r9 / "bank/scales.json", args.r9 / "technical/uncertainty.json"
    scales, errors = (json.loads(path.read_text()) for path in (scales_path, errors_path))
    teacher = capture.teacher
    reader = (SpatialReader(args.r1, teacher["checkpoint"], device=args.device,
                            ledger=args.root / "honf_attempts.jsonl", quota=40000, expected=teacher)
              if sequential else None)
    started = perf_counter()
    records = slots = realized = 0
    with gzip.open(pending, "xt", compresslevel=2) as stream:
        for record in issue(entries, capture, scales, errors, generator, args.configuration, args.panel,
                            args.strategy, reader=reader, batch_size=args.batch_size):
            draws = [draw for stage in record["rounds"] for draw in stage["draws"]]
            if "failure" not in record and [draw["index"] for draw in draws] != list(range(8)):
                raise ValueError("Incomplete proposal stream")
            records += 1
            slots += len(draws)
            realized += sum(draw["legal"] for draw in draws)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
    pending.replace(destination)
    receipt = dict(panel=args.panel, configuration=args.configuration, strategy=args.strategy, seed=args.seed,
                   epoch=generator.epoch, device=args.device, records=records, scheduled_slots=8 * records,
                   generated_slots=slots, realized_legal_slots=realized, dense_reads=reader.counter.dense_attempts if reader else 0,
                   seconds=perf_counter() - started, observer=teacher, artifact_sha256=_sha(destination),
                   inputs={str(path): _sha(path) for path in (checkpoint, response, inventory, scales_path, errors_path)})
    write_json(destination.with_suffix("").with_suffix(".receipt.json"), receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
