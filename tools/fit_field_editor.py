"""Compile frozen Thermal forecasts, fit one field editor and check exact process recovery."""

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter

import torch

from channelthermal.inverse.editing import thermal_limits
from honf_inverse_core.assembly.field_collection import select_allocation
from honf_inverse_core.assembly.field_editor import CalibratedMotion, SCHEMA
from honf_inverse_core.assembly.field_examples import compile_menu
from honf_inverse_core.assembly.field_learning import (
    PROTECTED_LATER_TARGETS, REQUEST_MODES, TERMS, FieldMenus, audit_protected_targets, diagnostics,
    objective, verify_recovery,
)
from honf_inverse_core.assembly.field_slope import calibrate
from honf_inverse_core.assembly.multiregion_fit import fit_multiregion, resolved_configuration
from honf_inverse_core.assembly.multiregion_recording import recording_definitions
from honf_runtime.reproducibility import seed_all
from honf_runtime.training_output import _atomic_json
from honf_runtime.unified_training import _atomic_torch_save


THERMAL_ACHIEVED = dict(temperature=((0, 1, 2, 3), (4, 5, 6, 7)), speed=((8, 9, 10, 11), (12, 13, 14, 15)),
                        flow=(18,), guards=(((2, 3), (5,), (6, 7), (8,)), ((0, 1), (4,), (6, 7), (8,))))


def read_menus(directory, source, choice):
    rows = []
    for uid in source["cases"]:
        with (directory / (uid + ".pkl")).open("rb") as stream:
            menus = pickle.load(stream)
        for menu in menus:
            if menu["owner"] != uid or menu["split"] not in ("fit", "development"):
                raise ValueError("Unexpected owner or split")
            rows.append(select_allocation(menu, choice))
    return rows


def prepare(args):
    started = perf_counter()
    directory = args.input
    source = json.loads((directory / "source.json").read_text())
    forward = source.get("forward")
    if "provider_epoch" in source:
        forward = dict(epoch=source["provider_epoch"], weights=source["provider_weights"])
    if args.provider_epoch is not None:
        supplied = dict(epoch=args.provider_epoch, weights=args.provider_weights)
        if forward is not None and supplied != forward:
            raise ValueError("Requested Forward weights or age differ from the collection receipt")
        forward = supplied
    if args.round_22 and (forward is None or forward["weights"] != "averaged"):
        raise ValueError("Round 22 requires an explicit averaged Forward checkpoint and age")
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = read_menus(directory, source, args.allocation)
    reference = (torch.load(args.reference_pack, weights_only=True, map_location="cpu")
                 if args.reference_pack else None)
    if reference is not None and reference["checkpoint"] != source["checkpoint"]:
        raise ValueError("Reference pack uses a different Forward checkpoint")
    if source["stage"] == "coverage":
        if args.coverage or args.allocation:
            raise ValueError("Do not supply a second coverage file or allocation during calibration")
        roots = [m for m in rows if m["split"] == "fit" and m["depth"] == -1]
        owners = [m["owner"] for m in roots]
        monitor = sorted({m["owner"] for m in rows if m["split"] == "development"})
        if len(set(owners)) != 96 or set(monitor) & set(owners):
            raise ValueError("Expected 96 separated FIT owners")
        norm = reference["normalization"] if reference is not None else calibrate(roots, device=args.device)
        rows = roots + [m for m in rows if m["split"] != "fit" or m["depth"] != -1]
        members = max(len(m["scene"].xy) for m in rows)
        result = dict(normalization=norm, owners=owners, monitor=monitor, diagnostics=source["diagnostics"])
    else:
        if not args.coverage or not args.allocation:
            raise ValueError("Use the matching prepared coverage file and either uniform or targeted collection")
        coverage = torch.load(args.coverage, weights_only=True, map_location="cpu")
        if (source["checkpoint"] != coverage["checkpoint"] or source["cases"] != coverage["owners"]
                or forward != coverage.get("forward")):
            raise ValueError("Collection and coverage differ in Forward or FIT membership")
        members, norm = coverage["members"], coverage["normalization"]
        result = dict(coverage=str(args.coverage.resolve()), allocation=args.allocation)
    limits = [thermal_limits(key) for key in ("lower", "upper")]
    achieved_spec = THERMAL_ACHIEVED if args.round_22 else None
    examples, stats = zip(*(compile_menu(menu, limits, norm, members=members, count=120, achieved_spec=achieved_spec)
                            for menu in rows))
    result.update(members=members, checkpoint=source["checkpoint"],
                  rows=[[r["owner"], r["split"], r["depth"]] for r in rows],
                  pack={key: torch.stack([x[key] for x in examples]) for key in examples[0]})
    if forward is not None:
        result["forward"] = forward
    replay = None
    if reference is not None:
        if reference["rows"] != result["rows"] or reference["members"] != members:
            raise ValueError("Reference pack uses a different scene order or member count")
        different = [key for key, saved in reference["pack"].items() if not torch.equal(saved, result["pack"][key])]
        if different:
            raise ValueError(f"The restored reference pack differs in {different}")
        replay = dict(pack=str(args.reference_pack.resolve()), exact_keys=list(reference["pack"]))
    _atomic_torch_save(args.output, result)
    if source["stage"] == "collect":
        # A different field provider needs the input actions and group correspondence
        # only. Keep the scene tensors and weak labels outside that reader's inputs.
        actions = {uid: [] for uid in source["cases"]}
        for menu in rows:
            actions[menu["owner"]].append(dict(
                base=menu["base"].tolist(), moves=menu["moves"].tolist(), depth=menu["depth"],
                priority=menu["priority"], adjustments=menu["adjustments"], common=menu["common"],
            ))
        _atomic_json(args.output.with_suffix(".actions.json"), dict(allocation=args.allocation, actions=actions))
    summary = dict(input=str(directory.resolve()), allocation=args.allocation, cases=len(rows),
                   actions=sum(s["actions"] for s in stats), eligible_adjustments=sum(len(s["teaching"]) for s in stats),
                   seconds=perf_counter() - started, output_bytes=args.output.stat().st_size, device=args.device)
    if replay is not None:
        summary["reference_replay"] = replay
    _atomic_json(args.output.with_suffix(".json"), dict(summary, menus=stats))
    print(json.dumps(summary), flush=True)


def fit(args):
    started = perf_counter()
    seed_all(0)
    if args.protected_later_targets and args.pooling != "attention":
        raise ValueError("Protected later targets require attention pooling")
    data = FieldMenus(args.coverage, collection=args.collection, route=args.route, zero_prior=args.zero_prior,
                      teaching=args.teaching, requests=args.requests, receiver_transport=args.receiver_transport,
                      protected_later_targets=args.protected_later_targets,
                      device=args.device)
    dims = dict(channels=data.inputs["edges"].shape[-1], width=40, pooling=args.pooling,
                route=args.route, zero_prior=args.zero_prior)
    if args.receiver_transport:
        dims["receiver_transport"] = True
    model = CalibratedMotion(**dims).to(args.device)
    terms = TERMS + ((("teaching", .5),) if args.teaching else ())
    ridge_response = "Frozen FIT ridge plus 0.35 times the learned residual"
    recipe = dict(loss=dict(terms), collection=str(args.collection.resolve()) if args.collection else None,
                  response="Zero tangent plus 0.35 times the learned response" if args.zero_prior else ridge_response,
                  fit="shared over requests")
    if args.requests != "original" or args.receiver_transport:
        recipe.update(requests=args.requests, receiver_transport=args.receiver_transport)
    if args.protected_later_targets:
        recipe["protected_later_targets"] = PROTECTED_LATER_TARGETS
    config = resolved_configuration(configuration=args.name, seed=0, bank=args.coverage.resolve(), dimensions=dims,
                                    parents=[data.provider["checkpoint"]], technical=args.technical, recipe=recipe)
    config["schedule"]["peak_lr"] = .001
    config.update(review_epochs=[1, 100, 500, 1000], technical_limit=2)
    if args.resume:
        saved = json.loads((args.run / "configs/resolved_config.json").read_text())
        # Older zero-prior runs recorded the ridge description unconditionally.
        # Keep their recipe byte-compatible while still checking the actual dimensions.
        if args.zero_prior and saved["recipe"]["response"] == ridge_response:
            config["recipe"]["response"] = ridge_response
        if saved != config:
            raise ValueError(f"Changed editor configuration: {[k for k in config if config[k] != saved.get(k)]}")
        config = saved
    definitions = recording_definitions(terms)
    definitions.update(fixed_base_denominator=True,
                       training_reduction="Mean over owner visits and four requests. Unavailable imitation is zero. "
                       "Teaching is normalized over the qualifying gain weights in each batch, zero when empty.",
                       validation_reduction="Fixed root and later state, same objective. No correction pairs on these menus.")
    if args.protected_later_targets:
        definitions["protected_later_targets"] = PROTECTED_LATER_TARGETS
    for category in ("training_columns", "validation_columns"):
        for column in definitions[category]:
            if column["name"] in dict(terms):
                column["meaning"] = (f"Scheduled mean of {column['name']}, unavailable terms zero."
                                     if column["name"] != "teaching" else "Batch loss over gain-weighted matched adjustments.")
    if not args.resume and not (args.run / "evaluations/startup.json").exists():
        _atomic_json(args.run / "evaluations/startup.json", diagnostics(model, data, 0))
    result = fit_multiregion(model, objective, data, terms=terms, config=config, run=args.run, stop_after=args.stop_after,
                             resume=args.resume, process_started=started, definitions=definitions,
                             checkpoint_schema=SCHEMA, review_diagnostics=diagnostics,
                             disable_progress=args.no_progress,
                             runtime_receipt=dict(visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"), python=sys.executable))
    if args.collection:
        _atomic_json(args.run / "metrics/teaching_exposure.json", data.teaching_exposure(result["epoch"]))
    print(json.dumps(result), flush=True)


def audit_protected(args):
    data = FieldMenus(args.coverage, collection=args.collection, zero_prior=True, requests="field-matched",
                      protected_later_targets=True, device=args.device)
    result = audit_protected_targets(data)
    _atomic_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("checkpoint", "supported", "changed_owners",
                                                    "eligible_joint_owners")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    compile_parser = sub.add_parser("prepare")
    compile_parser.add_argument("--input", type=Path, required=True)
    compile_parser.add_argument("--output", type=Path, required=True)
    compile_parser.add_argument("--allocation", choices=("uniform", "targeted"))
    compile_parser.add_argument("--coverage", type=Path)
    compile_parser.add_argument("--reference-pack", type=Path)
    compile_parser.add_argument("--round-22", action="store_true")
    compile_parser.add_argument("--provider-epoch", type=int)
    compile_parser.add_argument("--provider-weights", choices=("averaged", "raw"), default="averaged")
    compile_parser.add_argument("--device", required=True)
    train_parser = sub.add_parser("fit")
    train_parser.add_argument("--coverage", type=Path, required=True)
    train_parser.add_argument("--collection", type=Path)
    train_parser.add_argument("--name", required=True)
    train_parser.add_argument("--run", type=Path, required=True)
    train_parser.add_argument("--device", required=True)
    train_parser.add_argument("--stop-after", type=int, required=True)
    train_parser.add_argument("--pooling", choices=("original", "attention", "feedforward"), default="original")
    train_parser.add_argument("--route", choices=("applied", "distance"), default="applied")
    train_parser.add_argument("--requests", choices=REQUEST_MODES, default="original")
    for flag in ("teaching", "technical", "zero-prior", "receiver-transport", "protected-later-targets", "resume",
                 "no-progress"):
        train_parser.add_argument("--" + flag, action="store_true")
    audit = sub.add_parser("audit-protected")
    audit.add_argument("--coverage", type=Path, required=True)
    audit.add_argument("--collection", type=Path, required=True)
    audit.add_argument("--device", default="cpu")
    audit.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--uninterrupted", type=Path, required=True)
    check.add_argument("--resumed", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "fit":
        fit(args)
    elif args.mode == "audit-protected":
        audit_protected(args)
    else:
        print(json.dumps(verify_recovery(args.uninterrupted, args.resumed)), flush=True)


if __name__ == "__main__":
    main()
