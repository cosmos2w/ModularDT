#!/usr/bin/env python3
"""Fit a signed response, predict an accepted edit, draw a design or verify its native fields."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import numpy as np
import torch
from channelthermal.inverse.response_inputs import DIMENSIONS, pack
from channelthermal.inverse.response_model import load_response
from channelthermal.inverse.transport_geometry import TransportGeometry
from channelthermal.inverse.transport_inference import streams
from channelthermal.inverse.transport_reader import TransportReader

from honf_inverse_core.assembly.response_network import TREATMENTS, SignedResponse
from honf_inverse_core.assembly.response_objective import ResponseLoss
from honf_runtime.devices import resolve_device
from honf_runtime.training_output import _atomic_json


def fit(args, device):
    from channelthermal.inverse.response_bank import ResponseBank

    from honf_inverse_core.assembly.response_fit import CONFIG_PATH, fit_response

    if args.resume:
        config = json.loads((args.run / CONFIG_PATH).read_text())
        for key in ("seed", "treatment", "quadratic", "power_only"):
            value = getattr(args, key)
            if value is not None and value != config[key]:
                raise ValueError(f"Changed response option {key} at resume")
    else:
        if args.treatment is None or args.seed is None:
            raise ValueError("Specify the treatment and seed for a fresh fit")
        config = {
            "seed": args.seed,
            "treatment": args.treatment,
            "quadratic": bool(args.quadratic),
            "power_only": bool(args.power_only),
            "total_epochs": 1000,
            "batch_size": 32,
            "warmup_epochs": 20,
            "peak_learning_rate": 3e-4,
            "final_learning_rate": 3e-5,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "validation_every_epochs": 1 if args.technical else 100,
            "checkpoint_every_epochs": 100,
            "runtime": {"plot_every_steps": 10},
            "bank": str(args.bank.resolve()),
            "normalization_source": str(args.normalization.resolve()),
            "technical": args.technical,
        }
    if config["power_only"] and not config["technical"]:
        raise ValueError("The isolated power slice is for qualification only")
    if config["technical"] and args.stop_after > 24:
        raise ValueError("Technical qualification exceeds the round allowance")
    if (
        str(args.bank.resolve()) != config["bank"]
        or str(args.normalization.resolve()) != config["normalization_source"]
    ):
        raise ValueError("Response data source differs from the saved configuration")
    bank = ResponseBank.load(args.bank)
    physical = json.loads(args.normalization.read_text())
    if not np.array_equal(physical["physical"]["field_std"], bank.field_scales):
        raise ValueError("FIT physical scales differ")
    train, validation, masks = pack(bank, physical["physical"], device, power_only=config["power_only"])
    if not config["technical"]:
        sizes = tuple(len(batch["active"]) for batch in (*train, *validation))
        if sizes != (351, 410, 39, 66):
            raise ValueError(f"Unexpected number of measured response parents {sizes}")
    spec = dict(
        DIMENSIONS, width=128, heads=4, exchanges=2, quadratic=config["quadratic"], treatment=config["treatment"]
    )
    normalized = {
        "physical": physical["physical"],
        "demand": physical["demand"],
        "network": spec,
        "seed": config["seed"],
        "teacher": bank.metadata["teacher"],
        "operation_scales": bank.operation_scales.tolist(),
    }
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = SignedResponse(**spec).to(device)
    loss = ResponseLoss(bank.operation_matrix.copy(), bank.field_scales, bank.operation_scales).to(device)
    print(f"Loaded {len(bank.bases)} current states, {len(bank.edits)} labels. {spec}", flush=True)
    return fit_response(
        model,
        loss,
        train=train,
        validation=validation,
        run=args.run,
        config=config,
        train_eligible=masks,
        normalization=normalized,
        resume=args.resume,
        stop_after=args.stop_after,
        disable_progress=args.no_progress,
    )


def deploy(args, device):
    model = load_response(args.checkpoint, args.round1_root, device)
    reader = TransportReader(args.round1_root, args.teacher, device=device)
    record = json.loads(args.request.read_text())
    compiler = model.observations.compiler
    request = compiler.parse(record.get("request", record))
    initial = {} if not args.initial else json.loads(args.initial.read_text())
    geometry = TransportGeometry.from_request(
        compiler, request, member_ids=initial.get("member_ids"), free=initial.get("free")
    )
    seeds = streams(args.seed)
    raw = initial.get("raw_members", initial.get("members"))
    if args.command == "draw":
        from channelthermal.inverse.response_inference import response_draw

        result = response_draw(
            model,
            reader,
            geometry,
            seeds,
            raw=raw,
            decisions=args.decisions,
            zero_mode=args.zero_mode,
            proposal_model=load_response(args.proposal_checkpoint, args.round1_root, device)
            if args.proposal_checkpoint
            else None,
        )
    else:
        members = np.asarray(raw, dtype=np.float64)
        if geometry.check(members)[1]:
            raise ValueError("An accepted source is required for prediction or replay")
        obs, receipt, _ = reader.read_dense(
            members,
            request.re,
            requests=(request,),
            member_ids=geometry.member_ids,
            organization=model.capture and args.command == "predict",
        )
        result = {"read": receipt, "members": members.tolist(), "member_ids": list(geometry.member_ids)}
        if obs is not None:
            result["measurement"] = model.observations.measure(request, obs).to_record()
            if args.command == "predict":
                proposed = json.loads(args.proposed.read_text())["members"]
                result["edit"] = model.proposed_edit(obs, geometry, proposed)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    _atomic_json(args.output, result)
    return {"output": str(args.output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    for flag in ("run", "bank", "normalization"):
        train.add_argument("--" + flag, type=Path, required=True)
    train.add_argument("--treatment", choices=TREATMENTS)
    train.add_argument("--seed", type=int)
    train.add_argument("--power-only", action="store_true", default=None)
    train.add_argument("--quadratic", action="store_true", default=None)
    train.add_argument("--technical", action="store_true")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--no-progress", action="store_true")
    train.add_argument("--stop-after", type=int, required=True)
    for name in ("draw", "predict", "replay"):
        public = commands.add_parser(name)
        for flag in ("round1-root", "request", "teacher", "checkpoint", "output"):
            public.add_argument("--" + flag, type=Path, required=True)
        public.add_argument("--initial", type=Path, required=name != "draw")
        public.add_argument("--seed", type=int, default=0)
        if name == "predict":
            public.add_argument("--proposed", type=Path, required=True)
        if name == "draw":
            public.add_argument("--decisions", type=int, choices=(1, 4, 8), default=4)
            public.add_argument("--zero-mode", action="store_true")
            public.add_argument("--proposal-checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    print(json.dumps((fit if args.command == "fit" else deploy)(args, device), indent=2, default=str))


if __name__ == "__main__":
    main()
