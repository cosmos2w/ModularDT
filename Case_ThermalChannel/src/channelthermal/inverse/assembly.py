"""Thermal output binding. Generation finishes and is recorded before native replay."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.sampling import sample
from honf_runtime.training_output import _atomic_json

from .assembly_bank import RequestCompiler


def draw(model, norm, compiler: RequestCompiler, request: dict, *, seed: int, intervene=False) -> dict:
    """Draw one unordered design, keeping source-precision fixed records outside the flow."""
    started = perf_counter()
    device = next(model.parameters()).device
    public = compiler.compile([request], norm.to("cpu")).to(device)
    fixed = request.get("fixed", {})
    supplied = [fixed["member"]] if "member" in fixed else fixed.get("members", [])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prepared = perf_counter()
    result = sample(model, public, norm, seed=seed, intervene=intervene)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    generated = perf_counter()
    frames = []
    for frame in result.frames:
        members = frame.members[0].tolist()
        members[: len(supplied)] = supplied
        frames.append(
            {
                "step": frame.step,
                "members": members,
                "fields": frame.fields[0].tolist(),
                "assignment": frame.assignment[0].tolist(),
                "strength": frame.strength[0].tolist(),
                "availability": frame.availability[0].tolist(),
                "proposals": frame.proposals[0].tolist() if frame.proposals is not None else None,
            }
        )
    return {
        "request": request,
        "seed": seed,
        "count": int(result.count.item()),
        "re": float(result.control.item()),
        "members": frames[-1]["members"],
        "fixed_members": len(supplied),
        "frames": frames,
        "permutation": result.permutation[0].tolist() if intervene else None,
        "compile_seconds": prepared - started,
        "generation_seconds": generated - prepared,
        "evaluations": 8,
    }


def record_draw(path: Path, model, norm, compiler, request, *, seed, intervene=False):
    if path.exists():
        raise FileExistsError(f"A draw already exists at {path}")
    record = draw(model, norm, compiler, request, seed=seed, intervene=intervene)
    _atomic_json(path, record)
    return record


def score_record(path: Path, evaluator):
    """Replay the saved draw once. Invalid geometry never reaches the frozen predictor."""
    record = json.loads(path.read_text())
    request, members, control = record["request"], record["members"], record["re"]
    score = evaluator.score(request, members, control)
    score["retrieval"] = evaluator.retrieve(request)
    score["nearest"] = evaluator.nearest(request, members, control)
    if score["valid_geometry"]:
        frame = record["frames"][-1]
        common = np.asarray(score["public_valid"]) & (np.asarray(frame["availability"]) >= 0.5)
        score["common_points"] = int(common.sum())
        if common.any():
            difference = np.asarray(frame["fields"])[common] - np.asarray(score["public_fields"], dtype=float)[common]
            score["surrogate_rmse"] = np.sqrt((difference**2).mean(axis=0)).tolist()
    return score
