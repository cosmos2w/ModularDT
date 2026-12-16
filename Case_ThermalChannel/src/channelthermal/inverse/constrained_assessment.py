"""Record public attempts, then verify those precise records on native physical support."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.local_training import CONSTRAINED_CONFIGURATIONS, restore_constrained_generator
from honf_runtime.training_output import _atomic_json

from .constrained_inference import draw_constrained
from .constrained_panels import prompts
from .constrained_reader import SourceReader, save_organization
from .local_assembly import ThermalLocalCompiler
from .local_assembly_assessment import (
    read_records,
    record_public_draw,
    save_dense_field,
    score_reference,
    write_records,
)
from .local_assembly_data import LocalAssemblyProvider

_WORKER = None


def _init_worker(bank, support):
    global _WORKER
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _WORKER = SourceReader(bank, LocalAssemblyProvider(bank, support))


def _read_start(task):
    record, keys, capture = task
    request = _WORKER.provider.compiler.parse(record["request"])
    start = perf_counter()
    (receipt, dense), reads = _WORKER.read(
        record["base"]["members"], request.re, requests=(request,), case_key=keys[0], organization=capture
    )
    result = {"request_ids": keys, "receipt": receipt, "current": None, "elapsed": perf_counter() - start}
    if reads is None:
        return result, None, None
    ids = reads["module_ids"].tolist()
    if len(ids) != request.count or len(set(ids)) != request.count:
        raise ValueError("Source reader did not preserve the original Thermal member slots")
    result.update(
        current={
            "provenance": "native_replay",
            "member_ids": ids,
            "members": record["base"]["members"],
            "members_encoded": record["base_members_encoded"],
            "field_noise": record["base_fields_encoded"],
            "fields": receipt["fields"],
            "valid": receipt["valid"],
            "read": {"member_ids": ids, "strength": reads["strength"].tolist(), "shares": reads["shares"].tolist()},
        },
        read_timing=reads["timing_seconds"],
        read_work=reads["work"],
        environment_strength=reads["environment_strength"].tolist(),
    )
    return result, reads.get("organization"), dense if capture else None


def _score(record):
    start = perf_counter()
    score = {key: record[key] for key in ("request_id", "variant", "draw_index")}
    dense = None
    if record["status"] != "recorded":
        failure = record["status"]
        score.update(
            success=False, measurable=False, valid_geometry=False, failures=[failure], first_failure=failure, work={}
        )
    else:
        verified, dense = _WORKER.score_draw(record)
        score.update(verified)
        if record["variant"] != "legal_start":
            request = _WORKER.provider.compiler.parse(record["request"])
            if all(term.reduction_id is None for term in request.terms):
                fields = np.asarray(record["field_hypothesis"])
                score["hypothesis"] = score_reference(_WORKER.provider, request, fields, np.isfinite(fields), {})
    score["scoring_seconds"] = perf_counter() - start
    return score, dense if record["capture"] else None


def _sources(output, pool, panel, rows, original):
    """Trace each unique unmodified base once, with the same receipt for both revision modes."""
    path = output / "sources.jsonl"
    grouped = defaultdict(list)
    for row in rows:
        if panel["requests"][row["request_id"]]["family"] == "contrast":
            grouped[tuple(row["seed_entropy"])].append(row["request_id"])
    original_draws = read_records(original / "controls/base_draws.jsonl")
    starts = {tuple(row["seed_entropy"]): row for row in original_draws}
    if len(grouped) > 141 or starts.keys() != grouped.keys():
        raise ValueError("All directional requests must use the inherited legal starts")
    if not path.exists():
        capture = panel["examples"][0]["low"]
        tasks = [(starts[seed], keys, capture in keys) for seed, keys in grouped.items()]
        with path.open("x") as stream:
            for result, organization, dense in pool.map(_read_start, tasks):
                if organization is not None:
                    save_organization(organization, output / "organization.npz")
                    save_dense_field(output, "source_native", dense)
                print(json.dumps(result, allow_nan=False), file=stream, flush=True)
    traces = read_records(path)
    if [trace["request_ids"] for trace in traces] != list(grouped.values()):
        raise ValueError("Incomplete or mismatched source receipts")
    return {key: trace["current"] for trace in traces for key in trace["request_ids"]}


def _generate(compiler, model, norm, prompt, source=None):
    req = compiler.parse(prompt["request"])
    seed = np.random.SeedSequence(prompt["seed_entropy"])
    variant = prompt["variant"]
    if variant == "legal_start":
        result = record_public_draw(compiler, req, None, seed)
    elif variant in ("field_revision", "member_revision") and source is None:
        result = {"status": "source_unavailable", "generation_seconds": 0.0, "base_seconds": 0.0}
    else:
        result = draw_constrained(
            compiler,
            req,
            model,
            norm,
            seed,
            protected=variant != "raw",
            current=source,
            use_prior=variant == "member_revision",
            capture=prompt["capture"],
        )
    return {**prompt, **result}


def _draws(panel, rows, epoch, configuration, model, norm, compiler, sources):
    controls = configuration == "Legal_Start"
    residual = configuration == "Residual_Field_Assembly"
    for prompt in prompts(panel, rows, epoch, residual=residual, controls=controls):
        yield _generate(compiler, model, norm, prompt)
        key = prompt["request_id"]
        if (
            residual
            and epoch == 1000
            and prompt["variant"] == "protected"
            and not prompt["draw_index"]
            and panel["requests"][key]["family"] == "contrast"
        ):
            for variant in ("field_revision", "member_revision"):
                yield _generate(compiler, model, norm, dict(prompt, variant=variant), sources[key])


def _assess_run(output, pool, configuration, attempts):
    dest = output / configuration
    dest.mkdir(exist_ok=True)
    drawn = dest / "draws.jsonl"
    if not drawn.exists():
        write_records(drawn, attempts)
    records = read_records(drawn)
    scores = dest / "scores.jsonl"
    if not scores.exists():
        with scores.open("x") as stream:
            for score, dense in pool.map(_score, records, chunksize=2):
                if dense is not None:
                    save_dense_field(dest, f"native_{score['request_id']}_{score['variant']}", dense)
                print(json.dumps(score, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    results = read_records(scores)
    for record, score in zip(records, results, strict=True):
        if any(record[key] != score[key] for key in ("request_id", "draw_index", "variant")):
            raise ValueError("The scored request differs from the recorded candidate")
    return {
        "attempts": len(records),
        "generated": sum(row["status"] == "recorded" for row in records),
        "network_calls": sum(len(row.get("steps", [])) for row in records),
        "replays": sum(bool(row.get("work")) for row in results),
        "native_worker_seconds": sum(row["scoring_seconds"] for row in results),
        "base_seconds": sum(row["base_seconds"] for row in records),
        "generation_seconds": sum(row["generation_seconds"] for row in records),
    }


def assess(round_root: Path, bank: Path, previous: Path, epoch: int, workers: int):
    """Evaluate a scheduled raw checkpoint. CPU workers use the frozen averaged teacher."""
    if epoch not in (100, 500, 1000):
        raise ValueError("Expected a scheduled assessment epoch")
    torch.set_num_threads(1)
    started = perf_counter()
    root = round_root / "assessment"
    panel = json.loads((root / "private_panel.json").read_text())
    rows = read_records(root / "public_requests.jsonl")
    output = root / f"epoch_{epoch:04d}"
    output.mkdir(exist_ok=True)
    original = previous / "assessment/epoch_1000"
    summary = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(bank, previous / "support"),
    ) as pool:
        sources = _sources(output, pool, panel, rows, original) if epoch == 1000 else {}
        for configuration in CONSTRAINED_CONFIGURATIONS:
            checkpoint = round_root / "runs/ThermalChannel" / configuration / "checkpoints" / f"epoch_{epoch:04d}.pt"
            model, norm = restore_constrained_generator(checkpoint)
            compiler = ThermalLocalCompiler(bank, norm["physical"])
            draws = _draws(panel, rows, epoch, configuration, model, norm, compiler, sources)
            summary[configuration] = _assess_run(output, pool, configuration, draws)
        if epoch == 1000:
            draws = _draws(panel, rows, epoch, "Legal_Start", None, None, compiler, {})
            summary["Legal_Start"] = _assess_run(output, pool, "Legal_Start", draws)
    receipt = {"summaries": summary, "elapsed_seconds": perf_counter() - started, "workers": workers, "epoch": epoch}
    _atomic_json(output / "execution.json", receipt)
    return receipt


def _index_results(directory, configuration, records):
    draws = read_records(
        directory
        / ("base_draws.jsonl" if configuration == "Legal_Start" and directory.name == "controls" else "draws.jsonl")
    )
    scores = read_records(directory / "scores.jsonl")
    for draw, score in zip(draws, scores, strict=True):
        key, index = draw["request_id"], draw["draw_index"]
        if (key, index, draw["variant"]) != (score["request_id"], score["draw_index"], score["variant"]):
            raise ValueError("Draws and native results are out of order")
        variant = "legal_start" if configuration == "Legal_Start" else draw["variant"]
        identity = (configuration, variant, key, index)
        if identity in records:
            raise ValueError(f"Repeated candidate result {identity}")
        records[identity] = {**draw, **score, "variant": variant}


def _index_sources(folder, provider, prompts_by_id, records):
    """Rescore opposite requests on identical stored starts without another forward."""
    for trace in read_records(folder / "sources.jsonl"):
        receipt = trace["receipt"]
        initial = next(
            records["Legal_Start", "legal_start", key, 0]
            for key in trace["request_ids"]
            if ("Legal_Start", "legal_start", key, 0) in records
        )
        for key in trace["request_ids"]:
            prompt = prompts_by_id[key]
            if prompt["seed_entropy"] != initial["seed_entropy"]:
                raise ValueError("A revision source cannot be shared across different random inputs")
            request = provider.compiler.parse(prompt["request"])
            if receipt["missing_support"]:
                result = {
                    "success": False,
                    "measurable": False,
                    "first_failure": "support",
                    "failures": receipt["missing_support"],
                }
            else:
                result = score_reference(provider, request, receipt["fields"], receipt["valid"], receipt["reductions"])
            identity = ("Legal_Start", "legal_start", key, 0)
            if identity in records:
                previous = records[identity]
                if any(
                    previous.get(name) != receipt.get(name) for name in ("fields", "valid", "missing_support")
                ) or any(previous[name] != result[name] for name in ("success", "measurable")):
                    raise ValueError("Current source disagrees with the frozen unmodified-start replay")
            else:
                records[identity] = {**initial, **prompt, **receipt, **result}
            for variant in ("field_revision", "member_revision"):
                revision = records["Residual_Field_Assembly", variant, key, 0]
                revision["source_cost"] = trace["elapsed"]
                revision["source_forward"] = int(bool(receipt["work"]))
                if (trace["current"] is None) != (revision["status"] == "source_unavailable"):
                    raise ValueError("Missing source status was not preserved")


def collect_results(round_root, bank, previous, epoch):
    """Join recorded candidates and offline controls, independently checking actual stochastic inputs."""
    folder = round_root / "assessment" / f"epoch_{epoch:04d}"
    panel = json.loads((folder.parent / "private_panel.json").read_text())
    public = {r["request_id"]: r for r in read_records(folder.parent / "public_requests.jsonl")}
    records = {}
    for name in CONSTRAINED_CONFIGURATIONS:
        _index_results(folder / name, name, records)
    inherited = previous / "assessment/epoch_1000"
    if epoch == 1000:
        _index_results(folder / "Legal_Start", "Legal_Start", records)
        _index_results(inherited / "controls", "Legal_Start", records)
        _index_sources(folder, LocalAssemblyProvider(bank, previous / "support"), public, records)
        frozen = {
            r["request_id"]: r
            for r in read_records(round_root / "diagnostic/draws.jsonl")
            if r["method"] == "Euler_Feasible_8"
        }
        for row in read_records(round_root / "diagnostic/scores.jsonl"):
            if row["method"] == "Euler_Feasible_8":
                key = row["request_id"]
                records["Frozen_Assembly", "protected", key, 0] = {
                    **public[key],
                    **frozen[key],
                    **row,
                    "variant": "protected",
                    "draw_index": 0,
                }
    expected = {100: 78, 500: 422, 1000: 2927}
    if len(records) != expected[epoch]:
        raise ValueError(f"Missing recorded results for epoch {epoch} ({len(records)} of {expected[epoch]})")
    bases = {}
    for (_, _, key, index), record in records.items():
        if record["request"] != public[key]["request"] or record["seed_entropy"] != [
            *public[key]["seed_entropy"][:-1],
            index,
        ]:
            raise ValueError(f"Public request or seed mismatch for {key}")
        if record.get("base_members_encoded") is None:
            continue
        # Supplied exact observations are clamped, so compare free noise only at matching masks.
        seed = tuple(record["seed_entropy"])
        members, values, mask = (
            np.asarray(record[name]) for name in ("base_members_encoded", "base_fields_encoded", "observed")
        )
        old_members, old_values, old_mask = bases.setdefault(seed, (members, values, mask))
        common = ~(mask | old_mask)
        if not np.array_equal(members, old_members) or not np.array_equal(values[common], old_values[common]):
            raise ValueError(f"Unpaired member or free field base for {key}, draw {index}")
    return panel, records
