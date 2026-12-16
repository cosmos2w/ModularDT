"""Run the frozen Thermal local-request panels and build their paired receipts."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .assembly_bank import FIELD_CHANNELS
from .local_assembly import ThermalLocalCompiler
from .local_assembly_assessment import (
    EVALUATION_SEED,
    LocalNativeAssessment,
    design_distance,
    field_difference_on_common_fluid,
    generate_public_draws,
    read_records,
    save_dense_field,
    score_reference,
    write_records,
)
from .local_assembly_data import LocalAssemblyProvider

CONFIGURATIONS = ("Physical_Field_Assembly", "Context_Aligned_Assembly", "Context_and_Member_Assembly")
FAMILIES = ("contrast", "four_values", "one_value", "point_band", "aggregate")


def _csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _json(path, value):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def _request_key(request):
    return json.dumps(request.to_record(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def build_panels(provider, support: Path):
    """Only this preparation path reads the evaluator-private source schedule."""
    rows, keys, pairs, metadata = [], {}, [], {}
    source = _csv(support / "assessment_private.csv")
    stencils = json.loads((support / "support.json").read_text(encoding="utf-8"))["scales"]
    example_ids = ("0472", max(source, key=lambda row: int(row["count"]))["source_id"])

    def register(count, re, stencil, family, levels):
        request = provider.view(count, re, stencil, family, levels)
        key = _request_key(request)
        if key in keys:
            return keys[key]
        request_id = f"request_{len(rows) + 1:03d}"
        fit_ids = [state.case_id if hasattr(state, "case_id") else state for state in provider.fit_answers(request)]
        held = [
            state
            for state in provider.dev_states
            if state.re == re
            and len(state.members) == count
            and score_reference(provider, request, state.fields, state.valid, state.reductions)["success"]
        ]
        groups = sorted({state.group for state in held})
        meta = {
            "request_id": request_id,
            "family": family,
            "levels": levels,
            "stencil": stencil,
            "count": count,
            "re": re,
            "fit_answers": fit_ids,
            "held_witnesses": [state.case_id for state in held],
            "held_groups": groups,
            "primary": False,
            "small_panel": False,
            "capture_trajectory": False,
        }
        meta["aggregate_operation"] = next((term.reduction_id for term in request.terms if term.reduction_id), None)
        fixture = stencils[stencil]
        entropy = [EVALUATION_SEED, count, re, *fixture["points"], FIELD_CHANNELS.index(fixture["primary"])]
        rows.append({"request_id": request_id, "request": request.to_record(), "seed_entropy": entropy})
        metadata[request_id] = meta
        keys[key] = request_id
        return request_id

    for row in source:
        request_id = register(
            int(row["count"]),
            int(row["re"]),
            int(row["stencil_index"]),
            row["family"],
            json.loads(row["label_or_level"]),
        )
        meta = metadata[request_id]
        if meta["primary"]:
            raise ValueError(f"Repeated physical request in the fixed assessment schedule: {request_id}")
        if len(meta["fit_answers"]) != int(row["fit_answers"]) or row["source_id"] not in meta["held_witnesses"]:
            raise ValueError(f"Factual answer receipt disagrees with the Round-2 schedule: {row}")
        meta.update(
            primary=True,
            source_id=row["source_id"],
            geometry_group=row["geometry_group"],
            small_panel=row["small_panel"] == "1",
        )
        if row["source_id"] == example_ids[1] and row["family"] == "contrast" and meta["small_panel"]:
            meta["capture_trajectory"] = True

    for row in _csv(support / "contrast_pairs_private.csv"):
        count, re, stencil = (int(row[key]) for key in ("module_count", "re", "stencil_index"))
        low, high = (register(count, re, stencil, "contrast", [level]) for level in (-1, 1))
        pairs.append(
            {
                "low": low,
                "high": high,
                "count": count,
                "re": re,
                "stencil": stencil,
                "low_witnesses": row["negative_witness_ids"].split(),
                "high_witnesses": row["positive_witness_ids"].split(),
            }
        )
        if (count, re, stencil) == (4, 90, 0):
            metadata[low]["capture_trajectory"] = metadata[high]["capture_trajectory"] = True

    if len(rows) != 367 or len(pairs) != 80 or sum(meta["primary"] for meta in metadata.values()) != 297:
        raise ValueError(
            "The declared Thermal schedule must produce 297 primary and secondary requests and 70 more signs."
        )
    return rows, metadata, pairs, example_ids


def _prompt(row: dict, draw: int = 0, variant: str = "flow", *, trajectory=False, mechanism=False):
    return dict(
        row,
        seed_entropy=[*row["seed_entropy"], draw],
        draw_index=draw,
        variant=variant,
        capture_trajectory=trajectory,
        capture_mechanism=mechanism,
    )


def milestone_prompts(rows, metadata, milestone: int, *, intervention: bool, controls: bool = False):
    for row in rows:
        meta = metadata[row["request_id"]]
        if controls:
            if meta["primary"] and meta["family"] == "contrast":
                yield _prompt(row, variant="unchanged_base")
            continue
        if milestone == 100 and (not meta["primary"] or meta["family"] != "four_values"):
            continue
        if milestone == 500 and (not meta["primary"] or meta["family"] not in ("four_values", "contrast")):
            continue
        ensemble = milestone == 1000 and meta["small_panel"] and meta["family"] == "contrast"
        capture = milestone == 1000 and meta["capture_trajectory"]
        yield _prompt(row, trajectory=capture, mechanism=ensemble and intervention)
        if ensemble:
            for index in (1, 2, 3):
                yield _prompt(row, index)
            if intervention:
                yield _prompt(row, variant="mixed_assignment", mechanism=True)


def _checkpoint_name(path):
    return path.parent.parent.name


_WORKER = None


def _initialize_worker(round1_root, support):
    global _WORKER
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _WORKER = LocalNativeAssessment(round1_root, LocalAssemblyProvider(round1_root, support))


def _score_draw_group(task):
    records, dense_preselected = task
    output, pair_fields, fields_by_draw = [], [], {}
    for record in records:
        started = perf_counter()
        score, dense = _WORKER.score_draw(record)
        score["scoring_seconds"] = perf_counter() - started
        draw, variant = record["draw_index"], record["variant"]
        selector = dense_preselected and variant == "flow" and draw == 0
        early_failure_candidate = score["first_failure"] == "native_requirement" and variant == "flow" and draw == 0
        output.append(
            (record["request_id"], variant, draw, score, dense if selector or early_failure_candidate else None)
        )
        if len(records) > 1 and variant == "flow" and score["success"]:
            fields_by_draw[draw] = dense
    for left, right in combinations(fields_by_draw, 2):
        pair_fields.append(
            {
                "left": left,
                "right": right,
                "full_field_gap": field_difference_on_common_fluid(fields_by_draw[left], fields_by_draw[right]),
            }
        )
    return output, pair_fields


def _witness_task(task):
    case_id, records, keep_dense = task
    provider = _WORKER.provider
    state = provider.states_by_id[case_id]
    replay, arrays = _WORKER.replay(state.members, state.re, reference=state, case_key=f"held_{case_id}")
    checks = []
    for record in records:
        request = provider.compiler.parse(record["request"])
        measured = score_reference(provider, request, state.fields, state.valid, state.reductions)
        predicted = score_reference(provider, request, replay["fields"], replay["valid"], replay["reductions"])
        checks.append({"request_id": record["request_id"], "measured": measured, "replay": predicted})
    return {"case_id": case_id, "replay": replay, "requests": checks}, arrays if keep_dense else None


def _executor(round1_root, support, workers):
    return ProcessPoolExecutor(
        max_workers=workers,
        mp_context=get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(round1_root, support),
    )


def score_draw_file(output, round1_root, support, prompts, metadata, workers):
    """Workers score recorded draws. Only predeclared field displays are retained."""
    scores_path = output / "scores.jsonl"
    if scores_path.exists():
        return read_records(scores_path)
    started = perf_counter()
    groups = defaultdict(list)
    for row in read_records(prompts):
        groups[row["request_id"]].append(row)
    tasks = [(group, metadata[request_id]["capture_trajectory"]) for request_id, group in groups.items()]
    scores, ensemble, early_failure = [], {}, False
    with _executor(round1_root, support, workers) as executor:
        for group, pair_fields in executor.map(_score_draw_group, tasks, chunksize=2):
            for request_id, variant, draw, scored, dense in group:
                record = {"request_id": request_id, "variant": variant, "draw_index": draw, **scored}
                selected = metadata[request_id]["capture_trajectory"] and variant == "flow" and draw == 0
                earliest = not early_failure and scored["first_failure"] == "native_requirement"
                if dense is not None and (selected or earliest):
                    record["field_array"] = save_dense_field(output, f"native_{request_id}_{draw}", dense)
                    early_failure |= earliest
                scores.append(record)
            if len(group) >= 4 and group[0][1] == "flow":
                ensemble[group[0][0]] = pair_fields
    _json(output / "ensemble_native_gaps.json", ensemble)
    _json(
        output / "scoring_receipt.json",
        {"workers": workers, "elapsed_seconds": perf_counter() - started, "attempts": len(scores)},
    )
    write_records(scores_path, scores)
    return scores


def factual_controls(output, round1_root, support, provider, rows, metadata, pairs, example_ids, workers):
    control = output / "controls"
    control.mkdir(exist_ok=True)
    first = [row for row in rows if metadata[row["request_id"]]["primary"]]
    lookup = []
    for row in rows:
        meta = metadata[row["request_id"]]
        fits = meta["fit_answers"]
        retrieved = {
            "request_id": row["request_id"],
            "fit_answer_count": len(fits),
            "case_id": fits[0] if fits else None,
            "status": "measured" if fits else "abstain",
        }
        if fits:
            state = provider.states_by_id[fits[0]]
            request = provider.compiler.parse(row["request"])
            retrieved["members"] = state.members.tolist()
            retrieved["measured_request"] = score_reference(
                provider, request, state.fields, state.valid, state.reductions
            )
        lookup.append(retrieved)
    write_records(control / "lookup.jsonl", lookup)
    requests_by_witness = defaultdict(list)
    for row in first:
        requests_by_witness[metadata[row["request_id"]]["source_id"]].append(row)
    witness_path = control / "witnesses.jsonl"
    if not witness_path.exists():
        started = perf_counter()
        tasks = [
            (state.case_id, requests_by_witness[state.case_id], state.case_id in example_ids)
            for state in provider.dev_states
        ]
        witnesses = []
        with _executor(round1_root, support, workers) as executor:
            for row, dense in executor.map(_witness_task, tasks, chunksize=2):
                if dense is not None:
                    row["field_array"] = save_dense_field(control, f"witness_{row['case_id']}", dense)
                witnesses.append(row)
        _json(
            control / "witness_replay_receipt.json",
            {"workers": workers, "witnesses": len(witnesses), "elapsed_seconds": perf_counter() - started},
        )
        write_records(witness_path, witnesses)

    prompts = control / "public_base_requests.jsonl"
    writes = control / "base_draws.jsonl"
    if not writes.exists():
        write_records(prompts, milestone_prompts(rows, metadata, 1000, intervention=False, controls=True))
        write_records(writes, generate_public_draws(prompts, provider.compiler, None))
    scores = score_draw_file(control, round1_root, support, writes, metadata, workers)
    result = {
        "base": panel_summary(scores, metadata, first_variant="unchanged_base"),
        "witness": witness_summary(read_records(witness_path), metadata),
        "lookup": {
            key: sum(bool(row["fit_answer_count"]) for row in lookup if row["request_id"] in ids)
            for key, ids in panel_ids(metadata).items()
        },
        "lookup_reversal_pairs_with_both_signs": sum(
            all(metadata[pair[sign]]["fit_answers"] for sign in ("low", "high")) for pair in pairs
        ),
        "fit_separation": library_separation(provider, metadata),
    }
    _json(control / "summary.json", result)
    return result


def library_separation(provider, metadata):
    conditions = {(row["count"], row["re"]) for row in metadata.values() if row["primary"]}
    rows = []
    for count, re in sorted(conditions):
        library = [state for state in provider.fit_states if state.re == re and len(state.members) == count]
        for state in library:
            alternatives = [
                distance
                for other in library
                if state.group != other.group
                and (distance := design_distance(state.members, other.members)) is not None
            ]
            if alternatives:
                rows.append(
                    {
                        "count": count,
                        "re": re,
                        "case_id": state.case_id,
                        **min(alternatives, key=lambda row: row["position_rms"]),
                    }
                )
    return {"summary": _distance_summary(rows), "records": rows}


def run_assessment(
    round1_root: Path,
    support: Path,
    output: Path,
    milestone: int,
    checkpoints,
    *,
    workers: int,
    device="cpu",
    controls: bool = False,
    combine_only: bool = False,
):
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    provider = LocalAssemblyProvider(round1_root, support)
    rows, metadata, pairs, example_ids = build_panels(provider, support)
    _json(output / "private_panel.json", {"requests": metadata, "pairs": pairs, "example_ids": example_ids})
    teacher_provider = None

    for path in checkpoints:
        name = _checkpoint_name(path)
        if name not in CONFIGURATIONS:
            raise ValueError(f"Checkpoint run directory must identify its configuration, found {name!r}")
        if path.name != f"epoch_{milestone:04d}.pt":
            raise ValueError(f"Use the age-matched saved milestone, found {path.name!r} for epoch {milestone}")
        run = output / name
        run.mkdir(exist_ok=True)
        recorded = run / "draws.jsonl"
        public_requests = run / "public_requests.jsonl"
        intervention = name == "Context_and_Member_Assembly"
        model = None
        if not combine_only and not recorded.exists():
            from honf_inverse_core.assembly.local_training import restore_local_generator

            draw_started = perf_counter()
            model, scales = restore_local_generator(path, device=device)
            compiler = ThermalLocalCompiler(round1_root, scales)
            prompts = milestone_prompts(rows, metadata, milestone, intervention=intervention)
            write_records(public_requests, prompts)
            write_records(recorded, generate_public_draws(public_requests, compiler, model, device=device))
            _json(
                run / "draw_receipt.json",
                {
                    "checkpoint": str(path.resolve()),
                    "configuration": name,
                    "milestone_epoch": milestone,
                    "runtime_device": str(device),
                    "elapsed_seconds": perf_counter() - draw_started,
                },
            )
        if not combine_only:
            draws = read_records(recorded)
            scores = score_draw_file(run, round1_root, support, recorded, metadata, workers)
            summary = summarize_model(draws, scores, metadata, pairs if milestone == 1000 else (), run)
            diagnostic_path = run / "held_teacher_diagnostic.jsonl"
            if milestone == 1000 and not diagnostic_path.is_file():
                from honf_inverse_core.assembly.local_training import restore_local_generator

                from .local_assembly_diagnostics import held_teacher_diagnostics

                if teacher_provider is None:
                    teacher_provider = LocalAssemblyProvider(round1_root, support, context=True, members=True)
                if model is None:
                    model, _ = restore_local_generator(path, device=device)
                records = held_teacher_diagnostics(
                    model, teacher_provider, rows, metadata, run / "held_teacher_weights.npz", device=device
                )
                write_records(diagnostic_path, records)
            if diagnostic_path.is_file():
                summary["held_teacher_diagnostic"] = diagnostic_summary(read_records(diagnostic_path))
            _json(run / "summary.json", summary)

    if controls:
        factual_controls(output, round1_root, support, provider, rows, metadata, pairs, example_ids, workers)

    combined = combine_assessments(output, metadata, milestone)
    combined["command_elapsed_seconds"] = perf_counter() - started
    _json(output / "summary.json", combined)
    return combined


def panel_ids(metadata):
    primary = [row for row in metadata.values() if row["primary"]]
    result = {family: [row["request_id"] for row in primary if row["family"] == family] for family in FAMILIES}
    for covered, label in ((True, "contrast_covered"), (False, "contrast_uncovered")):
        result[label] = [
            row["request_id"] for row in primary if row["family"] == "contrast" and bool(row["fit_answers"]) == covered
        ]
    for operation in sorted({row["aggregate_operation"] for row in primary if row["aggregate_operation"]}):
        result[f"aggregate_{operation}"] = [
            row["request_id"] for row in primary if row["aggregate_operation"] == operation
        ]
    return result


def _distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "median": None, "q10": None, "q90": None}
    q10, median, q90 = np.quantile(values, (0.1, 0.5, 0.9))
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "median": float(median),
        "q10": float(q10),
        "q90": float(q90),
    }


def _distance_summary(rows):
    rows = [row for row in rows if row is not None]
    return {name: _distribution(row[name] for row in rows) for name in ("position_rms", "attribute_rms")}


def panel_summary(scores, metadata, *, first_variant="flow"):
    index = {row["request_id"]: row for row in scores if row["draw_index"] == 0 and row["variant"] == first_variant}
    outcomes = {}
    for stratum, ids in panel_ids(metadata).items():
        entries = [index[request_id] for request_id in ids if request_id in index]
        if not entries:
            continue
        geometry_hits = defaultdict(list)
        for row in entries:
            groups = metadata[row["request_id"]]["held_groups"]
            if len(groups) == 1:
                geometry_hits[groups[0]].append(row["success"])
        worst = [
            max(values)
            for row in entries
            if row["measurable"]
            and (
                values := [
                    term["normalized_violation"] for term in row["terms"] if term["normalized_violation"] is not None
                ]
            )
        ]
        measurable = sum(row["measurable"] for row in entries)
        hits = [row["request_id"] for row in entries if row["success"]]
        outcomes[stratum] = {
            "attempts": len(entries),
            "hits": len(hits),
            "hit_request_ids": hits,
            "valid_geometry": sum(row["valid_geometry"] for row in entries),
            "measurable": measurable,
            "conditional_hit_rate": len(hits) / measurable if measurable else None,
            "first_failures": dict(Counter(row["first_failure"] for row in entries if row["first_failure"])),
            "all_failures": dict(Counter(failure for row in entries for failure in row["failures"])),
            "open_boundary_failures": sum(
                term["open_boundary_failure"] for row in entries for term in row.get("terms", [])
            ),
            "worst_violation": _distribution(worst),
            "geometry_macro_mean": float(np.mean([np.mean(values) for values in geometry_hits.values()]))
            if geometry_hits
            else None,
            "geometry_macro_groups": len(geometry_hits),
            "geometry_macro_requests": sum(map(len, geometry_hits.values())),
            "native_replays": sum(bool(row["work"]) for row in entries),
        }
    return outcomes


def witness_summary(witnesses, metadata):
    by_family, by_term, by_operator = defaultdict(list), defaultdict(list), defaultdict(list)
    dense = defaultdict(list)
    for row in witnesses:
        for name, numbers in row["replay"]["physical_error"].items():
            dense[name].append(numbers)
        for request in row["requests"]:
            meta = metadata[request["request_id"]]
            by_family[meta["family"]].append(request["replay"]["success"])
            if meta["aggregate_operation"]:
                by_operator[meta["aggregate_operation"]].append(request["replay"]["success"])
            for term in request["replay"]["terms"]:
                name = " ".join((term["reducer"], term["channel"], *term["supports"]))
                by_term[name].append(term["met"])
    return {
        "witnesses": len(witnesses),
        "by_family": _boolean_summary(by_family),
        "by_operation": _boolean_summary(by_operator),
        "by_term": _boolean_summary(by_term),
        "same_layout_native_field_error": {
            name: {
                "scene_rmse": _distribution(row["rmse"] for row in rows),
                "scene_relative_l2": _distribution(row["relative_l2"] for row in rows),
                "physical_values": sum(row["valid"] for row in rows),
            }
            for name, rows in dense.items()
        },
    }


def _boolean_summary(groups):
    return {
        key: {"n": len(flags), "passed": sum(flags), "rejected": len(flags) - sum(flags)}
        for key, flags in groups.items()
    }


def diagnostic_summary(records):
    measured = [row for row in records if row["status"] == "measured"]
    result = {"requests": len(records), "measured": len(measured), "path_time": 0.9}
    stats = (
        "aligned_conditional_kl_weighted_by_teacher_mass",
        "overlap_absolute_error",
        "applied_concentration_mean_max_share",
        "teacher_concentration_mean_max_share",
    )
    result.update({name: _distribution(row[name] for row in measured) for name in stats})
    for index, role in enumerate(("member", "environment")):
        result[f"{role}_strength_rmse"] = _distribution(row["role_strength_rmse"][index] for row in measured)
    result["context_standardized_block_mse"] = [
        _distribution(row["context_standardized_block_mse"][index] for row in measured)
        for index in range(max((len(row["context_standardized_block_mse"]) for row in measured), default=0))
    ]
    result["predicted_member_row_mass"] = _distribution(mass for row in measured for mass in row["applied_member_mass"])
    result["teacher_member_row_mass"] = _distribution(mass for row in measured for mass in row["teacher_member_mass"])
    return result


def _key(row):
    return row["request_id"], row["variant"], row["draw_index"]


def _native_contrast(row):
    return row["terms"][0]["value"] if row["measurable"] else None


def _matches(value, demand):
    if value is None:
        return False
    return (
        demand["lower"] is None or value > demand["lower"] or (demand["lower_closed"] and value == demand["lower"])
    ) and (demand["upper"] is None or value < demand["upper"] or (demand["upper_closed"] and value == demand["upper"]))


def _contrast_description(request):
    term = request["terms"][0]
    channel = term["channel"]
    locations = [support["name"] for support in term["supports"]]
    name = f"{channel}_{locations[0]}_minus_{locations[1]}"
    limit = term["lower"] if term["lower"] is not None else term["upper"]
    return name, request["query_support"]["channel_units"][channel], abs(limit)


def reversal_summary(draws, scores, pairs):
    paired = []
    for pair in pairs:
        keys = [(pair[role], "flow", 0) for role in ("low", "high")]
        if any(key not in scores for key in keys):
            continue
        low, high = (scores[key] for key in keys)
        start_low, start_high = (draws[key] for key in keys)
        same_base = all(
            start_low.get(key) == start_high.get(key)
            for key in ("seed_entropy", "base_members_encoded", "base_fields_encoded")
        )
        if not same_base:
            raise ValueError(f"The opposite demands did not start from the same random tensors: {pair}")
        attained_low, attained_high = _native_contrast(low), _native_contrast(high)
        measurable = attained_low is not None and attained_high is not None
        low_term, high_term = start_low["request"]["terms"][0], start_high["request"]["terms"][0]
        contrast, units, threshold = _contrast_description(start_low["request"])
        paired.append(
            {
                **pair,
                "contrast": contrast,
                "native_units": units,
                "threshold": threshold,
                "same_initial_state": same_base,
                "low_measurable": low["measurable"],
                "high_measurable": high["measurable"],
                "both_measurable": measurable,
                "both_passed": low["success"] and high["success"],
                "low_passed": low["success"],
                "high_passed": high["success"],
                "low_achieved": attained_low,
                "high_achieved": attained_high,
                "signed_shift": attained_high - attained_low if measurable else None,
                "low_also_passes_high": _matches(attained_low, high_term),
                "high_also_passes_low": _matches(attained_high, low_term),
                "low_enters_target_from_high": measurable and low["success"] and not _matches(attained_high, low_term),
                "high_enters_target_from_low": measurable and high["success"] and not _matches(attained_low, high_term),
                "low_failures": low["failures"],
                "high_failures": high["failures"],
                "new_failures_in_low": sorted(set(low["failures"]) - set(high["failures"])),
                "new_failures_in_high": sorted(set(high["failures"]) - set(low["failures"])),
                "design_change": design_distance(start_low.get("members"), start_high.get("members")),
            }
        )
    if not paired:
        return None
    flags = (
        "both_measurable",
        "both_passed",
        "low_passed",
        "high_passed",
        "low_also_passes_high",
        "high_also_passes_low",
        "low_enters_target_from_high",
        "high_enters_target_from_low",
    )
    by_stencil = defaultdict(list)
    for row in paired:
        by_stencil[row["contrast"]].append(row)
    return {
        "expected_pairs": len(pairs),
        "paired": len(paired),
        "missing_pairs": len(pairs) - len(paired),
        **{name: sum(row[name] for row in paired) for name in flags},
        "by_stencil": {
            name: {
                "native_units": rows[0]["native_units"],
                "paired": len(rows),
                **{flag: sum(row[flag] for row in rows) for flag in flags},
                "signed_shift": _distribution(row["signed_shift"] for row in rows),
                "positive_shifts": sum(row["signed_shift"] is not None and row["signed_shift"] > 0 for row in rows),
            }
            for name, rows in by_stencil.items()
        },
        "signed_shift_divided_by_threshold": _distribution(
            row["signed_shift"] / row["threshold"] for row in paired if row["signed_shift"] is not None
        ),
        "positive_shifts": sum(row["signed_shift"] is not None and row["signed_shift"] > 0 for row in paired),
        "design_change": _distance_summary(row["design_change"] for row in paired),
        "pairs": paired,
    }


def _distinct_count(passed, distances, threshold):
    components = {index: {index} for index in passed}
    for left, right, distance in distances:
        if threshold == 0:
            matching = distance["state_exact"]
        else:
            matching = max(distance["position_rms"], distance["attribute_rms"]) <= threshold
        if matching:
            merged = components[left] | components[right]
            components.update({index: merged for index in merged})
    return len({frozenset(component) for component in components.values()})


def ensemble_summary(draws, scores, metadata, field_gaps):
    rows = []
    for request_id, meta in metadata.items():
        if meta["family"] != "contrast" or not meta["small_panel"]:
            continue
        keys = [(request_id, "flow", index) for index in range(4)]
        if not all(key in scores for key in keys):
            continue
        passed = [index for index, key in enumerate(keys) if scores[key]["success"]]
        legal = [index for index, key in enumerate(keys) if scores[key]["valid_geometry"]]
        measurable = [index for index, key in enumerate(keys) if scores[key]["measurable"]]
        distances = [
            (left, right, design_distance(draws[keys[left]]["members"], draws[keys[right]]["members"]))
            for left, right in combinations(passed, 2)
        ]
        rows.append(
            {
                "request_id": request_id,
                "legal_draw_indices": legal,
                "measurable_draw_indices": measurable,
                "successful_draw_indices": passed,
                "first_legal_index": legal[0] if legal else None,
                "first_measurable_index": measurable[0] if measurable else None,
                "fit_answer_count": len(meta["fit_answers"]),
                "nearest_fit": [scores[keys[index]]["fit_proximity"]["nearest_joint"] for index in passed],
                "successful_pair_distances": distances,
                "successful_full_native_field_gaps": field_gaps.get(request_id, []),
                "distinct_exact": _distinct_count(passed, distances, 0),
                "distinct_at_1pct": _distinct_count(passed, distances, 0.01),
                "distinct_at_5pct": _distinct_count(passed, distances, 0.05),
            }
        )
    if not rows:
        return None
    positions = (distance for row in rows for _, _, distance in row["successful_pair_distances"])
    return {
        "requests": len(rows),
        "draws": 4 * len(rows),
        "first_draw_success": sum(0 in row["successful_draw_indices"] for row in rows),
        "by_draw_four_success": sum(bool(row["successful_draw_indices"]) for row in rows),
        "all_four_geometries_legal": sum(len(row["legal_draw_indices"]) == 4 for row in rows),
        "all_four_native_measurable": sum(len(row["measurable_draw_indices"]) == 4 for row in rows),
        "legal_draws": sum(len(row["legal_draw_indices"]) for row in rows),
        "first_legal_index": dict(Counter(str(row["first_legal_index"]) for row in rows)),
        "requests_with_multiple_successes": sum(len(row["successful_draw_indices"]) >= 2 for row in rows),
        **{
            key: sum(row[key] >= 2 for row in rows)
            for key in ("distinct_exact", "distinct_at_1pct", "distinct_at_5pct")
        },
        "successful_distances": _distance_summary(positions),
        "successful_nearest_fit_distances": _distance_summary(ref for row in rows for ref in row["nearest_fit"]),
        "records": rows,
    }


def mechanism_summary(draws, scores):
    rows = []
    for key, relaxed in draws.items():
        request_id, variant, index = key
        if variant != "mixed_assignment":
            continue
        main_key = request_id, "flow", index
        main = draws[main_key]
        main_score, relaxed_score = scores[main_key], scores[key]
        contrast, units, threshold = _contrast_description(main["request"])
        row = {
            "request_id": request_id,
            "contrast": contrast,
            "native_units": units,
            "threshold": threshold,
            "original_success": main_score["success"],
            "intervention_success": relaxed_score["success"],
            "original_geometry": main_score["valid_geometry"],
            "intervention_geometry": relaxed_score["valid_geometry"],
            "original_failures": main_score["failures"],
            "intervention_failures": relaxed_score["failures"],
        }
        if "intervention_exchange" not in main or "intervention_exchange" not in relaxed:
            rows.append(row)
            continue
        for key in ("pre_intervention_members", "pre_intervention_fields"):
            if main[key] != relaxed[key]:
                raise ValueError(f"The intervention changed the pre-intervention state for {request_id}.")
        before = np.asarray(main["intervention_exchange"]["member_velocity"], dtype=np.float64)
        after = np.asarray(relaxed["intervention_exchange"]["member_velocity"], dtype=np.float64)
        original, changed = _native_contrast(main_score), _native_contrast(relaxed_score)
        row.update(
            {
                "time_before_divergence": main["intervention_exchange"]["time"],
                "velocity_change_rms": float(np.sqrt(np.mean(np.square(after - before)))),
                "per_slot_velocity_change_rms": np.sqrt(np.mean(np.square(after - before), axis=1)).tolist(),
                "design_change": design_distance(main.get("members"), relaxed.get("members")),
                "original_native_contrast": original,
                "intervention_native_contrast": changed,
                "native_contrast_shift": changed - original if original is not None and changed is not None else None,
            }
        )
        rows.append(row)
    if not rows:
        return None
    by_stencil = defaultdict(list)
    for row in rows:
        by_stencil[row["contrast"]].append(row)
    return {
        "attempts": len(rows),
        "original_passes": sum(row["original_success"] for row in rows),
        "intervention_passes": sum(row["intervention_success"] for row in rows),
        "lost_hits": sum(row["original_success"] and not row["intervention_success"] for row in rows),
        "gained_hits": sum(row["intervention_success"] and not row["original_success"] for row in rows),
        "valid_geometry_pairs": sum(row["original_geometry"] and row["intervention_geometry"] for row in rows),
        "by_stencil": {
            name: {
                "pairs": len(items),
                "native_units": items[0]["native_units"],
                "native_contrast_shift": _distribution(row.get("native_contrast_shift") for row in items),
                "original_passes": sum(row["original_success"] for row in items),
                "intervention_passes": sum(row["intervention_success"] for row in items),
            }
            for name, items in by_stencil.items()
        },
        "contrast_shift_divided_by_threshold": _distribution(
            row["native_contrast_shift"] / row["threshold"]
            for row in rows
            if row.get("native_contrast_shift") is not None
        ),
        "velocity_change_rms": _distribution(row.get("velocity_change_rms") for row in rows),
        "records": rows,
    }


def summarize_model(draws, scores, metadata, pairs, run):
    field_gaps = json.loads((run / "ensemble_native_gaps.json").read_text())
    draw_index, score_index = ({_key(row): row for row in values} for values in (draws, scores))
    if draw_index.keys() != score_index.keys():
        raise ValueError("Every stored draw must have an explicit assessment result")
    first_contrasts = [
        score
        for score in scores
        if score["variant"] == "flow"
        and score["draw_index"] == 0
        and metadata[score["request_id"]]["primary"]
        and metadata[score["request_id"]]["family"] == "contrast"
    ]
    fits = [row["fit_proximity"] for row in first_contrasts if "fit_proximity" in row]
    agreement = defaultdict(list)
    for row in first_contrasts:
        for field, evidence in row.get("free_hypothesis_agreement", {}).items():
            agreement[field].append(evidence)
    return {
        "primary_and_secondary": panel_summary(scores, metadata),
        "attempts": len(scores),
        "native_replays": sum(bool(row.get("work")) for row in scores),
        "reversal": reversal_summary(draw_index, score_index, pairs),
        "ensemble": ensemble_summary(draw_index, score_index, metadata, field_gaps),
        "mechanism": mechanism_summary(draw_index, score_index),
        "primary_from_base": _distance_summary(row.get("from_base") for row in first_contrasts),
        "primary_clearance_margin": _distribution(row.get("minimum_clearance_margin") for row in first_contrasts),
        "primary_free_hypothesis_vs_same_layout_replay": {
            field: {
                "per_layout_rmse": _distribution(value["rmse"] for value in values),
                "per_layout_relative_l2": _distribution(value["relative_l2"] for value in values),
                "comparable_free_values": sum(value["valid"] for value in values),
            }
            for field, values in agreement.items()
        },
        "primary_fit_proximity": {
            "nearest": _distance_summary(row["nearest_joint"] for row in fits),
            "measured_proposals": len(fits),
            **{
                key: sum(bool(row[key]) for row in fits)
                for key in (
                    "exact_layout_case_ids",
                    "exact_state_case_ids",
                    "fp32_state_case_ids",
                    "near_1pct_case_ids",
                    "near_5pct_case_ids",
                )
            },
        },
        "timing": {
            "generation_seconds": _distribution(row["generation_seconds"] for row in draws),
            "base_seconds": _distribution(row["base_seconds"] for row in draws),
            "native_replay_seconds": _distribution(
                row["timing_seconds"]["native_replay"] for row in scores if row.get("work")
            ),
            "scoring_seconds": _distribution(row["scoring_seconds"] for row in scores),
            "summed_worker_seconds": sum(row["scoring_seconds"] for row in scores),
        },
    }


def _paired_delta(left, right, metadata, ids):
    counts = Counter()
    changed = {"gained": [], "lost": []}
    grouped = defaultdict(list)
    for request_id in ids:
        if request_id not in left or request_id not in right:
            continue
        previous, next_score = left[request_id], right[request_id]
        delta = int(next_score) - int(previous)
        key = {1: "gained", -1: "lost", 0: "both_passed" if previous else "both_failed"}[delta]
        counts[key] += 1
        if delta:
            changed[key].append(request_id)
        groups = metadata[request_id]["held_groups"]
        if len(groups) == 1:
            grouped[groups[0]].append(delta)
    if not counts:
        return None
    means = np.asarray([np.mean(group) for group in grouped.values()])
    ci = None
    boot = np.random.default_rng(EVALUATION_SEED).choice(means, (10_000, len(means))) if means.size else None
    if boot is not None:
        ci = np.quantile(boot.mean(axis=1), (0.025, 0.975)).tolist()
    return {
        "attempts": sum(counts.values()),
        "gained": counts["gained"],
        "lost": counts["lost"],
        "both_passed": counts["both_passed"],
        "both_failed": counts["both_failed"],
        "changed": changed,
        "geometry_macro_difference": float(means.mean()) if means.size else None,
        "geometry_bootstrap_95_percent": ci,
        "geometry_groups": len(means),
        "unique_geometry_requests": sum(map(len, grouped.values())),
    }


def combine_assessments(output: Path, metadata, milestone):
    model_scores, summaries, timing = {}, {}, {}
    common_starts = {}
    for name in CONFIGURATIONS:
        path = output / name
        if not (path / "summary.json").is_file():
            continue
        model_scores[name] = {
            row["request_id"]: row["success"]
            for row in read_records(path / "scores.jsonl")
            if row["variant"] == "flow" and row["draw_index"] == 0
        }
        summaries[name] = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        timing[name] = {
            kind: json.loads((path / f"{kind}_receipt.json").read_text(encoding="utf-8"))
            for kind in ("scoring", "draw")
        }
        for row in read_records(path / "draws.jsonl"):
            key = _key(row)
            start = (row["seed_entropy"], row.get("base_members_encoded"), row.get("base_fields_encoded"))
            if key in common_starts and start != common_starts[key]:
                raise ValueError(f"Compared models have different public initial tensors for {key}")
            common_starts[key] = start
    strata = panel_ids(metadata)
    comparisons = {}
    for left, right in combinations(model_scores, 2):
        comparisons[f"{right}_minus_{left}"] = {
            stratum: paired
            for stratum, ids in strata.items()
            if (paired := _paired_delta(model_scores[left], model_scores[right], metadata, ids)) is not None
        }
    controls = output / "controls" / "summary.json"
    factual = json.loads(controls.read_text()) if controls.is_file() else None
    if factual is not None:
        base = {row["request_id"]: row["success"] for row in read_records(controls.parent / "scores.jsonl")}
        for row in read_records(controls.parent / "base_draws.jsonl"):
            model_key = row["request_id"], "flow", 0
            start = (row["seed_entropy"], row.get("base_members_encoded"), row.get("base_fields_encoded"))
            if model_key in common_starts and start != common_starts[model_key]:
                raise ValueError(f"The unchanged-base control differs from the model start for {model_key}")
        witness_consistent = {
            request["request_id"]
            for row in read_records(controls.parent / "witnesses.jsonl")
            for request in row["requests"]
            if request["replay"]["success"]
        }
        for name, outcomes in model_scores.items():
            comparisons[f"{name}_minus_unchanged_base"] = {
                stratum: paired
                for stratum, ids in strata.items()
                if (paired := _paired_delta(base, outcomes, metadata, ids)) is not None
            }
            summaries[name]["replay_consistent_witness_subset"] = {
                stratum: {"attempts": len(common), "hits": sum(outcomes[request_id] for request_id in common)}
                for stratum, ids in strata.items()
                if (common := witness_consistent & set(outcomes) & set(ids))
            }
    return {
        "milestone_epoch": milestone,
        "models": summaries,
        "paired": comparisons,
        "controls": factual,
        "timing_receipts": timing,
    }
