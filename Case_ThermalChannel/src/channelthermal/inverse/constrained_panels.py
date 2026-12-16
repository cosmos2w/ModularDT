"""Build paired public requests. Witness data never travels with a draw."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .assembly_bank import FIELD_CHANNELS
from .constrained_requests import CONTRAST_SUPPORTS, contrast_request
from .local_assembly_assessment import EVALUATION_SEED, read_records, score_reference, write_records


def _annotate(provider, request):
    compatible = provider.fit_by_condition[request.count, request.re]
    answers = provider.fit_answers(request)
    distances = []
    for state in compatible:
        terms = score_reference(provider, request, state.fields, state.valid, state.reductions)["terms"]
        errors = [term["normalized_violation"] for term in terms]
        if None not in errors:
            distances.append(max(errors))
    return dict(
        compatible_groups=sorted({state.group for state in compatible}),
        fit_answers=[state.case_id for state in answers],
        answer_groups=sorted({state.group for state in answers}),
        closest_violation=min(distances, default=None),
        missing_or_unscaled=len(compatible) - len(distances),
    )


def prepare_panels(provider, original: Path, support: Path, output: Path):
    """Extend the inherited panel in stored order with disjoint bands and nested bounds."""
    started_panel = json.loads((original / "private_panel.json").read_text())
    meta, signs = started_panel["requests"], started_panel["pairs"]
    original_rows = read_records(original / "Context_and_Member_Assembly/public_requests.jsonl")
    rows = {
        row["request_id"]: {key: row[key] for key in ("request", "seed_entropy")}
        for row in original_rows
        if row["variant"] == "flow" and row["draw_index"] == 0
    }
    if list(rows) != list(meta):
        raise ValueError("Original request order has changed")
    for key, record in rows.items():
        req = provider.compiler.parse(record["request"])
        annotation = _annotate(provider, req)
        if meta[key]["fit_answers"] != annotation["fit_answers"]:
            raise ValueError(f"Native lookup disagreement on {key}")
        meta[key].update(annotation)
    example = next(pair for pair in signs if (pair["count"], pair["re"], pair["stencil"]) == (4, 90, 0))
    highest = max(signs, key=lambda pair: pair["count"])
    failed = next(
        row["request_id"]
        for row in read_records(original / "controls/scores.jsonl")
        if row["measurable"] and not row["success"] and not meta[row["request_id"]]["fit_answers"]
    )
    examples = [example, highest, next(pair for pair in signs if failed in (pair["low"], pair["high"]))]
    locations = json.loads((support / "factual.json").read_text())["locations"]
    with (support / "amplitude_private.csv").open() as stream:
        schedule = list(csv.DictReader(stream))
    magnitudes, curves = [], []
    selected, counts = set(), Counter()
    witnesses = {row["case_id"]: row["replay"] for row in read_records(original / "controls/witnesses.jsonl")}
    replay_agreement = []

    def add(key, request, family, index, level, held_ids):
        first, second, field = CONTRAST_SUPPORTS[index]
        entropy = [EVALUATION_SEED, request.count, int(request.re), first, second, FIELD_CHANNELS.index(field), 0]
        rows[key] = dict(request=request.to_record(), seed_entropy=entropy)
        meta[key] = dict(
            family=family,
            stencil=index,
            count=request.count,
            re=request.re,
            level=level,
            **_annotate(provider, request),
            held_witnesses=held_ids,
            primary=False,
            small_panel=False,
        )
        for case_id in held_ids:
            state = provider.states_by_id[case_id]
            reference = score_reference(provider, request, state.fields, state.valid, state.reductions)
            if not reference["success"]:
                raise ValueError(f"Held answer misses the published requirement for {key}")
            replay = witnesses[case_id]
            computed = score_reference(provider, request, replay["fields"], replay["valid"], replay["reductions"])
            replay_agreement.append(dict(request_id=key, case_id=case_id, measured=reference, replay=computed))

    for record in schedule:
        index, count, re, level, alternative = (
            int(record[k]) for k in ("stencil", "count", "re", "held_level", "other_level")
        )
        if index in (4, 5):
            continue
        band = locations[index]
        threshold, edges = band["tau"], tuple(band["inner_edges"])
        if list(CONTRAST_SUPPORTS[index]) != band["stencil"]:
            raise ValueError("Stored physical supports changed")
        family = "magnitude" if index < 4 else "reserved"
        held = record["held_ids"].split()
        pair = {"sign": int(np.sign(level)), "family": family, "stencil": index}
        for position, choice in zip(("near", "far"), sorted((level, alternative), key=abs), strict=True):
            req = contrast_request(count, re, index, choice, threshold=threshold, edges=edges)
            key = f"amplitude_{len(magnitudes) + 1:03d}_{position}"
            add(key, req, family, index, choice, held if choice == level else [])
            if choice == alternative and set(meta[key]["fit_answers"]) != set(record["fit_ids"].split()):
                raise ValueError(f"Incorrect reflected interval for {key}")
            pair[position] = key
        magnitudes.append(pair)
        condition = (index, count, re, pair["sign"])
        if index >= 4 or counts[index] >= 3 or condition in selected:
            continue
        selected.add(condition)
        counts[index] += 1
        witness = provider.states_by_id[min(held)]
        value = provider.compiler.term_value(req.terms[0], witness.fields, witness.valid, witness.reductions)
        curve = []
        for percent in (20, 40, 60, 80, 100):
            req = contrast_request(count, re, index, pair["sign"], threshold=abs(value) * (percent / 100))
            key = f"nested_{len(curves) + 1:02d}_{percent:03d}"
            add(key, req, "nested", index, percent, [witness.case_id])
            curve.append(key)
        curves.append(dict(keys=curve, sign=pair["sign"], stencil=index))
    if (len(rows), len(magnitudes), len(curves)) != (623, 98, 12):
        raise ValueError("Wrong inherited or extended panel size")
    panel = dict(
        requests=meta, pairs=signs, magnitudes=magnitudes, curves=curves, examples=examples, documented_failure=failed
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "private_panel.json").write_text(json.dumps(panel, indent=2, allow_nan=False))
    write_records(output / "public_requests.jsonl", (dict(request_id=k, **v) for k, v in rows.items()))
    write_records(output / "witness_agreement.jsonl", replay_agreement)
    return panel


def prompts(panel, rows, epoch, *, residual=False, controls=False):
    """Ordered, first-draw and ensemble attempts for a single milestone."""
    example_ids = {example[side] for example in panel["examples"] for side in ("low", "high")}
    for record in rows:
        key = record["request_id"]
        meta = panel["requests"][key]
        contrast = meta["family"] == "contrast"
        primary = contrast and meta["primary"]
        small = primary and meta["small_panel"]

        def prompt(variant, draw=0):
            return dict(
                record,
                variant=variant,
                draw_index=draw,
                seed_entropy=[*record["seed_entropy"][:-1], draw],
                capture=epoch == 1000 and not draw and key in example_ids,
            )

        if controls:
            if primary:
                for draw in range(1, 4 if small else 2):
                    yield prompt("legal_start", draw)
            continue
        if epoch == 100 and not small or epoch == 500 and not contrast:
            continue
        yield prompt("protected")
        if epoch == 1000 and primary:
            yield prompt("raw")
            if small or residual:
                for draw in range(1, 4 if small else 2):
                    yield prompt("protected", draw)
