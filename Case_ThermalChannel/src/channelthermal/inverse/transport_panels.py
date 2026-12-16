"""Keep Round-4 assessment requests, draw order and physical witnesses separate."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from honf_runtime.run_store import atomic_write_json

from .assembly_bank import FIELD_CHANNELS
from .constrained_requests import CONTRAST_SUPPORTS, contrast_request
from .local_assembly import QUERY_IDS, ThermalLocalRequest
from .local_assembly_assessment import EVALUATION_SEED, read_records, write_records
from .local_assembly_data import _csv_rows


@dataclass(frozen=True)
class AssessmentRequest:
    request_id: str
    request: ThermalLocalRequest
    seed_entropy: tuple[int, ...]

    @property
    def seed(self):
        return self.seed_for(0)

    def seed_for(self, draw=0):
        return (*self.seed_entropy[:-1], draw)

    def stream_seeds(self, draw=0):
        return tuple(int(seed) for seed in np.random.SeedSequence(self.seed_for(draw)).generate_state(4, dtype=np.uint64))

    def to_record(self):
        return {"request_id": self.request_id, "request": self.request.to_record(), "seed_entropy": self.seed_entropy}


@dataclass(frozen=True)
class CountChoice:
    request_id: str
    template: ThermalLocalRequest
    counts: tuple[int, ...]
    weights: tuple[float, ...]
    seed_entropy: tuple[int, ...]

    def draw(self, draw_index, *, empirical):
        """Choose once using a paired uniform quantile, then apply native budget for that count."""
        entropy = (*self.seed_entropy[:-1], draw_index)
        quantile = np.random.default_rng(entropy).random()
        weights = self.weights if empirical else np.full(len(self.counts), 1.0 / len(self.counts))
        index = min(int(np.searchsorted(np.cumsum(weights), quantile, side="right")), len(self.counts) - 1)
        count = self.counts[index]
        request = ThermalLocalRequest(count, self.template.re, self.template.terms)
        # Same count and draw give the same downstream entropy under both laws.
        downstream = (entropy[0], count, *entropy[1:])
        return AssessmentRequest(self.request_id, request, downstream), float(quantile)

    def to_record(self):
        public = self.template.to_record()
        public.pop("count")
        public["inventory"].pop("count")
        public["inventory"]["allowed_counts"] = self.counts
        public["budget"].pop("sum_interval")
        public["budget"]["sum_per_member_interval"] = [1.0, 1.5]
        return {"request_id": self.request_id, "request": public, "fit_weights": self.weights,
                "seed_entropy": self.seed_entropy}


@dataclass(frozen=True)
class TransportPanels:
    requests: dict[str, AssessmentRequest]
    metadata: dict[str, dict]
    primary_ids: tuple[str, ...]
    small_ids: tuple[str, ...]
    pairs: tuple[dict, ...]
    magnitude_pairs: tuple[dict, ...]
    reserved_pairs: tuple[dict, ...]
    joint_ids: tuple[str, ...]
    count_choices: tuple[CountChoice, ...]
    count_metadata: dict
    demonstrations: dict
    audit: dict

    @property
    def validation(self):
        return tuple(self.requests[key] for key in self.small_ids)

    @property
    def broad_ids(self):
        contrast = set(self.primary_ids).union(pair[side] for pair in self.pairs for side in ("low", "high"))
        return tuple(key for key in self.requests if key in contrast)

    def joint_counterparts(self, joint_id):
        """Single terms from their original public rows, with the compound draw's common noise."""
        compound = self.requests[joint_id]
        return tuple(AssessmentRequest(key, self.requests[key].request, compound.seed_entropy)
                     for key in self.metadata[joint_id]["counterparts"])

    def save(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        write_records(output / "public_requests.jsonl", (record.to_record() for record in self.requests.values()))
        write_records(output / "public_count_choices.jsonl", (choice.to_record() for choice in self.count_choices))
        atomic_write_json(output / "private_panel.json", {
            "requests": self.metadata,
            "primary_ids": self.primary_ids,
            "small_ids": self.small_ids,
            "pairs": self.pairs,
            "magnitudes": self.magnitude_pairs,
            "reserved": self.reserved_pairs,
            "joint_ids": self.joint_ids,
            "count_choices": self.count_metadata,
            **self.demonstrations,
        })
        atomic_write_json(output / "panel_audit.json", self.audit)


def _seed_entropy(request):
    supports = tuple(dict.fromkeys(QUERY_IDS.index(support.name) for term in request.terms for support in term.supports))
    channels = tuple(sorted({FIELD_CHANNELS.index(term.channel) for term in request.terms}))
    return (EVALUATION_SEED, request.count, int(request.re), *supports, *channels, 0)


def _pairs_with_clusters(data, pairs, metadata, sides):
    """Keep repeated held geometries attached to the same descriptive bootstrap unit."""
    related = {}

    def root(group):
        while group in related:
            group = related[group]
        return group

    pairs_with_groups = []
    for pair in pairs:
        held_ids = {case_id for side in sides for case_id in metadata[pair[side]]["held_witnesses"]}
        held_ids.update(case_id for side in sides for case_id in pair.get(f"{side}_witnesses", ()))
        groups = tuple(sorted({data.dev_by_id[case_id].group for case_id in held_ids if case_id in data.dev_by_id}))
        roots = sorted({root(group) for group in groups})
        for other in roots[1:]:
            related[other] = roots[0]
        pairs_with_groups.append(dict(pair, held_groups=groups))
    return tuple(
        dict(pair, cluster=root(pair["held_groups"][0]) if pair["held_groups"] else f"public_pair_{pair[sides[0]]}")
        for pair in pairs_with_groups
    )


def _check_magnitude_pairs(data, rows, metadata, magnitudes):
    factual = json.loads((data.round3_support / "factual.json").read_text(encoding="utf-8"))["locations"]
    schedule = [row for row in _csv_rows(data.round3_support / "amplitude_private.csv") if int(row["stencil"]) not in (4, 5)]
    for row, pair in zip(schedule, magnitudes, strict=True):
        stencil, count, re, held_level, other = (int(row[key]) for key in ("stencil", "count", "re", "held_level", "other_level"))
        band = factual[stencil]
        if tuple(band["stencil"]) != CONTRAST_SUPPORTS[stencil] or pair["stencil"] != stencil:
            raise ValueError("Inherited assessment magnitude support changed")
        if rows[pair["near"]].seed != rows[pair["far"]].seed:
            raise ValueError("Paired magnitude draws have unequal inherited seeds")
        for side, level in zip(("near", "far"), sorted((held_level, other), key=abs), strict=True):
            public = rows[pair[side]]
            req = contrast_request(count, re, stencil, level, threshold=band["tau"], edges=tuple(band["inner_edges"]))
            if req != public.request or metadata[public.request_id]["level"] != level:
                raise ValueError(f"Inherited disjoint band changed for {public.request_id}")
            field = "held_witnesses" if level == held_level else "fit_answers"
            expected = row["held_ids"] if level == held_level else row["fit_ids"]
            if set(metadata[public.request_id][field]) != set(expected.split()):
                raise ValueError(f"Inherited band witnesses changed for {public.request_id}")


def _count_choices(data, rows, small_ids):
    choices, metadata = [], {}
    unique = {}
    for key in small_ids:
        public = rows[key]
        unique.setdefault((public.request.re, public.request.terms), []).append(key)
    for keys in unique.values():
        template = rows[keys[0]].request
        counts = tuple(sorted(count for count, re in data.fit_by_condition if re == template.re))
        eligible, passing = {}, {}
        for count in counts:
            states = data.fit_by_condition[count, template.re]
            request = ThermalLocalRequest(count, template.re, template.terms)
            eligible[count] = len({state.group for state in states})
            passing[count] = len({state.group for state in data.fit_answers(request)})
        weights = [(1 + passing[count]) / (2 + eligible[count]) for count in counts]
        weights = tuple(weight / sum(weights) for weight in weights)
        original = _seed_entropy(template)
        entropy = (original[0], *original[2:])  # The count quantile cannot depend on the removed count.
        name = f"count_choice_{len(choices) + 1:03d}"
        choices.append(CountChoice(name, template, counts, weights, entropy))
        metadata[name] = {"inherited_requests": keys, "fit_eligible_geometry_groups": eligible,
                          "fit_passing_geometry_groups": passing, "lookup_available": any(passing.values())}
    return tuple(choices), metadata


def prepare_panels(data, output=None):
    """Recover the exact inherited panels, and derive joint and count-choice requests from them."""
    source = data.round3_root / "assessment"
    inherited = json.loads((source / "private_panel.json").read_text(encoding="utf-8"))
    inherited_rows = read_records(source / "public_requests.jsonl")
    inherited_meta = inherited["requests"]
    if [row["request_id"] for row in inherited_rows] != list(inherited_meta):
        raise ValueError("Inherited public and private request order differs")
    primary = tuple(key for key, meta in inherited_meta.items() if meta["family"] == "contrast" and meta["primary"])
    small = tuple(key for key in primary if inherited_meta[key]["small_panel"])
    if {inherited_meta[key]["source_id"] for key in small} != set(data.dev_ids) or len(small) != len(data.dev_ids):
        raise ValueError("Round-4 validation requires one inherited small request per held state")
    pairs, magnitudes, curves = inherited["pairs"], inherited["magnitudes"], inherited["curves"]
    examples = inherited["examples"]
    retained = set(primary)
    retained.update(pair[side] for pair in (*pairs, *examples) for side in ("low", "high"))
    retained.update(pair[side] for pair in magnitudes for side in ("near", "far"))
    retained.update(key for curve in curves for key in curve["keys"])
    rows, metadata = {}, {}
    for row in inherited_rows:
        key = row["request_id"]
        if key not in retained:
            continue
        req = data.compiler.parse(row["request"])
        meta = inherited_meta[key]
        fit_ids = [state.case_id for state in data.fit_answers(req)]
        if fit_ids != meta["fit_answers"]:
            raise ValueError(f"Factual FIT retrieval changed for inherited request {key}")
        for case_id in meta["held_witnesses"]:
            state = data.dev_by_id[case_id]
            if not all(term["met"] for term in data.compiler.score_terms(req, state.fields, state.valid, state.reductions)):
                raise ValueError(f"Held witness {case_id} disagrees with inherited request {key}")
        rows[key] = AssessmentRequest(key, req, tuple(row["seed_entropy"]))
        metadata[key] = meta
    if any(rows[pair["low"]].seed != rows[pair["high"]].seed for pair in pairs):
        raise ValueError("Opposite-sign draws have unequal inherited seeds")
    _check_magnitude_pairs(data, rows, metadata, magnitudes)
    pairs = _pairs_with_clusters(data, pairs, metadata, ("low", "high"))
    magnitude_pairs = _pairs_with_clusters(data, [pair for pair in magnitudes if pair["family"] == "magnitude"],
                                          metadata, ("near", "far"))
    reserved = _pairs_with_clusters(data, [pair for pair in magnitudes if pair["family"] == "reserved"],
                                   metadata, ("near", "far"))
    relevant = [{metadata[key]["source_id"]: key for key in primary
                 if metadata[key]["stencil"] == stencil and metadata[key]["levels"][0]} for stencil in (2, 3)]
    joint_ids = []
    # Use the original u request order rather than choosing examples by an outcome.
    for case_id, left in relevant[0].items():
        right = relevant[1].get(case_id)
        if right is None:
            continue
        state = data.dev_by_id[case_id]
        key = f"joint_{len(joint_ids) + 1:03d}"
        req = data.compiler.parse(ThermalLocalRequest(state.count, state.re, (
            *rows[left].request.terms, *rows[right].request.terms,
        )).to_record())
        answers = data.fit_answers(req)
        rows[key] = AssessmentRequest(key, req, _seed_entropy(req))
        joint_ids.append(key)
        metadata[key] = {"family": "joint", "source_id": case_id, "geometry_group": state.group,
                         "held_witnesses": [case_id], "held_groups": [state.group], "counterparts": [left, right],
                         "fit_answers": [answer.case_id for answer in answers],
                         "answer_groups": sorted({answer.group for answer in answers})}
    choices, choice_metadata = _count_choices(data, rows, small)
    strata = Counter(
        (bool(metadata[pair["near"]]["fit_answers"]), bool(metadata[pair["far"]]["fit_answers"]))
        for pair in magnitude_pairs
    )
    audit = {
        "primary": len(primary),
        "primary_with_fit_answer": sum(bool(metadata[key]["fit_answers"]) for key in primary),
        "broad_directions": len(set(primary).union(pair[side] for pair in pairs for side in ("low", "high"))),
        "opposite_sign_pairs": len(pairs),
        "magnitude_pairs": len(magnitude_pairs),
        "magnitude_both_fit": strata[True, True],
        "magnitude_near_only_fit": strata[True, False],
        "magnitude_far_only_fit": strata[False, True],
        "reserved_pairs": len(reserved),
        "validation": len(small),
        "joint": len(joint_ids),
        "joint_with_common_fit_answer": sum(bool(metadata[key]["fit_answers"]) for key in joint_ids),
        "count_choice_keys": len(choices),
    }
    if tuple(audit.values()) != (141, 97, 211, 80, 66, 29, 13, 24, 32, 39, 30, 23, 34):
        raise ValueError(f"Round-4 assessment cohorts changed: {audit}")
    result = TransportPanels(rows, metadata, primary, small, pairs, magnitude_pairs, reserved, tuple(joint_ids), choices,
                             choice_metadata, {"curves": curves, "examples": examples,
                                               "documented_failure": inherited["documented_failure"]}, audit)
    if output is not None:
        result.save(output)
    return result
