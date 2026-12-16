"""Matched factual examples for direct generation and one measured Thermal revision."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.bank import align_ids, dense_role_reads
from honf_inverse_core.assembly.constrained_types import ConstrainedBatch, RevisionSource
from honf_inverse_core.assembly.local_objective import align_local_slots

from .constrained_requests import (
    FIT_CONTRAST_SUPPORTS,
    _compile_demand,
    contrast_request,
    fit_demand_scales,
)
from .local_assembly import LOCAL_COUNTS, BaseSamplingError, ThermalLocalRequest, sample_legal_base
from .local_assembly_data import (
    TEACHER_IDENTITY,
    LocalAssemblyProvider,
    StencilCalibration,
    _Stencil,
    _contrast,
    _csv_rows,
    _point,
    _view_request,
)

_SCENE_FAMILIES = ("broad", "magnitude", "point_band")
_LATE_FAMILIES = (
    "broad",
    "magnitude",
    "point_band",
    "broad",
    "magnitude",
    "exact",
    "broad",
    "magnitude",
    "point_band",
    "aggregate",
)
_RANDOM_STREAMS = ("scene", "request", "source", "target", "prior", "field", "time", "geometry", "shuffle")


def _random_streams(seed):
    return {
        key: np.random.default_rng(child)
        for key, child in zip(_RANDOM_STREAMS, np.random.SeedSequence(seed).spawn(len(_RANDOM_STREAMS)), strict=True)
    }


@dataclass(frozen=True)
class _View:
    request: ThermalLocalRequest
    family: str
    stencil: int
    level: int | None


@dataclass(frozen=True)
class _Visit:
    view: _View
    target: int
    stream: str
    source: int = -1
    prior: bool = False


class _RequestPool:
    """Rotate available observation and band strata, alternating witness multiplicity."""

    def __init__(self, views, answers, levels, rng):
        buckets = defaultdict(lambda: ([], []))
        for view in views:
            bucket = buckets[view.stencil, view.level]
            bucket[len(answers[view.request]) > 1].append(view)
        self.cells = tuple((stencil, level) for stencil in range(len(FIT_CONTRAST_SUPPORTS)) for level in levels)
        self.keys = {}
        for cell in self.cells:
            if cell in buckets:
                self.keys[cell] = tuple(
                    tuple(group[index] for index in rng.permutation(len(group))) for group in buckets[cell]
                )
        self.active = tuple(self.keys)
        self.cursor = 0
        if not self.active:
            raise ValueError("A Thermal request stream has no measured training pairs")

    def take(self):
        cycle, cell = divmod(self.cursor, len(self.active))
        single, multiple = self.keys[self.active[cell]]
        self.cursor += 1
        if single and multiple:
            cycle, multiplicity = divmod(cycle, 2)
            group = (single, multiple)[multiplicity]
        else:
            group = single or multiple
        return group[cycle % len(group)]


def _source_reads(root, compiler, states):
    """Coalesce applied source-module weights in the factual source's own ID order."""
    target_root = root / "teacher" / "train_targets"
    receipt = json.loads((target_root / "receipt.json").read_text(encoding="utf-8"))
    if (receipt["source_epoch"], receipt["weights"]) != (TEACHER_IDENTITY["epoch"], TEACHER_IDENTITY["weights"]):
        raise ValueError("Thermal revisions require the archived averaged epoch-2138 source reads")
    teacher = json.loads((target_root.parent / "teacher_bank_receipt.json").read_text(encoding="utf-8"))
    if (
        teacher["run"] != TEACHER_IDENTITY["run"]
        or teacher["snapshot_epoch"] != TEACHER_IDENTITY["epoch"]
        or teacher["weights"] != TEACHER_IDENTITY["weights"]
        or teacher["averaging_metadata"]["count"] != TEACHER_IDENTITY["averaging_contributions"]
    ):
        raise ValueError("The Thermal source reader does not match the pinned forward checkpoint identity")
    if not {state.case_id for state in states} <= set(receipt["case_ids"]):
        raise ValueError("The frozen Thermal read receipt is missing fit source IDs")
    align_ids(receipt["public_query_ids"], compiler.query_ids, label="Archived source query IDs")
    shape = len(states), len(compiler.query_ids)
    strength = np.zeros(shape, dtype=np.float32)
    shares = np.zeros((*shape, max(LOCAL_COUNTS)), dtype=np.float32)
    for row, state in enumerate(states):
        with np.load(target_root / f"{state.case_id}.npz", allow_pickle=False) as saved:
            label = f"Thermal source reads for {state.case_id}"
            order = align_ids(saved["public_query_ids"], compiler.query_ids, label=label)
            align_ids(saved["module_ids"], state.member_ids, label=label)
            if not np.array_equal(saved["physical_xy"][order], compiler.positions) or not np.array_equal(
                saved["query_cell_index"][order], compiler.cell_indices
            ):
                raise ValueError(f"{label} have inconsistent native query coordinates")
            applied = dense_role_reads(
                saved["query_index_M"],
                saved["original_id_M"],
                saved["coefficient_M"],
                order,
                state.member_ids,
                label=label,
            )
        mass = applied.sum(axis=-1, keepdims=True)
        strength[row] = mass[:, 0]
        shares[row, :, : state.count] = np.divide(applied, mass, out=np.zeros_like(applied), where=mass > 0)
    return torch.from_numpy(strength), torch.from_numpy(shares)


class ConstrainedProvider(LocalAssemblyProvider):
    """Prepare six fit contrast supports and three paired sampling streams."""

    def __init__(self, round1_root: Path, support_root: Path, *, seed: int = 20261219):
        super().__init__(round1_root, support_root)
        self.seed = seed
        self._rng = _random_streams(seed)
        self._completed = 0
        self._visits = ()
        self._visit_order = ()
        self._view_counts = Counter()
        self._target_counts = Counter()
        self._source_counts = Counter()
        self._fit_row = {case_id: row for row, case_id in enumerate(self.fit_ids)}
        self._dev_row = {case_id: row for row, case_id in enumerate(self.dev_ids)}
        self.normalization = {
            "physical": self.public_normalization,
            "demand": fit_demand_scales(
                np.stack([state.fields for state in self.fit_states]),
                self._fit.field_valid.numpy(),
            ),
            "source_reader": dict(TEACHER_IDENTITY),
        }
        self.training_normalization = self.normalization
        self._scene_views, contrasts = self._build_views()
        self._view_index = {
            view: row
            for row, view in enumerate(
                dict.fromkeys(view for by_family in self._scene_views for views in by_family.values() for view in views)
            )
        }
        self._views = tuple(self._view_index)
        requests = tuple(dict.fromkeys(view.request for view in self._views))
        self._request_index = {request: row for row, request in enumerate(requests)}
        self._public = self.compiler._compile(requests)
        self._demand = _compile_demand(self.compiler, requests, self.normalization)
        self._answers = {request: self._answer_groups(request) for request in requests}
        self._pools, self._sources = self._build_pools(contrasts)
        self._source_strength, self._source_shares = _source_reads(self.round1_root, self.compiler, self.fit_states)
        self._validation_requests, self._validation_targets = self._prepare_validation()

    def _build_views(self):
        by_state = [defaultdict(list) for _ in self.fit_states]
        contrasts = {}
        for stencil_index, (first, second, field) in enumerate(FIT_CONTRAST_SUPPORTS):
            stencil = _Stencil((first, second), field, field, "")
            values = [_contrast(state, stencil) for state in self.fit_states]
            observed = np.asarray([value for value in values if value is not None])
            if stencil_index < len(self.view_calibration):
                calibration = self.view_calibration[stencil_index]
            else:
                points = [_point(state, first, field) for state in self.fit_states]
                point_edges = tuple(np.quantile([value for value in points if value is not None], (1 / 3, 2 / 3)))
                contrast_iqr = self.normalization["demand"]["difference_iqr"][first][second][
                    self.public_normalization["field_channels"].index(field)
                ]
                calibration = StencilCalibration(0.10 * contrast_iqr, point_edges, (), (), contrast_iqr, 0.0)
            threshold = calibration.threshold
            absolute = np.abs(observed)
            edges = tuple(np.quantile(absolute[absolute >= threshold], (1 / 3, 2 / 3)))
            if not 0.0 < threshold < edges[0] < edges[1]:
                raise ValueError(f"Thermal contrast {stencil_index} has degenerate magnitude edges")
            for row, (state, value) in enumerate(zip(self.fit_states, values, strict=True)):
                if value is not None:
                    sign = int(value >= threshold) - int(value <= -threshold)
                    magnitude = sign * (1 + int(np.searchsorted(edges, abs(value), side="right")))
                    for family, level, breaks in (("broad", sign, None), ("magnitude", magnitude, edges)):
                        key = family, stencil_index, state.count, state.re, level
                        if key not in contrasts:
                            request = contrast_request(
                                state.count, state.re, stencil_index, level, threshold=threshold, edges=breaks
                            )
                            contrasts[key] = _View(request, family, stencil_index, level)
                        by_state[row][family].append(contrasts[key])
                point = _point(state, first, field)
                if point is not None:
                    level = int(np.searchsorted(calibration.point_edges, point, side="right"))
                    request = _view_request(state.count, state.re, stencil, calibration, "point_band", (level,))
                    by_state[row]["point_band"].append(_View(request, "point_band", stencil_index, level))
        for link in self.fit_links:
            if link.family in ("one_value", "four_values", "aggregate"):
                request = self.compiler.parse(link.request.to_record())
                by_state[self._fit_row[link.case_id]][link.family].append(
                    _View(request, link.family, link.stencil_index, None)
                )
        return tuple(by_state), contrasts

    def _answer_groups(self, request):
        groups = defaultdict(list)
        for state in self.fit_answers(request):
            groups[state.group].append(self._fit_row[state.case_id])
        return {group: tuple(rows) for group, rows in groups.items()}

    def _build_pools(self, contrasts):
        available = {name: [] for name in ("broad", "magnitude", "opposite_sign", "wrong_magnitude")}
        sources = {}
        for (family, stencil, count, re, level), view in contrasts.items():
            if family == "magnitude" and not level:
                continue
            available[family].append(view)
            if not level:
                continue
            if family == "broad":
                opposite = contrasts.get((family, stencil, count, re, -level))
                alternatives = () if opposite is None else (opposite,)
                stream = "opposite_sign"
            else:
                levels = (1, 2, 3) if level > 0 else (-1, -2, -3)
                alternatives = tuple(
                    other
                    for other_level in levels
                    if other_level != level
                    if (other := contrasts.get((family, stencil, count, re, other_level))) is not None
                )
                stream = "wrong_magnitude"
            target_groups = self._answers[view.request]
            candidates = tuple(
                row
                for alternative in alternatives
                for group, rows in self._answers[alternative.request].items()
                if set(target_groups) - {group}
                for row in rows
            )
            if candidates:
                available[stream].append(view)
                sources[view] = candidates
        levels = {
            "broad": (-1, 0, 1),
            "magnitude": (-3, -2, -1, 1, 2, 3),
            "opposite_sign": (-1, 1),
            "wrong_magnitude": (-3, -2, -1, 1, 2, 3),
        }
        pools = {
            name: _RequestPool(views, self._answers, levels[name], self._rng["request"])
            for name, views in available.items()
        }
        return pools, sources

    def _visits_for_epoch(self, epoch):
        visits = []
        for row, views in enumerate(self._scene_views):
            families = _SCENE_FAMILIES if epoch <= 500 else _LATE_FAMILIES
            offset = row + (epoch - 1 if epoch <= 500 else epoch - 501)
            cycle, phase = divmod(offset, len(families))
            rotated = families[phase:] + families[:phase]
            for family in rotated:
                if family == "exact":
                    family = "one_value" if cycle % 2 == 0 else "four_values"
                eligible = views.get(family, ())
                if eligible:
                    view = eligible[int(self._rng["scene"].integers(len(eligible)))]
                    visits.append(_Visit(view, row, "scene"))
                    break
            else:
                raise ValueError(f"No eligible view on fit scene {self.fit_ids[row]}")
        for index in range(175):
            family = ("broad", "magnitude")[(index + epoch - 1) % 2]
            view = self._pools[family].take()
            visits.append(_Visit(view, self._sample_target(view), "direct"))
        for stream in ("opposite_sign", "wrong_magnitude"):
            for use_prior in self._rng["prior"].permutation(np.repeat((False, True), 44)):
                view = self._pools[stream].take()
                sources = self._sources[view]
                source = sources[int(self._rng["source"].integers(len(sources)))]
                target = self._sample_target(view, exclude=self.fit_states[source].group)
                visits.append(_Visit(view, target, stream, source, bool(use_prior)))
        return tuple(visits)

    def _sample_target(self, view, *, exclude=None):
        groups = tuple(rows for group, rows in self._answers[view.request].items() if group != exclude)
        rng = self._rng["target"]
        states = groups[int(rng.integers(len(groups)))]
        return states[int(rng.integers(len(states)))]

    def _prepare_validation(self):
        requests, targets = [], []
        for row in _csv_rows(self.support_root / "assessment_private.csv"):
            if row["family"] == "contrast" and row["small_panel"] == "1":
                requests.append(
                    self.view(
                        int(row["count"]),
                        float(row["re"]),
                        int(row["stencil_index"]),
                        "contrast",
                        row["label_or_level"],
                    )
                )
                targets.append(row["source_id"])
        if len(targets) != len(self.dev_ids) or set(targets) != set(self.dev_ids):
            raise ValueError("The fixed Thermal contrast validation panel must cover each held state once")
        return tuple(requests), tuple(targets)

    def _assemble(self, public, demand, partition, rows, sources, prior, weights, rng):
        rows = torch.as_tensor(rows, dtype=torch.long)
        sources = torch.as_tensor(sources, dtype=torch.long)
        revision = sources >= 0
        prior = torch.as_tensor(prior, dtype=torch.bool)
        source_rows = sources.clamp_min(0)
        source_indices = torch.where(revision)[0]
        raw = np.zeros(tuple(public.fixed.shape), dtype=np.float64)
        raw[source_indices] = self._fit.members[source_rows[source_indices]].numpy()
        centers = torch.zeros(len(rows), dtype=torch.long)
        attributes = torch.zeros_like(centers)
        for index in torch.where(~revision)[0].tolist():
            count = partition.states[rows[index]].count
            try:
                raw[index, :count], trials = sample_legal_base(count, rng["geometry"])
            except BaseSamplingError as error:
                raise RuntimeError(
                    f"Thermal base failed for {partition.states[rows[index]].case_id}. {error}"
                ) from error
            centers[index] = sum(trials.center_trials)
            attributes[index] = trials.power_trials
        field_noise = rng["field"].standard_normal(tuple(public.values.shape), dtype=np.float32)
        initial = self.compiler.encode_initial(public, raw, field_noise)
        physical = partition.members[rows]
        order = align_local_slots(
            torch.from_numpy(raw[..., :2]), physical[..., :2], public.exchange_group, public.active
        )
        matched = physical.gather(1, order[..., None].expand_as(physical))
        encoded = torch.as_tensor(self.scales.encode_members(matched.numpy()), dtype=torch.float32)
        source_valid = self._fit.field_valid[source_rows] & revision[:, None, None]
        source_strength = self._source_strength[source_rows]
        available = prior[:, None] & source_valid.any(dim=-1) & (source_strength > 0)
        source = RevisionSource(
            revision=revision,
            members=initial.members.masked_fill(~revision[:, None, None], 0.0),
            fields=self._fit.fields[source_rows].masked_fill(~source_valid, 0.0),
            valid=source_valid,
            strength=source_strength.masked_fill(~available, 0.0),
            shares=self._source_shares[source_rows].masked_fill(~available[..., None], 0.0),
            prior=prior,
            replay=torch.zeros_like(revision),
        )
        return ConstrainedBatch(
            public=public,
            initial=initial,
            target_members=encoded.masked_fill(~public.active[..., None], 0.0),
            target_fields=partition.fields[rows],
            field_valid=partition.field_valid[rows],
            time=torch.from_numpy(rng["time"].random(len(rows), dtype=np.float32)),
            state_weight=weights,
            original_member_ids=partition.member_ids[rows].gather(1, order),
            base_center_trials=centers,
            base_attribute_trials=attributes,
            demand=demand,
            source=source,
        )

    def batch(self, requests, target_ids, *, split="fit", source_ids=None, prior=None, seed=20261219):
        """Pair explicit public requests with private targets and optional factual starting scenes."""
        requests = tuple(self.compiler.parse(request.to_record()) for request in requests)
        target_ids = tuple(target_ids)
        if not requests or len(requests) != len(target_ids) or split not in ("fit", "dev"):
            raise ValueError("Thermal batches require a public request and target ID per row from one split")
        target_rows = self._fit_row if split == "fit" else self._dev_row
        partition = self._fit if split == "fit" else self._dev
        source_ids = (None,) * len(requests) if source_ids is None else tuple(source_ids)
        prior = (False,) * len(requests) if prior is None else tuple(prior)
        if len(source_ids) != len(requests) or len(prior) != len(requests):
            raise ValueError("Thermal revision mode and prior masks must be specified independently for every row")
        rows, sources = [], []
        for request, target_id, source_id, use_prior in zip(requests, target_ids, source_ids, prior, strict=True):
            if target_id not in target_rows:
                raise ValueError(f"Factual target {target_id!r} is outside the Thermal {split} split")
            target = partition.states[target_rows[target_id]]
            if (request.count, request.re) != (target.count, target.re) or not all(
                score["met"]
                for score in self.compiler.score_terms(request, target.fields, target.valid, target.reductions)
            ):
                raise ValueError(f"Thermal target {target_id!r} does not satisfy its public request")
            rows.append(target_rows[target_id])
            if source_id is None:
                if use_prior:
                    raise ValueError("A direct Thermal example cannot have a source prior")
                sources.append(-1)
                continue
            if split != "fit" or source_id not in self._fit_row:
                raise ValueError("Factual Thermal revision sources and targets must belong to fit")
            source = self.fit_states[self._fit_row[source_id]]
            values = self.compiler.score_terms(request, source.fields, source.valid, source.reductions)
            if (
                source.group == target.group
                or (request.count, request.re) != (source.count, source.re)
                or any(score["value"] is None for score in values)
                or all(score["met"] for score in values)
            ):
                raise ValueError(
                    f"Thermal revision source {source_id!r} needs a measured unmet demand on a distinct layout"
                )
            sources.append(self._fit_row[source_id])
        return self._assemble(
            self.compiler._compile(requests),
            _compile_demand(self.compiler, requests, self.normalization),
            partition,
            rows,
            sources,
            prior,
            torch.ones(len(rows)),
            _random_streams(seed),
        )

    def epoch(self, epoch):
        if epoch != self._completed + 1:
            raise ValueError(f"Thermal provider expects epoch {self._completed + 1}, got {epoch}")
        visits = self._visits_for_epoch(epoch)
        order = tuple(self._rng["shuffle"].permutation(len(visits)).tolist())
        shuffled = tuple(visits[index] for index in order)
        public_rows = torch.tensor([self._request_index[visit.view.request] for visit in shuffled])
        targets = [visit.target for visit in shuffled]
        scene = torch.tensor([visit.stream == "scene" for visit in shuffled])
        weights = torch.where(scene, self._fit.weights[targets], 1.0)
        batch = self._assemble(
            self._public.select(public_rows),
            self._demand.select(public_rows),
            self._fit,
            targets,
            [visit.source for visit in shuffled],
            [visit.prior for visit in shuffled],
            weights,
            self._rng,
        )
        self._completed = epoch
        self._visits, self._visit_order = visits, order
        self._view_counts.update((visit.stream, self._view_index[visit.view]) for visit in visits)
        self._target_counts.update((visit.stream, visit.target) for visit in visits)
        self._source_counts.update((visit.stream, visit.source, visit.prior) for visit in visits if visit.source >= 0)
        return batch

    def validation(self, seed):
        return self.batch(self._validation_requests, self._validation_targets, split="dev", seed=seed)

    def visit_records(self):
        """Repeat the most recent actual shuffled public/target/source/mask sequence."""
        return tuple(
            {
                "request": visit.view.request,
                "family": visit.view.family,
                "stencil": visit.view.stencil,
                "level": visit.view.level,
                "stream": visit.stream,
                "target_id": self.fit_ids[visit.target],
                "source_id": self.fit_ids[visit.source] if visit.source >= 0 else None,
                "prior": visit.prior,
            }
            for visit in (self._visits[index] for index in self._visit_order)
        )

    def state_dict(self):
        return {
            "version": 1,
            "seed": self.seed,
            "completed": self._completed,
            "fit_ids": self.fit_ids,
            "dev_ids": self.dev_ids,
            "rng": {name: rng.bit_generator.state for name, rng in self._rng.items()},
            "pools": {
                name: {
                    "cursor": pool.cursor,
                    "keys": tuple(
                        tuple(tuple(self._view_index[view] for view in group) for group in groups)
                        for groups in pool.keys.values()
                    ),
                }
                for name, pool in self._pools.items()
            },
            "visits": tuple(
                (self._view_index[visit.view], visit.target, visit.stream, visit.source, visit.prior)
                for visit in self._visits
            ),
            "visit_order": self._visit_order,
            "view_counts": dict(self._view_counts),
            "target_counts": dict(self._target_counts),
            "source_counts": dict(self._source_counts),
        }

    def load_state_dict(self, saved):
        if (saved["version"], saved["seed"], saved["fit_ids"], saved["dev_ids"]) != (
            1,
            self.seed,
            self.fit_ids,
            self.dev_ids,
        ):
            raise ValueError("Thermal provider recovery has different sampling definitions or membership")
        current = self.state_dict()
        if saved["pools"].keys() != current["pools"].keys() or any(
            pool["keys"] != current["pools"][name]["keys"] for name, pool in saved["pools"].items()
        ):
            raise ValueError("Thermal provider recovery has different supported request orders")
        for name, rng in self._rng.items():
            rng.bit_generator.state = saved["rng"][name]
        for name, pool in self._pools.items():
            pool.cursor = saved["pools"][name]["cursor"]
        self._completed = saved["completed"]
        self._visits = tuple(
            _Visit(self._views[view], target, stream, source, prior)
            for view, target, stream, source, prior in saved["visits"]
        )
        self._visit_order = saved["visit_order"]
        self._view_counts = Counter(saved["view_counts"])
        self._target_counts = Counter(saved["target_counts"])
        self._source_counts = Counter(saved["source_counts"])

    def audit(self):
        """Cumulative exposure and measured answer coverage for review checkpoints."""
        requests, strata, by_stream, geometry, sources, mask = {}, Counter(), Counter(), Counter(), Counter(), Counter()
        for (stream, index), visits in self._view_counts.items():
            view = self._views[index]
            request = view.request
            key = self._request_index[request]
            if key not in requests:
                record = request.to_record()
                answers = self._answers[request]
                requests[key] = {
                    "request": {field: record[field] for field in ("count", "re", "terms")},
                    "fit_states": sum(map(len, answers.values())),
                    "fit_geometries": len(answers),
                    "visits": {},
                }
            stream_counts = requests[key]["visits"]
            stream_counts[stream] = stream_counts.get(stream, 0) + visits
            channels = tuple(sorted({term.channel for term in request.terms}))
            strata[stream, view.family, view.stencil, channels, view.level] += visits
            by_stream[stream] += visits
        targets = defaultdict(dict)
        for (stream, row), visits in self._target_counts.items():
            targets[stream][self.fit_ids[row]] = visits
            weight = float(self._fit.weights[row]) if stream == "scene" else 1.0
            geometry[stream, self.fit_states[row].group] += weight * visits
        for (stream, row, prior), visits in self._source_counts.items():
            sources[stream, self.fit_ids[row]] += visits
            mask[stream, prior] += visits

        def entries(counter, fields):
            return [{**dict(zip(fields, key, strict=True)), "visits": count} for key, count in counter.items()]

        return {
            "completed_epochs": self._completed,
            "streams": dict(by_stream),
            "modes": {
                "direct": by_stream["scene"] + by_stream["direct"],
                "revision": by_stream["opposite_sign"] + by_stream["wrong_magnitude"],
            },
            "requests": list(requests.values()),
            "target_state_visits": dict(targets),
            "source_state_visits": entries(sources, ("stream", "source_id")),
            "prior_visits": entries(mask, ("stream", "prior_on")),
            "strata": entries(strata, ("stream", "family", "stencil", "fields", "signed_level")),
            "effective_geometry_weight": [
                {"stream": stream, "geometry": group, "weight": weight} for (stream, group), weight in geometry.items()
            ],
            "empty_request_strata": {
                name: [list(cell) for cell in pool.cells if cell not in pool.keys] for name, pool in self._pools.items()
            },
        }
