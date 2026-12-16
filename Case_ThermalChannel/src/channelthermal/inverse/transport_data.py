"""Factual FIT joins and request sampling for closed-loop Thermal transport."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from honf_inverse_core.assembly.transport_objective import kernel_distance2
from honf_runtime.run_store import atomic_write_json

from .assembly_bank import FIELD_CHANNELS, MEMBER_HIGH, MEMBER_LOW, _physical_targets, read_train_designs
from .constrained_requests import FIT_CONTRAST_SUPPORTS, contrast_request, fit_demand_scales
from .local_assembly import QUERY_IDS, ThermalLocalCompiler, ThermalLocalRequest
from .local_assembly_assessment import write_records
from .local_assembly_data import _csv_rows, _factual_states, _fit_physical_scales, _split_designs

DATA_SEED = 20261223
DIAGNOSTIC_SEED = 20261224
MEMBER_RANGE = np.subtract(MEMBER_HIGH, MEMBER_LOW)
_FAMILIES = ("broad", "magnitude", "joint")
# Last epoch, three group quotas, and number of pairs inside the magnitude quota.
_CURRICULUM = ((100, (24, 8, 0), 2), (500, (10, 18, 4), 4), (1000, (8, 16, 8), 4))


def _native_difference(state, stencil):
    first, second, channel = FIT_CONTRAST_SUPPORTS[stencil]
    field = FIELD_CHANNELS.index(channel)
    if state.valid[first, field] and state.valid[second, field]:
        return float(state.fields[first, field]) - float(state.fields[second, field])
    return None


def _band_level(value, threshold, near, far):
    magnitude = abs(value)
    if magnitude < threshold:
        return 0
    return (1 if value > 0 else -1) * (1 + int(magnitude >= near) + int(magnitude >= far))


def _kernel_calibration(states):
    records = [state.members / MEMBER_RANGE for state in states]
    member_distances = np.concatenate([pdist(record) for record in records])
    members = member_distances[member_distances > 0]
    inner = float(np.median(members)) if len(members) else 1.0
    compatible = [
        kernel_distance2(records[i], records[j], inner)
        for i, j in combinations(range(len(states)), 2)
        if states[i].group != states[j].group
        and (states[i].count, states[i].re) == (states[j].count, states[j].re)
    ]
    distances = np.sqrt([square for square in compatible if square > 0])
    outer = float(np.median(distances)) if len(distances) else 1.0
    return {
        "inner": inner,
        "outer": outer,
        "inner_positive_distances": len(members),
        "outer_compatible_pairs": len(compatible),
        "outer_positive_distances": len(distances),
        "unit_fallback": [name for name, values in (("inner", members), ("outer", distances)) if not len(values)],
    }


@dataclass(frozen=True)
class FitRequest:
    key: str
    request: ThermalLocalRequest
    family: str
    stencils: tuple[int, ...]
    levels: tuple[int, ...]
    groups: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def case_ids(self):
        return tuple(case_id for _, case_ids in self.groups for case_id in case_ids)


@dataclass(frozen=True)
class TransportGroup:
    """One public request and two draws. Only paired bands share source and mode seeds."""

    request: ThermalLocalRequest
    key: str
    family: str
    source_seeds: tuple[int, int]
    mode_seeds: tuple[int, int]
    action_seeds: tuple[int, int]
    solver_seeds: tuple[int, int]
    pair_id: str | None = None
    band: str | None = None


def _balanced_strata(rows, rng, stratum):
    by_stratum = defaultdict(list)
    for row in rows:
        by_stratum[stratum(row)].append(row)
    # The last key is the support. Cycle signs and bands within supports before repeating a cell.
    order = sorted(by_stratum, key=lambda cell: (*cell[:-1], cell[-1]))
    return tuple(tuple(by_stratum[cell][i] for i in rng.permutation(len(by_stratum[cell]))) for cell in order)


def _at(strata, index):
    lap, stratum = divmod(index, len(strata))
    bucket = strata[stratum]
    return bucket[lap % len(bucket)]


def _quotas(epoch, groups_per_epoch):
    if groups_per_epoch not in (16, 32) or not 1 <= epoch <= 1000:
        raise ValueError("Transport requires an epoch in 1–1000 and 16 or 32 request groups")
    divisor = 32 // groups_per_epoch
    before = np.zeros(len(_FAMILIES) + 1, dtype=int)
    first = 1
    for last, groups, pairs in _CURRICULUM:
        current = np.asarray((*groups, pairs)) // divisor
        current[1] -= 2 * current[-1]
        if epoch <= last:
            return current, before + (epoch - first) * current
        before += (last + 1 - first) * current
        first = last + 1
    raise AssertionError("Unreachable transport epoch")


class TransportData:
    """Read only measured TRAIN requests and their authorized FIT/development assignments."""

    def __init__(self, round1_root, round2_support_root, round3_root):
        self.round1_root = Path(round1_root)
        self.round2_support_root = Path(round2_support_root)
        self.round3_root = Path(round3_root)
        self.round3_support = self.round3_root / "support"
        designs = read_train_designs(self.round1_root)
        fit_designs, dev_designs = _split_designs(designs, _csv_rows(self.round2_support_root / "membership.csv"))
        fields, fluid = _physical_targets(self.round1_root, tuple(row["case_id"] for row in designs), QUERY_IDS)
        self.scales = _fit_physical_scales(fields, fluid, [row["source_row"] for row in fit_designs])
        self.compiler = ThermalLocalCompiler(self.round1_root, self.scales)
        self.fit_states, self.dev_states = _factual_states(
            self.round1_root, self.compiler, designs, fit_designs, dev_designs, fields, fluid
        )
        self.fit_by_id = {state.case_id: state for state in self.fit_states}
        self.dev_by_id = {state.case_id: state for state in self.dev_states}
        self.fit_ids = tuple(self.fit_by_id)
        self.dev_ids = tuple(self.dev_by_id)
        self.fit_by_condition = defaultdict(list)
        for state in self.fit_states:
            self.fit_by_condition[state.count, state.re].append(state)
        self.membership = self._check_membership(len(designs))
        rng = np.random.default_rng(DIAGNOSTIC_SEED)
        diagnostic_rows = sorted(rng.choice(len(self.fit_states), size=35, replace=False))
        self.diagnostic_states = tuple(self.fit_states[i] for i in diagnostic_rows)
        self.normalization = {
            "physical": self.scales.to_record(),
            "demand": fit_demand_scales(
                np.stack([state.fields for state in self.fit_states]), np.stack([state.valid for state in self.fit_states])
            ),
            "kernel": _kernel_calibration(self.diagnostic_states),
        }
        self.bands, fit_bands, opposite_examples = self._check_fit_bands()
        self.fit_requests, self.magnitude_pairs = self._make_requests(fit_bands)
        self.audit = self._support_audit(opposite_examples)
        self._requests_by_spec = {record.request: record for family in self.fit_requests.values() for record in family}
        self._sample_pools, self._pair_pool = self._sampling_pools()
        self.local_neighbors = None

    def _check_membership(self, source_rows):
        saved = json.loads((self.round2_support_root / "support.json").read_text(encoding="utf-8"))
        populations = {"fit": self.fit_states, "dev": self.dev_states, "eligible": self.fit_states + self.dev_states}
        result = {
            part: {
                "states": len(states),
                "geometries": len({state.group for state in states}),
                "cells": len({(state.count, state.re) for state in states}),
            }
            for part, states in populations.items()
        }
        if source_rows != saved["source_rows"] or any(saved[part] != count for part, count in result.items()):
            raise ValueError("Round-4 population disagrees with the saved inverse TRAIN membership")
        if result["fit"] != {"states": 351, "geometries": 205, "cells": 99} or result["dev"]["states"] != 39:
            raise ValueError("Round-4 requires the declared 351 FIT and 39 development states")
        return result

    def _check_fit_bands(self):
        records = json.loads((self.round3_support / "factual.json").read_text(encoding="utf-8"))["locations"]
        bands = []
        measured = defaultdict(list)
        native_differences = {}
        for stencil, (support, record) in enumerate(zip(FIT_CONTRAST_SUPPORTS, records[:6], strict=True)):
            tau, (near, far) = record["tau"], record["inner_edges"]
            if tuple(record["stencil"]) != support or not 0 < tau < near < far:
                raise ValueError(f"Invalid native thresholds or support at Thermal stencil {stencil}")
            bands.append((tau, (near, far)))
            for state in self.fit_states:
                value = _native_difference(state, stencil)
                if value is not None:
                    native_differences[stencil, state.case_id] = value
                    level = _band_level(value, tau, near, far)
                    measured[stencil, state.count, state.re, level].append(state.case_id)
            first, second, field = support
            if self.normalization["demand"]["difference_iqr"][first][second][FIELD_CHANNELS.index(field)] <= 0:
                raise ValueError(f"Thermal FIT operation IQR is unavailable at stencil {stencil}")
        saved = {}
        for row in _csv_rows(self.round3_support / "fit_supported_bands.csv"):
            stencil = int(row["stencil"])
            if 0 <= stencil < len(bands):
                key = (stencil, int(row["count"]), float(row["re"]), int(row["signed_level"]))
                if key in saved:
                    raise ValueError(f"Duplicate saved FIT band {key}")
                saved[key] = row["fit_ids"].split()
        if saved != measured:
            changed = [key for key in sorted(saved.keys() | measured.keys()) if saved.get(key) != measured.get(key)]
            raise ValueError(f"Saved FIT bands disagree with native contrast values for {changed[:10]}")
        opposite = set()
        for row in _csv_rows(self.round3_support / "fit_opposite_witnesses.csv"):
            stencil = int(row["stencil"])
            if not 0 <= stencil < len(bands):
                continue
            low, high = row["low_id"], row["high_id"]
            controls = (int(row["count"]), float(row["re"]))
            values = [native_differences.get((stencil, case_id)) for case_id in (low, high)]
            tau = bands[stencil][0]
            if (values != [float(row["low_value"]), float(row["high_value"])] or not values[0] <= -tau
                    or not values[1] >= tau or any((self.fit_by_id[case_id].count, self.fit_by_id[case_id].re) != controls
                                                   for case_id in (low, high))):
                raise ValueError(f"Invalid signed FIT example at stencil {stencil}: {low}, {high}")
            opposite.add((stencil, *controls, low, high))
        return tuple(bands), measured, opposite

    def _groups(self, case_ids):
        groups = defaultdict(list)
        for case_id in case_ids:
            groups[self.fit_by_id[case_id].group].append(case_id)
        return tuple((group, tuple(ids)) for group, ids in sorted(groups.items()))

    def _make_requests(self, fit_bands):
        by_family = {family: [] for family in _FAMILIES}

        def record(family, controls, stencils, levels, terms, case_ids):
            req = self.compiler.parse(ThermalLocalRequest(*controls, terms).to_record())
            # The central broad and magnitude choices are one public specification.
            key = f"{family}_{len(by_family[family]) + 1:04d}"
            if family == "magnitude" and levels == (0,):
                key = centers[(*controls, *stencils)].key
            item = FitRequest(key, req, family, stencils, levels, self._groups(case_ids))
            by_family[family].append(item)
            return item

        broad = defaultdict(list)
        for (stencil, count, re, level), case_ids in fit_bands.items():
            broad[stencil, count, re, int(np.sign(level))].extend(case_ids)
        ranked = self.fit_ids.index
        centers, by_sign = {}, defaultdict(list)
        for (stencil, count, re, sign), case_ids in sorted(broad.items()):
            request = contrast_request(count, re, stencil, sign, threshold=self.bands[stencil][0])
            entry = record("broad", (count, re), (stencil,), (sign,), request.terms, sorted(case_ids, key=ranked))
            if sign == 0:
                centers[count, re, stencil] = entry
        for (stencil, count, re, level), case_ids in sorted(fit_bands.items()):
            tau, edges = self.bands[stencil]
            request = contrast_request(count, re, stencil, level, threshold=tau, edges=edges)
            entry = record("magnitude", (count, re), (stencil,), (level,), request.terms, case_ids)
            if level:
                by_sign[stencil, count, re, int(np.sign(level))].append(entry)
        pairs = tuple(
            pair
            for entries in by_sign.values()
            for pair in combinations(sorted(entries, key=lambda entry: abs(entry.levels[0])), 2)
        )
        paired_sources = set()
        for count, re in sorted(self.fit_by_condition):
            for signs in product((-1, 1), repeat=2):
                left, right = (broad.get((stencil, count, re, sign), ()) for stencil, sign in zip((2, 3), signs))
                sources = set(left).intersection(right)
                if sources:
                    terms = tuple(
                        contrast_request(count, re, stencil, sign, threshold=self.bands[stencil][0]).terms[0]
                        for stencil, sign in zip((2, 3), signs, strict=True)
                    )
                    record("joint", (count, re), (2, 3), signs, terms, sorted(sources, key=ranked))
                    paired_sources.update(sources)
        self.joint_fit_states = len(paired_sources)
        return {family: tuple(records) for family, records in by_family.items()}, pairs

    def _support_audit(self, opposite_examples):
        counts = {family: Counter(len(entry.groups) for entry in rows) for family, rows in self.fit_requests.items()}
        expected = {
            "broad": {1: 590, 2: 375, 3: 119, 4: 25, 5: 5},
            "magnitude": {1: 1199, 2: 250, 3: 41},
            "joint": {1: 122, 2: 47, 3: 13, 4: 5},
        }
        if counts != expected or len(self.magnitude_pairs) != 410 or self.joint_fit_states != 275:
            raise ValueError(f"Native Round-4 support differs from the planning audit: {counts}")
        return {
            "membership": self.membership,
            "geometry_groups_per_key": counts,
            "distinct_single_term_keys": len({row.key for family in ("broad", "magnitude")
                                              for row in self.fit_requests[family]}),
            "opposite_fit_examples": len(opposite_examples),
            "same_sign_disjoint_fit_pairs": len(self.magnitude_pairs),
            "joint_fit_states": self.joint_fit_states,
            "diagnostic_seed": DIAGNOSTIC_SEED,
            "diagnostic_ids": [state.case_id for state in self.diagnostic_states],
            "kernel": self.normalization["kernel"],
            "test_payload_reads": 0,
        }

    def _sampling_pools(self):
        rng = np.random.default_rng(DATA_SEED)
        pools = {}
        for family, records in self.fit_requests.items():
            pools[family] = tuple(
                _balanced_strata((row for row in records if (len(row.groups) > 1) == multi), rng,
                                 lambda row: (*row.levels, *row.stencils))
                for multi in (False, True)
            )
        pairs = _balanced_strata(
            self.magnitude_pairs, rng, lambda pair: (int(np.sign(pair[0].levels[0])), *pair[0].stencils)
        )
        return pools, pairs

    @lru_cache(maxsize=8192)  # noqa: B019 - finite per-process FIT lookup through the run
    def fit_answers(self, request):
        """Score every required term on one measured compatible record in saved FIT order."""
        return tuple(
            state for state in self.fit_by_condition.get((request.count, request.re), ())
            if all(term["met"] for term in self.compiler.score_terms(request, state.fields, state.valid, state.reductions))
        )

    @lru_cache(maxsize=8192)  # noqa: B019 - finite per-process FIT lookup through the run
    def reference(self, request):
        """Give equal mass to distinct satisfying geometries, then to their saved states."""
        entry = self._requests_by_spec.get(request)
        groups = entry.groups if entry is not None else self._groups(state.case_id for state in self.fit_answers(request))
        records, weights = [], []
        for _, case_ids in groups:
            records.extend(self.fit_by_id[case_id].members for case_id in case_ids)
            weights.extend([1.0 / (len(groups) * len(case_ids))] * len(case_ids))
        return tuple(records), np.asarray(weights, dtype=np.float64), len(groups)

    def sample_epoch(self, epoch, rng, *, groups_per_epoch=32):
        """Allocate four whole batches, retaining both bands at the same parameter version."""
        counts, starts = _quotas(epoch, groups_per_epoch)

        def seeds():
            return tuple(int(value) for value in rng.integers(0, 2**63, size=2, dtype=np.uint64))

        segments = [[] for _ in range(4)]
        for index in range(starts[-1], starts[-1] + counts[-1]):
            pair_id = f"magnitude_pair_{index + 1:05d}"
            near, far = _at(self._pair_pool, index)
            source, mode, solver = seeds(), seeds(), seeds()
            batch = segments[(index - starts[-1]) % len(segments)]
            for band, entry in (("near", near), ("far", far)):
                batch.append(TransportGroup(entry.request, entry.key, entry.family, source, mode, seeds(), solver,
                                            pair_id, band))
        singles = []
        for family, start, count in zip(_FAMILIES, starts[:3], counts[:3], strict=True):
            pools = self._sample_pools[family]
            for index in range(start, start + count):
                lap, multi = divmod(index, 2)
                strata = pools[multi] or pools[1 - multi]
                entry = _at(strata, lap if all(pools) else index)
                singles.append(TransportGroup(entry.request, entry.key, family, seeds(), seeds(), seeds(), seeds()))
        shuffled = (singles[i] for i in rng.permutation(len(singles)))
        for batch in segments:
            batch.extend(next(shuffled) for _ in range(groups_per_epoch // 4 - len(batch)))
        return tuple(tuple(batch) for batch in segments)

    def write_fit_records(self, output):
        """Publish model input specifications separately from references and preparation receipts."""
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        specs = {entry.key: entry.request for rows in self.fit_requests.values() for entry in rows}
        write_records(output / "fit_public_requests.jsonl", (
            {"request_id": key, "request": request.to_record()} for key, request in specs.items()
        ))
        families = defaultdict(list)
        for family, rows in self.fit_requests.items():
            for row in rows:
                families[row.key].append(family)
        entries = {entry.key: entry for rows in self.fit_requests.values() for entry in rows}
        write_records(output / "fit_private_references.jsonl", (
            {"request_id": entry.key, "families": families[entry.key], "stencils": entry.stencils,
             "levels": entry.levels, "geometry_states": dict(entry.groups), "provenance": "saved_native_fields"}
            for entry in entries.values()
        ))
        write_records(output / "fit_magnitude_pairs.jsonl", (
            {"near": near.key, "far": far.key} for near, far in self.magnitude_pairs
        ))
        atomic_write_json(output / "fit_audit.json", self.audit)
        atomic_write_json(output / "normalization.json", self.normalization)

    def load_local_neighbors(self, output):
        from .transport_neighbors import LocalNeighbors

        self.local_neighbors = LocalNeighbors.load(self, output)
        return self.local_neighbors

    def local_epoch(self, epoch, rng):
        if self.local_neighbors is None:
            raise ValueError("Prepare and load the Round-4 local training observations before fitting")
        return self.local_neighbors.epoch(epoch, rng)
