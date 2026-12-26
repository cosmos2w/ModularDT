"""Bind Thermal training visits to the original measured and frozen field bank."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.field_bank import FieldAlternative, FieldChangeMargins, FieldExampleJoin, total_variation
from honf_inverse_core.assembly.field_bank_sampling import (
    FieldVisitSampler, FocusedPreference, focused_preference_groups, is_focused_visit, pair_signature,
    sampling_questions,
)

from .field_bank_capture import child_slots, source_fields, thermal_authority
from .field_bank_diagnostics import class_key, eligible_child, measured_panel, physical_observation
from .field_interventions import SEED
from .field_questions import thermal_field_question_table
from .inventory_bank import read_rows
from .inventory_solver import physical_identity
from .joint_bank_teacher import owner


_BUILD_BANK = None


def _build_source(index):
    return index, _BUILD_BANK._prepare_source(index)


def _shard_fields(path):
    with np.load(path, allow_pickle=False) as data:
        fields = data["fields"]
        valid = np.unpackbits(data["valid_bits"], axis=1, count=fields.shape[1] * fields.shape[2],
                              bitorder="little").reshape(fields.shape).astype(bool)
    return fields, valid


class _ChildFields:
    def __init__(self, path, relevant):
        self.locations = {}
        for shard in sorted(Path(path).glob("children_*.npz")):
            with np.load(shard, allow_pickle=False) as data:
                for row, key in enumerate(data["ids"].tolist()):
                    if key not in relevant:
                        continue
                    if key in self.locations:
                        raise ValueError(f"Duplicate field read for the same Thermal child {key}")
                    self.locations[key] = shard, row
        self._arrays = lru_cache(maxsize=8)(_shard_fields)

    def __contains__(self, key):
        return key in self.locations

    def __getitem__(self, key):
        shard, row = self.locations[key]
        arrays = self._arrays(shard)
        return tuple(array[row] for array in arrays)


@dataclass(frozen=True, slots=True)
class ThermalSourceQuestions:
    requests: tuple
    laws: tuple[str, ...]
    measured: object
    weak: object
    inventory: dict
    guarded_preferences: tuple[tuple[int, int], ...] = ()
    weak_spatial_distances: np.ndarray | None = None
    unguarded_preferences: tuple[tuple[int, int], ...] = ()
    action_scales: tuple | None = None


class FieldBank:
    """One frozen bank, independent public requests, and class-balanced per-source visits."""

    def __init__(self, r9, capture, coverage, *, normalization, limited=False, seed=SEED, source_indices=None,
                 workers=1, preference_focus=None, neutral_preference=False, include_action_scales=False,
                 include_weak=True, include_margins=True):
        self.authority = authority = thermal_authority(r9)
        self.capture = Path(capture)
        self.coverage = Path(coverage)
        self.limited = bool(limited)
        self.seed = int(seed)
        if preference_focus not in (None, "historical", "reversal") or (neutral_preference and preference_focus is None):
            raise ValueError("Expected a historical or reversal focus before neutralizing preference draws")
        self.preference_focus = preference_focus
        self.neutral_preference = bool(neutral_preference)
        self.include_action_scales = include_action_scales
        self.indices = tuple(range(len(authority.sources))) if source_indices is None else tuple(map(int, source_indices))
        if len(set(self.indices)) != len(self.indices) or not set(self.indices) <= set(range(len(authority.sources))):
            raise ValueError("Field training source indices must be unique members of original Forward TRAIN")
        self.sources = authority.sources
        self.monitor = authority.monitor
        self.sampler = FieldVisitSampler(self.seed)
        self.coordinate_scales = np.asarray(normalization["coordinate_scales"], float)
        if (self.coordinate_scales.ndim != 2 or self.coordinate_scales.shape[1] != 3
                or self.coordinate_scales.shape[0] < max(len(source["members"]) for source in self.sources)
                or not np.all(np.isfinite(self.coordinate_scales) & (self.coordinate_scales > 0))):
            raise ValueError("Round 11 needs the saved Thermal standardized coordinate scales")
        parents = tuple(sorted(set(self.indices) | set(self.monitor)))
        endpoints, self.offsets, self.edges, _, _, self.measured, self.valid = measured_panel(authority, parents)
        self.frozen = source_fields(authority, endpoints, capture) if include_weak or include_margins else {}
        measured_set = set(self.edges)
        self.measured_edges = {idx: tuple(edge for edge in authority.outgoing[idx] if edge in measured_set)
                               for idx in parents}
        self.slots = defaultdict(list)
        self.margins = self._make_margins() if include_margins else None
        self._tables = {}
        self._focused_tables = {}
        if include_weak:
            self._open_weak(parents)
        if workers > 1:
            self.prebuild(parents, workers=workers)

    def _open_weak(self, parents):
        parent_set = set(parents)
        records = [row for row in child_slots(self.coverage) if row["source_index"] in parent_set]
        known = {row["attempt_id"]: row for row in records}
        self.children = _ChildFields(self.coverage, known)
        ledger = self.coverage / "honf_attempts.jsonl"
        paid = {row["task"] for row in read_rows(ledger)} if ledger.exists() else set()
        if not self.children.locations.keys() <= paid:
            raise ValueError("The Thermal child field bank differs from its physically charged slot ledger")
        for row in records:
            index = row["source_index"]
            if row["attempt_id"] not in self.children:
                continue
            source = self.sources[index]
            if (row["source_id"] != source["source_id"] or row["member_ids"] != source["member_ids"]
                    or row["reynolds"] != source["reynolds"] or not row["legal"]
                    or row["physical_id"] != physical_identity(row["members"], row["reynolds"], unordered=True)):
                raise ValueError("A frozen weak child differs from its saved source or realized input")
            self.slots[index].append(row)
        for ordinal in self.slots:
            self.slots[ordinal].sort(key=lambda row: row["slot"])

    def _make_margins(self):
        records = tuple(edge for index in self.monitor for edge in self.measured_edges[index]
                        if self.authority.begin[edge] != self.authority.end[edge])
        endpoints = tuple(sorted(set(self.monitor) | {int(self.authority.end[edge]) for edge in records}))
        positions = {index: at for at, index in enumerate(endpoints)}
        select = [self.offsets[idx] for idx in endpoints]
        return FieldChangeMargins(
            self.measured[select], self.valid[select], np.stack([self.frozen[idx][0] for idx in endpoints]),
            np.stack([self.frozen[idx][1] for idx in endpoints]),
            [positions[int(self.authority.begin[edge])] for edge in records],
            [positions[int(self.authority.end[edge])] for edge in records], [owner(self.sources[idx]) for idx in endpoints],
        )

    def _measured_bank(self, ordinal, source):
        options, layouts = [], []
        origin = np.asarray(source["members"], float)
        parent_position = self.offsets[ordinal]
        observation = physical_observation(self.measured[parent_position], self.valid[parent_position], source)
        for edge in self.measured_edges[ordinal]:
            edit = self.authority.edits[edge]
            target = int(self.authority.end[edge])
            after = np.asarray(edit["members"], float)[np.asarray(edit["survivor_map"], int)]
            if not eligible_child(source, after, "bounded"):
                continue
            index = self.offsets[target]
            child = FieldAlternative(physical_identity(after, source["reynolds"], unordered=True), self.measured[index],
                                     self.valid[index], class_key(origin, after), ordinal == target)
            options.append(child)
            layouts.append(after)
        return FieldExampleJoin(observation, options), np.stack(layouts)

    def _weak_bank(self, ordinal, source):
        origin = np.asarray(source["members"], float)
        observation = physical_observation(*self.frozen[ordinal], source)
        identity = physical_identity(origin, source["reynolds"], unordered=True)
        options = [FieldAlternative(identity, observation.values, observation.valid, ("hold", "small"), True)]
        layouts, slots = [origin], [-1]
        for row in self.slots[ordinal]:
            after = np.asarray(row["members"], float)
            if not eligible_child(source, after, "bounded"):
                raise ValueError("A frozen child falls outside its source's actual permissions")
            values, valid = self.children[row["attempt_id"]]
            options.append(FieldAlternative(row["physical_id"], values, valid, class_key(origin, after)))
            layouts.append(after)
            slots.append(row["slot"])
        return (FieldExampleJoin(observation, options, margin=self.margins, excluded_owners=(owner(source),)),
                np.stack(layouts), np.array(slots))

    @staticmethod
    def _eligible(source, layouts):
        return {law: np.array([eligible_child(source, layout, law) for layout in layouts])
                for law in ("bounded", "fixed")}

    def _prepare_source(self, ordinal):
        source = self.sources[ordinal]
        origin = np.asarray(source["members"], float)
        measured, measured_layouts = self._measured_bank(ordinal, source)
        weak, weak_layouts, weak_slots = self._weak_bank(ordinal, source)
        measured_eligible = self._eligible(source, measured_layouts)
        weak_eligible = self._eligible(source, weak_layouts)
        common = {law: (measured_eligible[law], weak_eligible[law] & (weak_slots < 16)) for law in weak_eligible}
        requests, laws, strata, pairs, base, template_count, occupied_count = thermal_field_question_table(
            weak.observation, self.authority.scales, ordinal, SEED, measured, weak, common,
        )
        if self.limited:
            weak_eligible = {law: mask & (weak_slots < 16) for law, mask in weak_eligible.items()}
        scale = self.coordinate_scales[:len(origin)]

        def prepare(join, layouts, eligibility):
            all_answers = [join.join(request, eligible=eligibility[law]) for request, law in zip(requests, laws, strict=True)]
            flow = defaultdict(list)
            for stratum, indices in strata.items():
                for idx in sorted(indices):
                    actual = base[idx] if idx in base and not all_answers[idx].tilt_available else idx
                    answer = all_answers[actual]
                    if len(answer.indices):
                        flow[stratum].append((actual, answer))
                flow[stratum] = tuple(dict(flow[stratum]).items())
            paired = defaultdict(list)
            for name, choices in pairs.items():
                for left, right in choices:
                    if laws[left] != laws[right]:
                        raise ValueError("Paired field requests must share the exact permissions")
                    if name == "preference" and not (all_answers[left].tilt_available and all_answers[right].tilt_available):
                        continue
                    joined = join.pair(requests[left], requests[right], eligible=eligibility[laws[left]],
                                       preference_only=name == "preference")
                    if joined is not None:
                        paired[name].append(((left, right), joined))
            identity = [item.identity for item in join.alternatives]
            actions = (layouts - origin) / scale
            return sampling_questions(dict(flow), dict(paired), actions, identity)

        measured_examples = prepare(measured, measured_layouts, measured_eligible)
        if np.any((weak_slots >= 0) & ((weak_slots < 16) | (not self.limited))):
            weak_examples = prepare(weak, weak_layouts, weak_eligible)
        else:
            weak_examples = sampling_questions({}, {}, (weak_layouts - origin) / scale,
                                               [alternative.identity for alternative in weak.alternatives])
        inventory = {"source": source["source_id"], "templates": template_count, "occupied_templates": occupied_count,
                     "questions": len(requests), "measured_actions": len(measured_layouts),
                     "weak_actions": int(np.count_nonzero(weak_slots < 16) if self.limited else len(weak_layouts)),
                     "eligible_measured_questions": {key: len(rows) for key, rows in measured_examples.single.items()},
                     "eligible_weak_questions": {key: len(rows) for key, rows in weak_examples.single.items()},
                     "measured_pair_groups": {key: len(rows) for key, rows in measured_examples.paired.items()},
                     "weak_pair_groups": {key: len(rows) for key, rows in weak_examples.paired.items()}}
        guarded, unguarded, distances = (), (), None
        if self.preference_focus is not None:
            guarded = tuple(dict.fromkeys((left, right) for left, right in pairs["preference"]
                                          if any(row.role == "guard" for row in requests[left].hard.rows)))
            guarded_keys = set(guarded)
            unguarded = tuple(key for key in dict.fromkeys(pairs["preference"]) if key not in guarded_keys)
            distances_by_slot = {row["slot"]: row["executed_spatial_distance"] for row in self.slots[ordinal]}
            distances = np.array([distances_by_slot.get(slot, 0.) for slot in weak_slots])
        action_scales = None
        if self.include_action_scales:
            from .field_scale import bank_scales

            action_scales = tuple(bank_scales(source, layouts) for layouts in (measured_layouts, weak_layouts))
        return ThermalSourceQuestions(requests, laws, measured_examples, weak_examples, inventory, guarded, distances,
                                      unguarded, action_scales)

    def _focused_questions(self, index, table, *, include_unguarded=False):
        candidates = table.guarded_preferences
        if include_unguarded:
            candidates += table.unguarded_preferences
        if not candidates or not table.weak.single:
            return ()
        choices = []
        if self.preference_focus == "historical":
            paired = dict(item for group in table.weak.paired.get("preference", ()) for item in group)
            singles = dict(table.weak.single.get("preference", ()))
            for left, right in candidates:
                answers = paired.get((left, right))
                if answers is None or total_variation(*answers) < .10:
                    continue
                choice = FocusedPreference((left, right), pair_signature(*answers), answers,
                                           (singles[left], singles[right]))
                choices.append((table.laws[left], choice))
        else:
            source = self.sources[index]
            weak, layouts, slots = self._weak_bank(index, source)
            eligible = self._eligible(source, layouts)
            if self.limited:
                eligible = {law: mask & (slots < 16) for law, mask in eligible.items()}
            for left, right in candidates:
                law = table.laws[left]
                reversal = weak.preference_reversal(table.requests[left], table.requests[right], eligible=eligible[law])
                if reversal is None or reversal.total_variation < .10:
                    continue
                base = reversal.base
                witness_mass = reversal.votes * np.outer(base.probabilities, base.probabilities)
                witness = np.unravel_index(witness_mass.argmax(), witness_mass.shape)
                signature = tuple(sorted(map(int, base.indices[list(witness)])))
                choices.append((law, FocusedPreference((left, right), signature, reversal.answers, reversal.answers)))
        return focused_preference_groups(choices)

    def prebuild(self, indices=None, *, workers=1):
        global _BUILD_BANK

        pending = tuple(idx for idx in (self.indices if indices is None else indices) if idx not in self._tables)
        if workers < 2 or len(pending) < 2:
            for idx in pending:
                self._get(idx)
            return
        _BUILD_BANK = self
        try:
            with get_context("fork").Pool(min(workers, len(pending))) as pool:
                for idx, table in pool.imap_unordered(_build_source, pending, chunksize=1):
                    self._tables[idx] = table
        finally:
            _BUILD_BANK = None

    def _get(self, index):
        if index not in self.measured_edges:
            raise IndexError("Source was outside the initialized Thermal training and monitor sets")
        if index not in self._tables:
            self._tables[index] = self._prepare_source(index)
        return self._tables[index]

    def requests(self, index):
        return self._get(index).requests

    def power_laws(self, index):
        return self._get(index).laws

    def inventory(self, index):
        return self._get(index).inventory

    def focused_preferences(self, index):
        if self.preference_focus is None:
            return ()
        if index not in self._focused_tables:
            self._focused_tables[index] = self._focused_questions(index, self._get(index))
        return self._focused_tables[index]

    def preference_examples(self, index, *, include_unguarded=False):
        from honf_inverse_core.assembly.field_replay import focused_examples

        table = self._get(index)
        # An expanded replay must never replace the ordinary guarded visit cache.
        groups = (self._focused_questions(index, table, include_unguarded=True)
                  if include_unguarded else self.focused_preferences(index))
        return focused_examples(index, table.weak, groups, neutral=self.neutral_preference)

    def protected_reversals(self, index):
        from honf_inverse_core.assembly.field_replay import protected_reversals

        table = self._get(index)
        return protected_reversals(index, table.requests, table.weak)

    def _visit(self, index, sampler, *, monitor):
        table = self._get(index)
        focus = ()
        if not monitor and self.preference_focus is not None and is_focused_visit(sampler.visits[index]):
            focus = self.focused_preferences(index)
        return sampler.visit(index, table.measured, table.weak, monitor=monitor, focus=focus,
                             neutral=self.neutral_preference)

    def visit(self, index, monitor=False):
        return self._visit(index, self.sampler, monitor=monitor)

    def diagnostic_visit(self, index, visit):
        sampler = FieldVisitSampler(self.seed)
        sampler.visits[index] = visit
        return self._visit(index, sampler, monitor=False)

    def weak_spatial_distances(self, index):
        return self._get(index).weak_spatial_distances

    def action_scale_labels(self, index, weak, answer_indices):
        scales, control_only = self._get(index).action_scales[int(weak)]
        positions = np.asarray(answer_indices, dtype=int)
        return scales[positions], control_only[positions]

    def state_dict(self):
        return self.sampler.state_dict()

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state)
