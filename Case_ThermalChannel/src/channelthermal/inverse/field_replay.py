"""Bind Round 13 replay slots to the saved Thermal bank and new FIT requests."""

import gzip
import json
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.field_conditional_replay import ReplayQuestion, make_replay_pair, question_from_record
from honf_inverse_core.assembly.field_multi_request import MIN_PREFERENCE_VARIATION, read_request
from honf_inverse_core.assembly.field_replay_allocation import StratifiedReplay, SupplementalReplay

from honf_inverse_core.assembly.field_recipes import GROUPED_CONFIGURATIONS, INDIVIDUAL_PROGRESS_FLOW

from .field_scale import THERMAL_SCALE_CLASSES


def _order_rows(records):
    if not isinstance(records, (str, Path)):
        yield from records
        return
    path = Path(records)
    if path.suffix == '.json':
        from honf_inverse_core.assembly.field_choice_targets import without_measured_transitions

        declaration = json.loads(path.read_text())
        measured = {tuple(sorted(pair)) for pair in declaration.get('measured_transitions', ())}
        for part in declaration['parts']:
            for row in _order_rows(path.parent / part):
                retained = without_measured_transitions(row, measured)
                if retained is not None:
                    yield retained
        return
    open_rows = gzip.open if path.suffix == ".gz" else open
    with open_rows(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _bank_question(source, pair, slot):
    if pair.oriented_probabilities is not None:
        raise ValueError("Round 13 requires the complete oriented law for each taught request")
    aligned = make_replay_pair(pair.request_indices, pair.answer_ids, pair.actions, pair.probabilities,
                              weight=pair.weight, answer_indices=pair.answer_indices, weak=pair.weak,
                              kind=pair.kind, progress=pair.progress)
    return ReplayQuestion(source, tuple(sorted(pair.request_indices)), slot, aligned)


def _same_chart(first, second):
    return (first.answer_ids == second.answer_ids and first.answer_indices == second.answer_indices
            and first.weak == second.weak and np.allclose(first.actions, second.actions, rtol=0., atol=1e-7))


def _positive_pair(first, second, first_weight, second_weight):
    if .5 * np.abs(first.probabilities[0] - second.probabilities[0]).sum() + 1e-12 < MIN_PREFERENCE_VARIATION:
        return None
    return replace(second, request_indices=(first.request_indices[0], second.request_indices[0]),
                   probabilities=np.stack((first.probabilities[0], second.probabilities[0])),
                   weight=min(first_weight, second_weight))


def _option_groups(records, anchors):
    """Retain only teaching attempts with the anchor's physical actions and full permissions."""
    alternatives, packets, known = defaultdict(list), {}, {}
    for record in _order_rows(records):
        anchor = (int(record["source"]), tuple(sorted(record["anchor_ids"])))
        original = anchors.get(anchor)
        if original is None or not record["protected"] or record["fidelity"] != "weak":
            continue
        if (record["split"] == "known" and record["kind"] == "preference"
                and tuple(record["request_ids"]) == original.pair.request_indices):
            known[anchor] = float(record["teacher"]["weights"][0])
        if record["split"] != "teaching" or not record["eligible"]:
            continue
        question = question_from_record(record, slot="supplemental")
        if not _same_chart(original.pair, question.pair):
            raise ValueError(f"Supplemental request changed the edit chart at source and anchor {anchor}")
        category = "relocated" if record["policy"] == "relocated" else record["local_order"]
        if category == "no_shared_order":
            category = "shape_only"
        question = replace(question, category=category)
        alternatives[anchor].append((int(record["attempt"]), question, float(record["teacher"]["weights"][0])))
        for index, request in zip(record["request_ids"], record["requests"], strict=True):
            identity = (question.source, index)
            declaration = (request, record["permissions"])
            if identity in packets and packets[identity] != declaration:
                raise ValueError(f"A supplemental request ID was reused for another request {identity}")
            packets[identity] = declaration

    groups = {}
    for anchor, patterns in alternatives.items():
        original = anchors[anchor].pair
        ordered = sorted(patterns, key=lambda row: (row[1].category, row[0], row[1].pair.request_indices))
        teaching = [(original, known.get(anchor, original.weight))]
        teaching.extend((question.pair, weight) for _, question, weight in ordered)
        options = []
        for _, question, weight in ordered:
            direct = None
            for other, other_weight in teaching:
                if other.request_indices != question.pair.request_indices:
                    direct = _positive_pair(other, question.pair, other_weight, weight)
                    if direct is not None:
                        break
            options.append((question, None if direct is None else replace(question, pair=direct, direct_patterns=True)))
        groups[anchor] = options
    return groups, packets


def allocation_replay(data, records, *, allocation, batches, device, response=False, receiver_value_dim=None,
                      monitor=False):
    """Use the historical guarded weak anchors and protected hard reversals on the declared sources."""
    sources = data.monitor if monitor else data.train_indices
    grouped = getattr(data, "configuration", None) in GROUPED_CONFIGURATIONS
    if grouped:
        from honf_inverse_core.assembly.field_grouped_replay import GroupedReplay
        from honf_inverse_core.assembly.field_pair_progress import PairProgress
        from .joint_bank_teacher import owner

        metadata = json.loads(Path(records).with_suffix(".json").read_text())
        medians = metadata["medians"]
        pair_reward = data.configuration != INDIVIDUAL_PROGRESS_FLOW
        from honf_inverse_core.assembly.field_recipes import CHOICE_CONFIGURATIONS, THRESHOLD_MOTION_FLOW
        from honf_inverse_core.assembly.field_choice_replay import ChoiceReplay
        choice = data.configuration in CHOICE_CONFIGURATIONS
        threshold = data.configuration == THRESHOLD_MOTION_FLOW
        if not monitor:
            technical = len(sources) < len(data.sources)
            selected = frozenset(sources)
            if choice:
                return ChoiceReplay.training(
                    (row for row in _order_rows(records) if row['source'] in selected),
                    owner=lambda index: owner(data.sources[index]), pack=data.extra_packet,
                    medians=medians, threshold=threshold,
                    count=metadata.get("technical_comparisons", 16 * batches) if technical else 1930,
                    progress_weight=data.progress_weight, batches=batches, seed=data.seed, device=device,
                    response=response, receiver_value_dim=receiver_value_dim,
                )
            return GroupedReplay(
                (row for row in _order_rows(records) if row["source"] in selected),
                owner=lambda index: owner(data.sources[index]), pack=data.extra_packet,
                medians=medians, pair_reward=pair_reward, count=16 * batches if technical else 1930,
                progress_weight=data.progress_weight, batches=batches, seed=data.seed, device=device,
                response=response, receiver_value_dim=receiver_value_dim,
            )
    original = tuple(_bank_question(source, visit.pairs[0], "original") for source in sources
                     for _, visit in data.bank.preference_examples(source))
    if grouped and choice:
        return ChoiceReplay(original, data.packet, monitor=True, medians=medians, threshold=threshold,
                            progress_weight=data.progress_weight, batches=batches, seed=data.seed, device=device,
                            response=response, receiver_value_dim=receiver_value_dim)
    options = packet_declarations = {}
    if not monitor:
        anchors = {(row.source, row.anchor): row for row in original}
        options, packet_declarations = _option_groups(records, anchors)

    @lru_cache(maxsize=16384)
    def extra_packet(source, index):
        record, law = packet_declarations[(source, index)]
        return data.extra_packet(source, read_request(record), law)

    def packet(source, index):
        if (source, index) in packet_declarations:
            return extra_packet(source, index)
        return data.packet(source, index)

    supplemental, hard = [], []
    if not monitor:
        for row in original:
            rows = options.get((row.source, row.anchor), ())
            repeat = replace(row, slot="supplemental", category="repeated_anchor", fallback=not rows)
            supplemental.append(SupplementalReplay.with_patterns(repeat, rows))
        hard = [_bank_question(source, visit.pairs[0], "hard") for source in sources
                for _, visit in data.bank.protected_reversals(source)]
    feasibility = progress = None
    if getattr(data, "feasibility_weight", None) is not None:
        from honf_inverse_core.assembly.field_feasibility import ReplayFeasibility
        from .field_feasibility import ThermalFieldFeasibility

        def binding(source, index):
            if (source, index) in packet_declarations:
                record, law = packet_declarations[(source, index)]
                request = read_request(record)
            else:
                law = data.bank.power_laws(source)[index]
                request = data.bank.requests(source)[index]
            return data._binding(source, "fixed" if law == "conserved" else law), request

        slots = (*original, *(item.repeated for item in supplemental), *hard)
        feasibility = ReplayFeasibility(data.feasibility_weight, ThermalFieldFeasibility(binding), slots)
    if grouped:
        progress = PairProgress(data.progress_weight, original, medians, pair_reward=pair_reward)
    elif getattr(data, 'progress_weight', None) is not None:
        from honf_inverse_core.assembly.field_physical_progress import ReplayPhysicalProgress
        from .field_progress import ThermalFiniteMotion

        slots = (*original, *(item.repeated for item in supplemental), *hard)
        progress = ReplayPhysicalProgress(data.progress_weight, slots, measure_scale=ThermalFiniteMotion.measure_scale,
                                          scale_classes=THERMAL_SCALE_CLASSES)
    scale = {}
    if getattr(data, "scale_conditional", False):
        scale.update(scale_classes=THERMAL_SCALE_CLASSES, scale_labels=data.bank.action_scale_labels)
    return StratifiedReplay(original, supplemental, hard, packet, allocation=allocation, batches=batches,
                            seed=data.seed, device=device, response=response, receiver_value_dim=receiver_value_dim,
                            monitor=monitor, feasibility=feasibility, progress=progress, **scale)
