"""Addressed paired replay of complete conditional laws over private edits."""

from collections import Counter
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
import torch

from .field_bank_sampling import FieldVisit, PairedExample
from .field_bridge import normalized_bridge_laws, sampled_action_indices
from .field_objective import PairedFieldBatch
from .field_replay import REPLAY_DRAWS, replay_loss_values
from .field_visits import BRIDGE_TIMES, pack_visits

REPLAY_SLOTS = ("original", "supplemental", "hard", "concentrated")
EXPOSURE_FLAGS = ("weak", "partial_progress", "fallback", "direct_patterns")
REPLAY_EXPOSURE = np.dtype([
    ("epoch", "<u4"), ("source", "<u4"), ("anchor", "<u4", (2,)), ("request", "<u4", (2,)),
    ("slot", "u1"), ("slot_visit", "<u4"), ("question_visit", "<u4"), ("bridge_time", "<f4"),
    ("confidence", "<f4"), ("flags", "u1"), ("absolute_edits", "<u4", (2, REPLAY_DRAWS)),
    ("bridge_edits", "<u4", (REPLAY_DRAWS,)),
])


def make_replay_pair(request_indices, answer_ids, actions, probabilities, *, weight, answer_indices=None,
                     keep_ids=None, weak=True, kind="preference", progress=False):
    """Align complete laws by physical edit identity and optionally restrict both laws to a subset."""
    request_indices = tuple(map(int, request_indices))
    answer_ids = tuple(map(str, answer_ids))
    answer_indices = tuple(range(len(answer_ids))) if answer_indices is None else tuple(map(int, answer_indices))
    actions = np.asarray(actions, dtype=np.float32)
    law = np.asarray(probabilities, dtype=np.float64)
    if (len(request_indices) != 2 or min(request_indices) < 0 or len(set(request_indices)) != 2
            or len(answer_ids) != len(set(answer_ids)) or len(answer_indices) != len(answer_ids)
            or len(set(answer_indices)) != len(answer_ids) or any(i < 0 for i in answer_indices)
            or actions.ndim != 3 or len(actions) != len(answer_ids) or not np.isfinite(actions).all()
            or law.shape != (2, len(answer_ids)) or not np.isfinite(law).all() or (law < 0).any()
            or not np.isfinite(weight) or weight < 0):
        raise ValueError("Invalid request, edit chart or law in paired replay")
    keep = set(answer_ids) if keep_ids is None else set(map(str, keep_ids))
    order = sorted((i for i, identity in enumerate(answer_ids) if identity in keep), key=answer_ids.__getitem__)
    law = law[:, order]
    mass = law.sum(axis=1, keepdims=True)
    if (mass <= 0).any():
        raise ValueError("Both requests need positive mass on the retained edits")
    return PairedExample(request_indices, tuple(answer_indices[i] for i in order), tuple(answer_ids[i] for i in order),
                         actions[order], law / mass, float(weight), bool(weak), bool(progress), kind)


@dataclass(frozen=True)
class ReplayQuestion:
    source: int
    anchor: tuple[int, int]
    slot: str
    pair: PairedExample
    category: str = ""
    fallback: bool = False
    direct_patterns: bool = False
    slot_source: int | None = None

    @property
    def slot_key(self):
        # Allocation arms match supplemental noise by anchor. The concentrated
        # lesson can teach several of its questions during one owner visit.
        key = self.pair.request_indices if self.slot == "concentrated" else self.anchor
        # An owner queue can rotate between equivalent starting views at the same slot.
        source = self.source if self.slot_source is None else self.slot_source
        return (int(source), REPLAY_SLOTS.index(self.slot), int(self.pair.weak), *sorted(map(int, key)))

    @property
    def question_key(self):
        return (*self.slot_key, *sorted(self.pair.request_indices))


def question_from_record(record, *, slot="concentrated", keep_ids=None):
    """Use a private order record with the same confidence convention as historical paired replay."""
    teacher = record["teacher"]
    pair = make_replay_pair(record["request_ids"], teacher["identities"], teacher["actions"],
                            teacher["probabilities"], weight=min(teacher["weights"]),
                            answer_indices=teacher["indices"], keep_ids=keep_ids, weak=record["fidelity"] == "weak",
                            progress=teacher.get("progress", False), kind=record["kind"])
    return ReplayQuestion(int(record["source"]), tuple(record["anchor_ids"]), slot, pair, record["kind"])


@dataclass(frozen=True)
class ReplayBatch:
    batch: PairedFieldBatch
    uniforms: torch.Tensor
    times: torch.Tensor
    questions: tuple[ReplayQuestion, ...]
    slot_visits: tuple[int, ...]
    question_visits: tuple[int, ...]


def replay_values(model, replay, *, context=None, return_work=False, nearest=None):
    """Return both private flow losses per question, before confidence or allocation weights."""
    return replay_loss_values(model, replay.batch, replay.uniforms, replay.times, context=context, return_work=return_work,
                              nearest=nearest)


def _member_address(identity):
    # Preserve the full integer or text identity and distinguish Python types.
    if isinstance(identity, Integral):
        raw = f"int:{int(identity)}".encode()
    elif isinstance(identity, str):
        raw = b"str:" + identity.encode("utf-8")
    else:
        raise TypeError("Replay member identities must be integers or strings")
    return int.from_bytes(raw, "big")


class ConditionalReplaySampler:
    """Separate the realized question's time coverage from its matched slot draw address."""

    def __init__(self, seed, *, match_slot_time=False):
        self.seed = int(seed)
        self.match_slot_time = bool(match_slot_time)
        self._slots = Counter()
        self._questions = Counter()

    def state_dict(self):
        return {
            "seed": self.seed, "match_slot_time": self.match_slot_time,
            "slots": [(*key, value) for key, value in sorted(self._slots.items())],
            "questions": [(*key, value) for key, value in sorted(self._questions.items())],
        }

    def load_state_dict(self, state):
        if state["seed"] != self.seed or state["match_slot_time"] != self.match_slot_time:
            raise ValueError("Saved replay draw seed or timing policy differs")

        def read_counts(rows, width):
            counts = Counter({tuple(row[:-1]): row[-1] for row in rows})
            if len(counts) != len(rows) or any(
                len(key) != width or any(type(value) is not int or value < 0 for value in key)
                or key[1] >= len(REPLAY_SLOTS) or key[2] not in (0, 1) or key[3] > key[4]
                or (width == 7 and key[5] > key[6]) or type(count) is not int or count < 1
                for key, count in counts.items()
            ):
                raise ValueError("Invalid saved replay visit counts")
            return counts

        slots = read_counts(state["slots"], 5)
        questions = read_counts(state["questions"], 7)
        counted = Counter()
        for key, count in questions.items():
            counted[key[:5]] += count
        if counted != slots:
            raise ValueError("Saved replay slot and question counts disagree")
        self._slots, self._questions = slots, questions

    def slot_visit(self, question, *, monitor=False):
        return 0 if monitor else self._slots[question.slot_key]

    def draw_address(self, question, slot_visit, *, monitor):
        return (20261223, self.seed, *question.slot_key, slot_visit, int(monitor))

    def draw(self, questions, packet, *, device="cpu", monitor=False, response=False, receiver_value_dim=None,
             scale_labels=None):
        """Pack whole actions separately from public requests, taking eight matched noises per pair."""
        questions = tuple(questions)
        packets = tuple({index: packet(q.source, index) for index in q.pair.request_indices} for q in questions)
        sources = tuple(row[q.pair.request_indices[0]].source for q, row in zip(questions, packets, strict=True))
        if not sources:
            raise ValueError("Conditional replay needs one or more paired questions")
        fields = len(questions)
        owners = max(len(source.member_ids) for source in sources)
        axes = sources[0].free.shape[-1]
        noise = np.zeros((fields, REPLAY_DRAWS, owners, axes), dtype=np.float32)
        absolute = np.empty((fields, 2, REPLAY_DRAWS), dtype=np.float32)
        relative = np.empty((fields, REPLAY_DRAWS), dtype=np.float32)
        times = np.empty((fields, REPLAY_DRAWS), dtype=np.float32)
        bridge_times = np.empty(fields, dtype=np.float32)
        slots, realized = Counter(), Counter()
        slot_visits, question_visits = [], []

        for row, (question, source) in enumerate(zip(questions, sources, strict=True)):
            slot_key, question_key = question.slot_key, question.question_key
            slot_visit = self.slot_visit(question, monitor=monitor) + slots[slot_key]
            question_visit = (0 if monitor else self._questions[question_key]) + realized[question_key]
            slots[slot_key] += 1
            realized[question_key] += 1
            slot_visits.append(slot_visit)
            question_visits.append(question_visit)
            address = self.draw_address(question, slot_visit, monitor=monitor)

            for member, identity in enumerate(source.member_ids):
                rng = np.random.default_rng([*address, 0, _member_address(identity)])
                noise[row, :, member] = rng.standard_normal((REPLAY_DRAWS, axes), dtype=np.float32)
            for canonical_side, side in enumerate(np.argsort(question.pair.request_indices)):
                rng = np.random.default_rng([*address, 1, canonical_side])
                absolute[row, side] = rng.random(REPLAY_DRAWS, dtype=np.float32)
            relative[row] = np.random.default_rng([*address, 2]).random(REPLAY_DRAWS, dtype=np.float32)
            times[row] = np.random.default_rng([*address, 3]).random(REPLAY_DRAWS, dtype=np.float32)
            visit = slot_visit if self.match_slot_time else question_visit
            bridge_times[row] = BRIDGE_TIMES[(question.source + int(question.pair.weak) + visit) % len(BRIDGE_TIMES)]

        # Use the ordinary paired packer for chart checks, private-label isolation and public collation.
        visits = [(i, FieldVisit((), (q.pair,), {})) for i, q in enumerate(questions)]
        dummy_noise = np.zeros((fields, 16, owners, axes), dtype=np.float32)
        dummy_bridge = (np.zeros((fields, 2), dtype=np.float32), np.zeros((fields, 2, 2), dtype=np.float32))
        lookup = None if scale_labels is None else lambda i, weak, indices: scale_labels(questions[i].source, weak, indices)
        _, packed = pack_visits(visits, lambda i, key: packets[i][key], dummy_noise, None, device=device,
                                bridge_draws=dummy_bridge, response=response, receiver_value_dim=receiver_value_dim,
                                scale_labels=lookup)
        bridge = replace(packed.bridge, time=torch.as_tensor(bridge_times, device=device),
                         uniforms=torch.as_tensor(relative, device=device))
        packed = replace(packed, noise=torch.as_tensor(noise, device=device), bridge=bridge)
        if not monitor:
            self._slots.update(slots)
            self._questions.update(realized)
        return ReplayBatch(packed, torch.as_tensor(absolute, device=device), torch.as_tensor(times, device=device),
                           questions, tuple(slot_visits), tuple(question_visits))


@torch.no_grad()
def exposure_rows(replay, epoch):
    """Record realized edit identities, time and the keys that reconstruct all random draws."""
    batch = replay.batch
    absolute = sampled_action_indices(batch.probabilities, replay.uniforms)
    law = batch.probabilities if batch.bridge.oriented_probabilities is None else batch.bridge.oriented_probabilities
    normalized, _ = normalized_bridge_laws(law)
    relative = sampled_action_indices(normalized.mean(1), batch.bridge.uniforms)
    selected = torch.cat((absolute.flatten(1), relative), dim=1).cpu().numpy()
    times = batch.bridge.time.cpu().numpy()
    rows = np.empty(len(replay.questions), dtype=REPLAY_EXPOSURE)
    for i, question in enumerate(replay.questions):
        pair = question.pair
        actions = np.asarray(pair.answer_indices)[selected[i]]
        flags = sum(int(flag) << bit for bit, flag in enumerate(
            (pair.weak, pair.progress, question.fallback, question.direct_patterns)))
        rows[i] = (epoch, question.source, tuple(sorted(question.anchor)), pair.request_indices,
                   REPLAY_SLOTS.index(question.slot), replay.slot_visits[i], replay.question_visits[i], times[i],
                   pair.weight, flags, actions[:2 * REPLAY_DRAWS].reshape(2, REPLAY_DRAWS), actions[2 * REPLAY_DRAWS:])
    return rows
