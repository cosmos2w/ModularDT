"""Deterministic per-source visits over private field-response answer distributions."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .field_bank import AnswerDistribution


STRATA = ("independent", "occupied", "preference", "mixed_or_guarded")


@dataclass(frozen=True, slots=True)
class FlowExample:
    request_index: int
    answer_index: int
    answer_id: str
    action: np.ndarray
    weight: float
    sampling_probability: float
    weak: bool


@dataclass(frozen=True, slots=True)
class PairedExample:
    request_indices: tuple[int, int]
    answer_indices: tuple[int, ...]
    answer_ids: tuple[str, ...]
    actions: np.ndarray
    probabilities: np.ndarray
    weight: float
    weak: bool
    progress: bool
    kind: str | None = None
    oriented_probabilities: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class FocusedPreference:
    request_indices: tuple[int, int]
    witness: tuple[int, int]
    paired: tuple[AnswerDistribution, AnswerDistribution]
    singles: tuple[AnswerDistribution, AnswerDistribution]


@dataclass(frozen=True, slots=True)
class ExposureDisplacement:
    single: FlowExample
    pair: PairedExample | None
    fallback: bool
    witness: tuple[int, int]
    orientation: int


@dataclass(frozen=True, slots=True)
class FieldVisit:
    flows: tuple[FlowExample, ...]
    pairs: tuple[PairedExample, ...]
    audit: dict
    displacement: ExposureDisplacement | None = None


@dataclass(frozen=True, slots=True)
class SamplingQuestions:
    single: dict
    paired: dict
    actions: np.ndarray
    identities: tuple[str, ...]


def pair_signature(left, right):
    eligible = [(left.probabilities[x] * right.probabilities[y], (min(a, b), max(a, b)))
                for x, a in enumerate(left.indices) for y, b in enumerate(right.indices) if a != b]
    return max(eligible, key=lambda value: (value[0], value[1]))[1] if eligible else None


def _pair_groups(pairs):
    """Cycle distinct action pairs, keeping the full distributions on each selected question."""
    by_actions = defaultdict(list)
    for question_pair, (left, right) in pairs:
        signature = pair_signature(left, right)
        if signature is not None:
            by_actions[signature].append((question_pair, (left, right)))
    return tuple(by_actions.values())


def focused_preference_groups(choices):
    by_law = defaultdict(lambda: defaultdict(list))
    for law, question in choices:
        by_law[law][question.witness].append(question)
    return tuple(tuple(tuple(questions) for _, questions in sorted(by_law[law].items())) for law in sorted(by_law))


def is_focused_visit(visit):
    return visit % 4 == 1


def _flow_example(questions, request_index, output, uniform, weak):
    index = output.sample(uniform)
    position = int(np.searchsorted(output.indices, index))
    return FlowExample(request_index, index, questions.identities[index], questions.actions[index], output.weight,
                       float(output.probabilities[position]), bool(weak))


def _paired_example(questions, request_indices, answers, weak, kind, *, neutral=False):
    left, right = answers
    actions = np.union1d(left.indices, right.indices)
    probabilities = np.zeros((2, len(actions)), float)
    probabilities[0, np.searchsorted(actions, left.indices)] = left.probabilities
    probabilities[1, np.searchsorted(actions, right.indices)] = right.probabilities
    oriented = probabilities if neutral else None
    if neutral:
        probabilities = np.broadcast_to(probabilities.mean(axis=0), probabilities.shape).copy()
    return PairedExample(request_indices, tuple(map(int, actions)), tuple(questions.identities[i] for i in actions),
                         questions.actions[actions], probabilities, min(left.weight, right.weight), bool(weak),
                         left.progress, kind, oriented)


def _neutral_single(singles):
    first, second = singles
    weight = first.weight + second.weight
    probabilities = (first.weight * first.probabilities + second.weight * second.probabilities) / weight
    return replace(first, probabilities=probabilities, weight=weight / 2.)


class FieldVisitSampler:
    """Use visit-addressed random draws, with recoverable epoch-independent counters."""

    def __init__(self, seed):
        self.seed = int(seed)
        self.visits = Counter()

    def state_dict(self):
        return {"seed": self.seed, "visits": dict(self.visits)}

    def load_state_dict(self, state):
        if state["seed"] != self.seed:
            raise ValueError("Cannot restore a visit sampler with a different seed")
        visits = Counter({int(key): int(value) for key, value in state["visits"].items()})
        if any(index < 0 or count < 0 for index, count in visits.items()):
            raise ValueError("Saved field visit counts must be nonnegative")
        self.visits = visits

    def _focused_choice(self, source_index, focus, visit):
        law_visit, law = divmod(visit // 4, len(focus))
        groups = focus[law]
        group_visit, offset = divmod(law_visit, len(groups))
        group_key = [self.seed, source_index, law, 1511]
        group = int(np.random.default_rng(group_key).permutation(len(groups))[offset])
        options = groups[group]
        question_visit, offset = divmod(group_visit, len(options))
        option = np.random.default_rng([*group_key, group]).permutation(len(options))[offset]
        selected = options[option]
        phase = np.random.default_rng([self.seed, source_index, *selected.request_indices, 1512]).integers(2)
        return selected, int((question_visit + phase) % 2)

    def visit(self, source_index, measured, weak, *, monitor=False, focus=(), neutral=False):
        visit = 0 if monitor else self.visits[source_index]
        selected = None
        if focus and is_focused_visit(visit):
            selected, orientation = self._focused_choice(source_index, focus, visit)
        displacement = None
        flows, paired = [], []
        audit = Counter(fallback=0, weak_fallback=0, empty=0, weak_empty=0)
        for is_weak, questions in enumerate((measured, weak)):
            pool = tuple({index: answer for rows in questions.single.values() for index, answer in rows}.items())
            prefix = "weak_" if is_weak else ""
            for stratum_index, stratum in enumerate(STRATA):
                rows = questions.single.get(stratum, ())
                for repeat in range(1 if is_weak else 2):
                    if not pool:
                        audit[f"{prefix}empty"] += 1
                        continue
                    rng = np.random.default_rng([self.seed, source_index, visit, int(monitor), is_weak, stratum_index, repeat])
                    # Address both draws separately so fallback does not change the action uniform.
                    question_uniform, action_uniform = rng.random(2)
                    choices = rows or pool
                    request_index, output = choices[int(question_uniform * len(choices))]
                    flow = _flow_example(questions, request_index, output, action_uniform, is_weak)
                    fallback = not rows
                    if is_weak and stratum == "preference" and selected is not None:
                        displacement = ExposureDisplacement(flow, None, fallback, selected.witness, orientation)
                        output = _neutral_single(selected.singles) if neutral else selected.singles[orientation]
                        flow = _flow_example(questions, selected.request_indices[orientation], output, action_uniform, True)
                        fallback = False
                    flows.append(flow)
                    audit[f"{prefix}fallback"] += fallback
                    audit[f"{prefix}{stratum}_draws"] += 1
                    audit[f"{prefix}draw_mass"] += output.weight
            pair_type = "preference" if visit % 2 else "hard_reversal"
            groups = questions.paired.get(pair_type, ())
            pair = None
            if groups:
                cycle, offset = divmod(visit // 2, len(groups))
                rng = np.random.default_rng([self.seed, source_index, int(monitor), is_weak, visit % 2, cycle, 31])
                options = groups[rng.permutation(len(groups))[offset]]
                request_indices, answers = options[int(rng.integers(len(options)))]
                pair = _paired_example(questions, request_indices, answers, is_weak, pair_type)
            if is_weak and displacement is not None:
                displacement = replace(displacement, pair=pair)
                pair = _paired_example(questions, selected.request_indices, selected.paired, True, pair_type, neutral=neutral)
            if pair is None:
                audit[f"{prefix}missing_{pair_type}_pair"] += 1
                continue
            paired.append(pair)
            audit[f"{prefix}{pair_type}_pair_mass"] += pair.weight
            audit[f"{prefix}progress_pairs"] += pair.progress
        if not monitor:
            self.visits[source_index] += 1
        return FieldVisit(tuple(flows), tuple(paired), dict(audit), displacement)


def sampling_questions(single, paired, actions, identities):
    return SamplingQuestions(single, {kind: _pair_groups(rows) for kind, rows in paired.items()}, actions, tuple(identities))
