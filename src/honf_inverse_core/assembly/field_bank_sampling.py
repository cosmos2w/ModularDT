"""Deterministic per-source visits over private field-response answer distributions."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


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


@dataclass(frozen=True, slots=True)
class FieldVisit:
    flows: tuple[FlowExample, ...]
    pairs: tuple[PairedExample, ...]
    audit: dict


@dataclass(frozen=True, slots=True)
class SamplingQuestions:
    single: dict
    paired: dict
    actions: np.ndarray
    identities: tuple[str, ...]


def _pair_groups(pairs):
    """Cycle distinct action pairs, keeping the full distributions on each selected question."""
    by_actions = defaultdict(list)
    for question_pair, (left, right) in pairs:
        eligible = [(left.probabilities[x] * right.probabilities[y], (min(a, b), max(a, b)))
                    for x, a in enumerate(left.indices) for y, b in enumerate(right.indices) if a != b]
        if eligible:
            signature = max(eligible, key=lambda value: (value[0], value[1]))[1]
            by_actions[signature].append((question_pair, (left, right)))
    return tuple(by_actions.values())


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

    def visit(self, source_index, measured, weak, *, monitor=False):
        visit = 0 if monitor else self.visits[source_index]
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
                    index = output.sample(action_uniform)
                    position = int(np.searchsorted(output.indices, index))
                    flows.append(FlowExample(request_index, index, questions.identities[index], questions.actions[index],
                                             output.weight, float(output.probabilities[position]), bool(is_weak)))
                    audit[f"{prefix}fallback"] += not rows
                    audit[f"{prefix}{stratum}_draws"] += 1
                    audit[f"{prefix}draw_mass"] += output.weight
            pair_type = "preference" if visit % 2 else "hard_reversal"
            groups = questions.paired.get(pair_type, ())
            if not groups:
                audit[f"{prefix}missing_{pair_type}_pair"] += 1
                continue
            cycle, offset = divmod(visit // 2, len(groups))
            rng = np.random.default_rng([self.seed, source_index, int(monitor), is_weak, visit % 2, cycle, 31])
            options = groups[rng.permutation(len(groups))[offset]]
            request_indices, (left, right) = options[int(rng.integers(len(options)))]
            actions = np.union1d(left.indices, right.indices)
            probabilities = np.zeros((2, len(actions)), float)
            probabilities[0, np.searchsorted(actions, left.indices)] = left.probabilities
            probabilities[1, np.searchsorted(actions, right.indices)] = right.probabilities
            weight = min(left.weight, right.weight)
            paired.append(PairedExample(request_indices, tuple(map(int, actions)),
                                        tuple(questions.identities[index] for index in actions), questions.actions[actions],
                                        probabilities, weight, bool(is_weak), left.progress))
            audit[f"{prefix}{pair_type}_pair_mass"] += weight
            audit[f"{prefix}progress_pairs"] += left.progress
        if not monitor:
            self.visits[source_index] += 1
        return FieldVisit(tuple(flows), tuple(paired), dict(audit))


def sampling_questions(single, paired, actions, identities):
    return SamplingQuestions(single, {kind: _pair_groups(rows) for kind, rows in paired.items()}, actions, tuple(identities))
