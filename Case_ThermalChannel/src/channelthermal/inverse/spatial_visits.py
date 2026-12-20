"""Matched source, question and child sampling for the Round 9 spatial bank."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import SpatialCondition

from .spatial_bank import mechanism_distribution, preference_distribution, replay_edit
from .spatial_templates import SEED, STRATA


DRAW_STRATA = ("simple", "simple", "contrast", "contrast", "joint_guard", "joint_guard", "repeated", "reconditioning")
FALLBACK = {
    "simple": ("contrast", "joint_guard"),
    "contrast": ("joint_guard", "simple"),
    "joint_guard": ("contrast", "simple"),
    "repeated": ("joint_guard", "contrast", "simple"),
    "reconditioning": ("joint_guard", "contrast", "simple"),
}


@dataclass(frozen=True, slots=True)
class SpatialVisit:
    source_index: int
    edit_index: int
    condition: SpatialCondition
    group_index: int
    stratum: str
    compatible_edits: tuple[int, ...]
    hint_bias: int = 0
    source_override: dict | None = None
    edit_override: dict | None = None
    realized_stratum: str = ""
    child_probability: float = 1.0
    child_base_probability: float = 1.0


class SpatialSampler:
    """Cycle through question sets, then balance mechanisms before the optional positive tilt."""

    def __init__(self, bank, seed, observations=None):
        self.bank = bank
        self.seed = int(seed)
        self.groups = defaultdict(list)
        for index, group in enumerate(bank.groups[:bank.fit_group_count]):
            if not group.answers:
                continue
            self.groups[group.source, group.stratum].append(index)
            if len(group.answers) > 1:
                self.groups[group.source, "repeated"].append(index)
        self.orders = {}
        self.child = np.random.default_rng([SEED, self.seed, 1])
        self.hint = np.random.default_rng([SEED, self.seed, 2])
        self.exposure = np.zeros(len(bank.edits), dtype=np.int64)
        self.audit = Counter()
        self._distribution = lru_cache(maxsize=None)(self._base)

    def _base(self, group_index):
        group = self.bank.groups[group_index]
        return mechanism_distribution(group.answers, self.bank.edits, len(self.bank.sources[group.source]["members"]))

    def _new_order(self, key, cycle):
        source, stratum = key
        rng = np.random.default_rng([SEED, self.seed, source, STRATA.index(stratum), cycle])
        return rng.permutation(self.groups[key]).tolist()

    def _group(self, source, requested, capped):
        for actual in (requested, *FALLBACK[requested]):
            key = source, actual
            if not self.groups.get(key):
                continue
            saved = self.orders.get(key)
            if saved is None:
                saved = [0, 0, self._new_order(key, 0)]
                self.orders[key] = saved
            cycle, offset, order = saved
            if offset == len(order):
                saved[:] = [cycle + 1, 0, self._new_order(key, cycle + 1)]
                _, offset, order = saved
            choice = offset
            if capped:
                for k in range(offset, len(order)):
                    if capped.isdisjoint(self.bank.groups[order[k]].answers):
                        choice = k
                        break
                else:
                    self.audit["cap_unavailable_in_remaining_questions"] += 1
            order[offset], order[choice] = order[choice], order[offset]
            saved[1] += 1
            if actual != requested:
                self.audit[f"fallback:{requested}->{actual}"] += 1
            return order[offset], actual
        raise ValueError(f"Source {self.bank.sources[source]['source_id']} has no compatible answer group")

    def _visit(self, group_index, requested, realized, idx, bias, weight, base):
        group = self.bank.groups[group_index]
        edit_index = group.answers[idx]
        source_override, edit_override = None, None
        if group.replay is not None:
            source_override = self.bank.replay_source(group_index)
            edit_override = replay_edit(source_override, self.bank.edits[edit_index])
            if edit_override is None:
                raise ValueError(f"Saved replay answer {edit_index} violates the original edit envelope")
        return SpatialVisit(group.source, edit_index, self.bank.condition(group_index, bias), group_index,
                            requested, group.answers, bias, source_override, edit_override, realized,
                            float(weight), float(base))

    def draw(self, source_indices):
        result = []
        for raw_source in source_indices:
            source = int(raw_source)
            picked = Counter()
            for requested in DRAW_STRATA:
                capped = {edit for edit, count in picked.items() if count >= 2}
                group_index, realized = self._group(source, requested, capped)
                base = self._distribution(group_index)
                options = self.bank.preferences.get(group_index)
                bias, weights = 0, base
                if options:
                    self.audit["preference_eligible_draws"] += 1
                    if self.hint.random() < 0.5:
                        bias = int(self.hint.choice(sorted(map(int, options))))
                        weights = preference_distribution(base, options[str(bias)][2])
                        self.audit["hinted_draws"] += 1
                        self.audit["hinted_draws_with_material_shift"] += int(0.5 * np.abs(weights - base).sum() >= 0.01)
                uniform = self.child.random()
                idx = min(len(weights) - 1, int(np.searchsorted(weights.cumsum(), uniform, side="right")))
                if bias:
                    unhinted = min(len(base) - 1, int(np.searchsorted(base.cumsum(), uniform, side="right")))
                    self.audit["hint_changed_coupled_child"] += int(idx != unhinted)
                visit = self._visit(group_index, requested, realized, idx, bias, weights[idx], base[idx])
                result.append(visit)
                picked[visit.edit_index] += 1
                self.exposure[visit.edit_index] += 1
                self.audit[f"drawn:{realized}"] += 1
                self.audit["cap_excess_draws"] += picked[visit.edit_index] > 2
                self.audit["hold_draws"] += self.bank.edits[visit.edit_index]["mechanism"] == "hold"
            self.audit["source_visits"] += 1
            self.audit["repeat_draws"] += len(DRAW_STRATA) - len(picked)
        return tuple(result)

    def monitor(self, split):
        """Shared monitor draws remain fixed across models, seeds, epoch ages and resumption."""
        result = []
        for ordinal, index in enumerate(self.bank.monitors[split]):
            group = self.bank.groups[index]
            rng = np.random.default_rng([SEED, ordinal, 4])
            base = self._distribution(index)
            idx = int(rng.choice(len(base), p=base))
            result.append(self._visit(index, group.stratum, group.stratum, idx, 0, base[idx], base[idx]))
        return tuple(result)

    def state_dict(self):
        return {"seed": self.seed, "orders": [(source, kind, cycle, offset, order.copy())
                                              for (source, kind), (cycle, offset, order) in sorted(self.orders.items())],
                "child_rng": deepcopy(self.child.bit_generator.state), "hint_rng": deepcopy(self.hint.bit_generator.state),
                "exposure": self.exposure.tolist(), "audit": dict(self.audit)}

    def load_state_dict(self, state):
        if state["seed"] != self.seed or len(state["exposure"]) != len(self.exposure):
            raise ValueError("Spatial sampler state belongs to a different seed or edge inventory")
        self.orders = {}
        for source, kind, cycle, offset, order in state["orders"]:
            key = int(source), kind
            if not 0 <= offset <= len(order) or sorted(self.groups[key]) != sorted(order):
                raise ValueError(f"Spatial sampler state changes the questions at source {source}, stratum {kind}")
            self.orders[key] = [int(cycle), int(offset), list(order)]
        self.child.bit_generator.state = state["child_rng"]
        self.hint.bit_generator.state = state["hint_rng"]
        self.exposure[:] = state["exposure"]
        self.audit = Counter(state["audit"])
