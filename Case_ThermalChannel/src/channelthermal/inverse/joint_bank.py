"""Source-balanced Round 10 data and matched physical/guarded/nominal exposure."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import json

import numpy as np

from .inventory_bank import read_rows
from .joint_bank_labels import FAMILIES, JUNCTIONS, lattice_condition
from .joint_bank_physical import LATTICE_BAND
from .joint_bank_teacher import SEED, owner, teacher_edit
from .joint_bank_weak import WEAK_ORDER, WEAK_POSITIVE, _read_pool
from .spatial_bank import load_bank, mechanism_distribution, replay_edit, replay_source
from .spatial_visits import DRAW_STRATA, FALLBACK, SpatialSampler, SpatialVisit


@dataclass(frozen=True, slots=True)
class JointComparison:
    first: SpatialVisit
    second: SpatialVisit
    index: int
    family: str
    category: str
    scores: tuple
    lower: tuple
    upper: tuple


@dataclass(frozen=True, slots=True)
class JointSourceVisit:
    source_index: int
    physical: tuple[SpatialVisit, ...]
    comparison: JointComparison | None
    auxiliary: SpatialVisit | JointComparison
    auxiliary_origin: str
    probabilities: tuple[tuple[float, float, float], ...]
    comparison_probability: float
    auxiliary_probability: float


def _index_by(rows, count):
    order = np.argsort(rows, kind="stable")
    bounds = np.searchsorted(rows[order], np.arange(count + 1))
    return tuple(order[lo:hi] for lo, hi in zip(bounds[:-1], bounds[1:], strict=True))


def _bits(mask):
    mask = int(mask)
    return tuple(bit for bit in range(mask.bit_length()) if mask & (1 << bit))


def _scores(values):
    return tuple(tuple(float(value) for value in row) for row in values)


class JointBank:
    """Physical answers, separate weak supervision and saved scoring from the literal R9 sources."""

    def __init__(self, path, r9_bank):
        self.path = Path(path).resolve()
        self.inventory = json.loads((self.path / "physical_join.json").read_text())
        self.legacy = load_bank(r9_bank)
        self.r9 = self.legacy
        self.sources, self.edits, self.scales = self.legacy.sources, self.legacy.edits, self.legacy.scales
        self.monitor_indices, self.monitors = self.legacy.monitor_indices, self.legacy.monitors
        self.field_mean, self.field_std = self.legacy.field_mean, self.legacy.field_std
        self._condition = lru_cache(maxsize=None)(self._compile)
        with np.load(self.path / "physical_lattice.npz", allow_pickle=False) as file:
            self.positive, self.ordered = file["positive"], file["ordered"]
            begin, self.child = file["begin"], file["end"]
        self.outgoing = _index_by(begin, len(self.sources))
        self.positive_by_source = _index_by(self.positive["source"], len(self.sources))
        self.ordered_by_source = _index_by(self.ordered["source"], len(self.sources))
        self.feedback = read_rows(self.path / "physical_feedback.jsonl")
        self.feedback_by_source = _index_by(np.asarray([record["source"] for record in self.feedback]), len(self.sources))
        self.legacy_groups = defaultdict(list)
        for index, group in enumerate(self.legacy.groups[:self.legacy.fit_group_count]):
            if not group.answers:
                continue
            self.legacy_groups[group.source, group.stratum].append(index)
            if len(group.answers) > 1 or self._inventory_answer(group.source, group.answers):
                self.legacy_groups[group.source, "repeated"].append(index)
        self._physical_offset = len(self.legacy.groups)
        self._feedback_offset = self._physical_offset + len(self.positive)
        self._comparison_offset = self._feedback_offset + len(self.feedback)
        self._weak_positive_offset = self._comparison_offset + 2 * len(self.ordered)
        self._teacher_policy = lru_cache(maxsize=8424)(self._build_teacher)
        self.weak_groups, self.teacher_records = (), ()
        self.weak_positive, self.weak_ordered = np.empty(0, dtype=WEAK_POSITIVE), np.empty(0, dtype=WEAK_ORDER)
        self.weak_positive_by_source, self.weak_ordered_by_source = _index_by(np.empty(0), len(self.sources)), _index_by(
            np.empty(0), len(self.sources))
        if (self.path / "weak_summary.json").is_file():
            self.weak_groups = json.loads((self.path / "weak_groups.json").read_text())
            self.teacher_records, _ = _read_pool(self.path / "teacher")
            with np.load(self.path / "weak_labels.npz", allow_pickle=False) as weak:
                self.weak_positive, self.weak_ordered = weak["positive"], weak["ordered"]
            parents = np.asarray([group["source"] for group in self.weak_groups])
            self.weak_positive_by_source = _index_by(parents[self.weak_positive["group"]], len(self.sources))
            self.weak_ordered_by_source = _index_by(parents[self.weak_ordered["group"]], len(self.sources))
        self._weak_order_offset = self._weak_positive_offset + len(self.weak_positive)

    def _inventory_answer(self, source, answers):
        count = len(self.sources[source]["members"])
        return any(self.edits[edge]["final_count"] != count for edge in answers)

    def _compile(self, family, pair, band, request):
        return lattice_condition(self.scales, family, pair, band, request)

    def _build_teacher(self, index):
        record = self.teacher_records[index]
        return teacher_edit(self.sources[record["source_index"]], record)

    def condition(self, record, request=None):
        if request is None:
            request = record["request"]
        return self._condition(*(int(record[key]) for key in ("family", "pair", "band")), int(request))

    def physical_lattice_answers(self, index):
        row = self.positive[index]
        return tuple(int(self.outgoing[row["source"]][k]) for k in _bits(row["answers"]))

    def _positive(self, source, group_index, condition, answers, requested, actual, rng, *, policy=None,
                  override=None, subset=None):
        count = len(self.sources[source]["members"])
        options = tuple(answers if subset is None else subset)
        weights = mechanism_distribution(options, self.edits, count)
        chosen = int(rng.choice(len(options), p=weights))
        edge = options[chosen]
        edit = override(policy, self.edits[edge]) if override is not None else None
        mechanism = self.edits[edge]["mechanism"]
        child_mechanism_count = sum(self.edits[item]["mechanism"] == mechanism for item in options)
        return SpatialVisit(source, edge, condition, group_index, requested, tuple(answers), source_override=policy,
                            edit_override=edit, realized_stratum=actual, child_probability=float(weights[chosen]),
                            child_base_probability=float(weights[chosen])), (float(weights[chosen]) * child_mechanism_count,
                                                                            1 / child_mechanism_count)

    def legacy_visit(self, index, requested, actual, rng, subset=None):
        group = self.legacy.groups[index]
        policy = self.legacy.replay_source(index) if group.replay is not None else None
        condition = self.legacy.condition(index)
        return self._positive(group.source, index, condition, group.answers, requested, actual, rng, policy=policy,
                              override=replay_edit if policy is not None else None, subset=subset)

    def lattice_visit(self, index, requested, actual, rng, subset=None):
        row = self.positive[index]
        return self._positive(int(row["source"]), self._physical_offset + index, self.condition(row),
                              self.physical_lattice_answers(index), requested, actual, rng, subset=subset)

    def feedback_visit(self, index, requested, rng):
        row = self.feedback[index]
        goal = self.condition(row)
        condition = replace(goal, rows=tuple(replace(row, low=low, high=high, low_closed=cl, high_closed=ch)
                                             for row, (low, high, cl, ch) in zip(goal.rows, row["step_bounds"], strict=True)))
        replay = replay_source(self.sources[row["original"]], self.edits[row["incoming"]], self.sources[row["source"]])
        return self._positive(row["source"], self._feedback_offset + index, condition, row["answers"], requested,
                              "reconditioning", rng, policy=replay, override=replay_edit)

    def comparison(self, index, *, teacher=False, flipped=False):
        table = self.weak_ordered if teacher else self.ordered
        row = table[index]
        first, second = int(row["first"]), int(row["second"])
        source = int(self.weak_groups[row["group"]]["source"] if teacher else row["source"])
        offset = (self._weak_order_offset if teacher else self._comparison_offset) + 2 * index
        family = FAMILIES[row["family"]]
        category = "teacher_order" if teacher else ("strict" if row["strict"] else "improving")

        def visit(edit, request):
            policy, override = self._teacher_policy(edit) if teacher else (None, None)
            index = -1 - edit if teacher else edit
            return SpatialVisit(source, index, self.condition(row, request), offset + request, family, (index,),
                                source_override=policy, edit_override=override, realized_stratum="ordering")

        visits = (visit(first, 0), visit(second, 1))
        direction = slice(None, None, -1) if flipped else slice(None)
        score = row["scores"][direction, direction]
        lower, upper = (row[key][direction, direction] for key in ("lower", "upper")) if teacher else (score, score)
        return JointComparison(*visits[direction], index, family, category, _scores(score), _scores(lower), _scores(upper))

    def teacher_positive(self, index, mode, rng):
        row = self.weak_positive[index]
        group = self.weak_groups[row["group"]]
        candidates = tuple(group["children"][key] for key in _bits(row[mode]))
        child = candidates[min(len(candidates) - 1, int(rng * len(candidates)))]
        policy, edit = self._teacher_policy(child)
        prob = 1 / len(candidates)
        return SpatialVisit(group["source"], -1 - child, self.condition(row), self._weak_positive_offset + index,
                            FAMILIES[row["family"]], tuple(-1 - item for item in candidates), source_override=policy,
                            edit_override=edit, realized_stratum="teacher_positive", child_probability=prob,
                            child_base_probability=prob)


def load_joint_bank(path, r9_bank=None):
    """Open authored evidence. The R9 bank can be relocated with its unchanged capture."""
    if r9_bank is None:
        physical = json.loads((Path(path) / "physical_join.json").read_text())
        r9_bank = Path(physical["frozen_source_capture"]).parent / "bank"
    r9_bank = Path(r9_bank)
    if not (r9_bank / "scales.json").is_file():
        r9_bank = r9_bank / "bank"
    return JointBank(path, r9_bank)


class JointSampler:
    """Draw exactly one source vote, keeping the eight physical answers identical across arms."""

    def __init__(self, bank, seed):
        self.bank, self.seed = bank, int(seed)
        self.visits = np.zeros(len(bank.sources), dtype=np.int64)
        self.exposure = np.zeros(len(bank.edits), dtype=np.int64)
        self.teacher_exposure = np.zeros(len(bank.teacher_records), dtype=np.int64)
        self.comparison_exposure = np.zeros(len(bank.edits), dtype=np.int64)
        self.audit = Counter()
        self._legacy_monitor = SpatialSampler(bank.legacy, seed)
        self._owner_ids = tuple(owner(source) for source in bank.sources)
        self._lattice_pools = lru_cache(maxsize=len(bank.sources) * len(DRAW_STRATA))(self._build_lattice_pools)
        self._weak_pools = lru_cache(maxsize=2 * len(bank.sources))(self._build_weak_pools)

    def _build_lattice_pools(self, source, stratum):
        pool = self.bank.positive_by_source[source]
        rows = self.bank.positive[pool]
        if stratum == "repeated":
            possible = (rows["answers"] & (rows["answers"] - np.uint64(1))) != 0
        else:
            families = {"simple": (10, 11), "contrast": (0, 1, 8, 9), "joint_guard": tuple(JUNCTIONS)}[stratum]
            possible = np.isin(rows["family"], families)
        choices = rows[possible]
        return {(int(family), int(request)): pool[possible][(choices["family"] == family) & (choices["request"] == request)]
                for family in sorted(set(choices["family"])) for request in range(2)
                if np.any((choices["family"] == family) & (choices["request"] == request))}

    def _physical(self, source, requested, rng):
        bank = self.bank
        for actual in (requested, *FALLBACK[requested]):
            legacy = bank.legacy_groups.get((source, actual), ())
            extra = bank.feedback_by_source[source] if actual == "reconditioning" else self._lattice_pools(source, actual)
            if not len(extra) and not legacy:
                continue
            origin_prob = .5 if len(extra) and legacy else 1.
            if actual != requested:
                self.audit[f"fallback:{requested}->{actual}"] += 1
            if len(extra) and (not legacy or rng.random() < .5):
                if actual == "reconditioning":
                    index = int(rng.choice(extra))
                    result, probs = bank.feedback_visit(index, requested, rng)
                    return result, (origin_prob / len(extra), *probs)
                families = sorted({family for family, _ in extra})
                family = int(rng.choice(families))
                signs = [key for key in range(2) if (family, key) in extra]
                sign = int(rng.choice(signs))
                options = extra[family, sign]
                index = int(rng.choice(options))
                result, probs = bank.lattice_visit(index, requested, actual, rng)
                return result, (origin_prob / (len(families) * len(signs) * len(options)), *probs)
            index = int(rng.choice(legacy))
            result, probs = bank.legacy_visit(index, requested, actual, rng)
            return result, (origin_prob / len(legacy), *probs)
        raise ValueError(f"Source has no physically compatible supervised answer: {bank.sources[source]['source_id']}")

    def _ordering(self, source, visit, rng, *, diagnostic=False):
        indices = self.bank.ordered_by_source[source]
        if not len(indices):
            return None, 0.
        rows = self.bank.ordered[indices]
        if diagnostic:
            primary = (rows["band"] == LATTICE_BAND) & np.isin(rows["family"], (2, 4, 6))
            if primary.any():
                indices, rows = indices[primary], rows[primary]
        kinds = np.unique(rows["strict"])
        category = rng.choice(kinds)
        families = np.unique(rows["family"][rows["strict"] == category])
        family = rng.choice(families)
        bands = np.unique(rows["band"][(rows["strict"] == category) & (rows["family"] == family)])
        band = bands[visit % len(bands)]
        candidates = indices[(rows["strict"] == category) & (rows["family"] == family) & (rows["band"] == band)]
        index = int(rng.choice(candidates))
        return self.bank.comparison(index, flipped=bool((visit + source) % 2)), 1 / (
            len(kinds) * len(families) * len(candidates))

    def _build_weak_pools(self, source, order):
        rows = self.bank.weak_ordered if order else self.bank.weak_positive
        pool = self.bank.weak_ordered_by_source[source] if order else self.bank.weak_positive_by_source[source]
        # Each family uses one fixed support type and quantity composition.
        # Compare uncertainty policies on that type, allowing the window IDs to differ.
        columns = ("family", "group", "band") if order else ("family", "group", "band", "request")
        indices = defaultdict(list)
        for index in pool:
            key = tuple(int(rows[index][column]) for column in columns)
            indices[key].append(int(index))
        result = {}
        for key, nominal in indices.items():
            safe = [index for index in nominal if rows["guarded"][index]]
            if safe:
                result[key] = (safe, nominal)
        return result

    def _weak(self, source, visit, rng, mode, fallback):
        if mode == "physical":
            return fallback
        bank = self.bank
        order = bool((source + visit) % 2)
        rows = bank.weak_ordered if order else bank.weak_positive
        pools = self._weak_pools(source, order)
        if not pools:
            self.audit[f"teacher_fallback:{'order' if order else 'positive'}"] += 1
            return fallback
        families = sorted({key[0] for key in pools})
        family = int(rng.choice(families))
        groups = sorted({key[1] for key in pools if key[0] == family})
        group = int(rng.choice(groups))
        strata = sorted(key for key in pools if key[:2] == (family, group))
        key = strata[int(rng.integers(len(strata)))]
        guarded, nominal = pools[key]
        coin, child_coin = rng.random(2)
        safe = guarded[min(len(guarded) - 1, int(coin * len(guarded)))]
        raw = nominal[min(len(nominal) - 1, int(coin * len(nominal)))]
        pool_size = len(guarded if mode == "guarded" else nominal)
        probability = 1 / (len(families) * len(groups) * len(strata) * pool_size)
        same_support = rows[safe]["pair"] == rows[raw]["pair"]
        if order:
            same_label = all(rows[safe][name] == rows[raw][name] for name in ("first", "second"))
            chosen = safe if mode == "guarded" else raw
            result = bank.comparison(chosen, teacher=True, flipped=bool((source + visit // 2) % 2))
            origin = "teacher_order"
        else:
            guarded_draw = bank.teacher_positive(safe, "guarded", child_coin)
            nominal_draw = bank.teacher_positive(raw, "nominal", child_coin)
            same_label = guarded_draw.edit_index == nominal_draw.edit_index
            result = guarded_draw if mode == "guarded" else nominal_draw
            probability *= result.child_probability
            origin = "teacher_compatible"
        self.audit["teacher_coincident_choices"] += int(same_support and same_label)
        self.audit["teacher_changed_support"] += int(not same_support)
        self.audit["teacher_changed_label"] += int(not same_label)
        self.audit[f"{origin}:changed_label"] += int(not same_label)
        return result, origin, probability

    def draw(self, source_indices, mode="physical"):
        if mode not in {"physical", "nominal", "guarded"}:
            raise ValueError(f"Unknown auxiliary label policy {mode}")
        if mode != "physical" and not (self.bank.path / "weak_summary.json").is_file():
            raise ValueError("Guarded and nominal training require completed matched teacher-label compilation")
        result = []
        for raw_index in source_indices:
            source = int(raw_index)
            visit = int(self.visits[source])
            rng = np.random.default_rng([SEED, self.seed, source, visit, 31])
            picked = [self._physical(source, strata, rng) for strata in DRAW_STRATA]
            physical, probabilities = zip(*picked, strict=True)
            compared, comparison_prob = self._ordering(source, visit, rng)
            extra, extra_prob = self._physical(source, DRAW_STRATA[(source + visit) % len(DRAW_STRATA)], rng)
            auxiliary, origin, auxiliary_prob = self._weak(source, visit, rng, mode,
                                                           (extra, "physical", float(np.prod(extra_prob))))
            self.visits[source] += 1
            self.audit["source_visits"] += 1
            self.audit[f"auxiliary:{origin}"] += 1
            self.audit["physical_repeat_draws"] += len(physical) - len({row.edit_index for row in physical})
            for row in physical:
                self.exposure[row.edit_index] += 1
                self.audit[f"drawn:{row.realized_stratum}"] += 1
            if compared is not None:
                self.audit[f"comparison:{compared.category}"] += 1
                for row in (compared.first, compared.second):
                    self.comparison_exposure[row.edit_index] += 1
            if origin == "teacher_order":
                self.teacher_exposure[-1 - auxiliary.first.edit_index] += 1
                self.teacher_exposure[-1 - auxiliary.second.edit_index] += 1
            if origin == "teacher_compatible":
                self.teacher_exposure[-1 - auxiliary.edit_index] += 1
            result.append(JointSourceVisit(source, physical, compared, auxiliary, origin, probabilities,
                                           comparison_prob, auxiliary_prob))
        return tuple(result)

    def monitor(self, split, source_indices=None):
        if split not in self.bank.monitors:
            raise ValueError(f"Unknown exposed monitor {split}")
        chosen = set(self.bank.monitor_indices if source_indices is None else source_indices)
        draws = defaultdict(list)
        for visit in self._legacy_monitor.monitor(split):
            if visit.source_index in chosen:
                draws[visit.source_index].append(visit)
        if set(draws) != chosen:
            raise ValueError("Requested diagnostic source is outside the exact 35-source monitor")
        result = []
        for source in sorted(draws):
            items = tuple(draws[source])
            rng = np.random.default_rng([SEED, source, 43])
            order, probability = self._ordering(source, 0, rng, diagnostic=True) if split == "familiar" else (None, 0.)
            probs = tuple((1., 1., item.child_probability) for item in items)
            result.append(JointSourceVisit(source, items, order, items[0], "physical", probs, probability,
                                           items[0].child_probability))
        return tuple(result)

    def exposure_summary(self):
        active = np.flatnonzero(self.exposure)
        seen = set()
        for edge in active:
            seen.add(self._owner_ids[self.bank.child[edge]])
        return dict(self.audit, physical_unique_directed_edges=len(active), physical_unique_target_geometries=len(seen),
                    teacher_unique_children=int(np.count_nonzero(self.teacher_exposure)),
                    physical_order_unique_directed_edges=int(np.count_nonzero(self.comparison_exposure)))

    def state_dict(self):
        return dict(seed=self.seed, visits=self.visits.tolist(), exposure=self.exposure.tolist(),
                    teacher_exposure=self.teacher_exposure.tolist(), comparison_exposure=self.comparison_exposure.tolist(),
                    audit=dict(self.audit))

    def load_state_dict(self, saved):
        if saved["seed"] != self.seed:
            raise ValueError("Sampler seed changed on resume")
        for name in ("visits", "exposure", "teacher_exposure", "comparison_exposure"):
            target = getattr(self, name)
            values = np.asarray(saved[name], dtype=np.int64)
            if target.shape != values.shape or (values < 0).any():
                raise ValueError(f"Sampler inventory or exposure changed on resume: {name}")
            target[:] = values
        self.audit = Counter(saved["audit"])
