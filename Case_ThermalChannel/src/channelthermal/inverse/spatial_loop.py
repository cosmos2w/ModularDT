"""Bounded feedback using frozen, paid observations and a protected incumbent."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import condition_values, passes, row_levels
from .inventory_encoding import SourceSnapshot
from .inventory_solver import physical_identity
from .spatial_feedback import allocate, observed_tiles, tile_keys, update_effort
from .spatial_goals import assess, issue_step, rank
from .spatial_service import next_source

REPEAT = "Repeat_Initial_Request"
NO_HINT = "Refresh_Residual_Only"
FIXED_HINT = "Keep_Initial_Preference"
REVISE = "Revise_Spatial_Preference"
STRATEGIES = (REPEAT, NO_HINT, FIXED_HINT, REVISE)


@dataclass
class State:
    snapshot: SourceSnapshot
    score: dict
    slot: int
    history: dict

    @property
    def fields(self):
        return self.snapshot.observation.field.fields

    @property
    def key(self):
        return rank(self.score, self.slot)


def _fixed_preference(step, initial, hint, factor, std, current):
    if not factor or not hint["amplitude"]:
        return step, dict(amplitude=0.)
    values = {(site, c): value * factor for (c, sites), value in
              zip(tile_keys(initial), hint["standardized"], strict=True) for site in sites}
    rows = []
    for row in step.rows:
        terms = tuple(replace(t, preference=tuple(float(values[t.site, c] * std[c]) for c in t.factors))
                      for t in row.terms)
        rows.append(replace(row, terms=terms, hint_strength=float(hint["amplitude"] * factor)))
    # This diagnostic uses the new frozen field, without optimizing the retained direction.
    proposal = np.array(current, dtype=np.float64, copy=True)
    for (site, c), change in values.items():
        proposal[site, c] += change * std[c]
    nominal = [(row_levels(r, proposal) - row_levels(r, current)) / r.scale for r in rows]
    return replace(step, rows=tuple(rows)), dict(
        amplitude=float(hint["amplitude"] * factor),
        standardized=(np.asarray(hint["standardized"]) * factor).tolist(),
        nominal=np.asarray(nominal).tolist(),
    )


def _identity(source):
    return (physical_identity(source["members"], source["reynolds"]), tuple(source["member_ids"]))


class Episode:
    """Keep the best edited return separate from the source and the exploration parent."""

    def __init__(self, snapshot, goal, strategy, std, errors, factor_errors, *, keep_inventory=False,
                 enable_preference=True):
        if strategy not in STRATEGIES:
            raise ValueError("Unknown spatial feedback strategy")
        self.goal, self.strategy = goal, strategy
        self.std, self.errors, self.factor_errors = map(np.asarray, (std, errors, factor_errors))
        self.keep_inventory = keep_inventory
        self.enable_preference = enable_preference
        self.root = snapshot
        self.initial = self.parent = self.incumbent = State(snapshot, self.score(snapshot), -1, {})
        if not self.initial.score["available"]:
            raise ValueError("The source does not support the requested goal")
        self.explored = False
        self.best = None
        self.visited = {_identity(snapshot.source)[0]}
        self.alpha = 1.
        self.rounds = []
        self.cache = {_identity(snapshot.source): snapshot.observation}

    def score(self, snapshot):
        before, after = self.root.observation.field, snapshot.observation.field
        return assess(self.goal, before.fields, after.fields, before.members, after.members,
                      initial_valid=before.valid, valid=after.valid, errors=self.errors)

    def issue(self, generator, seed):
        if len(self.rounds) >= 4:
            raise ValueError("Eight proposal slots already consumed")
        start = perf_counter()
        step = issue_step(self.goal, self.initial.fields, self.parent.fields, self.alpha)
        if self.strategy == NO_HINT or not self.enable_preference:
            hint = dict(amplitude=0.)
        elif self.strategy == FIXED_HINT and self.rounds:
            active = ~np.asarray(self.initial.score["guards"]) & (np.asarray(self.initial.score["deficits"]) > 0)
            remaining = np.any(np.asarray(self.parent.score["deficits"])[active] > 0)
            factor = min(2., self.parent.score["worst"] / self.initial.score["worst"]) if remaining else 0.
            step, hint = _fixed_preference(step, self.first_step, self.first_hint, factor, self.std,
                                           self.parent.fields)
        else:
            step, hint = allocate(step, self.parent.fields, self.std, history=self.parent.history)
        if not self.rounds:
            self.first_step, self.first_hint = step, hint
        self.step, self.hint = step, hint
        elapsed = perf_counter() - start
        batch = generator.draw(self.parent.snapshot, step, seed=seed, count=2, trace=True,
                               keep_inventory=self.keep_inventory, slot_offset=2 * len(self.rounds))
        batch.update(alpha=float(self.alpha), parent=self.parent.slot, incumbent=self.incumbent.slot,
                     allocation=hint, allocation_seconds=elapsed)
        batch["condition"] = [dict(
            terms=[(t.site, t.factors, t.weight, t.reference, t.preference) for t in row.terms],
            required_sites=row.required_sites, required_factors=row.required_factors,
        ) for row in step.rows]
        batch["required_sites"] = step.required_sites
        self.cache_parent = self.parent
        self.pending = batch
        needed = []
        for draw in batch["draws"]:
            if not draw["legal"]:
                continue
            source = next_source(self.parent.snapshot.source, draw, draw["physical_id"])
            key = _identity(source)
            if key[0] != draw["physical_id"]:
                raise ValueError("Decoded physical identity changed before observation")
            draw["read"] = "cached" if key in self.cache else "paid"
            if key not in self.cache:
                self.cache[key] = None
                needed.append(source)
        return needed

    def advance(self, observations):
        """Resolve one pair of proposals. A temporary parent never replaces the saved best."""
        available = [key for key, obs in self.cache.items() if obs is None]
        for key, observation in zip(available, observations, strict=True):
            self.cache[key] = observation
        batch = self.pending
        old = self.incumbent
        returning = self.parent is not self.incumbent
        candidates = []
        for draw in batch["draws"]:
            if draw["legal"]:
                source = next_source(self.parent.snapshot.source, draw, draw["physical_id"])
                snapshot = SourceSnapshot(source, self.cache[_identity(source)])
                score = self.score(snapshot)
                draw["prediction"] = score
                predicted = condition_values(self.step, snapshot.observation.field.fields,
                                             snapshot.observation.field.valid, initial=self.parent.fields,
                                             initial_valid=self.parent.snapshot.observation.field.valid)
                draw["predicted_step"] = predicted.tolist() if np.isfinite(predicted).all() else None
                draw["predicted_step_pass"] = bool(passes(self.step, predicted))
                fresh = draw["physical_id"] not in self.visited
                self.visited.add(draw["physical_id"])
                if score["available"] and draw["physical_id"] != _identity(self.root.source)[0]:
                    state = State(snapshot, score, draw["index"], {})
                    if self.best is None or state.key < self.best.key:
                        self.best = state
                    if fresh and draw["kind"] != "hold":
                        candidates.append(state)
            draw["return_slot"] = None if self.best is None else self.best.slot
        best = min(candidates, key=lambda state: state.key, default=None)
        improve = best is not None and best.key < old.key
        guard_loss = False
        if self.strategy == REPEAT:
            action = "repeat"
        else:
            if improve:
                self.parent = self.incumbent = best
                action = "improvement_after_excursion" if returning else "improvement"
            elif returning:
                self.parent = old
                action = "restore"
            elif (not self.explored and len(self.rounds) < 3 and best is not None
                  and best.score["worst"] <= old.score["worst"] + 1.):
                self.explored = True
                self.parent = best
                action = "excursion"
            else:
                action = "stationary"
            if self.parent is best:
                previous = self.cache_parent
                actual = observed_tiles(self.step, previous.fields, best.fields, self.std)
                batch["observed_tiles"] = actual.tolist()
                if (self.enable_preference and self.strategy != NO_HINT
                        and set(previous.snapshot.source["member_ids"]) == set(best.snapshot.source["member_ids"])):
                    errors = [self.factor_errors[c] for c, _ in tile_keys(self.step)]
                    best.history = update_effort(self.step, self.hint, actual, errors, previous.history)
                guard_loss = bool(np.any((np.array(previous.score["margins"]) - best.score["margins"]
                                          > self.errors) & np.array(best.score["guards"])))
            if not improve or guard_loss:
                self.alpha = max(.125, self.alpha / 2)
            elif old.score["worst"] - best.score["worst"] > self.errors[np.argmax(old.score["deficits"])]:
                self.alpha = min(1., 1.5 * self.alpha)
        batch.update(action=action, next_parent=self.parent.slot, guard_regression=guard_loss,
                     next_incumbent=self.incumbent.slot, next_alpha=self.alpha)
        self.rounds.append(batch)
        self.pending = None


def run_episodes(episodes, generator, reader, seeds, batch_size=16, *, round_in_seed=True):
    """Batch independent episodes without sharing attempts, histories or candidate rankings."""
    for iteration in range(4):
        pending, counts = [], []
        for episode, seed in zip(episodes, seeds, strict=True):
            needed = episode.issue(generator, [*seed, iteration] if round_in_seed else seed)
            pending.extend(needed)
            counts.append(len(needed))
        observations = []
        started = perf_counter()
        for i in range(0, len(pending), batch_size):
            batch = pending[i:i + batch_size]
            observations.extend(reader.read(*[[s[key] for s in batch]
                                              for key in ("capture_id", "members", "reynolds", "member_ids")]))
        seconds_per_read = (perf_counter() - started) / len(pending) if pending else 0.
        start = 0
        for episode, count in zip(episodes, counts, strict=True):
            episode.pending.setdefault("timing_seconds", {})["paid_reader_share"] = count * seconds_per_read
            episode.advance(observations[start:start + count])
            start += count
