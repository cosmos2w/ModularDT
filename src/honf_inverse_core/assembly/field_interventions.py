"""Sample bounded pairs of structural interventions from declared case coordinates."""

from collections import Counter
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .joint_coordinates import tangent


@dataclass(frozen=True, slots=True)
class EditGroup:
    axes: tuple[int, ...]
    radii: tuple[tuple[float, float], ...]
    min_owners: int = 1
    max_owners: int | None = None
    norm: str = "maximum"
    realized_norm: Callable | None = None


@dataclass(frozen=True, slots=True)
class InterventionFamily:
    name: str
    groups: tuple[EditGroup, ...]
    laws: tuple[str, ...] = ("bounded",)


@dataclass(frozen=True, slots=True)
class InterventionSpace:
    values: np.ndarray
    free: np.ndarray
    scales: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    realize: Callable
    identity: Callable
    distance: Callable
    equalities: tuple = ()
    conserved_equalities: tuple = ()

    def __post_init__(self):
        values = np.asarray(self.values, dtype=float)
        free = np.asarray(self.free, dtype=bool)
        if values.ndim != 2 or free.shape != values.shape or not values.size:
            raise ValueError("Interventions require aligned nonempty owner and axis records")
        for name in ("scales", "lower", "upper"):
            object.__setattr__(self, name, np.broadcast_to(np.asarray(getattr(self, name), float), values.shape))
        if (not np.isfinite(values).all() or not np.isfinite(self.scales).all() or np.any(self.scales <= 0)
                or not np.all((self.lower <= values) & (values <= self.upper))):
            raise ValueError("Interventions require a finite source within the declared physical bounds")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "free", free)


@dataclass(frozen=True, slots=True)
class InterventionSlot:
    slot: int
    family: str
    law: str
    regime: int
    sign: int
    values: np.ndarray | None
    identity: str | None
    nominal: np.ndarray | None
    static_attempts: int
    repaired: bool
    rejections: dict
    read_strategy: str = "balanced"
    selection: str | None = None


def _norm(values, mode):
    if mode == "maximum":
        return float(np.linalg.norm(values, axis=1).max(initial=0.))
    if mode == "rms":
        return float(np.linalg.norm(values) / np.sqrt(len(values)))
    raise ValueError(f"Unsupported edit-group norm {mode}")


def _draw(space, family, law, regime, rng, *, witness=None, reverse=False, disjoint=False):
    before = space.values
    draw = np.zeros_like(before)
    active = np.zeros_like(before, dtype=bool)
    bases = []
    selected_rows = np.flatnonzero(np.any(np.abs(witness) > 1e-9, axis=1)) if witness is not None else ()
    for group in family.groups:
        axes = list(group.axes)
        eligible = np.flatnonzero(space.free[:, axes].any(1))
        if disjoint:
            new_owners = np.setdiff1d(eligible, selected_rows)
            if len(new_owners) >= group.min_owners:
                eligible = new_owners
        if len(eligible) < group.min_owners:
            return None, "rank_or_locks"
        ceiling = min(len(eligible), group.max_owners or len(eligible))
        count = int(rng.integers(group.min_owners, ceiling + 1))
        indices = np.ix_(rng.choice(eligible, count, replace=False), axes)
        active[indices] = space.free[indices]
        drawn = rng.normal(size=(count, len(axes)))
        if group.norm == "rms" and count > 1:
            drawn += rng.normal(size=(1, len(axes)))
        if witness is not None and not disjoint:
            prior = witness[indices]
            amplitude = float(np.max(np.abs(prior), initial=0.))
            if amplitude:
                drawn = .55 * prior / amplitude + .45 * drawn
        draw[indices] = drawn
        low, high = group.radii[regime % len(group.radii)]
        bases.append((group, low, rng.uniform(low, high) if low < high else high))
    equalities = (*space.equalities, *space.conserved_equalities) if law == "conserved" else space.equalities
    projector = tangent(active, space.scales, equalities)
    if reverse and witness is not None:
        active = (np.abs(witness) > 1e-9) & space.free
        projector = tangent(active, space.scales, equalities)
        draw = -witness
    draw = (projector @ draw.ravel()).reshape(before.shape)
    for group, _, radius in bases:
        values = draw[:, group.axes]
        current = _norm(values, group.norm)
        if current <= 1e-12:
            return None, "rank_or_locks"
        draw[:, group.axes] *= radius / current
    draw = (projector @ draw.ravel()).reshape(before.shape)
    return (draw, active, bases), None


def _ray_bound(space, direction):
    native = direction * space.scales
    room = np.where(native > 0, space.upper - space.values, space.values - space.lower)
    ratios = np.divide(room, np.abs(native), out=np.full_like(native, np.inf), where=np.abs(native) > 1e-12)
    return min(1., float(ratios.min()))


def _realize(space, direction, active, bases, law, common, seen):
    scale = common
    if any(scale * _norm(direction[:, group.axes], group.norm) + 1e-10 < floor for group, floor, _ in bases):
        scale = _ray_bound(space, direction)
    trial = space.values + scale * direction * space.scales
    realized, repaired, reason = space.realize(trial, active, law)
    if realized is None:
        return None, reason or "invalid_geometry"
    realized = np.asarray(realized, float)
    if realized.shape != space.values.shape or not np.isfinite(realized).all():
        raise ValueError("Realization changed the owner count or returned nonfinite coordinates")
    if np.any(realized[~space.free] != space.values[~space.free]):
        raise ValueError("Realization moved a locked coordinate")
    delta = (realized - space.values) / space.scales
    for group, floor, _ in bases:
        magnitude = (group.realized_norm(space.values, realized) if group.realized_norm is not None
                     else _norm(delta[:, group.axes], group.norm))
        touched = np.count_nonzero(np.linalg.norm(delta[:, group.axes], axis=1) > 1e-9)
        if (magnitude + 1e-9 < floor or magnitude > max(radius[1] for radius in group.radii) + 1e-9
                or touched < group.min_owners):
            return None, "executed_size_or_owner_count"
    distance = space.distance(space.values, realized)
    if distance <= 1e-8:
        return None, "collapsed"
    identity = space.identity(realized)
    if identity in seen:
        return None, "duplicate_physical_input"
    return (realized, identity, direction, repaired), None


def balanced_interventions(space, families, key, *, first_slot=0, count=32, excluded=(), attempts=8):
    """Interleave families and sizes, and try both signs on the same randomly drawn ray."""
    families = tuple(families)
    if not families:
        return ()
    if first_slot % 2 or count % 2 or not 1 <= attempts <= 8:
        raise ValueError("Balanced interventions use whole signed pairs and at most eight static attempts")
    seen = set(excluded) | {space.identity(space.values)}
    result = []
    for slot in range(first_slot, first_slot + count, 2):
        pair = slot // 2
        family = families[pair % len(families)]
        direction_index = pair // len(families)
        regime = direction_index % max(len(group.radii) for group in family.groups)
        # Changing the law every second repeat covers both magnitudes under either law.
        law = family.laws[(direction_index // 2 + direction_index) % len(family.laws)]
        choices = [None, None]
        failures = [Counter(), Counter()]
        attempted = [0, 0]
        for trial in range(attempts):
            rng = np.random.default_rng([*key, 0, pair, trial])
            draw, reason = _draw(space, family, law, regime, rng)
            for index in range(2):
                attempted[index] += 1
            if draw is None:
                for failure in failures:
                    failure[reason] += 1
                continue
            direction, active, bases = draw
            common = min(_ray_bound(space, direction), _ray_bound(space, -direction))
            variants = []
            for index, sign in enumerate((-1, 1)):
                value, reason = _realize(space, sign * direction, active, bases, law, common, seen)
                variants.append(value)
                if reason is not None:
                    failures[index][reason] += 1
                elif choices[index] is None:
                    choices[index] = value
            if all(value is not None for value in variants) and variants[0][1] != variants[1][1]:
                choices = variants
                break
        for index, (sign, value) in enumerate(zip((-1, 1), choices, strict=True)):
            if value is not None and value[1] in seen:
                failures[index]["duplicate_selected"] += 1
                value = None
            realized, identity, nominal, repair = value if value is not None else (None, None, None, False)
            if identity is not None:
                seen.add(identity)
            result.append(InterventionSlot(slot + index, family.name, law, regime, sign, realized, identity, nominal,
                                           attempted[index], repair, dict(failures[index])))
    return tuple(result)


def targeted_intervention(space, families, key, slot, preceding, components, *, spatial_components=(), excluded=(),
                          attempts=8):
    """Use only earlier same-source field summaries to choose one next legal read."""
    if not 1 <= attempts <= 8 or len(preceding) != len(components):
        raise ValueError("Targeted intervention variants must share aligned prior observations")
    if not families:
        raise ValueError("Targeted interventions require at least one legal action family")
    rng = np.random.default_rng([*key, 1, slot])
    strategy = ("missing_opposite", "contrasting_pattern", "different_mechanism", "sparse_size")[(slot - 48) // 4 % 4]
    observed = np.asarray(components, float)
    family_by_name = {family.name: family for family in families}
    eligible = np.flatnonzero([item.values is not None and item.family in family_by_name for item in preceding])
    order = rng.permutation(eligible)
    witness = None
    if len(order) and observed.ndim == 2 and observed.shape[1] > 0:
        effect_counts = np.sum(observed[eligible] > 0.25, axis=0), np.sum(observed[eligible] < -0.25, axis=0)
        if strategy in {"missing_opposite", "contrasting_pattern"}:
            scores = np.minimum(*effect_counts).astype(float)
            scores += .01 * np.maximum(*effect_counts)
            scores[np.maximum(*effect_counts) == 0] = np.inf
            if strategy == "contrasting_pattern":
                available = np.zeros(observed.shape[1], bool)
                available[list(spatial_components)] = True
                scores[~available] = np.inf
            choices = rng.permutation(observed.shape[1])
            component = choices[np.argmin(scores[choices])]
            if np.isfinite(scores[component]):
                sign = 1 if effect_counts[0][component] >= effect_counts[1][component] else -1
                candidates = [int(index) for index in order if sign * observed[index, component] > .25]
                if candidates:
                    witness = preceding[max(candidates, key=lambda index: preceding[index].slot)]
        elif strategy == "different_mechanism":
            counts = np.sum(np.abs(observed[eligible]) > .25, axis=0)
            choices = [idx for idx in rng.permutation(observed.shape[1]) if counts[idx]]
            if choices:
                component = min(choices, key=lambda idx: counts[idx])
                witness = preceding[max((idx for idx in order if abs(observed[idx, component]) > .25),
                                        key=lambda idx: preceding[idx].slot)]
    if witness is None:
        family = min((families[i] for i in rng.permutation(len(families))),
                     key=lambda item: sum(previous.family == item.name and previous.regime == 1
                                          for previous in preceding))
        regime = max(len(group.radii) for group in family.groups) - 1 if strategy == "sparse_size" else int(rng.integers(2))
        law = "conserved" if strategy == "sparse_size" and "conserved" in family.laws else family.laws[slot % len(family.laws)]
        motion = None
    else:
        family, regime, law = family_by_name[witness.family], witness.regime, witness.law
        motion = (witness.values - space.values) / space.scales
    seen = set(excluded) | {space.identity(space.values)} | {item.identity for item in preceding}
    previous_values = tuple(item.values for item in preceding if item.values is not None)
    options = []
    failures = Counter()
    for attempt in range(attempts):
        reverse = strategy == "missing_opposite" and attempt == 0 and motion is not None
        draw, reason = _draw(space, family, law, regime, rng, witness=motion, reverse=reverse,
                             disjoint=strategy == "different_mechanism")
        if draw is not None:
            direction, active, bases = draw
            sign = 1 if reverse else int(rng.choice((-1, 1)))
            value, reason = _realize(space, sign * direction, active, bases, law, _ray_bound(space, sign * direction), seen)
            if value is not None:
                if reverse:
                    return InterventionSlot(slot, family.name, law, regime, sign, *value[:3], attempt + 1,
                                            value[3], dict(failures), "targeted", strategy)
                distance = min((space.distance(other, value[0]) for other in previous_values), default=0.)
                similarity = 0.
                if strategy == "different_mechanism" and motion is not None:
                    change = (value[0] - space.values) / space.scales
                    similarity = -float(np.linalg.norm(np.linalg.norm(change, axis=0) - np.linalg.norm(motion, axis=0)))
                options.append(((similarity, distance), sign, value))
        if reason is not None:
            failures[reason] += 1
    if not options:
        return InterventionSlot(slot, family.name, law, regime, 0, None, None, None, attempts, False, dict(failures),
                                "targeted", strategy)
    _, sign, value = max(options, key=lambda item: item[0])
    return InterventionSlot(slot, family.name, law, regime, sign, *value[:3], attempts, value[3], dict(failures),
                            "targeted", strategy)
