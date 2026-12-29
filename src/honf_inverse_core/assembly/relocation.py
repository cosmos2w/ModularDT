"""Paired, guarded relocation of at most two members in physical diameters.

A case observer owns physical admissibility and finite measurements. The
planner only sees those measurements and the applied root donor paths.
"""
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

from .finite_probes import relocation_groups, relocation_masses
from .finite_search import Assessment, _anchors, _fit, _radius, _step


@dataclass(frozen=True)
class RelocationRequest:
    """One gain and lower or two-sided guards in units of target or allowance.

    Each row maps raw field measurements to a signed normalized change.
    The first row is the goal. The remaining rows protect the lower bound
    of -1 and optionally the upper bound of +1.
    """
    operator: np.ndarray
    two_sided: tuple[bool, ...]
    target: float

    def __post_init__(self):
        matrix = np.asarray(self.operator, float)
        if (matrix.ndim != 2 or matrix.shape[0] != len(self.two_sided) + 1
                or not self.two_sided or not np.isfinite(matrix).all()
                or (abs(matrix).sum(axis=1) == 0).any() or not 0 < self.target < np.inf):
            raise ValueError("Expected one finite goal and aligned guard rows")
        object.__setattr__(self, "operator", matrix)

    def assess(self, root, current):
        values = self.operator @ (np.asarray(current, float) - root)
        bounds = [[1., np.inf]] + [[-1., 1. if both else np.inf] for both in self.two_sided]
        return Assessment(values, bounds, np.arange(len(values)) != 0)

    def with_target(self, target):
        """Change the requested gain in physical units, keeping all guard limits."""
        if not 0 < target < np.inf:
            raise ValueError("Expected a finite positive target")
        matrix = self.operator.copy()
        matrix[0] *= self.target / target
        return RelocationRequest(matrix, self.two_sided, target)

    def residuals(self, changes):
        """Return nonnegative deficits in target and guard units, in row order.

        Input has measurements on its last axis and is relative to the hold.
        A norm of these deficits grades a near miss. Only zero passes all rows.
        """
        changes = np.asarray(changes, dtype=float)
        if (not changes.ndim or changes.shape[-1] != self.operator.shape[1]
                or not np.isfinite(changes).all()):
            raise ValueError("Expected a finite change per measurement")
        projected = changes @ self.operator.T
        guards = projected[..., 1:]
        excess = np.where(self.two_sided, abs(guards), -guards) - 1.
        return np.maximum(0., np.concatenate((1. - projected[..., :1], excess), axis=-1))

    def urgency(self, assessment):
        values = assessment.values
        urgency = np.maximum(0., -values)
        urgency[0] = 1. - values[0] if values[0] < 1. else 1.
        urgency[1:] = np.where(self.two_sided, abs(values[1:]), urgency[1:])
        weights = abs(self.operator)
        return urgency @ (weights / weights.sum(axis=1, keepdims=True))


def matched_separation(xy, first, second, interchangeable=()):
    """Match only explicitly interchangeable IDs and measure the largest shift."""
    xy = np.asarray(xy, float)
    left, right = xy + first, xy + second
    order = np.arange(len(xy))
    for group in interchangeable:
        indices = np.asarray(group, int)
        costs = np.linalg.norm(left[indices, None] - right[indices], axis=2)
        rows, columns = linear_sum_assignment(costs)
        order[indices[rows]] = indices[columns]
    moved = lambda x: np.linalg.norm(x, axis=1) >= .1
    return (float(np.linalg.norm(left - right[order], axis=1).max()),
            bool(np.any(moved(first) != moved(np.asarray(second)[order]))))


def delivery(bank, distance):
    """Select from the observed prefix. A hold always occupies index zero."""
    pool = [i for i, row in enumerate(bank) if row.get("utility", 0.) > 0.]
    if not pool:
        return 0, None
    first = max(pool, key=lambda i: (bank[i]["utility"], bank[i]["margin"],
                                     -np.linalg.norm(bank[i]["layout"]), -i))
    close = [i for i in pool if i != first and bank[i]["utility"] >= .8 * bank[first]["utility"]]
    other = max(close, key=lambda i: distance(bank[first]["layout"], bank[i]["layout"]), default=None)
    return first, other


def _axis(shape, group, axis, opposed):
    direction = np.zeros(shape)
    direction[list(group), axis] = 1.
    if opposed:
        direction[group[-1], axis] = -1.
    return direction


def _direction(shape, group, model, here):
    choices = [_axis(shape, group, axis, opposed)
               for opposed in range(len(group)) for axis in (1, 0)]
    if model is None:
        return choices[0]

    def quality(direction):
        delta = .5 * direction.ravel() @ model[1]
        outcomes = [here.shifted(sign * delta).metrics() for sign in (-1, 1)]
        return max((r["utility"], r["margin"], r["signed"]) for r in outcomes)

    return max(choices, key=quality)


def _adjustment(bank, origin, group, radius):
    """Fit on all realized differences, then restrict the step to this group."""
    anchor = bank[origin]
    width = anchor["motion"].size
    model = _fit(bank, origin, SimpleNamespace(projector=np.eye(width)))
    if model is None:
        return None, None, "empty"
    active = np.zeros((width // 2, 2), bool)
    active[list(group)] = True
    projector = np.eye(width)[:, active.ravel()]
    local = projector.T @ model[0]
    basis, singular, _ = np.linalg.svd(local, full_matrices=False)
    basis = projector @ basis[:, singular > 1.e-8]
    chart = SimpleNamespace(lower=-np.ones(width), upper=np.ones(width), linear=None)
    step, info = _step(chart, (basis, model[1], model[2]), anchor, radius)
    if step is not None:
        # Intersect the ray with each unit disk measured from the initial site.
        for offset, move in zip(anchor["layout"], step.reshape(-1, 2), strict=True):
            if np.linalg.norm(offset + move) > 1.:
                dot = offset @ move
                square = move @ move
                scale = (np.sqrt(dot**2 + square * max(0., 1. - offset @ offset)) - dot) / square
                step = step * np.clip(scale, 0., 1.)
    return step, model, info["status"]


def common_movements(xy, available, ordinal):
    """Yield both poles of the public, request-independent probe directions."""
    common, _ = relocation_groups(available, ordinal, np.zeros(len(xy)))
    for i, group in enumerate(common):
        direction = _axis(np.shape(xy), group, i % 2, i >= 2)
        for sign in (-1, 1):
            yield sign * .25 * direction, group, sign


def search_relocations(observer, request, xy, available, *, policy, ordinal,
                       interchangeable=(), clock=perf_counter, propose=None):
    """Issue 8 common, 8 allocated and 12 feedback slots. Record timed prefixes.

    Every delta is relative to the original site. A batch becomes deliverable
    only after all its field observations and both selections have completed.
    """
    start = clock()
    shape = np.shape(xy)
    if len(shape) != 2 or shape[1] != 2:
        raise ValueError("Expected planar member coordinates")
    zero = np.zeros(shape)
    root, = observer.read([zero], paths=True)
    mass, fallback = relocation_masses(root.get("receiver_mass", root["mass"]),
                                       root.get("receiver_distance", root["distance"]), available,
                                       policy if propose is None else "distance")
    if mass.shape != (request.operator.shape[1], shape[0]):
        raise ValueError("Path and physical measurement identities differ")
    bank, snapshots, seen = [], [], set()

    def distance(a, b):
        return matched_separation(xy, a, b, interchangeable)[0]

    chart = SimpleNamespace(distance=distance, projector=np.eye(zero.size))

    def reserve(delta, source, parent=0, **extra):
        status = "illegal"
        if delta is not None:
            movers = np.flatnonzero(np.linalg.norm(delta, axis=1))
            if (len(movers) <= 2 and set(movers).issubset(available)
                    and np.linalg.norm(delta, axis=1).max() <= 1. + 1.e-12
                    and observer.legal(delta)):
                key = getattr(observer, "physical_id", lambda d: tuple(d.ravel()))(delta)
                status = "duplicate" if key in seen else "pending"
                seen.add(key)
        row = dict(layout=delta, source=source, parent=parent, status=status, assessment=None,
                   motion=None if delta is None else delta.ravel(), utility=0., merit=None, **extra)
        bank.append(row)
        return row

    def read(begin):
        pending = [r for r in bank[begin:] if r["status"] == "pending"]
        fields = [root] if not begin else observer.read([r["layout"] for r in pending]) if pending else []
        for row, field in zip(pending, fields, strict=True):
            if field is None:
                row["status"] = "unsupported"
                continue
            result = request.assess(root["values"], field["values"])
            row.update(status="observed", assessment=result, observation=field, **result.metrics())
            row["merit"] = row["utility"] if row["margin"] >= 0 else None
            row["gain"] = request.target * result.values[0]

    def nominate():
        primary, alternative = delivery(bank, distance)
        snapshots.append(dict(slot=len(bank)-1, primary=primary, alternative=alternative,
                              seconds=clock()-start))

    reserve(zero, "root")
    read(0)
    for delta, group, sign in common_movements(xy, available, ordinal):
        reserve(delta, "common", group=group, sign=sign)
        if (len(bank) - 1) % 4 == 0:
            read(len(bank)-4)
            nominate()
    model = _fit(bank, 0, chart)
    rank = model[0].shape[1] if model else 0
    best = bank[snapshots[-1]["primary"]]
    urgency = request.urgency(best["assessment"])
    _, groups = relocation_groups(available, ordinal, urgency @ mass)
    if propose is None:
        for group in groups:
            direction = _direction(shape, group, model, bank[0]["assessment"])
            for sign in (-1, 1):
                reserve(sign * .5 * direction, "allocated", group=group, sign=sign)
    else:
        # Both editors retain the distance fallback groups for a hold anchor.
        draws = list(propose(request, tuple(bank), tuple(available)))
        if len(draws) != 8:
            raise ValueError("A proposal batch must supply exactly eight attempts")
        for delta, group, metadata in draws:
            movers = tuple(np.flatnonzero(np.linalg.norm(delta, axis=1)))
            if sorted(group) != list(movers) or not movers:
                raise ValueError("Group must identify the realized displacement")
            reserve(delta, "sample", group=tuple(group), proposal=metadata)
    read(9)
    nominate()
    radii = {}
    for iteration in range(3):
        anchors = _anchors(chart, bank)
        begin = len(bank)
        for k, origin in enumerate(anchors):
            anchor = bank[origin]
            group = anchor.get("group", groups[(2*iteration+k) % len(groups)])
            radius = radii.get(origin, .08)
            step, local, status = _adjustment(bank[:begin], origin, group, radius)
            for fraction in (1., .5):
                delta = None if step is None else anchor["layout"] + fraction * step.reshape(shape)
                trial = reserve(delta, "full" if fraction == 1 else "half", origin, group=group,
                                radius=radius, fraction=fraction, solve_status=status)
                if delta is not None:
                    motion = trial["motion"] - anchor["motion"]
                    predicted = anchor["assessment"].shifted(motion @ local[1])
                    length = np.linalg.norm(motion)
                    basis = local[0]
                    trial.update(forecast=dict(values=predicted.values, **predicted.metrics()), length=length,
                                 remainder=np.linalg.norm(motion - motion @ basis @ basis.T) / max(length, 1.e-16))
        read(begin)
        for k, origin in enumerate(anchors):
            first = begin + 2*k
            pair = bank[first:first+2]
            updated = _radius(bank[origin], pair, pair[0]["radius"], False)
            for index in (origin, first, first+1):
                radii[index] = updated
        nominate()
    return dict(bank=bank, snapshots=snapshots, rank=rank, fallback=fallback,
                urgency=urgency, mass=mass, groups=groups, policy=policy)


def timed_delivery(snapshots, deadline):
    """Late batches remain diagnostic. Return the hold if nothing was ready."""
    hold = dict(slot=0, primary=0, alternative=None, seconds=0.)
    return next((s for s in reversed(snapshots) if s["seconds"] <= deadline), hold)
