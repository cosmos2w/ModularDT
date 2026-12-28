"""Search a frozen field reader with signed probes and two local models.

The case owns legal realization and the physical observation archive. A local
fit predicts changes for proposing trials only. All nominations and returns
use observed fields and the original brief.
"""
from dataclasses import dataclass, replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .field_feedback import FieldRealization, FieldStateRead, run_field_feedback
from .field_feedback_goals import FieldGoalScore
from .field_interval import solve_interval
from .finite_probes import directions

TOLERANCE = 1.e-5


@dataclass(frozen=True)
class Assessment:
    """Dimensionless changes from the root. Optional point changes use target units."""
    values: np.ndarray
    bounds: np.ndarray
    guards: np.ndarray
    shape: np.ndarray | None = None
    target: np.ndarray | None = None
    weights: np.ndarray | None = None
    # A nonlinear observable can use different exact and affine coordinates.
    exact: object = None

    def __post_init__(self):
        for name, dtype in (("values", float), ("bounds", float), ("guards", bool)):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype))
        if (self.values.ndim != 1 or self.bounds.shape != (len(self.values), 2)
                or self.guards.shape != self.values.shape or not np.isfinite(self.values).all()
                or not (self.bounds[:, 0] <= self.bounds[:, 1]).all()):
            raise ValueError("Expected finite measurements and aligned intervals")
        if self.shape is not None:
            if (np.shape(self.shape) != np.shape(self.target) or np.shape(self.target) != np.shape(self.weights)
                    or not np.isfinite([self.shape, self.target, self.weights]).all()
                    or np.min(self.weights) < 0 or not np.isclose(np.sum(self.weights), 1.)):
                raise ValueError("Expected a complete shape and unit physical measure")

    def metrics(self):
        if self.exact is not None:
            return self.exact.metrics()
        low, high = self.bounds.T
        slack = np.minimum(self.values - low, high - self.values)
        margin = float(slack[self.guards].min(initial=np.inf))
        deficit = float((-slack[~self.guards]).max(initial=0.))
        initial = float(np.maximum(low, -high)[~self.guards].max(initial=0.))
        signed = 1. - deficit / initial if initial else float(deficit == 0)
        passed = deficit == 0
        if self.shape is not None:
            denominator = (self.shape**2 + self.target**2) @ self.weights
            signed = float(2 * (self.shape * self.target) @ self.weights / denominator) if denominator else 1.
            passed = passed and signed >= .5
        utility = max(0., signed) if margin >= 0 else 0.
        merit = utility - .05 * max(0., 1. - margin / .1) if margin >= 0 else None
        return dict(margin=margin, utility=utility, merit=merit, signed=signed,
                    deficit=deficit, passed=bool(passed and margin >= 0))

    def columns(self):
        return self.values if self.shape is None else np.concatenate((self.values, self.shape))

    def shifted(self, effect):
        n = len(self.values)
        return replace(self, values=self.values + effect[:n], exact=None,
                       shape=None if self.shape is None else self.shape + effect[n:])


def fit_local(motions, changes, projector, floor=.04):
    """Return an orthonormal observed basis and a slope in ambient coordinates."""
    motion = np.asarray(motions, float) @ projector
    _, singular, right = np.linalg.svd(motion, full_matrices=False)
    # SVD roundoff on a locked axis can turn its zero-width box into
    # a spurious constraint on the free motion. Restore exact zeros.
    basis = projector @ right[singular > singular.max(initial=0.) * 1.e-8].T
    x = motion @ basis
    weight = 1. / np.maximum(np.linalg.norm(x, axis=1), floor)
    observations = np.asarray(changes, float)
    matrix = np.vstack((x * weight[:, None], .1 * np.eye(x.shape[1])))
    rhs = np.vstack((observations * weight[:, None], np.zeros((x.shape[1], observations.shape[1]))))
    return basis, basis @ np.linalg.lstsq(matrix, rhs, rcond=None)[0], singular


def _fit(bank, origin, chart):
    center = bank[origin]
    selected = [row for row in bank if row["assessment"] is not None and row is not center]
    x = [row["motion"] - center["motion"] for row in selected]
    y = [row["assessment"].columns() - center["assessment"].columns() for row in selected]
    return fit_local(x, y, chart.projector) if x else None


def _step(chart, model, anchor, radius):
    if model is None or not model[0].shape[1]:
        return None, dict(status="empty_basis")
    basis, slope, singular = model
    here = anchor["assessment"]
    motion = anchor["motion"]
    box = (np.column_stack((chart.lower, chart.upper)) - motion[:, None]) / radius
    linear = None
    if chart.linear is not None:
        matrix, bounds = chart.linear
        linear = matrix, (bounds - (matrix @ motion)[:, None]) / radius
    n = len(here.values)
    extra = {}
    if here.shape is not None:
        root_mass = np.sqrt(here.weights)
        extra = dict(shape_response=radius * slope[:, n:] * root_mass,
                     shape_residual=(here.shape - here.target) * root_mass)
    solution = solve_interval(radius * slope[:, :n], here.values, here.bounds, here.guards,
                              basis=basis, radius=1., offset_bounds=box, linear=linear, **extra)
    return (solution.offset * radius if solution.success else None), dict(
        status=solution.status, guard_violation=solution.guard_violation, rank=basis.shape[1],
        singular=singular, objective=solution.objective, active=solution.active,
        primal_error=solution.primal_error, stationarity=solution.stationarity)


def _best(bank, pool, incumbent=None):
    if not pool:
        return None
    maximum = max(bank[i]["merit"] for i in pool)
    ties = [i for i in pool if bank[i]["merit"] >= maximum - TOLERANCE]
    if incumbent in ties:
        return incumbent
    return min(ties, key=lambda i: (-bank[i]["margin"], np.linalg.norm(bank[i]["motion"]), i))


def _second(chart, bank, pool, first, *, portfolio=False):
    if first is None:
        return None
    rest = [i for i in pool if i != first]
    close = [i for i in rest if bank[i]["merit"] > 0 and bank[i]["merit"] >= .8 * bank[first]["merit"]]
    if close:
        return max(close, key=lambda i: (chart.distance(bank[first]["layout"], bank[i]["layout"]), -i))
    return None if portfolio else _best(bank, rest)


def _anchors(chart, bank):
    safe = [i for i, row in enumerate(bank) if row["merit"] is not None]
    first = _best(bank, safe, 0)
    second = _second(chart, bank, safe, first)
    if second is None:
        violations = [i for i, row in enumerate(bank) if row["assessment"] and row["margin"] < 0]
        second = max(violations, key=lambda i: bank[i]["margin"], default=0)
    return first, second


def _gain(start, end):
    if start["margin"] < 0 or end["margin"] < 0:
        return min(end["margin"], 0.) - min(start["margin"], 0.)
    if start["assessment"].shape is not None:
        return end["signed"] - start["signed"]
    return start["deficit"] - end["deficit"]


def _radius(anchor, pair, radius, direct):
    valid = [row for row in pair if row["assessment"] is not None]
    if not valid:
        return max(.02, radius / 2)
    best = max(valid, key=lambda row: (_gain(anchor, row), row["signed"]))
    gain = _gain(anchor, best)
    forecast = best.get("forecast")
    ratio = None
    if forecast is not None:
        predicted = _gain(anchor, forecast)
        if predicted > TOLERANCE:
            ratio = gain / predicted
    best.update(actual_gain=gain, ratio=ratio)
    false_safe = forecast is not None and forecast["margin"] >= 0 > best["margin"]
    expand = direct or (best["fraction"] == 1 and ratio is not None and ratio > .75
                        and best["length"] >= radius * (1 - TOLERANCE) and best["remainder"] <= TOLERANCE)
    if false_safe or gain <= 0 or (ratio is not None and ratio < .25):
        return max(.02, radius / 2)
    if expand and len(valid) == 2 and (direct or best["source"] == "full"):
        return min(.16, radius * 2)
    return radius


def search(chart, observe, score, *, ordinal, mass=None, distances=None, policy="organized",
           checkpoint=None):
    """Spend 16 signed and 12 adaptive positions, issuing two nominations per batch.

    observe accepts layouts in canonical slot order. score compares a pair of
    observations and returns an Assessment or None on missing support. The
    caller can persist its exact observations at each checkpoint and resume by
    replaying the prefix without dispatching a second physical read.
    """
    if policy not in ("organized", "direct", "fixed", "coordinate", "permuted", "geometry"):
        raise ValueError("Unknown allocation or search policy")
    started = perf_counter()
    stream = directions(chart, ordinal, mass, distances, policy)
    bank, rounds, issued = [], [], []
    archive = set()
    root, = observe([chart.root])

    def reserve(layout, parent, source, radius, **metadata):
        index = len(bank)
        row = dict(layout=layout, parent=parent, source=source, radius=radius, assessment=None,
                   motion=None, margin=None, utility=None, merit=None, status="infeasible", **metadata)
        if layout is not None:
            key = np.asarray(layout, dtype="<f8").tobytes()
            row.update(motion=chart.motion(layout), status="duplicate" if key in archive else "pending")
            archive.add(key)
        bank.append(row)
        return index

    def assess(begin):
        pending = [row for row in bank[begin:] if row["status"] == "pending"]
        fields = [root] if begin == 0 else observe([row["layout"] for row in pending]) if pending else []
        for row, field in zip(pending, fields, strict=True):
            result = score(root, field) if field is not None else None
            if result is None:
                row["status"] = "missing"
            else:
                row.update(assessment=result, status="observed", **result.metrics())

    reserve(chart.root, None, "root", 0.)
    assess(0)
    if bank[0]["assessment"] is None or bank[0]["merit"] is None:
        raise ValueError("Missing or ineligible original observation")
    bank[0]["merit"] = 0. if not bank[0]["passed"] else bank[0]["merit"]

    def realize(anchor, step):
        if step is not None and np.linalg.norm(step) > 1.e-12:
            for scale in (1., .5, .25):
                layout = chart.realize(anchor["motion"] + scale * step)
                if layout is not None and np.linalg.norm(chart.motion(layout) - anchor["motion"]) > 1.e-12:
                    return layout, scale
        return None, None

    for pair in range(8):
        index = pair % len(stream) if stream else None
        radius = (.04, .12)[pair % 2]
        if index is not None and pair >= len(stream):
            radius = (.12, .04)[index % 2]
        for sign in (-1, 1):
            step = None if index is None else radius * sign * stream[index]["vector"]
            layout, scale = realize(bank[0], step)
            reserve(layout, 0, "probe", radius, direction=index, sign=sign, scale=scale)
    assess(1)
    fixed = _fit(bank, 0, chart) if policy == "fixed" else None
    radii = {}
    direct = policy == "direct"
    remaining = list(range(8, len(stream)))
    ranked = sorted(range(min(8, len(stream))), key=lambda k: -max(
        (row["utility"] or 0.) for row in bank[2*k+1:2*k+3]))
    # Unused directions precede revisiting productive signed probes.
    queue = iter(remaining + (ranked + remaining) * 16)
    unseen = iter(remaining + (ranked + remaining) * 16)

    def sample_batch(parent, request, slots):
        anchors = _anchors(chart, bank)
        start = len(bank)
        models = []
        for origin in anchors:
            anchor = bank[origin]
            radius = radii.get(origin, .08)
            local = bank[:start]
            if hasattr(score, "rebase"):
                valid = [row for row in local if row["assessment"] is not None]
                adjusted = iter(score.rebase(anchor["assessment"], [row["assessment"] for row in valid]))
                local = [dict(row, assessment=next(adjusted)) if row["assessment"] else row for row in local]
                anchor = local[origin]
            model = None if direct else fixed if policy == "fixed" else _fit(local, origin, chart)
            if direct:
                direction = next(queue, None)
                step = None if direction is None else stream[direction]["vector"] * radius
                info = dict(status="direct", direction=direction)
            else:
                step, info = _step(chart, model, anchor, radius)
            models.append(info)
            for fraction in ((-1., 1.) if direct else (1., .5)):
                source = "direct" if direct else "full" if fraction == 1 else "half"
                layout, scale = realize(anchor, None if step is None else step * fraction)
                fallback = None
                if layout is None or np.asarray(layout, dtype="<f8").tobytes() in archive:
                    source = "coverage"
                    fallback = next(unseen, None)
                    if fallback is not None:
                        sign = -1 if fraction < 1 else 1
                        layout, scale = realize(anchor, sign * radius * stream[fallback]["vector"])
                trial = bank[reserve(layout, origin, source, radius, fraction=fraction, scale=scale,
                                     fallback=fallback, proposed=step)]
                if layout is not None:
                    delta = trial["motion"] - anchor["motion"]
                    trial["length"] = float(np.linalg.norm(delta))
                    if model is not None:
                        basis, slope, _ = model
                        predicted = anchor["assessment"].shifted(delta @ slope)
                        trial.update(forecast=dict(values=predicted.values, **predicted.metrics()),
                                     remainder=float(np.linalg.norm(delta - delta @ basis @ basis.T)
                                                     / max(trial["length"], 1.e-16)))
        assess(start)
        next_radii = {}
        for k, origin in enumerate(anchors):
            pair = bank[start+2*k:start+2*k+2]
            updated = _radius(bank[origin], pair, pair[0]["radius"], direct)
            next_radii[origin] = updated
            for i in range(start+2*k, start+2*k+2):
                next_radii[i] = updated
            models[k]["next_radius"] = updated
        radii.clear()
        radii.update(next_radii)
        pool = [i for i, row in enumerate(bank) if i and row["merit"] is not None and i not in issued]
        first = _best(bank, pool)
        second = _second(chart, bank, pool, first)
        issued.extend(i for i in (first, second) if i is not None)
        rounds.append(dict(anchors=anchors, models=models, nominations=[first, second]))
        return first, second

    def snapshot(index):
        return FieldStateRead(index, SimpleNamespace(observation=index))

    def evaluate(goal, initial, index):
        row = bank[index]
        return FieldGoalScore(True, row["passed"], row["margin"] >= 0,
                              deficits=(1. - row["utility"],))

    def choose(incumbent, eligible):
        options = {s.state: s for s in [incumbent, *eligible]}
        return options[_best(bank, options, incumbent.state)]

    def record(batch):
        first = batch.incumbent.state
        alternative = _second(chart, bank, issued, first, portfolio=True) if first else None
        rounds[-1].update(incumbent=first, alternative=alternative, elapsed_seconds=perf_counter()-started)
        if checkpoint is not None:
            checkpoint(bank, rounds)

    result = run_field_feedback(
        0, None, identify=lambda i: i, observe=snapshot, evaluate=evaluate, sample_batch=sample_batch,
        compile_request=lambda *_: None, realize=lambda _, __, i: FieldRealization(i, "empty" if i is None else None),
        choose_return=choose, on_round=record, repeat_initial=True, budget=6, fixed_prefix=True)
    return dict(bank=bank, rounds=rounds, directions=stream, attempts=result.attempts)
