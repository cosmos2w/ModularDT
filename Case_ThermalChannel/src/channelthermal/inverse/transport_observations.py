"""Compile current measurements and signed requirements without a reference bank."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.distance import cdist

from honf_inverse_core.assembly.transport_network import ObservationBatch, TransportSpec
from honf_inverse_core.assembly.transport_objective import linear_lift, realized_cost

from .assembly_bank import FIELD_CHANNELS, MEMBER_HIGH, MEMBER_LOW, MIN_CENTER_DISTANCE
from .local_assembly import AXIS_LENGTHS, ThermalLocalCompiler, conditions

LOW = np.array(MEMBER_LOW)
SPAN = np.subtract(MEMBER_HIGH, MEMBER_LOW)
AXES = np.array(AXIS_LENGTHS)
FIELDS = len(FIELD_CHANNELS)


@dataclass(frozen=True)
class Measurement:
    terms: list
    success: bool
    worst_normalized_miss: float | None
    cost: float

    @property
    def measurable(self):
        return self.worst_normalized_miss is not None

    def to_record(self):
        return dict(vars(self), measurable=self.measurable)


def planning_bounds(term, scale, value):
    if term.value is not None:
        return term.value - term.tolerance, term.value + term.tolerance
    lo = -np.inf if term.lower is None else term.lower
    hi = np.inf if term.upper is None else term.upper
    inset = min(1e-4 * scale, 0.25 * (hi - lo))
    # A passing value in the thin strip next to an open side needs no change.
    if not term.lower_closed and value <= lo:
        lo += inset
    if not term.upper_closed and value >= hi:
        hi -= inset
    return lo, hi


class ThermalObservations:
    """Identity, coordinates, field units and scales are fixed before a public draw."""

    def __init__(self, compiler: ThermalLocalCompiler, normalization):
        self.compiler = compiler
        self.rows = lru_cache(maxsize=4096)(self.rows)
        self.demand = normalization["demand"]
        self.coordinates = compiler.positions / AXES
        self.offset = np.array(compiler.scales.field_mean)
        self.scale = np.array(compiler.scales.field_std)
        self.spec = TransportSpec(
            member_dim=19, query_dim=3 * FIELDS + 17, context_dim=2 * FIELDS + 2, axis_dim=3, spatial_dim=2
        )

    def rows(self, request):
        rows = []
        for term in request.terms:
            if term.reducer not in ("point", "difference") or any(x.kind != "point" for x in term.supports):
                raise ValueError("Transport needs registered local point or difference terms")
            channel = FIELD_CHANNELS.index(term.channel)
            indices = tuple(self.compiler.query_ids.index(x.name) for x in term.supports)
            if len(indices) == 2:
                scale = self.demand["difference_iqr"][indices[0]][indices[1]][channel]
            else:
                scale = term.tolerance if term.value is not None else self.demand["point_iqr"][indices[0]][channel]
            if not scale or scale <= 0 or not np.isfinite(scale):
                raise ValueError("No positive FIT scale for requested operation")
            rows.append((channel, indices, scale))
        if not rows:
            raise ValueError("A transport draw requires a physical request")
        return tuple(rows)

    def measure(self, request, observation):
        rows = self.rows(request)
        terms = self.compiler.score_terms(request, observation.fields, observation.valid, {}, iqrs=[r[2] for r in rows])
        success = all(t["met"] for t in terms)
        worst = None
        if all(t["value"] is not None for t in terms):
            worst = max(t["normalized_violation"] for t in terms)
            for term, score, (_, _, scale) in zip(request.terms, terms, rows, strict=True):
                value = score["value"]
                lo, hi = planning_bounds(term, scale, value)
                score["correction"] = float(min(max(value, lo), hi) - value)
                score["scale"] = scale
        return Measurement(terms, success, worst, realized_cost(success, worst))

    def increments(self, request, observation, measured):
        rows = self.rows(request)
        supports = [(i, channel) for channel, indices, _ in rows for i in indices]
        if len(set(supports)) == len(supports):
            return {
                (i, channel): (1 if role == 0 else -1) * score["correction"] / len(indices)
                for score, (channel, indices, _) in zip(measured.terms, rows, strict=True)
                for role, i in enumerate(indices)
            }
        unique = list(dict.fromkeys(supports))
        matrix = np.zeros((len(rows), len(unique)))
        bounds = []
        for j, (term, (channel, indices, scale), score) in enumerate(
            zip(request.terms, rows, measured.terms, strict=True)
        ):
            for role, i in enumerate(indices):
                matrix[j, unique.index((i, channel))] += 1 if role == 0 else -1
            bounds.append(planning_bounds(term, scale, score["value"]))
        values = [observation.fields[i, c] for i, c in unique]
        weights = [2.25 / self.scale[c] ** 2 for _, c in unique]
        delta = linear_lift(values, matrix, *np.asarray(bounds).T, weights)
        return dict(zip(unique, delta, strict=True))

    def batch(self, records, device, *, intervention="aligned"):
        """All fields, masks and lift features come from the same dated observation."""
        size = len(records)
        count = max(item.request.count for item in records)
        length = max(sum(len(row[1]) for row in self.rows(item.request)) for item in records)
        members = np.zeros((size, count, self.spec.member_dim), np.float32)
        free = np.zeros((size, count, 3), bool)
        active = np.zeros((size, count), bool)
        queries = np.zeros((size, length, self.spec.query_dim), np.float32)
        weights = np.zeros((size, length), np.float32)
        signed = np.zeros_like(weights)
        relative = np.zeros((size, length, count, 2), np.float32)
        shares = np.zeros((size, length, count), np.float32)
        masses = np.zeros((size, length, 3), np.float32)
        context = np.zeros((size, len(self.coordinates), self.spec.context_dim), np.float32)
        for row, item in enumerate(records):
            request, layout, obs = item.request, item.members, item.observation
            n = len(layout)
            active[row, :n] = True
            free[row, :n] = item.free
            unit = (layout - LOW) / SPAN
            separation = cdist(layout[:, :2], layout[:, :2])
            np.fill_diagonal(separation, np.inf)
            total = layout[:, 2].sum()
            lo, hi = request.budget
            control = conditions(request.re)
            members[row, :n, :3] = unit
            members[row, :n, 3:6] = item.free
            members[row, :n, 6:9] = item.previous / SPAN
            members[row, :n, 9:12] = np.minimum(unit, 1 - unit)
            members[row, :n, 12] = separation.min(1) - MIN_CENTER_DISTANCE
            members[row, :n, 13:] = (
                (total - lo) / n,
                (hi - total) / n,
                n / 12,
                request.re / 200,
                control["nu"] * 20,
                item.age / 4,
            )
            valid = obs.valid & np.isfinite(obs.fields)
            values = np.where(valid, (obs.fields - self.offset) / self.scale, 0)
            context[row] = np.column_stack((self.coordinates, values, valid))
            shifts = self.increments(request, obs, item.measured)
            cursor = 0
            for term, score, (channel, indices, scale) in zip(
                request.terms, item.measured.terms, self.rows(request), strict=True
            ):
                lower = term.lower if term.value is None else term.value - term.tolerance
                upper = term.upper if term.value is None else term.value + term.tolerance
                for role, i in enumerate(indices):
                    sign = 1 if role == 0 else -1
                    delta = shifts[i, channel] / scale
                    features = [
                        *self.coordinates[i],
                        sign,
                        len(indices),
                        2.25,
                        float(lower is not None),
                        float(upper is not None),
                        (lower or 0.0) / scale,
                        (upper or 0.0) / scale,
                        float(term.lower_closed),
                        float(term.upper_closed),
                        scale / self.scale[channel],
                        score["value"] / scale,
                        score["correction"] / scale,
                        delta,
                        float(score["met"]),
                        item.age / 4,
                    ]
                    queries[row, cursor, :17] = features
                    queries[row, cursor, 17 + channel] = 1
                    queries[row, cursor, 17 + FIELDS : 17 + 2 * FIELDS] = values[i]
                    queries[row, cursor, 17 + 2 * FIELDS :] = valid[i]
                    signed[row, cursor] = delta
                    weights[row, cursor] = 1 / (len(request.terms) * len(indices))
                    relative[row, cursor, :n] = (layout[:, :2] - self.compiler.positions[i]) / AXES
                    if intervention != "masked" and obs.organization_available[i]:
                        p = obs.shares[i]
                        shares[row, cursor, :n] = np.roll(p, 1) if intervention == "permuted" else p
                        masses[row, cursor] = obs.module_mass[i], obs.environment_mass[i], 1
                    cursor += 1
        return ObservationBatch(
            *(
                torch.as_tensor(x, device=device)
                for x in (members, active, free, queries, weights, relative, context, shares, masses, signed)
            )
        )


@dataclass(frozen=True)
class VisibleState:
    request: object
    members: np.ndarray
    observation: object
    measured: Measurement
    previous: np.ndarray
    free: np.ndarray
    age: int
