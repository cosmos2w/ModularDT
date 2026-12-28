"""Refine realized, legal Thermal probes under a bounded physical response model."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_finite_score import packet_sites, score_request
from honf_inverse_core.assembly.field_interval import fit_response, solve_interval

from .field_correction import projected_draws
from .field_pattern import project_pattern, pattern_similarity
from .field_secants import SecantCompetition
from .field_verification import FACTORS
from .inventory_geometry import LOWER, UPPER


class MissingSlopeSupport(ValueError):
    """An executed alternate forecast lacks a mandatory physical observation."""

    def __init__(self, work):
        super().__init__("Incomplete mandatory support for the requested response")
        self.work = work


def chart_constraints(binding, anchor):
    """Translate absolute bounds to *extra* normalized motion from the physical anchor."""
    values, vectors = np.linalg.eigh(binding.projector)
    limits = np.stack(((LOWER - anchor) / binding.scales, (UPPER - anchor) / binding.scales), -1)
    linear = None
    if binding.source["power_mode"] == "bounded":
        resource = np.zeros_like(binding.scales)
        resource[:, 2] = binding.scales[:, 2]
        remaining = np.asarray(binding.source["power_bounds"]) - anchor[:, 2].sum()
        linear = resource.reshape(1, -1), remaining[None, :]
    return dict(basis=vectors[:, values > .5], offset_bounds=limits.reshape(-1, 2), linear=linear)


def row_limits(packet):
    rows = packet.rows[:len(packet.request.hard.rows)]
    bounds = np.stack((np.where(rows[:, 6], rows[:, 0], -np.inf),
                       np.where(rows[:, 7], rows[:, 1], np.inf)), axis=1)
    return bounds, rows[:, 12].astype(bool)


def retreat(binding, request, anchor, offset, slot, *, tangent=None, factors=(1., .5, .25, .125)):
    """Encode in the original chart, retreating only the added displacement."""
    base = (anchor - binding.reference) / binding.scales if tangent is None else tangent
    trials = []
    for scale in factors:
        motion = base + scale * offset.reshape(base.shape)
        draw, = projected_draws(binding.source, request.hard, binding.padded_scales, [motion], first_slot=slot)
        stage = draw['initial']
        trials.append(dict(scale=scale, legal=stage['legal'], reason=stage['reason']))
        if stage['legal']:
            break
    draw.update(offset_trials=trials, offset=offset.reshape(base.shape).tolist())
    return draw


def _priority(change, bounds, guards):
    error = np.maximum(bounds[:, 0] - change, change - bounds[:, 1]).clip(min=0.)
    return float(error[guards].sum()), float(error.max(initial=0.))


def pattern_increments(packet, changes):
    preference, = packet.request.preferences
    locations = np.searchsorted(packet_sites(packet), preference.sites)
    return changes.numpy()[:, locations, preference.factor] * float(packet.source.field_scale[preference.factor])


def pattern_projection(packet, table):
    return project_pattern(packet.request, pattern_increments(packet, table.changes)[table.order])


@dataclass
class IntervalMap:
    response: np.ndarray
    intercept: np.ndarray
    bounds: np.ndarray
    guards: np.ndarray
    work: dict
    projection: object = None
    shape_response: np.ndarray | None = None
    temperatures: np.ndarray | None = None

    def preferences(self, index):
        if self.projection is None:
            return {}
        return dict(shape_response=self.shape_response,
                    shape_residual=self.projection.project(self.temperatures[index]) - self.projection.target)


class IntervalCompetition(SecantCompetition):
    """Use one order and anchor forecast even when a different provider supplies the slope."""

    def __init__(self, service, verifier, *, threshold=np.inf, provider=None, trace=False):
        super().__init__(service, verifier, ordering='potential')
        self.threshold = threshold
        self.provider = provider
        self.trace = trace

    def prepare_map(self, parent, packet, table, *, projection=None, omit_target=False):
        """Keep the anchor and support fixed. Replace the slope only."""
        order = table.order
        bounds, guards = row_limits(packet)
        base = table.motions.realized.actions.numpy()[order].reshape(len(order), -1)
        intercept = table.scores.rows.numpy()[:, :len(bounds), 0].astype(float)
        slopes, fields = intercept, table.changes
        work = dict(rows=len(bounds), probes=len(order), coordinates=base.shape[1])
        if self.provider is not None:
            fields = self.provider(parent, packet, table, work)
            sites = packet_sites(packet)
            support = packet.motion_map.site_support(table.motions.realized, sites)
            scores = score_request(packet, sites, fields, support)
            slopes = scores.rows.numpy()[:, :len(bounds), 0].astype(float)
            if not scores.available[order].all() or not np.isfinite(slopes[order]).all():
                raise ValueError("Slope provider must preserve the supported physical probe identities")
        if omit_target:
            projection = None
            bounds = bounds.copy()
            bounds[~guards] = [-np.inf, np.inf]
        temperatures = None
        if projection is not None:
            temperatures = pattern_increments(packet, table.changes)
            columns = projection.project(pattern_increments(packet, fields))
            slopes = np.column_stack((slopes, columns))
            work.update(shape_columns=columns.shape[1], shape_target=projection.target,
                        projection_residuals=projection.residuals(temperatures[order]))
        start = perf_counter()
        fitted = fit_response(base, slopes[order])
        response = fitted[:, :len(bounds)]
        work.update(fit_seconds=perf_counter() - start, factorizations=1)
        if self.trace:
            work.update(actions=base, effects=slopes[order], response=response,
                        singular_values=np.linalg.svd(fitted, compute_uv=False))
        return IntervalMap(response, intercept, bounds, guards, work, projection,
                           fitted[:, len(bounds):] if projection is not None else None, temperatures)

    def trials(self, parent, packet, table, indices, priors=None, first=0, *,
               radius=.5, use_tangent=False, mapping=None):
        """Return the pre-check challengers and a bounded record of the inverse solves."""
        request = packet.request
        binding = packet.motion_map.binding
        chart = table.motions.realized
        if not len(indices):
            return [], dict(solves=0)
        if mapping is None:
            mapping = self.prepare_map(parent, packet, table)
        response, intercept = mapping.response, mapping.intercept
        bounds, guards = mapping.bounds, mapping.guards
        work = dict(mapping.work, solves=len(indices))
        proposals = []
        for i, index in enumerate(indices):
            anchor = chart.physical[index]
            prior = np.zeros_like(anchor) if priors is None else np.asarray(priors[i]).reshape(anchor.shape)
            limits = chart_constraints(binding, anchor)
            start = perf_counter()
            result = solve_interval(response, intercept[index], bounds, guards, prior=prior.ravel(),
                                    radius=radius, **mapping.preferences(index), **limits)
            seconds = perf_counter() - start
            direction = result.offset if result.success else np.zeros_like(prior).ravel()
            raw = direction.copy()
            if radius is None:
                direction = direction * (.5 / max(.5, np.linalg.norm(direction)))
            draw = retreat(binding, request, anchor, direction, first + i,
                           tangent=chart.tangent[index] if use_tangent else None)
            realized = ((draw['initial']['members'] - anchor) / binding.scales).ravel()
            info = dict(status=result.status, iterations=result.iterations, seconds=seconds,
                        free_rank=limits['basis'].shape[1], active=result.active,
                        anchor=intercept[index], predicted=realized @ response,
                        actual_offset=realized, nominal=direction @ response, unscaled_solution=raw)
            if result.success:
                info.update(objective=result.objective, guard_violation=result.guard_violation,
                            stationarity=result.stationarity, primal_error=result.primal_error)
            draw.update(origin='generated', nfe=0, base_probe=int(index), prior_motion=prior, interval=info)
            proposals.append(draw)
        return proposals, work

    def _changes(self, parent, packet, draws, forecasts=None):
        sites = packet_sites(packet)
        values = self.verifier._forecast(parent.state, [d['initial']['members'] for d in draws], sites)
        if forecasts is not None:
            positions = np.searchsorted(sites, packet.request.hard.required_sites)
            for draw, change in zip(draws, values, strict=True):
                key = np.asarray(draw['initial']['members'], dtype=float).tobytes()
                forecasts[key] = change[positions]
        normalized = np.zeros((len(draws), len(sites), len(packet.source.field_scale)), np.float32)
        normalized[:, :, FACTORS] = values / packet.source.field_scale[list(FACTORS)]
        scores = score_request(packet, sites, torch.from_numpy(normalized), np.ones(normalized.shape[:2], bool))
        return scores.rows.numpy()[:, :len(packet.request.hard.rows), 0].astype(float), values

    def refine(self, parent, packet, table, indices, priors=None, first=0, *, forecasts=None,
               mapping=None, original_preference=None):
        if mapping is None and len(indices):
            mapping = self.prepare_map(parent, packet, table)
        draws, work = self.trials(parent, packet, table, indices, priors, first, mapping=mapping)
        if not draws:
            return draws, work
        binding = packet.motion_map.binding
        bounds, guards = mapping.bounds, mapping.guards
        chart = table.motions.realized
        full, changes = self._changes(parent, packet, draws, forecasts)
        halves, slots = [], []
        for i, draw in enumerate(draws):
            info = draw['interval']
            predicted = info['anchor'] + info['predicted']
            error = full[i] - predicted
            disagreement = float(np.max(np.abs(error), initial=0.))
            crossing = any(((full[i, guards] < side) != (predicted[guards] < side)).any()
                           for side in bounds[guards].T)
            margin = np.minimum(full[i] - bounds[:, 0], bounds[:, 1] - full[i])
            info.update(full=draw['initial'], finite=full[i], disagreement=disagreement,
                        signed_error=error, guard_margin=margin[guards], crossing=crossing)
            if draw['initial']['legal'] and (crossing or disagreement > self.threshold):
                scale = draw['offset_trials'][-1]['scale'] * .5
                halves.append(retreat(binding, packet.request, chart.physical[indices[i]],
                                      np.asarray(draw['offset']), first + i, factors=(scale,)))
                slots.append(i)
        work['extra_half_trials'] = len(halves)
        half_effects, half_changes = self._changes(parent, packet, halves, forecasts) if halves else ([], [])
        pattern = mapping.projection
        if pattern is not None:
            local = pattern.preference
            origin = local if original_preference is None else original_preference
            locations = np.searchsorted(packet_sites(packet), local.sites)
            factor = FACTORS.index(local.factor)
            half_temperatures = {i: row[locations, factor] for i, row in zip(slots, half_changes, strict=True)}
        options = dict(zip(slots, zip(halves, half_effects, strict=True), strict=True))
        for i, draw in enumerate(draws):
            info = draw['interval']
            index = indices[i]
            anchor, = projected_draws(parent.state, packet.request.hard, binding.padded_scales,
                                      [chart.tangent[index]], tangent=True, first_slot=first + i)
            candidates = [('anchor', anchor, info['anchor']), ('full', draw, full[i])]
            if i in options:
                half, effect = options[i]
                candidates.append(('half', half, effect))
                info.update(half=half['initial'], half_effect=effect)
            priorities = {label: _priority(change, bounds, guards) for label, _, change in candidates}
            if pattern is not None:
                increments = dict(anchor=mapping.temperatures[index], full=changes[i, locations, factor])
                if i in options:
                    increments['half'] = half_temperatures[i]
                similarity = {label: float(pattern_similarity(values + origin.desired - local.desired,
                                                               origin.desired, pattern.weights))
                              for label, values in increments.items()}
                priorities = {label: (damage, -similarity[label]) for label, (damage, _) in priorities.items()}
                info.update(pattern_similarity=similarity, projected=pattern.project(increments['full']),
                            shape_errors=pattern.residuals(increments['full']))
            name, winner, _ = min((item for item in candidates if item[1]['initial']['legal']),
                                  key=lambda item: priorities[item[0]])
            info.update(chosen=name, full_trials=draw['offset_trials'])
            draws[i] = dict(draw, **winner)
        return draws, work

    def compete(self, parent, request, inner, seed, slots, kind, *, radii=None):
        if kind != 'zero' or inner is not request:
            raise ValueError("Expected a zero-prior interval solve on the actual request")
        scene = parent.read.scene
        packet, table = self._table(scene, request)
        context = self.context(parent, request)
        probes, report = self._select_probes(scene, request, table, len(slots), context)
        self.history.record(context, probes)
        indices = [item['probe_index'] for item in probes]
        forecasts = {}
        generated, report['interval'] = self.refine(parent, packet, table, indices, first=slots[0],
                                                     forecasts=forecasts)
        return self._screen(parent, request, slots, probes + generated, report,
                            packet.motion_map.binding.padded_scales, forecasts=forecasts)
