"""Refine realized, legal Thermal probes under a bounded physical response model."""

from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_finite_score import packet_sites, score_request
from honf_inverse_core.assembly.field_interval import fit_response, solve_interval

from .field_correction import projected_draws
from .field_secants import SecantCompetition
from .field_verification import FACTORS
from .inventory_geometry import LOWER, UPPER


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


class IntervalCompetition(SecantCompetition):
    """Use one order and anchor forecast even when a different provider supplies the slope."""

    def __init__(self, service, verifier, *, threshold=np.inf, provider=None, trace=False):
        super().__init__(service, verifier, ordering='potential')
        self.threshold = threshold
        self.provider = provider
        self.trace = trace

    def trials(self, parent, packet, table, indices, priors=None, first=0, *,
               radius=.5, use_tangent=False):
        """Return the pre-check challengers and a bounded record of the inverse solves."""
        request = packet.request
        binding = packet.motion_map.binding
        chart = table.motions.realized
        order = table.order
        if not len(indices):
            return [], dict(solves=0)
        bounds, guards = row_limits(packet)
        base = chart.actions.numpy()[order].reshape(len(order), -1)
        intercept = table.scores.rows.numpy()[:, :len(bounds), 0].astype(float)
        slopes = intercept
        work = dict(solves=len(indices), rows=len(bounds), probes=len(order), coordinates=base.shape[1])
        if self.provider is not None:
            slopes = self.provider(parent, packet, table, work)
            if slopes.shape != intercept.shape or not np.isfinite(slopes[order]).all():
                raise ValueError("Slope provider must preserve the supported physical probe identities")
        start = perf_counter()
        response = fit_response(base, slopes[order])
        work.update(fit_seconds=perf_counter() - start, factorizations=1)
        if self.trace:
            work.update(actions=base, effects=slopes[order], response=response,
                        singular_values=np.linalg.svd(response, compute_uv=False))
        proposals = []
        for i, index in enumerate(indices):
            anchor = chart.physical[index]
            prior = np.zeros_like(anchor) if priors is None else np.asarray(priors[i]).reshape(anchor.shape)
            limits = chart_constraints(binding, anchor)
            start = perf_counter()
            result = solve_interval(response, intercept[index], bounds, guards, prior=prior.ravel(),
                                    radius=radius, **limits)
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

    def refine(self, parent, packet, table, indices, priors=None, first=0, *, forecasts=None):
        draws, work = self.trials(parent, packet, table, indices, priors, first)
        if not draws:
            return draws, work
        binding = packet.motion_map.binding
        bounds, guards = row_limits(packet)
        chart = table.motions.realized
        full, _ = self._changes(parent, packet, draws, forecasts)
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
        half_effects = self._changes(parent, packet, halves, forecasts)[0] if halves else []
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
            name, winner, _ = min((item for item in candidates if item[1]['initial']['legal']),
                                  key=lambda item: _priority(item[2], bounds, guards))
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
