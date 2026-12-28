"""Realize and compare direct and continuous Thermal proposals before correction."""

import numpy as np
import torch

from honf_inverse_core.assembly.field_competition import OfferHistory, correction_places
from honf_inverse_core.assembly.field_multi_request import write_request

from .field_amplitudes import prescribed_draws, unavailable_stage
from .field_correction import projected_draws
from .field_feedback import BLIND, REQUESTED
from .field_verification import FACTORS, forecast_change
from .joint_service import matched_inputs


def shorten(source, request, scales, draw):
    """Try the same displacement at decreasing radii and reapply the native chart."""
    if draw['initial']['members'] is None:
        return draw, []
    attempts = []
    for factor in (1., .75, .5, .25):
        candidate = draw
        if factor != 1.:
            mapped, = projected_draws(source, request.hard, scales,
                                      [np.asarray(draw['normalized_proposal']) * factor],
                                      first_slot=draw['index'])
            candidate = dict(draw, **mapped)
        stage = candidate['initial']
        moved = not np.array_equal(stage['members'], source['members'])
        attempts.append(dict(factor=factor, legal=stage['legal'], moved=moved, reason=stage['reason']))
        if moved and stage['legal']:
            return candidate, attempts
    return dict(draw, initial=unavailable_stage('no_nonzero_legal_radius')), attempts


class ThermalCompetition:
    """One instance per policy and brief, sharing only its own current parent reads."""

    def __init__(self, service, verifier, *, ordering='signed'):
        if ordering not in ('signed', 'potential'):
            raise ValueError("Unknown finite ordering")
        self.service, self.verifier, self.ordering = service, verifier, ordering
        self.history = OfferHistory()

    @staticmethod
    def context(parent, request):
        return parent.read.identity, repr(write_request(request))

    @torch.no_grad()
    def _table(self, scene, request):
        generator = self.service.generator
        model = generator.model
        source = scene.snapshot.source
        binding = generator._prepare_finite(scene.snapshot, scene.contrast, scene.projected)
        packet = binding.pack(request)

        def forecast(layouts, sites):
            values = np.zeros((len(layouts), len(sites), len(packet.source.field_scale)), dtype=np.float32)
            if len(layouts):
                delta = forecast_change(source, self.service.linear.guidance, layouts, sites)
                values[:, :, FACTORS] = delta / packet.source.field_scale[list(FACTORS)]
            return torch.from_numpy(values)

        table = model.probe_reader.candidate_table(
            model.response, model.frozen_decoder, packet,
            forecast=forecast if self.ordering == 'potential' else None)
        return packet, table

    def probes(self, scene, request, count, *, previous=None):
        _, table = self._table(scene, request)
        return self._select_probes(scene, request, table, count, previous)

    def _select_probes(self, scene, request, table, count, previous):
        source = scene.snapshot.source
        generator = self.service.generator
        indices = self.history.untried(previous, table.order, count)
        probes = table.motions.realized
        draws = projected_draws(source, request.hard, generator.normalization['coordinate_scales'],
                                probes.tangent[indices], tangent=True)
        for item, index in zip(draws, indices, strict=True):
            if not np.array_equal(item['initial']['members'], probes.physical[index]):
                raise ValueError("Probe chart changed the forecast layout")
            item.update(nfe=0, origin='direct', probe_index=index, predicted_utility=float(table.scores.utility[index]))
        report = dict(**table.work, ordering=self.ordering, ranked_indices=table.order.tolist(),
                      ranked_utility=table.scores.utility[table.order].tolist(),
                      finite_catalogue=probes.physical.tolist())
        return draws, report

    def perturb(self, source, request, probes, seed, first, radii):
        """Add projected Gaussian changes with joint position and power radii from FIT."""
        scales = np.asarray(self.service.generator.normalization['coordinate_scales'])
        noise = matched_inputs(source, seed, len(radii), first, self.service.device)[1].cpu().numpy()
        changes = prescribed_draws(source, request.hard, scales, noise, radii, first_slot=first)
        offers = []
        for i, change in enumerate(changes):
            if not probes or change['initial']['members'] is None:
                offer = dict(change, initial=unavailable_stage('missing_probe_or_perturbation'))
            else:
                base = probes[i % len(probes)]
                combined = np.asarray(base['normalized_proposal']) + change['normalized_proposal']
                offer, = projected_draws(source, request.hard, scales, [combined], first_slot=first + i)
                offer.update(base_probe=base['probe_index'], perturbation_radii=radii[i])
            offers.append(dict(offer, nfe=0, origin='perturbation'))
        return offers

    def compete(self, parent, request, inner, seed, slots, kind, *, radii=None):
        scene, source = parent.read.scene, parent.state
        scales = self.service.generator.normalization['coordinate_scales']
        context = self.context(parent, request)
        report = {}
        if kind == 'blind':
            first = 2 * slots[0]
            raw = self.service.draw(scene, request, BLIND, seed, tuple(range(first, first + 4)))
            scales = self.service.correction_scales
            for item in raw:
                item.update(origin='blind')
        else:
            raw, report = self.probes(scene, request, 4 if kind == 'direct' else 2, previous=context)
            self.history.record(context, raw)
            if kind == 'perturbed':
                raw.extend(self.perturb(source, request, raw, seed, slots[0], radii))
            elif kind == 'guided':
                draws = self.service.draw(scene, inner, REQUESTED, seed, slots)
                raw.extend(dict(item, origin='generated') for item in draws)
            elif kind != 'direct':
                raise ValueError("Expected direct, blind, perturbed or guided proposals")
        return self._screen(parent, request, slots, raw, report, scales)

    def _screen(self, parent, request, slots, raw, report, scales, *, forecasts=None, evaluate=None, rerank=None):
        source = parent.state
        pool, candidates = [], []
        for i, draw in enumerate(raw):
            trial, attempts = shorten(source, request, scales, draw)
            stage = trial['initial']
            novelty = float(stage['legal'] and stage['physical_id'] not in {
                item['initial']['physical_id'] for item in candidates})
            trial = dict(trial, pool_index=i, novelty=novelty)
            candidates.append(trial)
            pool.append(dict(**{k: v for k, v in draw.items() if k != 'index'}, index=i,
                             raw_slot=draw['index'], screened=stage, shortening=attempts))
        options = {} if forecasts is None else dict(forecasts=forecasts)
        if evaluate is not None:
            options["evaluate"] = evaluate
        order, features = self.verifier.screen(parent, request, candidates, **options)
        identifiers = [item['initial']['physical_id'] for item in candidates]
        if rerank is not None:
            unique = correction_places(order, identifiers, len(candidates))
            if len(unique) > 2:
                order = rerank(unique, candidates, features)
        selected = correction_places(order, identifiers, len(slots))
        for i, row in enumerate(pool):
            row.update(features=features[i], selected=i in selected)
        paid = [candidates[index] for index in selected]
        while len(paid) < len(slots):
            empty, = projected_draws(source, request.hard, scales, [np.zeros_like(source['members'])])
            paid.append(dict(empty, origin='empty', nfe=0, initial=unavailable_stage('empty_place')))
        return [dict(item, index=slot) for item, slot in zip(paid, slots, strict=True)], pool, report
