"""Couple a continuous Thermal motion to changes predicted at feasible finite edits."""

import numpy as np

from honf_inverse_core.assembly.field_secants import conditional_offsets

from .field_competition import ThermalCompetition
from .field_correction import projected_draws
from .field_feedback import REQUESTED
from .joint_service import matched_inputs


class SecantCompetition(ThermalCompetition):
    """Share a physical response table across direct and conditional offers."""

    def _prior(self, scene, request, seed, slots, kind):
        source = scene.snapshot.source
        if kind == 'flow':
            return self.service.draw(scene, request, REQUESTED, seed, slots)
        if kind == 'zero':
            return [dict(normalized_proposal=np.zeros_like(source['members'], dtype=float).tolist()) for _ in slots]
        if kind != 'gaussian':
            raise ValueError("Expected a flow, Gaussian or zero prior")
        scales = self.service.generator.normalization['coordinate_scales']
        noise = matched_inputs(source, seed, len(slots), slots[0], self.service.device)[1]
        return projected_draws(source, request.hard, scales, noise.cpu().numpy(), first_slot=slots[0])

    def _generate(self, parent, packet, table, indices, priors, scales, first):
        source, request = parent.state, packet.request
        n = len(source['members'])
        order = table.order
        if not len(indices):
            return []
        chart = table.motions.realized
        base = chart.actions.numpy()[order].reshape(len(order), -1)
        effects = table.scores.rows.numpy()[order, :len(request.hard.rows), 0]
        rows = packet.rows[:effects.shape[1]]
        bounds = np.stack((np.where(rows[:, 6], rows[:, 0], -np.inf),
                           np.where(rows[:, 7], rows[:, 1], np.inf)), axis=1)
        prior = np.array([draw['normalized_proposal'][:n] for draw in priors]).reshape(len(priors), -1)
        prior *= .25 / np.maximum(np.linalg.norm(prior, axis=1, keepdims=True), 1.e-12)
        anchors = [indices[i % len(indices)] for i in range(len(priors))]
        positions = {index: i for i, index in enumerate(order)}
        offsets = conditional_offsets(base, effects, bounds, [positions[k] for k in anchors], prior)
        proposals = []
        for i, (index, direction, draw) in enumerate(zip(anchors, offsets, priors, strict=True)):
            # Preserve the legal anchor while shortening only the continuous innovation.
            anchor = chart.tangent[index]
            trials = []
            for scale in (1., .5, .25, .125):
                motion = anchor + scale * direction.reshape(n, 3)
                candidate, = projected_draws(source, request.hard, scales, [motion], first_slot=first + i)
                stage = candidate['initial']
                trials.append(dict(scale=scale, legal=stage['legal'], reason=stage['reason']))
                if stage['legal']:
                    break
            candidate.update(origin='generated', nfe=draw.get('nfe', 0), base_probe=int(index),
                             prior_motion=draw['normalized_proposal'], prior_choice=draw.get('probe_choice'),
                             offset=direction.reshape(n, 3).tolist(), offset_trials=trials)
            if 'finite_preparation' in draw:
                candidate['finite_preparation'] = draw['finite_preparation']
            proposals.append(candidate)
        return proposals

    def compete(self, parent, request, inner, seed, slots, kind, *, radii=None):
        scene = parent.read.scene
        context = self.context(parent, request)
        packet, table = self._table(scene, request)
        probes, report = self._select_probes(scene, request, table, 2, context)
        self.history.record(context, probes)
        # Changing the inner demand must leave direct competitors and the
        # outer screen fixed. Use the same visit number for either request.
        used = len(self.history.submitted[context]) - len(probes)
        if inner is not request:
            packet, table = self._table(scene, inner)
            report['inner_work'] = table.work
        indices = table.order[used:used + len(slots)]
        if len(table.order) and not len(indices):
            indices = table.order[:len(slots)]
        scales = self.service.generator.normalization['coordinate_scales']
        priors = self._prior(scene, inner, seed, slots, kind)
        generated = self._generate(parent, packet, table, indices, priors, scales, slots[0])
        return self._screen(parent, request, slots, probes + generated, report, scales)
