"""Compare direct probes, bounded interval edits and full alternatives on one physical table."""

from dataclasses import replace

import numpy as np
import torch

from honf_inverse_core.assembly.field_feedback_goals import evaluate_field_goal
from honf_inverse_core.assembly.field_interval import separate_prior

from .field_amplitudes import prescribed_draws
from .field_correction import projected_draws
from .field_interval import IntervalCompetition, pattern_projection
from .joint_service import matched_inputs


class IntervalSearch(IntervalCompetition):
    """A single search owns its prior, table history and fixed original preference."""

    def __init__(self, *args, editor=None, goal=None, initial=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.editor = editor
        self.goal, self.initial = goal, initial
        self.projection = None

    def alternatives(self, parent, packet, table, indices, mapping, seed, first, radii):
        deterministic, _ = self.trials(parent, packet, table, indices, first=first, mapping=mapping)
        count = len(indices)
        binding = packet.motion_map.binding
        n = len(binding.reference)
        uniform, noise = matched_inputs(parent.state, seed, count, first, self.service.device)
        uniforms = torch.stack([uniform['hold'], uniform['inventory']], -1).cpu().numpy()
        noise = noise[:, :n].cpu().numpy()
        if self.editor is not None:
            choices = self.editor.draw(packet, table, indices, deterministic, mapping.response, noise, uniforms)
        else:
            samples = prescribed_draws(parent.state, packet.request.hard, binding.padded_scales,
                                       noise, radii[:count], first_slot=first)
            choices = []
            for k, sample in enumerate(samples):
                action = np.asarray(sample['normalized_proposal'][:n])
                mode = 'free' if uniforms[k, 1] < .25 else 'continuous'
                if sample['initial']['members'] is None:
                    mode = 'missing'
                choices.append(dict(action=action, mode=mode, nfe=0, uniforms=uniforms[k],
                                    assigned_radii=radii[k], realized=sample['initial']))
        for item, draw in zip(choices, deterministic, strict=True):
            item['deterministic'] = draw['interval']
            item['deterministic_members'] = draw['initial']['members']
        return choices

    def challengers(self, parent, packet, table, indices, mapping, first, choices, forecasts):
        """Spend the assigned positions, including a categorical hold or duplicate."""
        chart = table.motions.realized
        binding, request = packet.motion_map.binding, packet.request
        proposals = [None] * len(indices)
        local, priors = [], []
        for k, (index, choice) in enumerate(zip(indices, choices, strict=True)):
            mode = choice['mode']
            if mode == 'zero':
                local.append(k)
                priors.append(np.zeros_like(binding.reference))
            elif mode == 'continuous':
                offset = choice['action'] - (chart.physical[index] - binding.reference) / binding.scales
                prior, trace = separate_prior(offset, binding.projector, mapping.response, mapping.intercept[index],
                                               mapping.bounds, mapping.guards, **mapping.preferences(index))
                choice.update(parent_offset=offset, decomposition=trace)
                local.append(k)
                priors.append(prior.reshape(binding.reference.shape))
            elif mode in ('free', 'hold', 'retain', 'missing'):
                draw, = projected_draws(parent.state, request.hard, binding.padded_scales, [choice['action']],
                                        first_slot=first + k, tangent=mode == 'retain')
                if mode == 'missing':
                    draw['initial'] = choice['realized']
                if mode == 'retain' and not np.array_equal(draw['initial']['members'], chart.physical[index]):
                    raise ValueError("Retention must return the exact physical anchor")
                proposals[k] = dict(draw, base_probe=int(index), origin='generated')
            else:
                raise ValueError("Unknown prior action")
        original = self.goal.original.preferences[0] if mapping.projection is not None else None
        # Slot numbers affect the resulting binding. Keep the original slot
        # even when the first position was consumed by an independent branch.
        start = first + (local[0] if local else 0)
        if local and local != list(range(local[0], local[0] + len(local))):
            raise ValueError("Expected a contiguous local subset of two challengers")
        refined, work = self.refine(parent, packet, table, [indices[k] for k in local],
                                    priors, start, forecasts=forecasts, mapping=mapping,
                                    original_preference=original)
        for k, draw in zip(local, refined, strict=True):
            proposals[k] = draw
        for draw, choice in zip(proposals, choices, strict=True):
            draw.update(prior_record=choice, nfe=choice.get('nfe', 0))
        return proposals, dict(mapping.work, **work)

    def compete(self, parent, request, inner, seed, slots, kind, *, radii=None):
        if inner is not request or kind not in ('direct', 'zero', 'alternative') or len(slots) != 2:
            raise ValueError("Expected two assigned positions on a single physical request")
        scene = parent.read.scene
        packet, table = self._table(scene, request)
        context = self.context(parent, request)
        probes, report = self._select_probes(scene, request, table, 4 if kind == 'direct' else 2, context)
        self.history.record(context, probes)
        self.projection = pattern_projection(packet, table) if request.preferences else None
        evaluate = None
        if self.projection is not None:
            report.update(shape_rank=len(self.projection.target), shape_target=self.projection.target)

            def evaluate(candidate):
                public = self.goal.evaluate(self.initial, candidate)
                # Guard margins are measured in the local bounds at this parent.
                local = evaluate_field_goal(request, parent.observation, candidate)
                return replace(public, values=local.values)

        forecasts, generated = {}, []
        if kind != 'direct' and probes:
            indices = [p['probe_index'] for p in probes]
            mapping = self.prepare_map(parent, packet, table, projection=self.projection)
            choices = ([dict(mode='zero') for _ in indices] if kind == 'zero' else
                       self.alternatives(parent, packet, table, indices, mapping, seed, slots[0], radii))
            generated, report['interval'] = self.challengers(
                parent, packet, table, indices, mapping, slots[0], choices, forecasts)
        return self._screen(parent, request, slots, probes + generated, report,
                            packet.motion_map.binding.padded_scales, forecasts=forecasts, evaluate=evaluate)
