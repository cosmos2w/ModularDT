"""Compare direct probes, bounded interval edits and full alternatives on one physical table."""

from dataclasses import replace

import numpy as np
import torch

from honf_inverse_core.assembly.field_feedback_goals import evaluate_field_goal
from honf_inverse_core.assembly.field_finite_score import score_request
from honf_inverse_core.assembly.field_interval import fit_response, separate_prior
from honf_inverse_core.assembly.field_verification import screen_order

from .field_amplitudes import prescribed_draws
from .field_correction import projected_draws
from .field_interval import IntervalCompetition, MissingSlopeSupport, pattern_projection
from .joint_service import matched_inputs
from .field_progress import admissible_distance
from .field_verification import FACTORS


def correction_features(source, first, other):
    """Estimate the incremental value of spending the second correction."""
    delta = np.asarray(other['forecast']) - first['forecast']
    linear = np.asarray(other['linear']) - first['linear']
    a, b = first['features'], other['features']
    return [b[0], b[1], -b[2], float(np.max(abs(delta - linear))),
            admissible_distance(source, other['members'], first['members']),
            float(np.linalg.norm(delta)), a[0], -a[2], b[0] - a[0]]


def rank_second(packet, table, ordered, candidates, features, forecasts, weights):
    """Keep the first guard-first candidate and rank distinct alternatives on a common potential."""
    source = packet.motion_map.binding
    sites = list(packet.request.hard.required_sites)
    layouts = np.asarray([candidates[j]['initial']['members'] for j in ordered], float)
    values = np.array([forecasts[x.tobytes()] for x in layouts])
    fields = torch.zeros(len(layouts), len(sites), len(packet.source.field_scale))
    fields[:, :, FACTORS] = torch.as_tensor(values / packet.source.field_scale[list(FACTORS)], dtype=fields.dtype)
    scores = score_request(packet, np.asarray(sites), fields, np.ones(fields.shape[:2], bool))
    nrows = len(packet.request.hard.rows)
    order = table.order
    chart = table.motions.realized
    motion = chart.actions.numpy()[order].reshape(len(order), -1)
    response = fit_response(motion, table.scores.rows.numpy()[order, :nrows, 0])
    moves = ((layouts - source.reference) / source.scales).reshape(len(layouts), -1)
    predictions = moves @ response
    options = [dict(forecast=scores.rows[k, :nrows, 0].numpy().astype(float), linear=predictions[k], members=layouts[k],
                    features=features[j]) for k, j in enumerate(ordered)]
    pairs = [correction_features(source.source, options[0], other) for other in options[1:]]
    ranking = screen_order(pairs, weights)
    return [ordered[0], *(ordered[k + 1] for k in ranking)], pairs


class IntervalSearch(IntervalCompetition):
    """A single search owns its prior, table history and fixed original preference."""

    def __init__(self, *args, editor=None, goal=None, initial=None, second_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.editor = editor
        self.second_weights = second_weights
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
            try:
                mapping = self.prepare_map(parent, packet, table, projection=self.projection)
            except MissingSlopeSupport as error:
                # The paid direct pair still competes. Never silently switch
                # providers or fit a different subset when support is missing.
                report['interval'] = dict(error.work, unavailable=True, solves=0)
            else:
                choices = ([dict(mode='zero') for _ in indices] if kind == 'zero' else
                           self.alternatives(parent, packet, table, indices, mapping, seed, slots[0], radii))
                generated, report['interval'] = self.challengers(
                    parent, packet, table, indices, mapping, slots[0], choices, forecasts)
        rerank = None
        if self.second_weights is not None:
            def rerank(ordered, candidates, features):
                result, pairs = rank_second(packet, table, ordered, candidates, features, forecasts, self.second_weights)
                report.update(guard_first=ordered, second_order=result, second_features=pairs)
                return result

        return self._screen(parent, request, slots, probes + generated, report,
                            packet.motion_map.binding.padded_scales, forecasts=forecasts, evaluate=evaluate, rerank=rerank)
