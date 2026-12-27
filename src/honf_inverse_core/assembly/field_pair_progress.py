"""Evaluate two independent editor draws at each of two matched requests."""

import numpy as np
import torch
from torch.nn.functional import softplus

from .field_finite_score import packet_sites, score_request
from .field_flow import integrate_field_flow
from .field_physical_progress import ProgressEvaluation
from .joint_network import FLOW_EVALUATIONS


PAIR_EXPOSURE = np.dtype([
    ('epoch', '<u4'), ('source', '<u4'), ('request', '<u4', (2,)), ('slot_visit', '<u4'),
    ('weak', '?'), ('confidence', '<f4'), ('legal', '?', (2, 2)), ('supported', '?', (2, 2, 2)),
    ('partial_preference', '?', (2, 2, 2)), ('quality', '<f4', (2, 2, 2)),
    ('motion_gradient', '<f4', (2, 2)), ('finite_gradient', '<f4', (2,)),
    ('squared_distance', '<f4', (2,)), ('diversity', '<f4', (2,)), ('loss', '<f4'),
])


def pair_objective(quality, available, squared_distance, radius, *, pair_reward, detached_contrast=True):
    """Axes are scoring request, generating request and coupled slot noise."""
    if quality.shape != (2, 2, 2) or available.shape != quality.shape or squared_distance.shape != (2,):
        raise ValueError('Expected all cross scores for two requests with two noises each')
    quality = torch.where(available, quality, 0.)
    assigned = quality.diagonal().T
    exchanged = quality.flip(1).diagonal().T.detach()
    both = available.all(dim=1)
    contrast = (softplus(exchanged - assigned) * both).sum() / both.sum().clamp_min(1)
    diversity = assigned.detach().prod(-1) * (-torch.expm1(-squared_distance / radius**2))
    reward = assigned.mean(-1)
    if pair_reward:
        reward = .5 * (reward + assigned.amax(-1)) + .10 * diversity
    return -reward.mean() + (.25 * contrast if detached_contrast else 0.), diversity


def partial_preferences(packet, sites, support):
    """Count motions admitting some but not all positively weighted sites in a required group."""
    partial = np.zeros(len(support), dtype=bool)
    for pref in packet.request.preferences:
        if pref.mandatory:
            selected = np.asarray(pref.sites)[pref.importance > 0]
            live = support[:, np.searchsorted(sites, selected)]
            partial |= live.any(-1) & ~live.all(-1)
    return partial


class PairProgress:
    exposure_dtype = PAIR_EXPOSURE
    columns = tuple(dict(name='progress_' + name, dtype=dtype,
                         unit='count' if dtype == 'int' else 'dimensionless', meaning=meaning)
                    for name, dtype, meaning in (
        ('rollouts', 'int', 'Terminal proposals integrated across both requests'),
        ('velocity_evaluations', 'int', 'Additional flow evaluations counted per proposal'),
        ('legal_slots', 'int', 'Draws passing physical geometry validation'),
        ('supported_slots', 'int', 'Legal draws with all assigned mandatory sites'),
        ('surviving_singles', 'int', 'Supported draws whose same-request partner was unavailable'),
        ('contrast_slots', 'int', 'Assigned and exchanged draws available at the same noise'),
        ('partial_preferences', 'int', 'Assigned draws with partial mandatory preference support'),
        ('confidence_mass', 'float', 'Example confidence across scheduled groups'),
        ('supported_confidence_mass', 'float', 'Confidence times supported fraction across scheduled groups'),
        ('diversity_sum', 'float', 'Sum of detached-quality-weighted separation across draw pairs'),
    ))

    def __init__(self, weight, slots, medians, *, pair_reward, detached_contrast=True):
        if not medians or not all(np.isfinite(r) and r > 0 for r in medians.values()):
            raise ValueError('Expected positive within-parent reference distances')
        self.weight = weight
        self.medians = medians
        self.pair_reward = pair_reward
        self.detached_contrast = detached_contrast
        keys = [q.slot_key for q in slots]
        if len(set(keys)) != len(keys):
            raise ValueError('Each replay group needs a distinct slot')
        # Spread adjacent allocations over 16 phases. For 1,930 slots the
        # last eight epochs of 1,000 include exactly 965 groups.
        self.phases = tuple(frozenset(keys[i::16]) for i in range(16))
        self.definition = dict(
            training_selection='Advance five phases per epoch and one extra per full cycle of 16 epochs.',
            monitor_selection='Phase zero of the historical monitoring roster.',
            noise_draws=[0, 1], draws_per_request=2, euler_evaluations=FLOW_EVALUATIONS,
            quality='Exp of the negative sum of clipped hard, guard and preference costs. Zero if unavailable.',
            reward=('Half mean plus half maximum plus 0.10 times detached quality product times saturated separation.'
                    if pair_reward else 'Mean across assigned draws.'),
            contrast='Mean softplus of detached exchanged minus assigned quality over comparisons available '
                     'under the scoring request, or zero when none. Weight 0.25.',
            reference_radii=medians, exposure=dict(dtype=PAIR_EXPOSURE.descr,
                gradients='Pre-clip L2 norms from the weighted endpoint loss alone, at the terminal motion '
                          'of each draw and at finite compatibility features shared by its two noises.',
                order='Scoring request, generating request, draw for quality, support and partial preference.'),
        )

        if not detached_contrast:
            self.definition['contrast'] = 'Omitted. Raw alternatives receive separate score supervision.'

    def selection(self, epoch, *, monitor):
        # Rotate the offset so one slot can encounter both contrast types
        # even when that source has an odd number of visits per epoch.
        cycle, step = divmod(epoch - 1, 16)
        return self.phases[0 if monitor else (5 * step + cycle) % 16]

    def evaluate(self, model, context, sample, selected, *, sampler, monitor, epoch):
        packets = sample.batch.conditions['finite_packets']
        noise = sample.batch.noise
        indices = torch.as_tensor(selected, device=noise.device)
        sides = torch.stack((2 * indices, 2 * indices + 1), dim=1).flatten()
        initial = noise.index_select(0, indices)[:, :2].repeat_interleave(2, dim=0)
        paired = context.select_rows(sides)
        if paired.choice_uniforms is not None:
            paired = paired._replace(choice_uniforms=paired.choice_uniforms[:, :2])
        final = integrate_field_flow(model, paired, initial, steps=FLOW_EVALUATIONS)
        rows = np.zeros(len(selected), dtype=PAIR_EXPOSURE)
        if final.requires_grad:
            def record_motion(gradient):
                rows['motion_gradient'] = gradient.flatten(2).norm(dim=2).reshape(-1, 2, 2).cpu().numpy()

            def record_finite(gradient):
                rows['finite_gradient'] = gradient.flatten(1).norm(dim=1).reshape(-1, 2).cpu().numpy()

            final.register_hook(record_motion)
            if paired.finite_axes is not None and paired.finite_axes.requires_grad:
                paired.finite_axes.register_hook(record_finite)
        confidence = sample.batch.weight[indices]
        rows['confidence'] = confidence.detach().cpu().numpy()
        losses = []
        for local, slot in enumerate(selected):
            pair = packets[2 * slot:2 * slot + 2]
            left, right = pair
            if left.motion_map is not right.motion_map or left.source is not right.source:
                raise ValueError('Paired requests must share the same public source and motion chart')
            binding = left.motion_map
            question = sample.questions[slot]
            row = rows[local]
            row['epoch'], row['source'] = epoch, question.source
            row['request'] = question.pair.request_indices
            row['slot_visit'], row['weak'] = sample.slot_visits[slot], question.pair.weak
            motion = final[2 * local:2 * local + 2, :, :len(left.source.free)].flatten(0, 1)
            realized = binding.realize(motion)
            row['legal'] = realized.legal.reshape(2, 2)
            sites = np.union1d(packet_sites(left), packet_sites(right))
            support = binding.site_support(realized, sites)
            legal = torch.as_tensor(realized.legal, device=motion.device)
            prediction = model.probe_reader.predict(model.response, model.frozen_decoder, left.source, sites,
                                                    realized.actions)
            scores = [score_request(packet, sites, prediction, support) for packet in pair]
            available = torch.stack([s.available & legal for s in scores]).view(2, 2, 2)
            score = torch.stack([s.utility for s in scores]).view(2, 2, 2)
            quality = torch.where(available, score.exp(), 0.)
            distance = torch.stack([binding.separation_squared(realized, i, i + 1) for i in (0, 2)])
            value, diversity = pair_objective(quality, available, distance, self.medians[binding.resource_law],
                                              pair_reward=self.pair_reward, detached_contrast=self.detached_contrast)
            losses.append(value)
            row['partial_preference'] = np.stack([partial_preferences(p, sites, support) for p in pair]).reshape(2, 2, 2)
            row['supported'] = available.detach().cpu().numpy()
            row['quality'] = quality.detach().cpu().numpy()
            row['squared_distance'] = distance.detach().cpu().numpy()
            row['diversity'] = diversity.detach().cpu().numpy()
        losses = torch.stack(losses)
        rows['loss'] = losses.detach().cpu().numpy()
        own = rows['supported'].diagonal(axis1=1, axis2=2)
        stats = dict(progress_rollouts=4 * len(rows),
                     progress_velocity_evaluations=4 * len(rows) * FLOW_EVALUATIONS,
                     progress_legal_slots=int(rows['legal'].sum()), progress_supported_slots=int(own.sum()),
                     progress_surviving_singles=int((own.sum(1) == 1).sum()),
                     progress_contrast_slots=int(rows['supported'].all(2).sum()),
                     progress_partial_preferences=int(rows['partial_preference'].diagonal(axis1=1, axis2=2).sum()),
                     progress_confidence_mass=float(rows['confidence'].sum()),
                     progress_supported_confidence_mass=float(rows['confidence'] @ own.mean((1, 2))),
                     progress_diversity_sum=float(rows['diversity'].sum()))
        return ProgressEvaluation((confidence * losses).sum(), len(rows), stats, rows)
