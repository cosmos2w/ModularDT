"""Fit the one authorized editor on measured alternatives and public contexts."""

from collections import Counter
from functools import partial
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import huber_loss

from honf_inverse_core.assembly.field_alternative import (
    SCHEMA, TERMS, ConditionalAlternativeFlow, masked_mean, paired_losses, protected_pair_reward,
    utility_distribution,
)
from honf_inverse_core.assembly.field_flow import field_model_dimensions
from honf_inverse_core.assembly.joint_network import project
from honf_inverse_core.assembly.multiregion_fit import _fit_epoch, fit_multiregion, resolved_configuration
from honf_inverse_core.assembly.multiregion_recording import plot_and_link, recording_definitions
from honf_runtime.reproducibility import seed_all


COUNTS = ('correction', 'co_valid', 'ordinary', 'weak', 'comparisons', 'vacant', 'owners',
          'max_owner', 'unique_groups', 'public_comparisons', 'paired_odds', 'actual_corrected_pairs',
          'masked_correction_sides', 'guard_labels', 'velocity_labels', 'off_list_targets',
          'hold_draws', 'retain_draws', 'free_draws', 'continuous_draws', 'teacher_disagreement',
          'integrated_groups', 'integrated_draws', 'realized_legal', 'realized_supported',
          'positive_quality', 'choice_gradient_count', 'correction_gradient_count', 'velocity_gradient_count')
SUMS = ('choice_gradient_norm', 'velocity_gradient_norm', 'correction_gradient_norm',
        'confidence_sum', 'public_choice_probability_sum', 'predicted_quality_sum',
        'separated_quality_sum', 'training_seconds')


def _gradient_hook(stats, label):
    def measure(gradient):
        stats[label + '_gradient_count'] = gradient.ne(0.).sum()
        stats[label + '_gradient_norm'] = gradient.norm()
    return measure


def _integrated(model, context, batch, label, rows, select, indices, charts, calibration, stats):
    active = torch.as_tensor(indices, device=rows.device)
    sides = (2 * active[:, None] + active.new_tensor([0, 1])).flatten()
    selected = select[sides]
    paired = context.select_rows(selected)
    anchor = batch['anchor'][selected]
    # Independent draws within a request and common noise across request sides.
    noise = torch.randn(len(indices), 2, *context.free.shape[1:], device=rows.device)
    uniforms = torch.rand(len(indices), 2, 2, device=rows.device)
    moves, _ = model.generate(paired, anchor, noise.repeat_interleave(2, dim=0),
                              uniforms.repeat_interleave(2, dim=0))
    # Transfer once. The true Thermal projector preserves live gradients within
    # the realized active set, including constrained and saturated power axes.
    motions = moves.flatten(0, 1).cpu()
    distances, edits, allowed, legal = [], [], [], []
    for j, (chart, sites) in enumerate(charts):
        result = chart.realize(motions[4 * j:4 * j + 4, :chart.count])
        edits.append(torch.nn.functional.pad(result.actions, (0, 0, 0, moves.shape[2] - chart.count)))
        distances.extend(chart.separation_squared(result, k, k + 1) for k in (0, 2))
        legal.extend(result.legal)
        for k, support in zip((0, 2), sites, strict=True):
            allowed.extend(chart.site_support(result, support)[k:k + 2].all(-1) & result.legal[k:k + 2])
    supported = torch.as_tensor(np.asarray(allowed), device=rows.device).view(-1, 2)
    changes = torch.cat(edits).flatten(1).reshape(len(sides), 2, -1).to(rows.device)
    slope = label['slope'][active].flatten(0, 1)
    role = label['guard'][active].flatten(0, 1)
    factor = changes.new_tensor(calibration)[role.long()]
    predicted = (changes @ slope) * factor[:, None]
    reward, quality, diversity = protected_pair_reward(predicted, rows[sides, :2], supported,
                                                       torch.stack(distances).to(rows.device))
    stats.update(integrated_groups=len(indices), integrated_draws=len(allowed), realized_legal=sum(legal),
                 realized_supported=sum(allowed), positive_quality=(quality > 0).sum(),
                 predicted_quality_sum=quality.detach().sum(), separated_quality_sum=diversity.detach().sum())
    values = reward.new_zeros(len(label['position']))
    mask = torch.zeros_like(values, dtype=torch.bool)
    values[active] = -reward.reshape(-1, 2).mean(-1)
    mask[active] = True
    return values, mask


def _velocity(model, context, public, label, select, stats, *, training):
    count = len(label['actions'])
    device = select.device
    paired = context.select_rows(select)
    target_mask = label['available'] & label['safe']
    # Hold has its own zero probe. Sampling hold as a physical transport
    # endpoint must also produce zero motion, never a neighboring action.
    density = utility_distribution(label['quality'], label['allowance'], target_mask)
    shared = torch.rand(count, 1, 1, device=device)
    index = (density.cumsum(-1) <= shared * density.sum(-1, keepdim=True)).sum(-1).clamp_max(2)
    endpoint = label['actions'][torch.arange(count, device=device)[:, None], index].flatten(0, 1)
    origin = torch.randn(count, *endpoint.shape[1:], device=device).repeat_interleave(2, dim=0)
    origin = project(paired.projector, origin)
    desired = project(paired.projector, endpoint) - origin
    time = torch.rand(count, device=device).repeat_interleave(2)
    uniforms = torch.rand(count, 2, device=device).repeat_interleave(2, dim=0)
    choice = model.select(paired, uniforms)
    candidate = model.condition(paired, choice)
    estimate = model.velocity(candidate, origin + time[:, None, None] * desired, time)
    if training:
        estimate.register_hook(_gradient_hook(stats, 'velocity'))
    rank = public['rank'][select].clamp_min(1)
    loss = (estimate - desired).square().sum((-1, -2)) / rank
    hold = choice[:, 0] == 0
    retain = choice[:, 0] == public['anchor'][select]
    free = choice[:, 0] < 0
    live = ~(hold | retain)
    assigned = label['public'].gather(-1, index[..., None]).flatten()
    probability = model.distribution(paired).gather(1, choice.clamp_min(0))[:, 0]
    probability = torch.where(free, .25, .75 * probability)
    stats.update(hold_draws=hold.sum(), retain_draws=retain.sum(), free_draws=free.sum(),
                 continuous_draws=(live & ~free).sum(), off_list_targets=(assigned < 0).sum(),
                 teacher_disagreement=((assigned >= 0) & (assigned != choice[:, 0])).sum(),
                 public_choice_probability_sum=probability.detach().sum(), velocity_labels=live.sum())
    return masked_mean(loss.view(-1, 2), live.view(-1, 2) & target_mask.any(-1))


def alternative_objective(data, model, sample):
    size, active = sample
    if active is None:
        zero = next(model.parameters()).sum().expand(size) * 0.
        return {key: (zero, torch.zeros_like(zero, dtype=torch.bool)) for key in TERMS}
    batch, label, integrate, charts = active
    context = model.encode(batch)
    count = len(label['position'])
    select = label['contexts'].flatten()
    request = context.select_rows(select)
    rows = batch['rows'][select]
    row_valid = batch['row_valid'][select]
    actions = label['actions'].repeat_interleave(2, dim=0)
    effects = label['effects'].flatten(0, 1).transpose(1, 2)[:, :rows.shape[1]]
    _, gains, guards = model.private_scores(request, rows, row_valid, actions, effects)
    present = (label['public'] >= 0) & label['available']
    logits = request.probe_logits.gather(1, label['public'].flatten(0, 1).clamp_min(0)).view(count, 2, -1)
    stats = {}
    if model.training:
        logits.register_hook(_gradient_hook(stats, 'choice'))
        gains.register_hook(_gradient_hook(stats, 'correction'))
    losses = paired_losses(logits, label['quality'], label['allowance'], present,
                           gains.view(count, 2, -1), label['corrected'], label['corrected_mask'],
                           label['corrected_width'])
    errors = label['observed'] - label['effects'][..., :2, 0]
    guard_target = label['guard'][:, :, None] & label['available'][..., None]
    guard_target[:, :, 0] = False
    guard = guards[:, :2].transpose(1, 2).reshape_as(errors)
    losses['guard'] = masked_mean(huber_loss(guard, errors, reduction='none'), guard_target)
    losses['flow'] = _velocity(model, context, batch, label, select, stats, training=model.training)
    zero = torch.zeros_like(label['confidence'])
    losses['useful_pair'] = _integrated(
        model, context, batch, label, rows, select, integrate, charts, data.calibration, stats
    ) if integrate else (zero, zero.bool())
    stats.update(confidence_sum=label['confidence'].sum(), guard_labels=guard_target.sum(),
                 public_comparisons=losses['choice'][1].sum(), paired_odds=losses['change_in_odds'][1].sum(),
                 actual_corrected_pairs=losses['corrected_gain'][1].sum(),
                 masked_correction_sides=(label['corrected_mask'].sum(-1) < 2).sum())
    if model.training:
        data.stats.append(stats)
    # All visits of a geometry sit in the same block. Give each active owner
    # exactly one vote in each component, irrespective of observation count.
    at = label['owner']
    slots = torch.arange(size, device=at.device)
    by_owner = torch.where(label['position'][:, None] == slots[None, :], at[:, None], -1).amax(0)
    representatives = ~(by_owner[:, None].eq(by_owner[None, :]).tril(-1)).any(-1)
    matches = (by_owner[:, None] == at[None, :]) & representatives[:, None]
    result = {}
    for key, (value, available) in losses.items():
        mask = matches & available[None, :]
        loss = ((value * label['confidence'])[None, :] * mask).sum(1) / mask.sum(1).clamp_min(1)
        result[key] = loss, mask.any(1)
    return result


def editor_total(row, definitions):
    """Keep unavailable values blank, and contribute zero only to the scalar total."""
    weights = {term['name']: term['weight'] for term in definitions['loss_terms']}
    return sum(0. if row[name] is None else row[name] * weights[name]
               for name in definitions['total_accumulation_order'])


def _epoch(model, objective, data, split, **kwargs):
    start = perf_counter()
    data.begin(split, kwargs['epoch'], kwargs.get('generator'))
    if split == 'monitoring':
        with torch.random.fork_rng(devices=[data.device] if torch.device(data.device).type == 'cuda' else []):
            torch.manual_seed(0)
            row, gradients = _fit_epoch(model, objective, data, split, **kwargs)
    else:
        row, gradients = _fit_epoch(model, objective, data, split, **kwargs)
        total = Counter(data.counts)
        for stats in data.stats:
            total.update(stats)
        device = next(model.parameters()).device
        cols = COUNTS + SUMS
        vector = torch.stack([torch.as_tensor(total[k], device=device, dtype=torch.float64) for k in cols])
        items = {k: (int(value) if k in COUNTS else value)
                 for k, value in zip(cols, vector.tolist(), strict=True)}
        data.totals.update({k: v for k, v in items.items() if k not in ('max_owner', 'unique_groups')})
        items['training_seconds'] = perf_counter() - start
        row.update(items)
    if data.queue:
        raise ValueError("Unvisited parent slots")
    row['total'] = editor_total(row, kwargs['definitions'])
    return row, gradients


def fit_editor(data, *, device, run, stop, resume=False, started=None):
    seed_all(0)
    dimensions = field_model_dimensions(next(batch for _, _, batch in data.blocks['training'] if batch))
    model = ConditionalAlternativeFlow(**dimensions).to(device)
    config = resolved_configuration(configuration='Conditional_Alternative_Flow', seed=0,
                                    dimensions=dimensions, technical=data.technical, bank=data.provider['bank'],
                                    parents=dict(residual=data.provider['residual'], teacher=data.provider['teacher']))
    config.update(batch_size=16, technical_limit=2)
    definitions = editor_recording()
    return fit_multiregion(model, partial(alternative_objective, data), data, terms=TERMS, config=config,
                           run=run, stop_after=stop, resume=resume, process_started=started, epoch_fn=_epoch,
                           definitions=definitions, checkpoint_schema=SCHEMA,
                           plotter=partial(plot_and_link, exposed_fit=True, monitor_label='Fixed FIT monitor, available terms'))


def editor_recording():
    definitions = recording_definitions(TERMS.items())
    definitions.update(batch_order='Permute owner-packed blocks of 16 parent positions. Keep the last partial block.',
                       selection='Lowest available-component FIT monitor total is a diagnostic alias only. '
                                 'Use the raw terminal weights for deployment.',
                       validation_reduction='Fixed FIT questions and noise. Average within geometry then over '
                                            'active owners. Unavailable components remain blank, with zero eligible '
                                            'owners and zero contribution to the ordered total. The monitor normally '
                                            'has no paired corrections, exact alternatives or integrated draws.',
                       training_reduction='Mean of active comparisons per geometry and component, then mean over '
                                          'active geometries. Multiply weak losses by confidence once.')
    for k in COUNTS + SUMS:
        definitions['training_columns'].append(dict(name=k, dtype='int' if k in COUNTS else 'float',
                                                    unit='count' if k in COUNTS else 's' if k == 'training_seconds'
                                                    else 'dimensionless', meaning=k.replace('_', ' ')))
    for key in ('training_columns', 'validation_columns'):
        for column in definitions[key]:
            if column['name'] == 'total':
                column['meaning'] = 'Ordered weighted sum of available terms. An unavailable term contributes zero.'
            if column['name'].endswith('_eligible'):
                column['meaning'] = column['meaning'].replace('Bases', 'Geometry owners')
    return definitions
