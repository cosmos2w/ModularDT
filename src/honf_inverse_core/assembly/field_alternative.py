"""Explicit hold, retention and continuous editing on public finite supports."""

import torch
from torch import nn
from torch.nn.functional import huber_loss

from .field_choice_flow import FieldChoiceFlow, MotionScore
from .field_finite_score import FEATURE_COUNT
from .field_flow import FieldFlow, integrate_field_flow

SCHEMA = "honf_conditional_alternative_flow_v1"
TERMS = dict(flow=1., choice=.2, change_in_odds=.1, corrected_gain=.1, guard=.1, useful_pair=.05)


class ConditionalAlternativeFlow(FieldFlow):
    """Reuse the field routing, public choice and conditional velocity in one chart.

    Column zero is always physical hold. The other columns are indexed by exact
    realized probes. Neither private alternatives nor their labels enter encode.
    """

    distribution = staticmethod(FieldChoiceFlow.distribution)
    select = classmethod(FieldChoiceFlow.select.__func__)
    condition = FieldChoiceFlow.condition
    score = FieldChoiceFlow.score

    def __init__(self, **dimensions):
        super().__init__(**dimensions)
        width, axes = dimensions["width"], dimensions["axes"]
        self.motion_score = MotionScore(dimensions["row_dim"], width, axes)
        self.probe_contribution = nn.Linear(66, self.path_width, bias=False)
        self.solution_axis = nn.Linear(2, self.path_width)
        self.response_row = nn.Sequential(nn.Linear(6, self.path_width), nn.SiLU(),
                                          nn.Linear(self.path_width, self.path_width))
        self.solution_member = nn.Linear(axes * self.path_width, width, bias=False)
        self.guard = nn.Sequential(nn.Linear(64 + FEATURE_COUNT + dimensions["row_dim"], 32),
                                   nn.SiLU(), nn.Linear(32, 1))

    def encode(self, batch):
        context = super().encode(batch)
        solutions = self.solution_axis(batch["solutions"].asinh())
        response = self.response_row(batch["response_rows"].asinh())
        axes = solutions + (response * context.row_attention[..., None, None]).sum(1)
        context = context._replace(axis_state=context.axis_state + axes,
                                   members=context.members + self.solution_member(axes.flatten(2)))
        actions = batch["public_actions"]
        logits, gain, embedding = self.score(context, batch, batch["public_effects"], actions)
        return context._replace(probe_actions=actions, probe_logits=logits, corrected_gain=gain,
                                probe_valid=batch["public_valid"], probe_embedding=embedding)

    def private_scores(self, context, rows, row_valid, actions, effects):
        """Predict signed residuals per row and an alternative's corrected quality."""
        logits, gain, embedding = self.motion_score(rows, row_valid, context.members,
                                                    context.member_valid, effects, actions)
        n, r, count, _ = effects.shape
        features = torch.cat((embedding[:, None].expand(-1, r, -1, -1), effects.asinh(),
                              rows[:, :, None].asinh().expand(-1, -1, count, -1)), -1)
        return logits, gain, self.guard(features).squeeze(-1)

    def generate(self, context, anchor, noise, uniforms):
        """The free branch uses no sampled probe contribution. Count every slot."""
        index = self.select(context, uniforms)
        motion = integrate_field_flow(self, self.condition(context, index), noise)
        rows = torch.arange(len(index), device=index.device)
        retained = context.probe_actions[rows, anchor][:, None]
        motion = torch.where((index == anchor[:, None])[..., None, None], retained, motion)
        motion = motion.masked_fill((index == 0)[..., None, None], 0.)
        return motion, index


def masked_mean(values, mask):
    count = mask.flatten(1).sum(1)
    return values.masked_fill(~mask, 0.).flatten(1).sum(1) / count.clamp_min(1), count > 0


def paired_losses(logits, value, width, present, correction, observed, correction_mask, corrected_width=None):
    """Compute private labels only on common *physical* alternatives in both lists.

    The input has shape [comparison, request, alternative]. Logits for absent
    actions are placeholders. Never project an off-list motion to a nearby class.
    """
    tau = width.masked_fill(~present, 0.).amax((1, 2), keepdim=True).clamp_min(.10)
    target = utility_distribution(value, width, present, tau)
    logp = logits.masked_fill(~present, -1.e9).log_softmax(-1)
    choice = masked_mean(-(target * logp).sum(-1), present.sum(-1) > 1)
    left, right = torch.triu_indices(logits.shape[-1], logits.shape[-1], 1, device=logits.device)

    def difference(x):
        return x[..., left] - x[..., right]

    advantage = difference(value)
    allowance = width[..., left] + width[..., right]
    differences = advantage.masked_fill(advantage.abs() <= allowance, 0.)
    target_shift = (differences[:, 0] - differences[:, 1]) / tau[:, 0]
    estimate = difference(logits[:, 0]) - difference(logits[:, 1])
    live = (present[..., left] & present[..., right]).all(1)
    odds = masked_mean(huber_loss(estimate, target_shift, reduction='none'), live)
    factual = correction_mask[..., left] & correction_mask[..., right]
    observed_gap = difference(observed.nan_to_num())
    if corrected_width is not None:
        error = corrected_width[..., left] + corrected_width[..., right]
        observed_gap = observed_gap.masked_fill(observed_gap.abs() <= error, 0.)
    gain = masked_mean(huber_loss(difference(correction), observed_gap, reduction='none'), factual)
    return dict(choice=choice, change_in_odds=odds, corrected_gain=gain)


def utility_distribution(value, width, present, tau=None):
    """Pool indistinguishable best alternatives and mask unmeasured identities."""
    if tau is None:
        tau = width.masked_fill(~present, 0.).amax((1, 2), keepdim=True).clamp_min(.10)
    peak = value.masked_fill(~present, -1.e9).amax(-1, keepdim=True)
    floor = (value - width).masked_fill(~present, -1.e9).amax(-1, keepdim=True)
    tied = torch.where(value + width >= floor, peak, value)
    return (tied / tau).masked_fill(~present, -1.e9).softmax(-1) * present


def protected_pair_reward(change, rows, valid, separation_squared):
    """Each side receives two realized draws. Invalid physical outcomes earn zero."""
    bounds = rows[:, None]
    low = (bounds[..., 0] - change) * bounds[..., 6]
    high = (change - bounds[..., 1]) * bounds[..., 7]
    violation = torch.maximum(low, high).clamp_min(0.)
    unsafe = ((violation > 0.) & bounds[..., 12].bool()).any(-1)
    initial = (bounds[..., 2].abs() * bounds[..., 11]).amax(-1)
    progress = (1. - violation.amax(-1) / initial.clamp_min(1.e-8)).clamp(0., 1.)
    quality = progress.masked_fill(unsafe | ~valid, 0.)
    distance = (separation_squared.clamp_min(1.e-16).sqrt() / .05).clamp_max(1.)
    diversity = quality.prod(-1) * distance
    return quality.amax(-1) + .10 * diversity, quality, diversity
