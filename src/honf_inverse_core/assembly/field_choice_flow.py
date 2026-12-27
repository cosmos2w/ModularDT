"""Choose a joint physical probe and condition the unrestricted velocity on its members."""

import torch
from torch import nn

from .field_finite_score import FEATURE_COUNT, SIGNED_FEATURE_PERMUTATION
from .field_physical_flow import PhysicalFieldFlow


class MotionScore(nn.Module):
    """Use the same row and member maps for every action, including private examples."""

    def __init__(self, row_dim, member_dim, axes):
        super().__init__()
        self.request = nn.Linear(row_dim, 64)
        self.effect = nn.Linear(FEATURE_COUNT, 64)
        self.member = nn.Linear(member_dim, 64)
        self.displacement = nn.Linear(axes, 64)
        self.priority = nn.Linear(64, 1)
        self.hidden = nn.Sequential(nn.Linear(129, 64), nn.SiLU())
        self.logit = nn.Linear(64, 1)
        self.correction = nn.Linear(64, 1)

    def forward(self, rows, row_valid, members, member_valid, effects, actions):
        detail = torch.nn.functional.silu(self.effect(effects.asinh()) + self.request(rows.asinh())[:, :, None])
        weights = self.priority(detail).masked_fill(~row_valid[:, :, None, None], -1.e4).softmax(1)
        request = (detail * weights * row_valid[:, :, None, None]).sum(1)
        motion = torch.nn.functional.silu(self.displacement(actions) + self.member(members)[:, None])
        mass = actions.abs().sum(-1) * member_valid[:, None]
        size = mass.sum(-1, keepdim=True)
        moved = (mass[..., None] * motion).sum(2) / size.clamp_min(1.e-12)
        embedding = self.hidden(torch.cat((request, moved, size.log1p()), -1))
        return self.logit(embedding).squeeze(-1), self.correction(embedding).squeeze(-1), embedding


class FieldChoiceFlow(PhysicalFieldFlow):
    def __init__(self, **dimensions):
        super().__init__(**dimensions)
        self.motion_score = MotionScore(dimensions['row_dim'], dimensions['width'], dimensions['axes'])
        self.probe_contribution = nn.Linear(66, self.path_width, bias=False)

    def encode(self, batch):
        # The additional action list is scored separately and never enters this context.
        prepared = dict(batch)
        context = super().encode(prepared)
        actions, valid, effects = prepared.pop('_choice')
        logits, corrected, embedding = self.score(context, batch, effects, actions)
        return context._replace(probe_actions=actions, probe_valid=valid, probe_logits=logits,
                                probe_embedding=embedding, corrected_gain=corrected,
                                choice_uniforms=batch.get('choice_uniforms'))

    def score(self, context, batch, effects, actions):
        return self.motion_score(batch['rows'], batch['row_valid'], context.members, context.member_valid,
                                 effects, actions)

    @staticmethod
    def distribution(context):
        valid = context.probe_valid
        masked = context.probe_logits.masked_fill(~valid, -1.e9)
        return masked.softmax(-1) * valid

    @classmethod
    def select(cls, context, uniforms):
        if uniforms.ndim == 2:
            uniforms = uniforms[:, None]
        cdf = cls.distribution(context).double().cumsum(-1)
        threshold = uniforms[..., 0] * cdf[:, -1:]
        index = (cdf[:, None] <= threshold[..., None]).sum(-1).clamp_max(cdf.shape[-1] - 1)
        free = (uniforms[..., 1] < .25) | ~context.probe_valid.any(-1, keepdim=True)
        return index.masked_fill(free, -1)

    def condition(self, context, indices):
        rows = torch.arange(len(indices), device=indices.device)[:, None]
        chosen = indices.clamp_min(0)
        displacement = context.probe_actions[rows, chosen]
        embedding = context.probe_embedding[rows, chosen]
        gain = context.corrected_gain[rows, chosen]
        features = torch.cat((embedding, gain[..., None]), -1)
        features = features[:, :, None, None].expand(*displacement.shape, -1)
        contribution = self.probe_contribution(torch.cat((features, displacement[..., None]), -1))
        return context._replace(chosen_axes=contribution * (indices >= 0)[..., None, None, None])

    def _response_condition(self, batch, attention):
        axes, finite, rows = self._read_response(batch, attention, include_actions=True)
        features, _, _, actions, valid = rows
        effects = features[..., :FEATURE_COUNT]
        if batch.get('finite_intervention') == 'permuted_signed_effects':
            effects = effects[..., SIGNED_FEATURE_PERMUTATION]
        if batch.get('finite_intervention') == 'zero_compatibility':
            effects = torch.zeros_like(effects)
        batch['_choice'] = actions, valid, effects
        return axes, finite
