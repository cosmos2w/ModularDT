"""Direct, request-conditioned relocation of one or two components."""

import torch
from torch import nn
from torch.nn import functional as F


def _layers(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class FieldMotion(nn.Module):
    """Map current member/field edges and signed residuals to joint actions.

    Member order is shared across all field conditions. The decoder has no
    input listing possible displacements. A diagonal group is a singleton.
    """
    def __init__(self, channels, width=40):
        super().__init__()
        self.edge = nn.Sequential(_layers(channels, width, width), nn.SiLU(),
                                  nn.Linear(width, width + 2))
        self.fuse = _layers(2 * width + 4, width, width)
        self.pair = _layers(2 * width + 2, width, width)
        self.score = nn.Linear(width, 1)
        self.motion = _layers(2 * width, width, 3)

    def forward(self, edges, request, xy, groups, allowed):
        """Inputs have batch, member, observation axes and a request axis."""
        features = self.edge(edges)
        slope = features[..., :2]
        # Pool the field at each member separately for each residual pattern.
        # The two signs separate deficits from an opposite protective pressure.
        weight = request / request.abs().sum(-1, keepdim=True).clamp_min(1.e-8)

        def pool(w):
            values = features.transpose(1, 2).flatten(2)
            return (w @ values).unflatten(-1, (edges.size(1), features.size(-1)))

        state = self.fuse(torch.cat((pool(weight), pool(weight.abs())), -1))
        left, right = groups.unbind(1)
        a, b = state.index_select(2, left), state.index_select(2, right)
        dx = xy.index_select(1, left) - xy.index_select(1, right)
        sep = dx.norm(dim=-1, keepdim=True) / 10.
        pair = (left != right).to(a.dtype)
        geom = torch.cat((sep, pair[None, :, None].expand_as(sep)), -1)
        context = self.pair(torch.cat((a + b, (a - b).abs(), geom[:, None].expand(*a.shape[:-1], 2)), -1))
        live = allowed[:, left] & allowed[:, right]
        logits = self.score(context).squeeze(-1).masked_fill(~live[:, None], -1.e6)
        both = torch.stack((a, b), -2)
        raw = self.motion(torch.cat((both, context.unsqueeze(-2).expand_as(both)), -1))
        direction = F.normalize(raw[..., :2], dim=-1, eps=1.e-6)
        radius = .08 + .88 * raw[..., 2:].sigmoid()
        mask = torch.stack((torch.ones_like(pair), pair), -1)
        moves = direction * radius * mask[..., None]
        return logits, moves, slope

    @staticmethod
    def select(logits, moves, groups, count):
        """Emit group identities and their movements before any forward reads."""
        indices = logits.argsort(dim=-1, descending=True, stable=True)[..., :count]
        gather = indices[..., None, None].expand(*indices.shape, 2, 2)
        return groups[indices], moves.gather(-3, gather)


def motion_losses(logits, moves, slope, request, design, selected, observations, valid, group_ids,
                  *, focus=1.):
    """Imitate useful finite changes. Only FIT demonstrations enter a training loss.

    Score observed mover groups conditionally on their support. Within a group
    preserve directional preference and displacement length. Separately fit
    the signed response of each finite move, including adverse moves.
    """
    projected = request @ observations.transpose(-1, -2)
    gain = torch.asinh(projected * 2.)
    logit = (focus * 3. * gain).masked_fill(~valid[:, None], -1.e6)
    weight = logit.softmax(-1)
    index = group_ids[:, None, :].expand_as(weight)
    count = torch.zeros_like(logits).scatter_add_(2, index, valid[:, None].expand_as(weight).float())
    prediction = logits.masked_fill(count == 0, -1.e6)
    group = -(weight * prediction.log_softmax(-1).gather(-1, index)).sum(-1).mean(1)
    predicted = moves.gather(2, index[..., None, None].expand(*index.shape, 2, 2))
    target = selected[:, None]
    eligible = (target.norm(dim=-1) > 0).float()
    fraction = eligible / eligible.sum(-1, keepdim=True).clamp_min(1.)
    angle = (1. - F.cosine_similarity(predicted, target, dim=-1)) * fraction
    radius = (predicted.norm(dim=-1) - target.norm(dim=-1)).square() * fraction
    size = (weight * radius.sum(-1)).sum(-1).mean(1)
    direction = (weight * angle.sum(-1)).sum(-1).mean(1)
    signed = design.flatten(2) @ slope.transpose(2, 3).flatten(1, 2)
    point = F.smooth_l1_loss(signed.asinh(), observations.asinh(), reduction="none")
    response = (point.sum(-1) * valid).sum(-1) / valid.sum(-1).clamp_min(1.) / observations.size(-1)
    return dict(group=group, direction=direction, radius=size, response=response)
