"""Ordered loss terms with fixed scheduled family weights."""

from math import log

import torch
from torch.nn import functional as F

from .relocation_editor import preference_shift

TERMS = (("group", 1.0), ("move", 1.0), ("switch", 0.25))


def exchange_penalty(scores, conditional, rule):
    """Scores end in (request, action). Each action has its own requested sign.

    Half the original log-odds margin per action preserves the combined margin.
    The motion control also enforces the preference at fixed group membership.
    """
    if rule == "relative":
        return F.softplus(log(2.0) - preference_shift(scores))

    def separate(values):
        first = values[..., 0, 0] - values[..., 1, 0]
        second = values[..., 1, 1] - values[..., 0, 1]
        return 0.5 * (F.softplus(log(2.0) - 2 * first) + F.softplus(log(2.0) - 2 * second))

    if rule == "bidirectional":
        return separate(scores)
    if rule == "conditional":
        return 0.5 * (separate(scores) + separate(conditional))
    raise ValueError("Unknown preference objective")


def signed_motion_penalty(model, output, targets):
    """Favor the archived displacement under the goal it serves better.

    The comparison fixes the physical movement and its group. Neither the
    group softmax nor the motion Jacobian can supply this difference.
    """
    index = targets["signed_indices"][:, None, None].expand(-1, 2, 1)
    delta = targets["signed_delta"][:, None, None]
    density = model.likelihood(output, index, delta).squeeze(-1)
    advantage = targets["signed_direction"] * (density[:, 0] - density[:, 1])
    return F.softplus(log(2.0) - 2 * advantage) * targets["signed_active"]


def editor_losses(model, state, targets, *, preference="relative"):
    """Compute both goals together and mix separate measured and forecast menus.

    Targets use axes family, source, selected movement (two preferred, two
    reversing). No target action or observed-group mask enters the forward call.
    """
    output = model(state, targets["requests"])
    logits = output[0]
    index = targets["indices"]
    batch, sources, _ = index.shape
    expanded = index.flatten(1)[:, None].expand(-1, 2, -1)
    delta = targets["delta"].flatten(1, 2)[:, None]
    log_q = model.likelihood(output, expanded, delta).view(batch, 2, sources, 4)
    mask = targets["tested"]
    active = targets["active"]
    eligible = mask.any(-1)
    # An empty menu has zero weight. Use the deployment normalization there
    # so an empty logsumexp cannot inject NaNs into the backward pass.
    scores = logits[:, :, None].masked_fill(~(mask | ~eligible[..., None])[:, None], -torch.inf)
    chosen = scores.log_softmax(-1).gather(-1, index[:, None].expand(-1, 2, -1, -1))
    chosen = chosen.masked_fill(~torch.isfinite(chosen), 0.0)
    paired = model.groups[index].diff(dim=-1).squeeze(-1) != 0
    preferred = active[..., :2]
    group = -chosen[..., :2].diagonal(dim1=1, dim2=3)
    motion = -log_q[..., :2].diagonal(dim1=1, dim2=3) / (2 + 2 * paired[..., :2])
    scores = (chosen + log_q)[..., 2:].transpose(1, 2)
    shift = preference_shift(scores)
    conditional = log_q[..., 2:].transpose(1, 2)
    switch = exchange_penalty(scores, conditional, preference) * active[..., 2]
    if "signed_active" in targets:
        extra = signed_motion_penalty(model, output, targets)
        switch = torch.stack((switch[:, 0], switch[:, 1] + extra), dim=1)
    components = torch.stack(((group * preferred).mean(-1), (motion * preferred).mean(-1), switch), -1)
    weights = eligible * components.new_tensor([0.25, 1.0])
    weights = weights / weights.sum(1, keepdim=True).clamp_min(0.25)
    means = (components * weights[..., None]).sum(1)
    return means, {
        "components": components,
        "weights": weights,
        "shift": shift,
        "logits": logits,
        "conditional": conditional,
        "differences": scores[..., 0, :] - scores[..., 1, :],
    }
