"""Masked event probabilities with one optional birth or removal and no subset table."""

import torch

TERMS = ("hold", "inventory", "survivors")


def _choose(logits, valid, supplied, uniform):
    logp = logits.masked_fill(~valid, -torch.inf).log_softmax(-1)
    if supplied is None:
        accum = logp.double().exp().cumsum(-1)
        supplied = (accum <= uniform[:, None] * accum[:, -1:]).sum(-1).clamp_max(logp.shape[-1] - 1)
    # Differentiable indexed reads allow deterministic CUDA graph replay.
    chosen = logp[torch.arange(len(logp), device=logp.device), supplied]
    return supplied, -chosen, valid.sum(-1) > 1, logp


def decisions(model, context, source, *, given=None, uniforms=None, keep_inventory=False):
    """Use identical feasible event masks for sampling and teacher forcing."""
    if (given is None) == (uniforms is None):
        raise ValueError("Supply exactly one recorded event or matched uniform draws")
    occupied = source["present"]
    allowed = source["allowed"]
    batch, slots = occupied.shape
    device = occupied.device
    positions = torch.arange(slots, device=device)[None]
    birth_slot = positions == slots - 1
    zero = torch.zeros(batch, dtype=torch.long, device=device)
    terms, probabilities = {}, {}
    preserve = torch.as_tensor(keep_inventory, dtype=torch.bool, device=device).reshape(-1, 1, 1)
    unchanged = (torch.arange(4, device=device) == 0)[None, :, None]
    allowed = allowed & (~preserve | unchanged)

    def factor(name, logits, valid, enabled, fallback):
        supplied = None if given is None else torch.where(enabled, given[name].long(), fallback)
        valid = torch.where(enabled[:, None], valid, torch.arange(logits.shape[-1], device=device) == fallback[:, None])
        categorical = None if uniforms is None else uniforms.get(f"{name}_members")
        if categorical is not None:
            limit = torch.finfo(categorical.dtype).eps
            gumbel = -(-categorical.clamp(limit, 1. - limit).log()).log()
            supplied = (logits + gumbel).masked_fill(~valid, -torch.inf).argmax(-1)
        uniform = None if supplied is not None else uniforms[name]
        choice, nll, eligible, logp = _choose(logits, valid, supplied, uniform)
        terms[name] = (nll, enabled & eligible)
        if given is None:
            probabilities[name] = logp.exp()
        return choice

    editable = allowed.any((1, 2))
    score = model.hold(context.pooled).squeeze(-1)
    hold = factor("hold", torch.stack((torch.zeros_like(score), score), -1),
                  torch.stack((editable, torch.ones_like(editable)), -1),
                  torch.ones_like(editable), zero + 1).bool()
    inventory = factor("inventory", model.inventory_head(context.pooled), allowed.any(2), ~hold, zero)
    add, remove = inventory.remainder(2).bool(), inventory >= 2
    removal_scores = model.removal(context.tokens)[torch.arange(batch, device=device)[:, None], positions,
                                                   add[:, None].long()]
    permitted = allowed.gather(1, inventory[:, None, None].expand(batch, 1, slots)).squeeze(1)
    removed = factor("survivors", removal_scores, permitted, remove, zero + slots - 1)
    final = (occupied & ~(remove[:, None] & (positions == removed[:, None]))) | (add[:, None] & birth_slot)
    active = final[..., None] & source["free"] & ~hold[:, None, None]
    event = dict(hold=hold, inventory=inventory, survivors=removed, final=final, active=active)
    return event, terms, probabilities
