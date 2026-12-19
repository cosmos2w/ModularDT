"""Normalized discrete factorization shared by teacher forcing and sampling."""

import torch

# kind index = birth + 2 * removal. The extra final slot is reserved for a birth.
KINDS = ("no inventory change", "addition", "removal", "replacement")
TERMS = ("hold", "inventory", "survivors", "occupancy", "power_activity", "position_activity", "flow")


def _choose(logits, valid, given, uniform):
    """Sample a masked categorical in its stated order or score a supplied outcome."""
    masked = logits.masked_fill(~valid, -torch.inf)
    logp = masked.log_softmax(-1)
    if given is None:
        cdf = logp.exp().double().cumsum(-1)
        index = (cdf <= uniform[..., None] * cdf[..., -1:]).sum(-1).clamp_max(cdf.shape[-1] - 1)
    else:
        index = given
    value = -logp.gather(-1, index[..., None]).squeeze(-1)
    return index, value, (valid.sum(-1) > 1), logp


def power_support(subsets, source, final, enabled):
    """Capacity test for a whole subset of paying survivors and any new member.

    Sums are physical FP64. A single free power at unchanged fixed inventory
    cannot change when every other value is copied exactly.
    """
    possible = final[:, :-1] & source["free"][:, :-1, 2]
    excluded = (~possible).float() @ subsets.T
    original = source["power"][:, :-1] * final[:, :-1]
    copied = original.sum(1, keepdim=True) - original @ subsets.T.double()
    size = subsets.sum(-1)[None, :] + final[:, -1:]
    lo, hi = source["bounds"].double().unbind(1)
    # Per-member limits apply to all surviving active powers and the birth.
    low = copied + size.double() * source["limits"][:, 0:1]
    high = copied + size.double() * source["limits"][:, 1:2]
    valid = (excluded == 0) & (low <= hi[:, None] + 1e-8) & (high >= lo[:, None] - 1e-8)
    same = (final == source["present"]).all(1, keepdim=True)
    fixed = source["fixed"][:, None]
    valid &= ~(same & fixed & (size == 1))
    motion_available = (final[..., None] & source["free"][..., :2]).any((1, 2))
    valid &= ~(same & ~motion_available[:, None] & (size == 0))
    return torch.where(enabled[:, None], valid, subsets.sum(-1)[None] == 0)


def _motion(logits, allowed, required, given, uniform):
    """Product of four-way axis laws, conditioned on at least one move when required.

    The first nonempty member has probability proportional to the preceding
    all-zero probability times its own nonzero mass. Following members are free.
    """
    support = torch.stack((torch.ones_like(allowed[..., 0]), allowed[..., 0], allowed[..., 1],
                           allowed.all(-1)), -1)
    logp = logits.masked_fill(~support, -torch.inf).log_softmax(-1)
    no_move = logp[..., 0]
    # Use a finite sentinel only inside the logsumexp, to avoid all-inf gradients
    # on immutable rows. Exclude those rows exactly from the first-mover law.
    nonzero = torch.logsumexp(logp[..., 1:].clamp_min(-1e30), -1)
    first = torch.cumsum(no_move, 1) - no_move + nonzero
    possible = allowed.any(-1)
    first = first.masked_fill(~possible, -torch.inf)
    first = torch.where(required[:, None], first, torch.zeros_like(first))
    normalizer = torch.where(required, first.logsumexp(1), 0.)
    if given is None:
        start = _choose(first, torch.isfinite(first), None, uniform[:, 0])[0]
        slots = torch.arange(logits.shape[1], device=logits.device)[None]
        force = required[:, None] & (slots == start[:, None])
        before = required[:, None] & (slots < start[:, None])
        choice = support.clone()
        choice[..., 0] &= ~force
        choice[..., 1:] &= ~before[..., None]
        indices = _choose(logits, choice, None, uniform[:, 1:])[0]
    else:
        indices = given[..., 0].long() + 2 * given[..., 1].long()
    nll = -logp.gather(-1, indices[..., None]).squeeze(-1).sum(1) + normalizer
    nll = nll.masked_fill(required & (indices.sum(1) == 0), torch.inf)
    active = torch.stack((indices % 2 != 0, indices >= 2), -1)
    return active, nll, allowed.sum((1, 2)) > required.long()


def decisions(model, context, source, *, given=None, uniforms=None, keep_inventory=False):
    """Compute the same factors for a recorded legal edit or a fresh draw."""
    if (given is None) == (uniforms is None):
        raise ValueError("Supply recorded choices or independent uniforms")
    batch, slots = source["present"].shape
    device = source["present"].device
    row = torch.arange(batch, device=device)
    ix = torch.arange(slots, device=device)
    socket = source["socket"]
    occupied = source["present"]
    terms, probabilities = {}, {}

    def factor(name, logits, valid, enabled, fallback):
        if given is None:
            candidate = None
        else:
            candidate = torch.where(enabled, given[name], fallback)
        valid = torch.where(enabled[:, None], valid, torch.arange(logits.shape[-1], device=device) == fallback[:, None])
        choice, nll, eligible, logp = _choose(logits, valid, candidate, None if given is not None else uniforms[name])
        terms[name] = (nll, enabled & eligible)
        if given is None:
            probabilities[name] = logp.exp()
        return choice

    zero = torch.zeros(batch, device=device, dtype=torch.long)
    allowed = source["allowed"]
    if keep_inventory:
        allowed = allowed.clone()
        allowed[:, 1:] = False
    can_edit = allowed.any((1, 2))
    score = model.hold(context.pooled).squeeze(-1)
    hold = factor("hold", torch.stack((torch.zeros_like(score), score), 1),
                  torch.stack((can_edit, torch.ones_like(can_edit)), 1), ~socket, zero).bool()
    editing = ~hold & ~socket
    kind = factor("inventory", model.inventory(context.pooled), allowed.any(-1), editing, zero)
    # Only the selected survivor-count bucket is scored. One column denotes no deletion.
    candidates = occupied[:, None, :] & (ix[None, :, None] != ix[None, None, :])
    candidates[:, :, -1] = (kind % 2 == 1)[:, None]
    deleted = factor("survivors", model.set_score(context, occupied, candidates),
                     allowed[row, kind], editing, zero + slots - 1)
    continuous = candidates[row, deleted]
    patterns = source["patterns"]
    selected = factor("occupancy", model.set_score(context, occupied, patterns),
                      source["pattern_valid"], socket, zero)
    final = torch.where(socket[:, None], patterns[row, selected], continuous)
    features = model.activity_features(context, final, occupied)
    funding = power_support(model.subsets, source, final, editing)
    payment = factor("power_activity", model.power_scores(features, final), funding, editing, zero)
    powers = torch.cat((model.subsets[payment].bool(), final[:, -1:] & editing[:, None]), 1)
    unlocked = source["free"][..., :2] & (occupied & final & editing[:, None])[..., None]
    required = editing & (kind == 0) & ~powers.any(1)
    positions, loss, eligible = _motion(
        model.position_scores(features, powers), unlocked, required,
        given["active"][..., :2] & occupied[..., None] if given is not None else None,
        None if given is not None else uniforms["position_activity"],
    )
    positions[:, -1, :] = (final[:, -1] & editing)[:, None]
    active = torch.cat((positions, powers[..., None]), 2)
    terms["position_activity"] = (loss, eligible & editing)
    event = dict(hold=hold, inventory=kind, survivors=deleted, occupancy=selected,
                 power_activity=payment, active=active, final=final)
    return event, terms, probabilities
