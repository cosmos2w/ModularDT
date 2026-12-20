"""Source-balanced compatibility, flow matching and coupled first-proposal ordering."""

import torch

from .joint_network import integrate, project
from .joint_network_decisions import TERMS, decisions

LOSS_TERMS = (
    "measured_discrete", "measured_flow", "measured_order",
    "auxiliary_measured_discrete", "auxiliary_measured_flow", "weak_discrete", "weak_flow", "weak_order",
)
SOURCE_MEASURED, AUXILIARY_MEASURED, AUXILIARY_TEACHER = range(3)
CLEARANCE = "Routed_Guarded_Clearance"


def clearance_loss(proposal, scales, final, constraints):
    """Bound relative separation deficits for live pairs and protected locations."""
    reference = constraints["reference"]
    dims = reference.shape[-1]
    positions = reference + (proposal * scales)[..., :dims]
    positions = positions.clamp(constraints["lower"], constraints["upper"])
    offset = positions[:, :, None] - positions[:, None, :]
    gap = (1 - offset.norm(dim=-1) / constraints["spacing"]).relu()
    live = final[:, :, None] & final[:, None, :]
    pair = torch.where(live.triu(diagonal=1), gap.square(), 0.).sum((1, 2))
    distance = (positions[:, :, None] - constraints["sites"][:, None]).norm(dim=-1)
    deficit = (1 - distance / constraints["clearance"]).relu()
    nearest = torch.where(constraints["required"][:, None], deficit, 0.).amax(-1)
    site = torch.where(final, nearest.square(), 0.).sum(-1)
    return -torch.expm1(-4 * (pair + site))



def weights(use_order):
    return (1 / 1.2, 1 / 1.2, 0.1 / 1.2 if use_order else 0.,
            0.2 / 1.2, 0.2 / 1.2, 0.2 / 1.2, 0.2 / 1.2, 0.02 / 1.2)


def compatible(model, batch):
    """Score only the licensed discrete choices and the actual projected velocity target."""
    source, target = batch["source"], batch["event"]
    context = model.encode(source, batch["scales"])
    # Weak edits provide a conditional same-inventory likelihood. Only measured records can train the inventory law.
    keep_inventory = batch["origin"] == AUXILIARY_TEACHER
    event, terms, _ = decisions(model, context, source, given=target, keep_inventory=keep_inventory)
    mismatch = ((event["final"] != target["final"]).any(1) |
                (event["active"] != target["active"]).any((1, 2)))
    nll = batch["time"].new_zeros(batch["time"].shape)
    eligible = torch.zeros_like(mismatch)
    for name in TERMS:
        value, mask = terms[name]
        mismatch = mismatch | ~torch.isfinite(value)
        nll = nll + torch.where(mask, value, 0.)
        eligible = eligible | mask
    projector = batch["projector"]
    origin = project(projector, batch["noise"])
    truth = batch["target"] - origin
    current = origin + batch["time"][:, None, None] * truth
    action = model.prepare_action(context, event["final"], event["active"], batch["reference"], projector)
    estimate = model.velocity(action, current, batch["time"])
    rank = projector.diagonal(dim1=-2, dim2=-1).sum(1).round()
    flow = (estimate - truth).square().sum((1, 2)) / rank.clamp_min(1)
    values = torch.stack((nll, flow), -1).masked_fill(mismatch[:, None], torch.nan)
    return values, torch.stack((eligible, rank > 0), -1)


def order_score(difference, first, second):
    """Normalize the aligned proposal displacement by the measured action separation."""
    return 2 * (difference * (first - second)).sum((1, 2)) / (difference.square().sum((1, 2)) + 1e-8)


def comparison(model, batch, *, return_trace=False, return_proposal=False):
    """Integrate both demands on one discrete event and the same projected noise."""
    context = model.encode(batch["source"], batch["scales"])
    outcome = integrate(model, context, batch["final"], batch["active"], batch["reference"], batch["projector"],
                        batch["noise"], return_trace=return_trace)
    proposal = outcome[0] if return_trace else outcome
    first, second = proposal.reshape(-1, 2, *proposal.shape[1:]).unbind(1)
    score = order_score(batch["difference"], first, second)
    if return_trace:
        return score, context, outcome
    return (score, proposal) if return_proposal else score


def contributions(model, batch, kind):
    """Each record has an explicit source weight and an eligibility flag for diagnostics."""
    origin, live = batch["origin"], batch["record_valid"]
    if kind == "positive":
        (nll, flow), (nll_ok, flow_ok) = (tensor.unbind(1) for tensor in compatible(model, batch))
        nll = torch.where(live, nll, 0.)
        flow = torch.where(live, flow, 0.)
        base = (origin == SOURCE_MEASURED) & live
        extra = (origin == AUXILIARY_MEASURED) & live
        weak = (origin == AUXILIARY_TEACHER) & live
        zero = nll.new_zeros(nll.shape)
        missing = torch.zeros_like(live)
        values = (torch.where(base, nll / 8, 0.), torch.where(base, flow / 8, 0.), zero,
                  torch.where(extra, nll, 0.), torch.where(extra, flow, 0.),
                  torch.where(weak, nll, 0.), torch.where(weak, flow, 0.), zero)
        eligible = (base & nll_ok, base & flow_ok, missing, extra & nll_ok, extra & flow_ok,
                    weak & nll_ok, weak & flow_ok, missing)
        order = torch.zeros((2, 3), dtype=torch.int64, device=live.device)
    else:
        if "separation" in batch:
            score, proposal = comparison(model, batch, return_proposal=True)
            penalty = clearance_loss(proposal, batch["scales"], batch["final"], batch["separation"])
        else:
            score = comparison(model, batch)
        loss = (0.5 - score).clamp_min(0).square()
        base = (origin == SOURCE_MEASURED) & live
        weak = (origin == AUXILIARY_TEACHER) & live
        zero = loss.new_zeros(loss.shape)
        missing = torch.zeros_like(live)
        values = (zero, zero, torch.where(base, loss, 0.), zero, zero, zero, zero, torch.where(weak, loss, 0.))
        eligible = (missing, missing, base, missing, missing, missing, missing, weak)
        order = torch.stack([torch.stack((mask.sum(), (mask & (score > 0)).sum(), (mask & (score == 0)).sum()))
                             for mask in (base, weak)])
    if "separation" in batch:
        # One vote per measured pair. Auxiliary teacher labels keep their original weight.
        extra = torch.where(base, penalty.reshape(-1, 2).mean(-1), 0.) if kind == "order" else zero
        values += (extra,)
        eligible += (base if kind == "order" else missing,)
    return torch.stack(values, -1), torch.stack(eligible, -1), order
