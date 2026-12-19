"""Likelihood on the selected record plus velocity error per free coordinate."""

import torch

from .inventory_decisions import TERMS, decisions
from .inventory_paths import apply_blocks, bridge


def objective(model, batch):
    source = batch["source"]
    target = batch["event"]
    context = model.encode(source)
    event, terms, _ = decisions(model, context, source, given=target)
    # Ground-truth masks must match the actual action support, even for forced coordinates.
    mismatched = ((event["final"] != target["final"]).any(1) |
                  (event["active"] != target["active"]).any((1, 2)))
    p = batch["projector"]
    rank = p.diagonal(dim1=-2, dim2=-1).sum((1, 2)).round()
    state, truth, direction, bend = bridge(batch["noise"], batch["target"], batch["time"], p,
                                           batch.get("schedule"))
    velocity = model.velocity(context, event["final"], event["active"], batch["reference"], state, batch["time"])
    residual = apply_blocks(p, velocity) - truth
    flow = residual.square().sum((1, 2)) / rank.clamp_min(1)
    terms["flow"] = (flow, rank > 0)
    values = torch.stack([terms[name][0] for name in TERMS], 1)
    eligible = torch.stack([terms[name][1] for name in TERMS], 1)
    mismatched |= ~torch.isfinite(values).all(1)
    values = values.masked_fill(~eligible, 0.).masked_fill(mismatched[:, None], torch.inf)
    with torch.no_grad():
        energy = direction.square().sum((1, 2))
        tangent = (bend * direction).sum((1, 2)) / energy.clamp_min(1e-12)
        perpendicular = bend - tangent[:, None, None] * direction
        count_change = event["final"].sum(1) - source["present"].sum(1)
        diagnostics = torch.stack((
            (count_change > 0).float(), (count_change < 0).float(),
            (event["inventory"] == 3).float(), event["hold"].float(), rank,
            (rank > 0).float(), (bend.square().sum((1, 2)) / energy.clamp_min(1e-12)).sqrt(),
            (perpendicular.square().sum((1, 2)) / energy.clamp_min(1e-12)).sqrt(),
            event["active"][:, :-1, :2].sum((1, 2)).float(), event["active"][:, :-1, 2].sum(1).float(),
        ), 1)
    return values, eligible, diagnostics
