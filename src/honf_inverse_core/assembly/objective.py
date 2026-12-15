"""Per-example flow, classification and support losses for both generators."""

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from .batches import Batch
from .types import Normalization

# Each entry is a separately recorded contribution. The invalid path is 5% of the field path.
TERMS = {
    "design": (1.0, "Mean squared velocity error on free member coordinates and attributes"),
    "field": (0.5, "Measured-valid physical field velocity error"),
    "neutral": (0.025, "Neutral-fill velocity error where observations are unavailable"),
    "context_member": (0.25 / 3, "Module context velocity error on variable channels"),
    "context_environment": (0.25 / 3, "Environment context velocity error on variable channels"),
    "context_message": (0.25 / 3, "Receiver message velocity error on variable channels"),
    "count": (0.25, "Categorical cross entropy for free count only"),
    "control": (0.25, "Categorical cross entropy for free control conditional on count"),
    "assignment": (0.2, "Positive-mass multi-member cross entropy on aligned columns"),
    "strength_member": (0.025, "Squared error of total member read strength"),
    "strength_environment": (0.025, "Squared error of total environment read strength"),
    "valid": (0.05, "Binary cross entropy for observation availability"),
    "geometry": (0.1, "Squared normalized negative margins at the estimated clean state times time squared"),
}

DIAGNOSTICS = {
    "eligible_assignments": ("query rows", "Positive member mass with at least two active members"),
    "empty_assignments": ("query rows", "Queries with zero member mass"),
    "missing_fields": ("query rows", "Unavailable physical references"),
    "free_counts": ("examples", "Unspecified counts"),
    "free_controls": ("examples", "Unspecified operating categories"),
    "fixed_members": ("records", "Supplied complete members"),
    "member_mass": ("read strength", "Mean measured member strength"),
    "environment_mass": ("read strength", "Mean measured environment strength"),
}


def weighted_mean(error, weight):
    mass = weight.sum(1)
    return ((error * weight).sum(1) / mass.clamp_min(torch.finfo(error.dtype).tiny)).mean()


def losses(model, batch: Batch, norm: Normalization, geometry_penalty: Callable[[Tensor, Tensor], Tensor]):
    public = batch.public
    out = model(
        public, batch.count, batch.control, batch.members, batch.active, batch.clamped, batch.queries, batch.time
    )
    free = batch.active & ~batch.clamped
    unknown_count, unknown_control = public.count < 0, public.control < 0
    member_error = (out.member_velocity - batch.member_target).square().mean(-1)
    result = {"design": weighted_mean(member_error, free.float())}
    query_error = (out.query_velocity - batch.query_target).square()
    widths = [model.spec.field_dim] + [model.spec.context_dim] * 3
    blocks = query_error.split(widths, dim=-1)
    variable = norm.query_variable.split(widths)
    measure = public.measure
    names = ("field", "context_member", "context_environment", "context_message")
    for name, block, mask in zip(names, blocks, variable, strict=True):
        error = (block * mask).sum(-1) / mask.sum().clamp_min(1)
        if name == "field":
            result[name] = weighted_mean(error, measure * batch.valid)
            result["neutral"] = weighted_mean(error, measure * ~batch.valid)
        else:
            result[name] = weighted_mean(error, measure)
    # Prescribed choices have no categorical supervision. Do not even apply AdamW
    # to the unused classifier parameters in the fully prescribed phase.
    for name, unknown, target in (("count", unknown_count, batch.count), ("control", unknown_control, batch.control)):
        if unknown.any():
            logits = model.count_logits(public) if name == "count" else model.control_logits(public, batch.count)
            result[name] = F.cross_entropy(logits[unknown], target[unknown], reduction="sum") / len(target)
        else:
            result[name] = query_error.new_zeros(())
    positive = batch.strength[..., 0] > 0
    eligible = positive & (batch.active.sum(1, keepdim=True) > 1)
    ce = -(batch.assignment * out.assignment.clamp_min(1e-30).log()).sum(-1)
    result["assignment"] = weighted_mean(ce, measure * eligible)
    for i, role in enumerate(("member", "environment")):
        result["strength_" + role] = weighted_mean((out.strength[..., i] - batch.strength[..., i]).square(), measure)
    availability = F.binary_cross_entropy_with_logits(out.valid_logits, batch.valid.float(), reduction="none")
    result["valid"] = weighted_mean(availability, measure)
    estimated = batch.members + (1 - batch.time[:, None, None]) * out.member_velocity * free.unsqueeze(-1)
    result["geometry"] = (batch.time.square() * geometry_penalty(norm.decode(estimated), batch.active)).mean()
    diagnostics = {
        "eligible_assignments": eligible.sum(),
        "empty_assignments": (~positive).sum(),
        "missing_fields": (~batch.valid).sum(),
        "free_counts": unknown_count.sum(),
        "free_controls": unknown_control.sum(),
        "fixed_members": batch.clamped.sum(),
        "member_mass": weighted_mean(batch.strength[..., 0], measure),
        "environment_mass": weighted_mean(batch.strength[..., 1], measure),
    }
    return result, diagnostics


def contributions(raw, definitions):
    """Use the run's saved ordered list for differentiable accumulation."""
    terms = {name: raw[name] * definitions["terms"][name]["weight"] for name in definitions["training_loss_order"]}
    return terms, sum(terms.values())
