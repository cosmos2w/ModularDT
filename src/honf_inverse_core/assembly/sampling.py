"""Eight uncorrected Euler updates. No scoring, witness lookup or teacher dependencies."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .types import Normalization, Public


@dataclass(frozen=True)
class Frame:
    step: int
    members: Tensor
    fields: Tensor
    # A step >0 shows the actual exchange used to update the previous state.
    assignment: Tensor
    proposals: Tensor | None
    availability: Tensor
    strength: Tensor


@dataclass(frozen=True)
class Sample:
    count: Tensor
    control: Tensor
    active: Tensor
    clamped: Tensor
    frames: list[Frame]
    permutation: Tensor | None


def reverse_free(active: Tensor, clamped: Tensor) -> Tensor:
    """A consistent within-example permutation, with all fixed and padded columns unchanged."""
    free = active & ~clamped
    index = torch.arange(active.size(1), device=active.device).expand_as(active)
    # In generated inventories, supplied members are a prefix and padding a suffix.
    return torch.where(free, clamped.sum(1, keepdim=True) + active.sum(1, keepdim=True) - 1 - index, index)


def _choose(fixed, logits, rng):
    selected = fixed.clone()
    unknown = fixed < 0
    if unknown.any():
        probs = logits()[unknown].softmax(-1).cpu()
        selected[unknown] = torch.multinomial(probs, 1, generator=rng).squeeze(1).to(fixed.device)
    return selected


@torch.no_grad()
def sample(model, public: Public, norm: Normalization, *, seed: int, intervene: bool = False) -> Sample:
    """Work only from public conditions. The adapter restores exact supplied values on export."""
    spec = model.spec
    device = public.terms.device
    rng = torch.Generator().manual_seed(seed)
    ci = _choose(public.count, lambda: model.count_logits(public).masked_fill(~public.allowed, -torch.inf), rng)
    ui = _choose(public.control, lambda: model.control_logits(public, ci), rng)
    counts = torch.tensor(spec.counts, device=device)[ci]
    controls = torch.tensor(spec.controls, dtype=torch.float64, device=device)[ui]
    b, q = public.measure.shape
    width = int(counts.max())
    index = torch.arange(width, device=device)
    active = index < counts[:, None]
    clamped = index < public.fixed_mask.sum(1, keepdim=True)
    if (clamped & ~active).any() or (counts < public.fixed_mask.sum(1)).any():
        raise ValueError("Inventory cannot hold the supplied records")
    permutation = reverse_free(active, clamped) if intervene else None
    queries = torch.randn(b, q, spec.query_dim, generator=rng).to(device)
    # CPU normal kernels can change stream layout with tensor size. A slot at a
    # time gives paired requests shared noise even if their sampled counts differ.
    members = torch.stack([torch.randn(b, spec.member_dim, generator=rng) for _ in range(width)], dim=1).to(device)
    members[~active] = 0
    members[clamped] = public.fixed[public.fixed_mask]
    frames = []

    def record(step, output):
        channels = slice(0, spec.field_dim)
        fields = norm.query_mean[channels] + norm.query_std[channels] * queries[..., channels]
        frames.append(
            Frame(
                step,
                norm.decode(members),
                fields,
                output.assignment,
                output.proposals,
                output.valid_logits.sigmoid(),
                output.strength,
            )
        )

    for step in range(8):
        time = members.new_full((b,), step / 8)
        out = model(public, ci, ui, members, active, clamped, queries, time, permutation=permutation)
        if step == 0:
            record(0, out)
        members = torch.where((active & ~clamped).unsqueeze(-1), members + out.member_velocity / 8, members)
        queries = queries + out.query_velocity / 8
        if step + 1 in (2, 4, 8):
            record(step + 1, out)
    return Sample(counts, controls, active, clamped, frames, permutation)
