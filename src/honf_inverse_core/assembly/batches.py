"""Sample training pairs and align all supervised columns to the same noise slots."""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

from ..models.matching import token_assignment
from ..models.rectified_flow import flow_interpolation
from .bank import TrainingBank
from .types import Public


@dataclass(frozen=True)
class Batch:
    public: Public
    count: Tensor
    control: Tensor
    members: Tensor
    active: Tensor
    clamped: Tensor
    queries: Tensor
    time: Tensor
    member_target: Tensor
    query_target: Tensor
    valid: Tensor
    assignment: Tensor
    strength: Tensor
    ids: Tensor

    def to(self, device):
        return Batch(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


def align_slots(noise: Tensor, clean: Tensor, free: Tensor, groups: Tensor | None = None) -> Tensor:
    """Return clean column indices per noise slot. Fixed and padded slots stay in place.

    Run the existing Hungarian primitive on CPU, batching groups of equal size.
    Only one exchangeability class occurs in the first adapter.
    """
    index = torch.arange(clean.size(1)).expand(clean.shape[:2]).clone()
    masks = [free] if groups is None else [(groups == label) & free for label in groups[free].unique()]
    for mask in masks:
        sizes = mask.sum(1)
        for size in sizes.unique().tolist():
            if size < 2:
                continue
            rows = (sizes == size).nonzero().flatten()
            slots = mask[rows].nonzero()[:, 1].reshape(-1, size)
            selected = (rows[:, None], slots)
            match = token_assignment(noise[selected], clean[selected], method="hungarian")
            index[selected] = slots.gather(1, match.argmax(-1))
    return index


@dataclass(frozen=True)
class Draws:
    rows: Tensor
    requests: Tensor
    free_count: Tensor
    free_control: Tensor
    fixed_slot: Tensor

    def select(self, sl):
        return Draws(**{f.name: getattr(self, f.name)[sl] for f in fields(self)})


class Provider:
    """One independent CPU stream for the weighted visit law, masks, time and noise."""

    def __init__(self, bank: TrainingBank, seed: int):
        self.bank = bank
        self.rng = torch.Generator().manual_seed(seed)
        self.fixed_visits = 0
        self.counts = torch.tensor(bank.spec.counts)[bank.count]

    def state_dict(self):
        return {"rng": self.rng.get_state(), "fixed_visits": self.fixed_visits}

    def load_state_dict(self, state):
        self.rng.set_state(state["rng"])
        self.fixed_visits = state["fixed_visits"]

    def plan(self, epoch: int) -> Draws:
        bank = self.bank
        size = len(bank.weights)
        rows = torch.multinomial(bank.weights, size, replacement=True, generator=self.rng)
        request_u, choice, member_u, slot_u = torch.rand(4, size, generator=self.rng, dtype=torch.float64)
        requests = torch.tensor(
            [bank.requests[i][int(u * len(bank.requests[i]))] for i, u in zip(rows.tolist(), request_u.tolist())]
        )
        counts = self.counts[rows]
        if epoch <= 200:
            free_count = free_control = torch.zeros(size, dtype=torch.bool)
            supply = member_u < 0.5
        elif epoch <= 500:
            free_count = (choice < 0.5) | (choice >= 0.75)
            free_control = choice >= 0.5
            supply = member_u < 0.25
        else:
            free_count = (choice < 0.75) | (choice >= 0.875)
            free_control = (choice < 0.5) | (choice >= 0.875)
            supply = choice >= 0.875
        supply &= counts > 1
        alternate = (self.fixed_visits + supply.long().cumsum(0)) % 2 == 0
        self.fixed_visits += int(supply.sum())
        # A coordinate is monotone in its standardized bounded encoding.
        first = bank.members[rows, :, 0].masked_fill(bank.ids[rows] < 0, torch.inf).argmin(1)
        slot = torch.where(alternate, first, (slot_u * counts).long())
        return Draws(rows, requests, free_count, free_control, slot.masked_fill(~supply, -1))

    def batch(self, draw: Draws, supervision: str) -> Batch:
        bank, rows = self.bank, draw.rows
        if supervision not in ("Geometry", "HONF"):
            raise ValueError(f"Unknown assignment source {supervision!r}")
        count, control = bank.count[rows], bank.control[rows]
        active = bank.ids[rows] >= 0
        clamped = torch.arange(active.size(1)) == draw.fixed_slot[:, None]
        clean = bank.members[rows]
        fixed = (clean * clamped.unsqueeze(-1)).sum(1, keepdim=True)
        base = bank.public.select(draw.requests)
        allowed = base.allowed & (draw.free_count[:, None] | (torch.arange(len(bank.spec.counts)) == count[:, None]))
        public = replace(
            base,
            allowed=allowed,
            fixed=fixed,
            fixed_mask=clamped.any(1, keepdim=True),
            count=count.masked_fill(draw.free_count, -1),
            control=control.masked_fill(draw.free_control, -1),
        )
        noise = torch.randn(clean.shape, generator=self.rng)
        order = align_slots(noise, clean, active & ~clamped)
        aligned = clean.gather(1, order.unsqueeze(-1).expand_as(clean))
        time = torch.rand(len(rows), generator=self.rng)
        noise = torch.where(clamped.unsqueeze(-1), aligned, noise)
        members, target, _, _ = flow_interpolation(aligned, noise=noise, time=time)
        members = torch.where(clamped.unsqueeze(-1), aligned, members).masked_fill(~active.unsqueeze(-1), 0)
        reference = bank.queries[rows]
        queries, query_target, _, _ = flow_interpolation(
            reference, noise=torch.randn(reference.shape, generator=self.rng), time=time
        )
        composition = (bank.honf if supervision == "HONF" else bank.geometry)[rows]
        return Batch(
            public,
            count,
            control,
            members,
            active,
            clamped,
            queries,
            time,
            target,
            query_target,
            bank.valid[rows],
            composition.gather(2, order[:, None].expand_as(composition)),
            bank.strength[rows],
            bank.ids[rows].gather(1, order),
        )
