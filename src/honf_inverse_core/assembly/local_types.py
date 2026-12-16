"""Public tensors and states for the fixed-inventory local assembly flow."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LocalSpec:
    spatial_dim: int
    member_dim: int
    field_dim: int
    member_types: int
    term_dim: int
    condition_dim: int
    context_dims: tuple[int, ...] = ()

    def __post_init__(self):
        if not 0 < self.spatial_dim <= self.member_dim:
            raise ValueError("Member records must start with the declared position coordinates")
        if min(self.field_dim, self.member_types, self.term_dim) <= 0 or self.condition_dim < 0:
            raise ValueError("Invalid field, inventory, term or condition dimensions")
        if any(width <= 0 for width in self.context_dims):
            raise ValueError("Context blocks must have positive widths")


class _LocalTensorRecord:
    def to(self, device):
        item = {name: value.to(device) if value is not None else None for name, value in vars(self).items()}
        return type(self)(**item)

    def select(self, rows):
        item = {name: value[rows] if value is not None else None for name, value in vars(self).items()}
        return type(self)(**item)


@dataclass(frozen=True)
class LocalPublic(_LocalTensorRecord):
    """Batched case-encoded request with no factual design or availability labels.

    Support may store two nonnegative ordered roles ``[B,Q,T,2]`` even at
    overlapping locations. Signed ``[B,Q,T]`` represents disjoint roles.
    Only ``observed`` field values and supplied (non-free, active) member
    variables carry values. Zero measure represents padded locations.
    """

    terms: Tensor
    term_mask: Tensor
    support: Tensor
    global_terms: Tensor
    positions: Tensor
    measure: Tensor
    observed: Tensor
    values: Tensor
    member_types: Tensor
    active: Tensor
    fixed: Tensor
    free: Tensor
    condition: Tensor
    exchange_group: Tensor | None = None

    def validate(self, spec: LocalSpec) -> None:
        """Check only publicly supplied values and dimensions."""
        if self.measure.ndim != 2 or self.active.ndim != 2 or self.term_mask.ndim != 2:
            raise ValueError("Public measures, active slots and term masks must be batched matrices")
        batch, query_count = self.measure.shape
        member_count, term_count = self.active.shape[1], self.term_mask.shape[1]
        if batch < 1 or query_count < 1 or member_count < 1:
            raise ValueError("A public batch needs at least one query and one member slot")
        expected = {
            "terms": (batch, term_count, spec.term_dim),
            "term_mask": (batch, term_count),
            "global_terms": (batch, term_count),
            "positions": (batch, query_count, spec.spatial_dim),
            "observed": (batch, query_count, spec.field_dim),
            "values": (batch, query_count, spec.field_dim),
            "member_types": (batch, member_count),
            "active": (batch, member_count),
            "fixed": (batch, member_count, spec.member_dim),
            "free": (batch, member_count, spec.member_dim),
            "condition": (batch, spec.condition_dim),
        }
        if self.exchange_group is not None:
            expected["exchange_group"] = (batch, member_count)
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"Public {name} must have shape {shape}")
        shape = (batch, query_count, term_count)
        if self.support.shape not in (shape, (*shape, 2)):
            raise ValueError("Public support must have one signed or two ordered roles per query and term")
        for name in ("term_mask", "global_terms", "observed", "active", "free"):
            if getattr(self, name).dtype != torch.bool:
                raise ValueError(f"Public {name} must be boolean")
        for name in ("member_types", "exchange_group"):
            value = getattr(self, name)
            if value is not None and value.dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Public {name} must be integer")
        member_types = self.member_types[self.active]
        if ((member_types < 0) | (member_types >= spec.member_types)).any():
            raise ValueError("An active slot has a type outside the declared vocabulary")
        if not self.measure.isfinite().all() or (self.measure < 0).any():
            raise ValueError("Public query measures must be finite and nonnegative")
        query_present = self.measure > 0
        if (self.observed & ~query_present[..., None]).any():
            raise ValueError("A padded query cannot supply an observation")
        support = self.support[query_present[..., None] & self.term_mask[:, None]]
        supplied = {
            "terms": self.terms[self.term_mask],
            "support": support,
            "positions": self.positions[query_present],
            "values": self.values[self.observed],
            "fixed": self.fixed[self.active[..., None] & ~self.free],
            "condition": self.condition,
        }
        for name, values in supplied.items():
            if not values.isfinite().all():
                raise ValueError(f"Public {name} contains a nonfinite supplied value")
        if self.support.ndim == 4 and (support < 0).any():
            raise ValueError("Ordered public supports must be nonnegative")


@dataclass(frozen=True)
class LocalInitial(_LocalTensorRecord):
    """Adapter-supplied random design and field noise in flow units."""

    members: Tensor
    fields: Tensor


def normalized_measure(measure: Tensor) -> Tensor:
    total = measure.sum(dim=1, keepdim=True)
    return measure / total.masked_fill(total == 0, 1)


def clamp_members(public: LocalPublic, members: Tensor) -> Tensor:
    return torch.where(public.free, members, public.fixed).masked_fill(~public.active[..., None], 0)


def clamp_fields(public: LocalPublic, fields: Tensor) -> Tensor:
    return torch.where(public.observed, public.values, fields).masked_fill(public.measure[..., None] <= 0, 0)
