"""Extra public tensors and source-only information for constrained joint flow."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .local_objective import LocalBatch
from .local_types import LocalPublic, _LocalTensorRecord


@dataclass(frozen=True)
class Demand(_LocalTensorRecord):
    """Native lower/upper sides per term, field decoder and geometry supplied by the adapter.

    The structured terms follow LocalPublic.term_mask in the same order. Only
    local operations are evaluable on the supplied support. Zero scale marks an
    undefined residual. Positions use the same length units on both sides.
    """

    channel: Tensor
    bounds: Tensor
    present: Tensor
    closed: Tensor
    scale: Tensor
    local: Tensor
    field_offset: Tensor
    field_scale: Tensor
    axes: Tensor
    member_offset: Tensor
    member_scale: Tensor
    size: Tensor
    clearance: Tensor
    length: Tensor
    geometry: Tensor
    exact: Tensor


@dataclass(frozen=True)
class RevisionSource(_LocalTensorRecord):
    """Read-only starting records. Shares follow the *starting* member columns.

    A replay flag records provenance for auditing only. Strength is applied
    member mass before conditional normalization. No target fields belong here.
    """

    revision: Tensor
    members: Tensor
    fields: Tensor
    valid: Tensor
    strength: Tensor
    shares: Tensor
    prior: Tensor
    replay: Tensor

    @classmethod
    def direct(cls, public: LocalPublic):
        off = torch.zeros_like(public.active[:, 0])
        return cls(
            off,
            torch.zeros_like(public.fixed),
            torch.zeros_like(public.values),
            torch.zeros_like(public.observed),
            torch.zeros_like(public.measure),
            public.measure.new_zeros((*public.measure.shape, public.active.size(1))),
            off.clone(),
            off.clone(),
        )


@dataclass(frozen=True, kw_only=True)
class ConstrainedBatch(LocalBatch):
    demand: Demand
    source: RevisionSource

    def select(self, rows):
        def subset(value):
            if isinstance(value, Tensor):
                return value[rows]
            return None if value is None else value.select(rows)

        return type(self)(**{key: subset(value) for key, value in vars(self).items()})
