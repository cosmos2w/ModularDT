"""The sampler accepts only public tensors and TRAIN-wide calibration, never a witness."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor


@dataclass(frozen=True)
class Spec:
    term_dim: int
    member_dim: int
    field_dim: int
    context_dim: int
    spatial_dim: int
    counts: tuple[int, ...]
    controls: tuple[float, ...]

    @property
    def query_dim(self) -> int:
        return self.field_dim + 3 * self.context_dim


class TensorRecord:
    def to(self, device):
        return type(self)(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})


@dataclass(frozen=True)
class Public(TensorRecord):
    """Category indices use -1 for a free choice. Only supplied records occupy fixed slots."""

    terms: Tensor
    term_mask: Tensor
    support: Tensor
    positions: Tensor
    measure: Tensor
    fixed: Tensor
    fixed_mask: Tensor
    allowed: Tensor
    count: Tensor
    control: Tensor

    def select(self, rows):
        return Public(**{f.name: getattr(self, f.name)[rows] for f in fields(self)})


@dataclass(frozen=True)
class Normalization(TensorRecord):
    member_low: Tensor
    member_high: Tensor
    member_mean: Tensor
    member_std: Tensor
    query_mean: Tensor
    query_std: Tensor
    query_variable: Tensor

    def encode(self, raw: Tensor) -> Tensor:
        unit = (raw - self.member_low) / (self.member_high - self.member_low)
        return (torch.logit(unit, eps=1e-6) - self.member_mean) / self.member_std

    def decode(self, encoded: Tensor) -> Tensor:
        unit = torch.sigmoid(self.member_mean + encoded * self.member_std)
        return self.member_low + unit * (self.member_high - self.member_low)


@dataclass(frozen=True)
class Prediction:
    member_velocity: Tensor
    query_velocity: Tensor
    assignment: Tensor
    strength: Tensor
    valid_logits: Tensor
    proposals: Tensor | None = None
