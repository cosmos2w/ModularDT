"""Unranked eight-step Euler sampling from a complete public random start."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .local_network import LocalAssemblyNetwork, LocalPrediction
from .local_types import LocalInitial, LocalPublic, clamp_fields, clamp_members

_STEPS = 8


@dataclass(frozen=True)
class LocalFrame:
    step: int
    time: Tensor
    members: Tensor
    fields: Tensor
    prediction: LocalPrediction


@dataclass(frozen=True)
class LocalSample:
    members: Tensor
    fields: Tensor
    frames: tuple[LocalFrame, ...]


@torch.no_grad()
def sample_local(
    model: LocalAssemblyNetwork,
    public: LocalPublic,
    initial: LocalInitial,
    *,
    intervene: bool = False,
    capture: bool = False,
) -> LocalSample:
    """Integrate the free variables with no teacher, physical replay or random draws."""
    public.validate(model.spec)
    if initial.members.shape != public.fixed.shape or initial.fields.shape != public.values.shape:
        raise ValueError("The public random start must match the supplied inventory and query support")
    members = clamp_members(public, initial.members)
    fields = clamp_fields(public, initial.fields)
    if not members.isfinite().all() or not fields.isfinite().all():
        raise ValueError("The public random start contains a nonfinite active value")

    frames = []
    for step in range(_STEPS):
        time = members.new_full((members.shape[0],), step / _STEPS)
        mix_assignment = 0.25 if intervene and step >= _STEPS - 2 else 0.0
        prediction = model(public, members, fields, time, mix_assignment=mix_assignment, capture=capture)
        if capture:
            frames.append(LocalFrame(step, time, members, fields, prediction))
        members = clamp_members(public, members + prediction.member_velocity / _STEPS)
        fields = clamp_fields(public, fields + prediction.field_velocity / _STEPS)
    return LocalSample(members, fields, tuple(frames))
