"""E-anchored access rows and the row-local typed member read.

The directory stores only positive original-member entries in packed rows.
Its shortlist indices are discrete, while the access coefficients stored at
those indices remain connected to the applied final-cycle EM/EE tensors.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager
from contextvars import ContextVar
import math
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..content_hypergraph.query_chunks_v1 import slice_query_v1
from ..read_execution import read_execution, validate_read_mode
from .core import InteractionJointOutput, InteractionReusedMemberRoutingCore, _pack_work_counts, _tensor_version
from .primitives import build_joint_member_measure, prior_weighted_scores, read_probability


_decoder_execution = ContextVar("anchored_decoder_execution", default="checkpoint")
_training_execution = ContextVar("anchored_training_execution", default=False)
_retention_cutoff = ContextVar("anchored_retention_cutoff", default=None)
_checkpoint_integer_plans = ContextVar("anchored_checkpoint_integer_plans", default=False)
_applied_member_read_observer = ContextVar("anchored_applied_member_read_observer", default=None)
_applied_address_read_observer = ContextVar("anchored_applied_address_read_observer", default=None)
_MESSAGE_REUSE_MODES = ("coefficient_only", "receiver_specific")
_MESSAGE_CONTRAST_MODES = ("native", "off", "head_mean", "head_mean_norm_matched")
_MESSAGE_COUNT_KEYS = (
    "query_receiver_message_head_moment_entries",
    "query_receiver_message_value_pairs",
    "query_receiver_message_projection_rows",
)


@contextmanager
def observe_applied_member_reads(observer):
    """Observe one inference scope's coalesced original-member reads per query tile.

    Receives the prepared organization, query tile, sorted query/member keys,
    and applied coefficients. The observer treats these tensors as read-only.
    Each key is a flattened query position times the scene's total member
    count plus a slot on the concatenated M/E axis.
    """
    token = _applied_member_read_observer.set(observer)
    try:
        yield
    finally:
        _applied_member_read_observer.reset(token)


@contextmanager
def observe_applied_address_reads(observer):
    """Observe detached, uncoalesced donor paths of field read tiles in this scope.

    The packed read and donor indices carry the same semantics as the native
    trace. The last two arguments map paths into the live coalesced weights;
    observing a tile requires neither replay nor retaining a full trace.
    """
    token = _applied_address_read_observer.set(observer)
    try:
        yield
    finally:
        _applied_address_read_observer.reset(token)


@contextmanager
def anchored_training_execution(enabled: bool = False):
    """Opt into indexed reader operations and fused first-order CUDA FP32 training."""
    if type(enabled) is not bool:
        raise ValueError("Indexed training execution requires a boolean.")
    token = _training_execution.set(enabled)
    try:
        yield
    finally:
        _training_execution.reset(token)


def _sorted_union_inverse(ids: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """Rank only the occupied integer addresses, in the original sorted order."""
    if size > 8 * ids.numel():
        return torch.unique(ids, sorted=True, return_inverse=True)
    present = torch.zeros(size, dtype=torch.bool, device=ids.device)
    present.index_fill_(0, ids, True)
    keys = present.nonzero(as_tuple=False).flatten()
    ranks = ids.new_empty(size)
    ranks.index_copy_(0, keys, torch.arange(keys.numel(), device=ids.device))
    return keys, ranks[ids]


def _gather_scalar(values: Tensor, indices: Tensor) -> Tensor:
    # A single index dimension avoids general advanced-index sorting in backward.
    return values.index_select(0, indices) if _training_execution.get() else values[indices]


def _fused_reader(values: Tensor) -> bool:
    return (_training_execution.get() and values.is_cuda and values.dtype == torch.float32
            and values.shape[-1] == 128 and not torch.is_autocast_enabled())


@contextmanager
def anchored_checkpoint_integer_plans(enabled: bool):
    """Select checkpoint index reuse for controlled executor comparisons."""
    if type(enabled) is not bool:
        raise ValueError("Checkpoint integer-plan selection must be boolean.")
    token = _checkpoint_integer_plans.set(enabled)
    try:
        yield
    finally:
        _checkpoint_integer_plans.reset(token)


@contextmanager
def anchored_decoder_execution(mode: str | float, *, checkpoint_above_bytes: int | None = None):
    """Optionally recompute selected tiles once live CUDA allocations reach a threshold.

    This is checked before each tile. Leave room for the next tile and backward
    workspace when choosing the threshold. It is not a hard allocator limit.
    """
    if isinstance(mode, str):
        if mode not in ("checkpoint", "retain"):
            raise ValueError("Anchored decoder execution must be 'checkpoint' or 'retain'.")
        mode = 0.0 if mode == "checkpoint" else 1.0
    if (isinstance(mode, bool) or not isinstance(mode, (float, int))
            or not math.isfinite(float(mode)) or not 0 <= mode <= 1):
        raise ValueError("Anchored decoder retained fraction must be finite and in [0, 1].")
    if checkpoint_above_bytes is not None and (type(checkpoint_above_bytes) is not int or checkpoint_above_bytes < 1):
        raise ValueError("The activation retention cutoff must be a positive byte count.")
    token = _decoder_execution.set(mode)
    cutoff_token = _retention_cutoff.set(checkpoint_above_bytes)
    try:
        yield
    finally:
        _retention_cutoff.reset(cutoff_token)
        _decoder_execution.reset(token)


def _below_retention_cutoff(device: torch.device) -> bool:
    cutoff = _retention_cutoff.get()
    return cutoff is None or device.type != "cuda" or torch.cuda.memory_allocated(device) < cutoff


def retained_decoder_tile_indices(tile_count: int, fraction: float) -> tuple[int, ...]:
    """Evenly spaced tile centres; the final partial tile counts as one tile."""
    if type(tile_count) is not int or tile_count < 0:
        raise ValueError("Tile count must be a nonnegative integer.")
    if (isinstance(fraction, bool) or not isinstance(fraction, (int, float))
            or not math.isfinite(float(fraction)) or not 0 <= fraction <= 1):
        raise ValueError("Decoder retained fraction must be finite and in [0, 1].")
    count = min(tile_count, math.floor(tile_count * fraction + .5))
    return tuple((2 * index + 1) * tile_count // (2 * count) for index in range(count))


@dataclass(frozen=True)
class EAccessRow:
    """One packed E-receiver row over original M/E records."""

    member_index: Tensor
    original_id: Tensor
    is_module: Tensor
    access_weight: Tensor
    applied_exchange: Tensor
    structural_self: Tensor
    measure: Tensor


@dataclass(frozen=True)
class PackedEAccessRows:
    """Ragged E rows represented by flat tensors and small CPU offsets."""

    offsets: Tensor
    member_index: Tensor
    original_id: Tensor
    is_module: Tensor
    access_weight: Tensor
    applied_exchange: Tensor
    structural_self: Tensor
    measure: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.offsets.shape[0])

    @property
    def anchor_count(self) -> int:
        return int(self.offsets.shape[1] - 1)

    def row(self, batch_index: int, anchor_index: int) -> EAccessRow:
        if not 0 <= batch_index < self.batch_size:
            raise IndexError("E-access batch index is outside the packed directory.")
        if not 0 <= anchor_index < self.anchor_count:
            raise IndexError("E-access anchor index is outside the packed directory.")
        start = int(self.offsets[batch_index, anchor_index])
        stop = int(self.offsets[batch_index, anchor_index + 1])
        return EAccessRow(
            member_index=self.member_index[start:stop],
            original_id=self.original_id[start:stop],
            is_module=self.is_module[start:stop],
            access_weight=self.access_weight[start:stop],
            applied_exchange=self.applied_exchange[start:stop],
            structural_self=self.structural_self[start:stop],
            measure=self.measure[start:stop],
        )


@dataclass(frozen=True)
class EAccessDirectory:
    """Scene-conditioned full and joint-95 E receiver directories."""

    full: PackedEAccessRows
    restricted: PackedEAccessRows
    own_e_member_index: Tensor
    module_count: int
    environment_count: int
    retained_mass: float


@dataclass(frozen=True)
class AnchoredRoleRead:
    """One typed, row-local read and its exact probability/statistic state."""

    probabilities: Tensor
    calibrated_scores: Tensor
    expectation: Tensor
    normalized_entropy: Tensor
    gate_logits: Tensor
    strength: Tensor
    context_before_strength: Tensor | None
    context: Tensor | None
    access_prior_agreement: Tensor | None = None


_ENVIRONMENT_READ_STATISTICS = ("count_normalized_entropy", "access_prior_agreement")


def _normalized_log_positive_prior(prior: Tensor, group: Tensor | None = None,
                                   group_count: int | None = None) -> Tensor:
    """Normalize positive priors without subtracting large, nearly equal logs.

    Combining the normalization in log space also combines its gradients before
    the raw prior logarithm's backward division, preserving representable zero
    derivatives at agreement even when the priors are subnormal.
    """
    positive = prior > 0
    safe_prior = torch.where(prior > 0, prior, torch.ones_like(prior))
    log_prior = safe_prior.log()
    masked = torch.where(positive, log_prior, torch.full_like(log_prior, -torch.inf))
    if group is None:
        if prior.shape[-1] == 0:
            return prior
        maximum = masked.amax(-1, keepdim=True)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        shifted = torch.where(positive, log_prior - maximum, torch.zeros_like(log_prior))
        total = (torch.exp(shifted) * positive.to(prior.dtype)).sum(-1, keepdim=True)
        log_total = torch.where(total > 0, total, torch.ones_like(total)).log()
        log_q = shifted - log_total
    else:
        maximum = prior.new_full((group_count,), -torch.inf).scatter_reduce(
            0, group, masked, reduce="amax", include_self=True)
        maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        shifted = torch.where(positive, log_prior - maximum[group], torch.zeros_like(log_prior))
        scaled = torch.exp(shifted) * positive.to(prior.dtype)
        total = prior.new_zeros(group_count).index_add(0, group, scaled)
        log_total = torch.where(total > 0, total, torch.ones_like(total)).log()
        log_q = shifted - log_total[group]
    return torch.where(positive, log_q, torch.zeros_like(log_q))


def _prior_agreement_terms(probabilities: Tensor, log_q: Tensor) -> Tensor:
    """KL uses actual executed p, including historical probability floors."""
    log_p = torch.where(probabilities > 0, probabilities, torch.ones_like(probabilities)).log()
    return torch.where(probabilities > 0, probabilities * (log_p - log_q),
                       torch.zeros_like(probabilities))


def _agreement_from_kl(kl: Tensor, absolute_terms: Tensor, present: Tensor) -> Tensor:
    # KL is nonnegative. Remove only a roundoff-sized negative residual; a
    # substantive violation stays visible as nonfinite rather than being
    # silently converted into perfect agreement. No device/host synchronization.
    tolerance = 8 * torch.finfo(kl.dtype).eps * (1 + absolute_terms)
    nonnegative = torch.where(kl >= -tolerance, kl.clamp_min(0), torch.full_like(kl, torch.nan))
    return torch.where(present, torch.exp(-nonnegative), torch.zeros_like(kl))


def _validate_measure(value: Tensor, shape: tuple[int, ...], name: str) -> None:
    if tuple(value.shape) != shape or not value.is_floating_point():
        raise ValueError(f"{name} must be floating point with shape {shape}.")
    if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
        raise ValueError(f"{name} must be finite and nonnegative.")


def _validate_ids(value: Tensor, shape: tuple[int, ...], name: str) -> None:
    if tuple(value.shape) != shape or value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be an integer tensor with shape {shape}.")


def _pack_masked_rows(
    candidate_indices: Tensor,
    selected: Tensor,
    access: Tensor,
    exchange: Tensor,
    self_access: Tensor,
    member_measure: Tensor,
    member_ids: Tensor,
    is_module: Tensor,
) -> PackedEAccessRows:
    """Pack selected ``[B,E,N]`` entries in row-major order without row loops."""
    batch_size, anchor_count = selected.shape[:2]
    coordinates = selected.nonzero(as_tuple=False)
    batch_index, anchor_index, candidate_position = coordinates.unbind(-1)
    member_index = candidate_indices[batch_index, anchor_index, candidate_position]

    # Offsets remain the small CPU-side ragged index used by row() and the
    # packed decoder. Counts are reduced over device rows and transferred once.
    row_counts = selected.sum(-1)
    batch_counts = row_counts.sum(-1)
    batch_starts = torch.cat((batch_counts.new_zeros((1,)), batch_counts.cumsum(0)[:-1]))
    row_ends = row_counts.cumsum(-1) + batch_starts[:, None]
    offsets = torch.cat((batch_starts[:, None], row_ends), dim=-1).to(device="cpu", dtype=torch.long)

    return PackedEAccessRows(
        offsets=offsets,
        member_index=member_index,
        original_id=member_ids[batch_index, member_index],
        is_module=is_module[member_index],
        access_weight=access[batch_index, anchor_index, member_index],
        applied_exchange=exchange[batch_index, anchor_index, member_index],
        structural_self=self_access[batch_index, anchor_index, member_index],
        measure=member_measure[batch_index, member_index],
    )


def build_e_access_measure(
    module_mask: Tensor, environment_mask: Tensor, environment_measure: Tensor,
    *, dtype: torch.dtype, access_measure: str = "inventory_unit_total",
) -> Tensor:
    """Prepare directory measures independently of contextual exchange.

    Mean-one counts only active positive-measure E records; M is discrete.
    Active-domain uses the same inventory measure here and renormalizes it
    per receiver and role during compilation: M remains a discrete count,
    while E retains its original physical cell-area ratios.
    """
    measure = build_joint_member_measure(module_mask, environment_mask, environment_measure, dtype=dtype)
    if access_measure in ("inventory_unit_total", "active_domain"):
        return measure
    if access_measure != "mean_one":
        raise ValueError("Unsupported anchored access_measure.")
    m_count = module_mask.sum(-1, keepdim=True).to(dtype)
    e_count = (environment_mask & (environment_measure > 0)).sum(-1, keepdim=True).to(dtype)
    return torch.cat((measure[:, :module_mask.shape[1]] * m_count,
                      measure[:, module_mask.shape[1]:] * e_count), dim=-1)


def compile_e_access_directory(
    applied_em: Tensor,
    applied_ee: Tensor,
    module_measure: Tensor,
    environment_measure: Tensor,
    module_mask: Tensor,
    environment_mask: Tensor,
    module_ids: Tensor,
    environment_ids: Tensor,
    *,
    own_e_member_index: Tensor | None = None,
    retained_mass: float = 0.95,
    access_measure: str = "inventory_unit_total",
) -> EAccessDirectory:
    """Compile receiver-first ``(applied EM + applied EE + self) * μ`` rows.

    Each E slot is one directory receiver. The applied blocks are the actual
    final-cycle ``E←M`` and ``E←E`` relations. ``module_measure`` and
    ``environment_measure`` are the caller's already prepared μ values and
    are multiplied exactly once. Active-domain additionally normalizes their
    positive support per receiver and role before joint row normalization.
    The 95% prefix is selected over the whole
    normalized M+E row, with role/original-ID tie ordering; the anchor E
    member is appended if it did not enter that prefix.
    """
    if applied_em.ndim != 3 or applied_ee.ndim != 3:
        raise ValueError("Applied EM/EE blocks must have [B,E,M] and [B,E,E] axes.")
    batch_size, environment_count, module_count = applied_em.shape
    if tuple(applied_ee.shape) != (batch_size, environment_count, environment_count):
        raise ValueError("Applied EE must align with the E receiver and donor inventories.")
    if not (applied_em.is_floating_point() and applied_ee.is_floating_point()):
        raise TypeError("Applied EM/EE relation blocks must be floating point.")
    if (applied_em.device != applied_ee.device or applied_em.dtype != applied_ee.dtype):
        raise ValueError("Applied EM/EE blocks must share device and dtype.")
    if (not bool(torch.isfinite(applied_em).all()) or not bool(torch.isfinite(applied_ee).all())
            or bool((applied_em < 0).any()) or bool((applied_ee < 0).any())):
        raise ValueError("Applied EM/EE blocks must be finite and nonnegative.")
    _validate_measure(module_measure, (batch_size, module_count), "module_measure")
    _validate_measure(environment_measure, (batch_size, environment_count), "environment_measure")
    if module_measure.device != applied_em.device or environment_measure.device != applied_em.device:
        raise ValueError("Measures and applied relations must share a device.")
    if module_mask.shape != module_measure.shape or module_mask.dtype != torch.bool:
        raise ValueError("module_mask must be boolean and match module_measure.")
    if environment_mask.shape != environment_measure.shape or environment_mask.dtype != torch.bool:
        raise ValueError("environment_mask must be boolean and match environment_measure.")
    if module_mask.device != applied_em.device or environment_mask.device != applied_em.device:
        raise ValueError("Masks and applied relations must share a device.")
    _validate_ids(module_ids, (batch_size, module_count), "module_ids")
    _validate_ids(environment_ids, (batch_size, environment_count), "environment_ids")
    if module_ids.device != applied_em.device or environment_ids.device != applied_em.device:
        raise ValueError("Original IDs and applied relations must share a device.")
    if (isinstance(retained_mass, bool) or not isinstance(retained_mass, (float, int))
            or not 0.0 < float(retained_mass) <= 1.0):
        raise ValueError("retained_mass must be in (0,1].")
    if access_measure not in ("inventory_unit_total", "active_domain"):
        raise ValueError("Unsupported directory access measure.")

    if own_e_member_index is None:
        own_e_member_index = torch.arange(environment_count, device=applied_em.device, dtype=torch.long)
        own_e_member_index = own_e_member_index[None, :].expand(batch_size, -1)
    if (tuple(own_e_member_index.shape) != (batch_size, environment_count)
            or own_e_member_index.dtype not in (torch.int32, torch.int64)
            or own_e_member_index.device != applied_em.device):
        raise ValueError("own_e_member_index must be integer [B,E] on the relation device.")
    if environment_count:
        valid_anchor = environment_mask & (environment_measure > 0)
        anchor_index = own_e_member_index
        if bool(((anchor_index < 0) & valid_anchor).any()) or bool(
                ((anchor_index >= environment_count) & valid_anchor).any()):
            raise ValueError("Every valid E receiver must map to a present E self member.")
        safe_anchor = anchor_index.clamp(0, max(environment_count - 1, 0))
        mapped_valid = environment_mask.gather(1, safe_anchor) & (environment_measure.gather(1, safe_anchor) > 0)
        if bool((valid_anchor & ~mapped_valid).any()):
            raise ValueError("A valid E receiver's structural self must have positive measure.")

    total_members = module_count + environment_count
    member_measure = torch.cat((module_measure, environment_measure), dim=-1)
    member_valid = torch.cat((module_mask, environment_mask), dim=-1)
    member_measure = member_measure * member_valid.to(member_measure.dtype)
    member_ids = torch.cat((module_ids, environment_ids), dim=-1)
    is_module = torch.arange(total_members, device=applied_em.device) < module_count
    exchange = torch.cat((applied_em, applied_ee), dim=-1)
    receiver_valid = environment_mask & (environment_measure > 0)
    exchange = exchange * member_valid[:, None, :].to(exchange.dtype)
    exchange = exchange * receiver_valid[:, :, None].to(exchange.dtype)
    self_access = torch.zeros_like(exchange)
    if environment_count:
        rows = torch.arange(environment_count, device=applied_em.device)[None, :].expand(batch_size, -1)
        batches = torch.arange(batch_size, device=applied_em.device)[:, None].expand_as(rows)
        destinations = module_count + own_e_member_index.clamp(0, max(environment_count - 1, 0))
        valid_self = (environment_mask & (environment_measure > 0)).to(exchange.dtype)
        self_access[batches, rows, destinations] = valid_self
    if access_measure == "active_domain":
        gate = exchange + self_access
        expanded_measure = member_measure[:, None, :].expand_as(gate)
        active = (gate > 0) & (expanded_measure > 0)
        role = is_module[None, None, :]
        module_total = (expanded_measure * (active & role)).sum(-1, keepdim=True)
        environment_total = (expanded_measure * (active & ~role)).sum(-1, keepdim=True)
        denominator = torch.where(role, module_total, environment_total)
        scaled_measure = torch.where(
            active & (denominator > 0),
            expanded_measure / denominator.clamp_min(torch.finfo(gate.dtype).tiny),
            torch.zeros_like(gate),
        )
        unnormalized = gate * scaled_measure
    else:
        unnormalized = (exchange + self_access) * member_measure[:, None, :]
    row_total = unnormalized.sum(-1, keepdim=True)
    tiny = torch.finfo(unnormalized.dtype).tiny
    access = torch.where(row_total > 0, unnormalized / row_total.clamp_min(tiny),
                         torch.zeros_like(unnormalized))

    # Stable secondary order is role then original ID. The primary order is
    # descending live access mass; only the discrete permutation is detached.
    tie_orders: list[Tensor] = []
    for batch_index in range(batch_size):
        ids_cpu = member_ids[batch_index].detach().cpu().tolist()
        tie_indices = sorted(range(total_members), key=lambda idx: (0 if idx < module_count else 1, ids_cpu[idx]))
        tie_orders.append(torch.tensor(tie_indices, device=applied_em.device, dtype=torch.long))

    own_global = module_count + own_e_member_index.to(torch.long)
    if batch_size and environment_count and total_members:
        tie_order = torch.stack(tie_orders, dim=0)
        tie_order_rows = tie_order[:, None, :].expand(batch_size, environment_count, total_members)
        tied_weights = access.gather(-1, tie_order_rows)
        order_in_ties = torch.argsort(tied_weights.detach(), dim=-1, descending=True, stable=True)
        sorted_indices = tie_order_rows.gather(-1, order_in_ties)
        sorted_weights = access.gather(-1, sorted_indices)
        full_counts = (sorted_weights.detach() > 0).sum(-1)
        cumulative = sorted_weights.detach().cumsum(-1)
        target = cumulative[..., -1:] * float(retained_mass)
        prefix_counts = torch.searchsorted(cumulative.contiguous(), target.contiguous(), right=False).squeeze(-1) + 1
        prefix_counts = torch.minimum(prefix_counts, full_counts)
        positions = torch.arange(total_members, device=applied_em.device)[None, None, :]
        own_in_prefix = ((sorted_indices == own_global[..., None]) &
                         (positions < prefix_counts[..., None])).any(-1)
    else:
        sorted_indices = torch.empty((batch_size, environment_count, 0),
                                     device=applied_em.device, dtype=torch.long)
        full_counts = torch.zeros((batch_size, environment_count),
                                  device=applied_em.device, dtype=torch.long)
        prefix_counts = full_counts
        own_in_prefix = torch.zeros((batch_size, environment_count),
                                    device=applied_em.device, dtype=torch.bool)

    # Convert the ragged choices to row-major masks, then gather all columns in
    # two batched passes. The final restricted column is reserved for structural
    # self when it was outside the positive joint-95 prefix.
    positions = torch.arange(total_members, device=applied_em.device)[None, None, :]
    full_selected = positions < full_counts[..., None]
    restricted_indices = torch.cat((sorted_indices, own_global[..., None]), dim=-1)
    own_appended = receiver_valid & ~own_in_prefix
    restricted_selected = torch.cat((positions < prefix_counts[..., None], own_appended[..., None]), dim=-1)

    return EAccessDirectory(
        full=_pack_masked_rows(
            sorted_indices, full_selected, access, exchange, self_access,
            member_measure, member_ids, is_module,
        ),
        restricted=_pack_masked_rows(
            restricted_indices, restricted_selected, access, exchange, self_access,
            member_measure, member_ids, is_module,
        ),
        own_e_member_index=own_e_member_index,
        module_count=module_count,
        environment_count=environment_count,
        retained_mass=float(retained_mass),
    )


def _measure_only_access_rows(rows: PackedEAccessRows, scene) -> PackedEAccessRows:
    """Replace selected within-role proportions while retaining each role's mass."""
    if not rows.member_index.numel():
        return rows
    row_count = rows.batch_size * rows.anchor_count
    row_lengths = (rows.offsets[:, 1:] - rows.offsets[:, :-1]).reshape(-1)
    row_index = torch.repeat_interleave(
        torch.arange(row_count, device=rows.member_index.device),
        row_lengths.to(device=rows.member_index.device),
    )
    batch_index = torch.div(row_index, rows.anchor_count, rounding_mode="floor")
    group = 2 * row_index + (~rows.is_module).to(torch.long)
    measure = torch.cat((scene.module_measure, scene.environment_measure), dim=-1)
    measure = measure.to(dtype=rows.access_weight.dtype)[batch_index, rows.member_index]
    prior_mass = rows.access_weight.new_zeros(2 * row_count).index_add(0, group, rows.access_weight)
    measure_mass = measure.new_zeros(2 * row_count).index_add(0, group, measure)
    if bool(((prior_mass > 0) & (measure_mass <= 0)).any()):
        raise ValueError("Selected access role has positive prior mass but zero physical measure.")
    denominator = measure_mass[group]
    denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    prior = prior_mass[group] * (measure / denominator)
    return replace(rows, access_weight=prior, measure=measure)


def _measure_only_access_directory(directory: EAccessDirectory, scene, modes) -> EAccessDirectory:
    """Apply the control after the original full/restricted supports are selected."""
    return replace(directory, **{mode: _measure_only_access_rows(getattr(directory, mode), scene)
                                 for mode in modes})


def anchored_row_read(
    raw_scores: Tensor,
    access_prior: Tensor,
    candidate: Tensor,
    values: Tensor | None,
    normalized_query: Tensor,
    typed_gate: nn.Module,
    scene_eligible_count: Tensor | int,
    query_mask: Tensor,
    *,
    score_calibration: str = "inherited",
    reduce_values: bool = True,
    read_statistic: str = "count_normalized_entropy",
) -> AnchoredRoleRead:
    """Read one role from one E row using one final p for stats and values.

    ``raw_scores`` is gathered once from the shared query/member union and has
    shape ``[Q,S]``. ``access_prior`` and ``candidate`` describe this one
    compiled row and role; values are the corresponding original records.
    The typed gate receives the usual query, p-weighted calibrated score mean,
    and the requested statistic. Core callers opt into prior agreement only
    for E; the default retains entropy divided by the scene eligible count.
    """
    if raw_scores.ndim != 2:
        raise ValueError("raw_scores must have [Q,S] axes for one anchor row.")
    queries, members = raw_scores.shape
    if access_prior.shape != (members,) or candidate.shape != (members,) or candidate.dtype != torch.bool:
        raise ValueError("access_prior and boolean candidate must match one row's member axis.")
    if not access_prior.is_floating_point() or access_prior.device != raw_scores.device:
        raise ValueError("access_prior must be floating point on the score device.")
    if not bool(torch.isfinite(access_prior).all()) or bool((access_prior < 0).any()):
        raise ValueError("access_prior must be finite and nonnegative.")
    if reduce_values:
        if values is None or values.ndim not in (2, 3) or values.shape[-2] != members:
            raise ValueError("values must have [S,D] or [Q,S,D] axes when reducing a row context.")
        if values.ndim == 3 and values.shape[0] != queries:
            raise ValueError("Per-query values must match the raw score query count.")
        if values.device != raw_scores.device or values.dtype != raw_scores.dtype:
            raise ValueError("Values and raw scores must share device and dtype.")
    elif values is not None and (values.device != raw_scores.device or values.dtype != raw_scores.dtype):
        raise ValueError("Optional values and raw scores must share device and dtype.")
    if normalized_query.ndim != 2 or normalized_query.shape[0] != queries:
        raise ValueError("normalized_query must have [Q,Dq] axes.")
    if normalized_query.device != raw_scores.device or normalized_query.dtype != raw_scores.dtype:
        raise ValueError("normalized_query and raw scores must share device and dtype.")
    if query_mask.shape != (queries,) or query_mask.dtype != torch.bool or query_mask.device != raw_scores.device:
        raise ValueError("query_mask must be boolean [Q] on the score device.")
    if score_calibration not in ("inherited", "bounded_tanh"):
        raise ValueError("score_calibration must be 'inherited' or 'bounded_tanh'.")
    if read_statistic not in _ENVIRONMENT_READ_STATISTICS:
        raise ValueError("Unsupported anchored read statistic.")
    if isinstance(scene_eligible_count, Tensor):
        if scene_eligible_count.shape not in ((), (queries,)) or scene_eligible_count.device != raw_scores.device:
            raise ValueError("scene_eligible_count must be scalar or [Q] on the score device.")
        eligible_count = scene_eligible_count.to(raw_scores)
    else:
        eligible_count = raw_scores.new_full((queries,), int(scene_eligible_count))
    if bool((eligible_count < 0).any()) or not bool(torch.isfinite(eligible_count).all()):
        raise ValueError("scene_eligible_count must be finite and nonnegative.")
    if eligible_count.ndim == 0:
        eligible_count = eligible_count.expand(queries)

    candidate = candidate & (access_prior > 0)
    candidate_rows = candidate[None, :].expand(queries, members)
    prior_rows = access_prior[None, :].expand(queries, members)
    if score_calibration == "inherited":
        calibrated = prior_weighted_scores(raw_scores, prior_rows, candidate_rows)
    else:
        calibrated = 4.0 * torch.tanh(raw_scores / 4.0) * candidate_rows.to(raw_scores.dtype)

    if members:
        valid = candidate_rows & query_mask[:, None]
        log_prior = torch.where(valid, prior_rows.clamp_min(torch.finfo(raw_scores.dtype).tiny).log(),
                                torch.zeros_like(raw_scores))
        log_weight = torch.where(valid, log_prior + calibrated,
                                 torch.full_like(raw_scores, -torch.inf))
        has_members = valid.any(-1, keepdim=True)
        maximum = log_weight.amax(-1, keepdim=True)
        maximum = torch.where(has_members, maximum, torch.zeros_like(maximum))
        shifted = torch.where(valid, log_weight - maximum, torch.zeros_like(log_weight))
        unnormalized = torch.exp(shifted).clamp_min(torch.finfo(raw_scores.dtype).tiny)
        unnormalized = unnormalized * valid.to(raw_scores.dtype)
        normalizer = unnormalized.sum(-1, keepdim=True)
        probabilities = torch.where(normalizer > 0,
                                    unnormalized / normalizer.clamp_min(torch.finfo(raw_scores.dtype).tiny),
                                    torch.zeros_like(unnormalized))
    else:
        has_members = torch.zeros((queries, 1), dtype=torch.bool, device=raw_scores.device)
        probabilities = raw_scores.new_zeros((queries, 0))
    expectation = (probabilities * calibrated).sum(-1)
    tiny = torch.finfo(raw_scores.dtype).tiny
    entropy = -(probabilities * probabilities.clamp_min(tiny).log()).sum(-1)
    normalized_entropy = torch.where(
        eligible_count > 1,
        entropy / eligible_count.clamp_min(2.0).log(),
        torch.zeros_like(entropy),
    )
    agreement = None
    statistic = normalized_entropy
    if read_statistic == "access_prior_agreement":
        positive_prior = torch.where(candidate_rows, prior_rows, torch.zeros_like(prior_rows))
        terms = _prior_agreement_terms(probabilities, _normalized_log_positive_prior(positive_prior))
        agreement = _agreement_from_kl(terms.sum(-1), terms.abs().sum(-1), has_members[:, 0])
        statistic = agreement
    gate_inputs = torch.cat((normalized_query, expectation[:, None], statistic[:, None]), dim=-1)
    gate_logits = typed_gate(gate_inputs)
    if gate_logits.shape != (queries, 2):
        raise ValueError("typed_gate must return two logits per query.")
    contrast = gate_logits[:, 0] - gate_logits[:, 1]
    strength = read_probability(contrast) * has_members[:, 0].to(raw_scores.dtype)
    strength = strength * query_mask.to(strength.dtype)

    if reduce_values:
        if values.ndim == 2:
            value_read = torch.einsum("qs,sd->qd", probabilities, values)
        else:
            value_read = torch.einsum("qs,qsd->qd", probabilities, values)
        context = value_read * strength[:, None]
    else:
        value_read = None
        context = None
    return AnchoredRoleRead(
        probabilities=probabilities,
        calibrated_scores=calibrated,
        expectation=expectation,
        normalized_entropy=normalized_entropy,
        gate_logits=gate_logits,
        strength=strength,
        context_before_strength=value_read,
        context=context,
        access_prior_agreement=agreement,
    )


def blend_anchored_contexts(contexts: Tensor, anchor_weights: Tensor) -> Tensor:
    """Blend completed row contexts with the adapter's unnormalized λ sum."""
    if contexts.ndim != 4 or anchor_weights.shape != contexts.shape[:3]:
        raise ValueError("contexts and anchor_weights must have [B,Q,K,D] and [B,Q,K] axes.")
    if not (contexts.is_floating_point() and anchor_weights.is_floating_point()):
        raise TypeError("Contexts and anchor weights must be floating point.")
    if contexts.device != anchor_weights.device or contexts.dtype != anchor_weights.dtype:
        raise ValueError("Contexts and anchor weights must share device and dtype.")
    if not bool(torch.isfinite(contexts).all()) or not bool(torch.isfinite(anchor_weights).all()):
        raise ValueError("Contexts and anchor weights must be finite.")
    if bool((anchor_weights < 0).any()):
        raise ValueError("Anchor weights must be nonnegative.")
    return (contexts * anchor_weights[..., None]).sum(dim=2)


@dataclass(frozen=True)
class _AnchorReadGroup:
    batch_index: int
    anchor_index: int
    query_indices: Tensor
    anchor_slots: Tensor
    anchor_weights: Tensor
    row: EAccessRow


@dataclass(frozen=True)
class ReceiverMessageHeadInputs:
    """The ordinary joint-head inputs and the separate live receiver message."""

    encoded_query: Tensor
    module_context: Tensor
    environment_context: Tensor
    receiver_message: Tensor
    query_mask: Tensor
    work_counts: dict[str, int]


@dataclass(frozen=True)
class ReceiverMessageRead:
    """The proposal read and the work it actually executed."""

    message: Tensor
    work_counts: dict[str, int]


class AnchoredMemberRoutingCore(InteractionReusedMemberRoutingCore):
    """R13-8 A/L core with actual E exchange rows governing member reads."""

    schema = "interaction_reused_e_anchored_member_routing_v1"
    _ANCHOR_COUNT_KEYS = (
        "query_unique_union_raw_score_pairs_M", "query_unique_union_raw_score_pairs_E",
        "query_anchor_member_pairs_M", "query_anchor_member_pairs_E",
        "query_anchor_normalization_rows_M", "query_anchor_normalization_rows_E",
        "query_anchor_typed_gate_rows_M", "query_anchor_typed_gate_rows_E",
        "query_anchor_coalesced_value_pairs_M", "query_anchor_coalesced_value_pairs_E",
        "query_anchor_value_reduction_pairs_M", "query_anchor_value_reduction_pairs_E",
        "query_M_member_query_affine_rows", "query_E_member_query_affine_rows",
        "query_joint_field_head_rows",
        "query_full_reader_head_rows", "query_restricted_reader_head_rows",
        "mediated_source_eligible_alternatives", "mediated_conditioned_anchor_M_rows",
        "mediated_conditioned_positive_ME_edges", "mediated_expanded_ME_edge_rows",
        "mediated_source_prefix_sort_entries", "mediated_E_prefix_sort_entries",
    )
    _additional_decode_count_keys = tuple(getattr(
        InteractionReusedMemberRoutingCore, "_additional_decode_count_keys", (),
    )) + _ANCHOR_COUNT_KEYS

    def __init__(self, base_model_config: Mapping[str, Any], *, locator_mode: str = "e_anchor",
                 input_dataset: str = "native_records", query_tile_size: int = 256,
                 retained_mass: float = 0.95, score_calibration: str = "inherited",
                 access_measure: str = "inventory_unit_total",
                 within_role_access_prior: str = "learned",
                 ee_incidence_aggregation: str = "pre_gate",
                 ee_gate_mode: str = "legacy", ee_initial_tau: float | None = None,
                 environment_read_statistic: str = "count_normalized_entropy",
                 message_reuse: str = "coefficient_only", adaptive_receiver_read: bool = False):
        if type(adaptive_receiver_read) is not bool:
            raise ValueError("adaptive_receiver_read must be boolean.")
        if adaptive_receiver_read and getattr(self, "reader_capability", None) == "all_native":
            raise ValueError("Adaptive receiver reads require receiver-addressed rows.")
        self.adaptive_receiver_read = adaptive_receiver_read
        if locator_mode not in ("e_anchor", "local_e_cover"):
            raise ValueError("locator_mode must be 'e_anchor' or 'local_e_cover'.")
        if (isinstance(retained_mass, bool) or not isinstance(retained_mass, (float, int))
                or not 0 < float(retained_mass) <= 1):
            raise ValueError("retained_mass must be in (0,1].")
        if score_calibration not in ("inherited", "bounded_tanh"):
            raise ValueError("score_calibration must be 'inherited' or 'bounded_tanh'.")
        if access_measure not in ("inventory_unit_total", "mean_one", "active_domain"):
            raise ValueError("Unsupported anchored access_measure.")
        if within_role_access_prior not in ("learned", "measure_only"):
            raise ValueError("Unsupported within-role access prior.")
        if environment_read_statistic not in _ENVIRONMENT_READ_STATISTICS:
            raise ValueError("Unsupported environment read statistic.")
        if message_reuse not in _MESSAGE_REUSE_MODES:
            raise ValueError("Unsupported contextual message reuse mode.")
        self.message_reuse = message_reuse
        if ee_incidence_aggregation not in ("pre_gate", "post_gate"):
            raise ValueError("Unsupported EE incidence aggregation.")
        if ee_gate_mode not in ("legacy", "relative_quadratic", "relative_sigmoid"):
            raise ValueError("Unsupported EE gate mode.")
        if ee_gate_mode == "legacy" and ee_initial_tau is not None:
            raise ValueError("Legacy EE does not have a relative width.")
        if ee_gate_mode != "legacy" and (ee_incidence_aggregation != "post_gate"
                or isinstance(ee_initial_tau, bool) or not isinstance(ee_initial_tau, (int, float))
                or not math.isfinite(ee_initial_tau) or ee_initial_tau <= 0):
            raise ValueError("Relative EE requires post-gate aggregation and a positive finite initial tau.")
        self.access_measure = access_measure
        self.within_role_access_prior = within_role_access_prior
        self.environment_read_statistic = environment_read_statistic
        self.ee_incidence_aggregation = ee_incidence_aggregation
        self.ee_gate_mode = ee_gate_mode
        self.ee_initial_tau = ee_initial_tau
        self.locator_mode = locator_mode
        self.retained_mass = float(retained_mass)
        self.score_calibration = score_calibration
        super().__init__(base_model_config, member_routing_mode="route", input_dataset=input_dataset,
                         query_tile_size=query_tile_size)
        # Preserve the original seeded typed gates and state-dict names. They
        # govern the anchored member read, independent of earlier model arms.
        self._read_execution_override = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._stable_seed("relative_typed_read_skip"))
            self.typed_read_gates = nn.ModuleDict({role: nn.Sequential(
                nn.Linear(self.context_dim + 2, max(8, self.context_dim // 4)),
                nn.SiLU(), nn.Linear(max(8, self.context_dim // 4), 2),
            ) for role in ("M", "E")})
            for module in self.typed_read_gates.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
        self.applied_incidence.ee_incidence_aggregation = ee_incidence_aggregation
        if ee_gate_mode != "legacy":
            self.applied_incidence.set_relative_ee_gate(ee_gate_mode, float(ee_initial_tau))
        self.score_calibration = score_calibration
        self.joint_member_coverage = self.retained_mass
        # Initialization used the exact U parameter inventory and name seeds;
        # remove the learned entrance scorer from the actual A/L state dict.
        if hasattr(self.member_router, "proposal_M"):
            del self.member_router.proposal_M
        self.architecture = self.architecture_name
        if adaptive_receiver_read:
            # Keep shared weights and subsequent sampling identical to the parent.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self._stable_seed("adaptive_receiver_read"))
                self.receiver_score = nn.Sequential(
                    nn.Linear(3 * self.context_dim + self.coordinate_dim, 16),
                    nn.SiLU(), nn.Linear(16, 1), nn.Tanh())
            self.receiver_gate = nn.Parameter(torch.zeros(2))

    def read_execution(self, mode: str):
        """Select full or restricted member access for this execution scope."""
        return read_execution(self, mode)

    @staticmethod
    def _routing_features(features):
        return F.layer_norm(features, (features.shape[-1],))

    @staticmethod
    def _anchored_arm_name(locator_mode: str) -> str:
        return "R13-8-A-EAnchor" if locator_mode == "e_anchor" else "R13-8-L-LocalECover"

    @property
    def architecture_name(self) -> str:
        return self._anchored_arm_name(self.locator_mode)

    @property
    def active_parameter_inventory(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.named_parameters())

    def get_config(self) -> dict[str, Any]:
        base = InteractionReusedMemberRoutingCore.get_config(self)
        config = {
            "schema": self.schema,
            "architecture": self.architecture_name,
            "locator_mode": self.locator_mode,
            "base_model_config": base["base_model_config"],
            "input_dataset": self.input_dataset,
            "input_capability": self.input_capability,
            "query_tile_size": self.query_tile_size,
            "retained_mass": self.retained_mass,
            "score_calibration": self.score_calibration,
        }
        if self.access_measure != "inventory_unit_total":
            config["access_measure"] = self.access_measure
        if self.within_role_access_prior != "learned":
            config["within_role_access_prior"] = self.within_role_access_prior
        if self.environment_read_statistic != "count_normalized_entropy":
            config["environment_read_statistic"] = self.environment_read_statistic
        if self.message_reuse != "coefficient_only":
            config["message_reuse"] = self.message_reuse
        if self.adaptive_receiver_read:
            config["adaptive_receiver_read"] = True
        if self.ee_incidence_aggregation != "pre_gate":
            config["ee_incidence_aggregation"] = self.ee_incidence_aggregation
        if self.ee_gate_mode != "legacy":
            config["ee_gate_mode"] = self.ee_gate_mode
            config["ee_initial_tau"] = self.ee_initial_tau
        return config

    @classmethod
    def validate_config(cls, config: Mapping[str, Any]) -> None:
        config = dict(config)
        required = {"schema", "architecture", "locator_mode", "base_model_config", "input_dataset",
                    "input_capability", "query_tile_size", "retained_mass", "score_calibration"}
        if (set(config) - {"access_measure", "within_role_access_prior", "ee_incidence_aggregation", "ee_gate_mode", "ee_initial_tau", "environment_read_statistic", "message_reuse", "adaptive_receiver_read"} != required or config.get("schema") != cls.schema
                or type(config.get("adaptive_receiver_read", False)) is not bool
                or config.get("access_measure", "inventory_unit_total") not in ("inventory_unit_total", "mean_one", "active_domain")
                or config.get("within_role_access_prior", "learned") not in ("learned", "measure_only")
                or config.get("message_reuse", "coefficient_only") not in _MESSAGE_REUSE_MODES
                or config.get("environment_read_statistic", "count_normalized_entropy") not in _ENVIRONMENT_READ_STATISTICS
                or config.get("ee_incidence_aggregation", "pre_gate") not in ("pre_gate", "post_gate")):
            raise ValueError("R13-8 anchored routing configuration inventory/schema differs.")
        gate_mode = config.get("ee_gate_mode", "legacy")
        tau = config.get("ee_initial_tau")
        if (gate_mode not in ("legacy", "relative_quadratic", "relative_sigmoid")
                or (gate_mode == "legacy" and tau is not None)
                or (gate_mode != "legacy" and (config.get("ee_incidence_aggregation", "pre_gate") != "post_gate"
                    or isinstance(tau, bool) or not isinstance(tau, (int, float))
                    or not math.isfinite(tau) or tau <= 0))):
            raise ValueError("Invalid relative EE gate configuration.")
        locator_mode = config["locator_mode"]
        if (locator_mode not in ("e_anchor", "local_e_cover")
                or config["architecture"] != cls._anchored_arm_name(locator_mode)):
            raise ValueError("R13-8 architecture and locator_mode disagree.")
        if config["input_capability"] != InteractionReusedMemberRoutingCore.input_capability:
            raise ValueError("R13-8 input capability differs from the joint-record core.")
        if not isinstance(config["input_dataset"], str) or not config["input_dataset"]:
            raise ValueError("R13-8 input dataset identity is required.")
        if type(config["query_tile_size"]) is not int or config["query_tile_size"] < 1:
            raise ValueError("R13-8 query tile size must be positive.")
        if (isinstance(config["retained_mass"], bool) or not isinstance(config["retained_mass"], (int, float))
                or not 0 < float(config["retained_mass"]) <= 1):
            raise ValueError("R13-8 retained mass must be in (0,1].")
        if config["score_calibration"] not in ("inherited", "bounded_tanh"):
            raise ValueError("R13-8 score calibration is unsupported.")
        base_config = {
            "schema": InteractionReusedMemberRoutingCore.schema,
            "architecture": InteractionReusedMemberRoutingCore._arm_name("route"),
            "member_routing_mode": "route",
            "base_model_config": config["base_model_config"],
            "input_dataset": config["input_dataset"],
            "input_capability": config["input_capability"],
            "entmax_temperature": 1.0,
            "query_tile_size": config["query_tile_size"],
        }
        InteractionReusedMemberRoutingCore.validate_config(base_config)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]):
        cls.validate_config(config)
        return cls(config["base_model_config"], locator_mode=config["locator_mode"],
                   input_dataset=config["input_dataset"], query_tile_size=config["query_tile_size"],
                   retained_mass=config["retained_mass"], score_calibration=config["score_calibration"],
                   access_measure=config.get("access_measure", "inventory_unit_total"),
                   within_role_access_prior=config.get("within_role_access_prior", "learned"),
                   adaptive_receiver_read=config.get("adaptive_receiver_read", False),
                   ee_incidence_aggregation=config.get("ee_incidence_aggregation", "pre_gate"),
                   ee_gate_mode=config.get("ee_gate_mode", "legacy"),
                   ee_initial_tau=config.get("ee_initial_tau"),
                   environment_read_statistic=config.get("environment_read_statistic", "count_normalized_entropy"),
                   message_reuse=config.get("message_reuse", "coefficient_only"))

    def _captures_receiver_specific_message(self) -> bool:
        return self.message_reuse == "receiver_specific"

    @staticmethod
    def _directory_versions(directory: EAccessDirectory) -> tuple[int, ...]:
        tensors = []
        for rows in (directory.full, directory.restricted):
            tensors.extend((rows.offsets, rows.member_index, rows.original_id, rows.is_module,
                            rows.access_weight, rows.applied_exchange, rows.structural_self, rows.measure))
        tensors.append(directory.own_e_member_index)
        return tuple(_tensor_version(value) for value in tensors)

    def prepare(self, scene, **options):
        """Prepare the shared encoder and only member scorer key terms."""
        prepared = InteractionReusedMemberRoutingCore.prepare(self, scene, **options)
        prepared._anchored_normalized_member_keys_M = self._routing_features(prepared.member_keys_M)
        prepared._anchored_normalized_member_keys_E = self._routing_features(prepared.member_keys_E)
        width = self.context_dim
        specs = (("member_M_M", self.member_router.member_M, "M"),
                 ("member_E_E", self.member_router.member_E, "E"))
        prepared._anchored_affine_key_terms = {}
        affine_versions = []
        for name, scorer, role in specs:
            keys = (prepared._anchored_normalized_member_keys_M if role == "M"
                    else prepared._anchored_normalized_member_keys_E)
            term = F.linear(keys, scorer[0].weight[:, width:2 * width])
            prepared._anchored_affine_key_terms[name] = term
            affine_versions.append((name, _tensor_version(term), _tensor_version(scorer[0].weight)))
        prepared._anchored_affine_key_versions = tuple(affine_versions)
        prepared._anchored_normalized_key_versions = (
            _tensor_version(prepared.member_keys_M), _tensor_version(prepared.member_keys_E),
            _tensor_version(prepared._anchored_normalized_member_keys_M),
            _tensor_version(prepared._anchored_normalized_member_keys_E),
        )
        directory = getattr(prepared, "e_access_directory", None)
        if not isinstance(directory, EAccessDirectory):
            raise ValueError("Prepared anchored scene lacks its compiled E access directory.")
        prepared._anchored_directory_versions = self._directory_versions(directory)
        prepared._anchored_exchange_versions = (
            _tensor_version(prepared.anchored_applied_EM),
            _tensor_version(prepared.anchored_applied_EE),
        )
        prepared.work_counts.update({
            "normalized_member_key_rows_M": int(scene.batch_size * scene.num_modules),
            "normalized_member_key_rows_E": int(scene.batch_size * scene.num_environment_tokens),
            "prepared_e_directory_rows": int(scene.batch_size * scene.num_environment_tokens),
            "prepared_e_directory_full_entries": int(directory.full.member_index.numel()),
            "prepared_e_directory_joint95_entries": int(directory.restricted.member_index.numel()),
            "prepared_e_directory_sort_entries": int(
                scene.batch_size * scene.num_environment_tokens *
                (scene.num_modules + scene.num_environment_tokens)
            ),
        })
        return prepared

    def _finalize_native_preparation(self, organization, cycle_trace):
        """Capture applied final-cycle E←M/E←E and compile the live directory."""
        organization = InteractionReusedMemberRoutingCore._finalize_native_preparation(
            self, organization, cycle_trace,
            build_legacy_directory=getattr(self, "_prepare_legacy_directory", False),
        )
        scene = organization.scene
        cycle_trace = {} if cycle_trace is None else cycle_trace
        applied_em = self._safe_snapshot_gate(cycle_trace, "em", scene)
        applied_ee = self._safe_snapshot_gate(cycle_trace, "ee", scene)
        snapshots = {route: cycle_trace.get(route + "_native_route_snapshot") for route in ("em", "ee")}
        expected = {"em": (scene.environment_ids, scene.module_ids),
                    "ee": (scene.environment_ids, scene.environment_ids)}
        cycles = set()
        for route, snapshot in snapshots.items():
            if snapshot is None:
                raise ValueError(f"Final contextual cycle lacks the actual {route.upper()} route snapshot.")
            stage = str(getattr(snapshot, "stage_identity", ""))
            if getattr(snapshot, "route", None) != route or not stage.endswith("/" + route):
                raise ValueError(f"Captured {route.upper()} provenance does not match its applied route.")
            if (not torch.equal(snapshot.destination_ids, expected[route][0])
                    or not torch.equal(snapshot.donor_ids, expected[route][1])):
                raise ValueError(f"Captured {route.upper()} IDs do not preserve original record identity.")
            cycles.add(stage.rsplit("/", 1)[0])
        if len(cycles) != 1:
            raise ValueError("Anchored EM and EE must come from one actual final contextual cycle.")
        organization.anchored_applied_EM = applied_em
        organization.anchored_applied_EE = applied_ee
        organization.anchored_route_provenance = {
            route: {"stage_identity": snapshots[route].stage_identity, "route": route,
                    "receiver_role": "E", "donor_role": "M" if route == "em" else "E",
                    "destination_ids": snapshots[route].destination_ids,
                    "donor_ids": snapshots[route].donor_ids}
            for route in ("em", "ee")
        }
        member_measure = build_e_access_measure(
            scene.module_mask, scene.environment_mask, scene.environment_measure,
            dtype=applied_em.dtype, access_measure=self.access_measure,
        )
        directory = compile_e_access_directory(
            applied_em, applied_ee, member_measure[:, :scene.num_modules],
            member_measure[:, scene.num_modules:],
            scene.module_mask, scene.environment_mask, scene.module_ids, scene.environment_ids,
            retained_mass=self.retained_mass,
            access_measure=("active_domain" if self.access_measure == "active_domain"
                            else "inventory_unit_total"),
        )
        if self.within_role_access_prior == "measure_only":
            directory = _measure_only_access_directory(directory, scene, ("full", "restricted"))
            organization.work_counts["prepared_e_directory_measure_only_entries"] = int(
                directory.full.member_index.numel() + directory.restricted.member_index.numel())
        organization.e_access_directory = directory
        organization.work_counts.update({
            "prepared_e_directory_compile_pair_rows": int(applied_em.numel() + applied_ee.numel()),
            "prepared_e_directory_positive_exchange_entries": int((directory.full.applied_exchange > 0).sum()),
            "prepared_e_directory_total_access_entries": int(directory.full.member_index.numel()),
        })
        return organization

    def _validate_prepared_state(self, organization):
        InteractionReusedMemberRoutingCore._validate_prepared_state(self, organization)
        normalized_m = getattr(organization, "_anchored_normalized_member_keys_M", None)
        normalized_e = getattr(organization, "_anchored_normalized_member_keys_E", None)
        if normalized_m is None or normalized_e is None:
            raise ValueError("Prepared anchored scene lacks normalized member keys; rebuild it.")
        current = (_tensor_version(organization.member_keys_M), _tensor_version(organization.member_keys_E),
                   _tensor_version(normalized_m), _tensor_version(normalized_e))
        if current != organization._anchored_normalized_key_versions:
            raise ValueError("Prepared anchored member-key views changed; rebuild the scene.")
        affine = getattr(organization, "_anchored_affine_key_terms", None)
        if not isinstance(affine, dict) or set(affine) != {"member_M_M", "member_E_E"}:
            raise ValueError("Prepared anchored scene lacks member-only scorer terms.")
        current_affine = tuple(
            (name, _tensor_version(affine[name]), _tensor_version(scorer[0].weight))
            for name, scorer in (("member_M_M", self.member_router.member_M),
                                 ("member_E_E", self.member_router.member_E))
        )
        if current_affine != organization._anchored_affine_key_versions:
            raise ValueError("Prepared anchored scorer terms changed; rebuild the scene.")
        directory = getattr(organization, "e_access_directory", None)
        if (not isinstance(directory, EAccessDirectory)
                or self._directory_versions(directory) != organization._anchored_directory_versions):
            raise ValueError("Prepared E access directory changed; rebuild the scene.")
        exchange_versions = (
            _tensor_version(organization.anchored_applied_EM),
            _tensor_version(organization.anchored_applied_EE),
        )
        if exchange_versions != organization._anchored_exchange_versions:
            raise ValueError("Prepared applied E exchange blocks changed; rebuild the scene.")

    def validate_prepared_state(self, organization, query):
        self._validate_prepared_state(organization)
        self._validate_query(organization, query)
        self._validate_anchor_carrier(organization.scene, query)

    @staticmethod
    def _directory_trace(prepared, directory=None) -> dict[str, Tensor]:
        """Expose compiled access columns separately from their applied source blocks."""
        directory = prepared.e_access_directory if directory is None else directory
        result = {
            "e_access_own_e_member_index": directory.own_e_member_index,
            "e_access_applied_EM": prepared.anchored_applied_EM,
            "e_access_applied_EE": prepared.anchored_applied_EE,
        }
        for label, rows in (("full", directory.full), ("restricted", directory.restricted)):
            for column in ("offsets", "member_index", "original_id", "is_module", "access_weight",
                           "applied_exchange", "structural_self", "measure"):
                result[f"e_access_{label}_{column}"] = getattr(rows, column)
        for role in ("em", "ee"):
            provenance = prepared.anchored_route_provenance[role]
            result[f"e_access_{role}_destination_ids"] = provenance["destination_ids"]
            result[f"e_access_{role}_donor_ids"] = provenance["donor_ids"]
        return result

    def _validate_anchor_carrier(self, scene, query) -> tuple[Tensor, Tensor]:
        indices = getattr(query, "anchor_indices", None)
        weights = getattr(query, "anchor_weights", None)
        if not isinstance(indices, Tensor) or not isinstance(weights, Tensor):
            raise ValueError("R13-8 queries require adapter-supplied anchor_indices and anchor_weights.")
        if indices.ndim != 3 or weights.shape != indices.shape or indices.shape[:2] != (
                query.batch_size, query.num_queries):
            raise ValueError("Anchor indices and weights must have matching [B,Q,K] axes.")
        if indices.dtype not in (torch.int32, torch.int64) or not weights.is_floating_point():
            raise TypeError("Anchor indices must be integers and anchor weights floating point.")
        if indices.device != query.coordinates.device or weights.device != query.coordinates.device:
            raise ValueError("Anchor carrier and query coordinates must share a device.")
        if weights.dtype != query.coordinates.dtype:
            raise ValueError("Anchor weights and query coordinates must share a floating dtype.")
        slots = indices.shape[-1]
        max_cover = 8 if scene.coordinate_dim == 3 else 4
        if (slots < 1 or (self.locator_mode == "e_anchor" and slots != 1)
                or (self.locator_mode == "local_e_cover" and slots > max_cover)):
            raise ValueError("The E locator exceeds the tensor-product cover for the scene dimension.")
        if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
            raise ValueError("Anchor weights must be finite and nonnegative.")
        query_mask = self._query_mask(query)
        positive = weights > 0
        if scene.num_environment_tokens == 0 and bool((positive & query_mask[..., None]).any()):
            raise ValueError("A query cannot select an E anchor from an empty E inventory.")
        if scene.num_environment_tokens and bool(
                (((indices < 0) | (indices >= scene.num_environment_tokens)) & positive).any()):
            raise ValueError("A positive anchor weight references an absent E slot.")
        if scene.num_environment_tokens:
            safe_indices = indices.clamp(0, scene.num_environment_tokens - 1).to(torch.long)
            selected_present = scene.environment_mask.gather(1, safe_indices.reshape(scene.batch_size, -1))
            selected_measure = scene.environment_measure.gather(1, safe_indices.reshape(scene.batch_size, -1))
            selected_present = selected_present.reshape_as(positive)
            selected_measure = selected_measure.reshape_as(weights)
            if bool((positive & ~(selected_present & (selected_measure > 0))).any()):
                raise ValueError("A positive anchor weight references an absent or zero-measure E slot.")
        if bool((positive & ~query_mask[..., None]).any()):
            raise ValueError("Masked queries cannot carry positive E anchor weights.")
        sums = weights.sum(-1)
        if bool((query_mask & ((sums - 1.0).abs() > 1.0e-5)).any()):
            raise ValueError("Every valid query's E anchor weights must sum to one.")
        if bool((~query_mask & (sums.abs() > 1.0e-7)).any()):
            raise ValueError("Masked queries must have zero E anchor weight.")
        for index in range(slots - 1):
            duplicate = ((indices[..., index, None] == indices[..., index + 1:])
                         & positive[..., index, None] & positive[..., index + 1:])
            if bool(duplicate.any()):
                raise ValueError("Positive E anchor slots must be deduplicated by the adapter.")
        return indices, weights


    @staticmethod
    def _segment_sum(values, indices, count):
        return values.new_zeros((count,) + values.shape[1:]).index_add(0, indices, values)

    def _packed_memberships(self, prepared, query, table, intervention):
        """Expand only located directory rows, retaining live selected priors."""
        anchors, weights = query.anchor_indices, query.anchor_weights
        batch, queries, slots = anchors.shape
        active = (weights > 0) & self._query_mask(query)[..., None]
        reads = active.nonzero(as_tuple=False)
        b, q, k = reads.unbind(-1)
        a = anchors[b, q, k]
        offsets = table.offsets.to(device=anchors.device)
        starts, lengths = offsets[b, a], offsets[b, a + 1] - offsets[b, a]
        read_id = torch.repeat_interleave(torch.arange(len(reads), device=anchors.device), lengths)
        previous = lengths.cumsum(0) - lengths
        local = torch.arange(read_id.numel(), device=anchors.device) - previous[read_id]
        entries = starts[read_id] + local
        members = table.member_index[entries]
        prior = _gather_scalar(table.access_weight, entries)
        original = table.original_id[entries]
        is_module = table.is_module[entries]
        structural = table.structural_self[entries]
        control = intervention.get("access_intervention", intervention.get("directory_intervention"))
        if control is not None:
            control = ({**intervention, "kind": control} if isinstance(control, str) else dict(control))
            kind = control.get("kind", control.get("mode"))
            keep = torch.ones_like(members, dtype=torch.bool)
            if kind == "self_only":
                own = prepared.e_access_directory.own_e_member_index[b[read_id], a[read_id]]
                keep = members == (prepared.scene.num_modules + own)
            elif kind in ("remove_member", "reassign_member"):
                role = control.get("source_role", control.get("member_role", control.get("role")))
                identity = control.get("source_id", control.get("member_id", control.get("original_id")))
                if role not in ("M", "E") or identity is None:
                    raise ValueError("Access interventions require source_role and source_id.")
                hit = (is_module == (role == "M")) & (original == int(identity)) & (structural == 0)
                if control.get("anchor_id") is not None:
                    hit = hit & (prepared.scene.environment_ids[b[read_id], a[read_id]] == int(control["anchor_id"]))
                if kind == "remove_member":
                    keep = ~hit
                else:
                    if self._captures_receiver_specific_message():
                        raise ValueError("Receiver-specific reuse requires an executed contextual edge for each member.")
                    target_role, target_id = control.get("target_role", role), control.get("target_id")
                    if target_role not in ("M", "E") or target_id is None:
                        raise ValueError("Reassignment requires target_role and target_id.")
                    ids = prepared.scene.module_ids if target_role == "M" else prepared.scene.environment_ids
                    mask = prepared.scene.module_mask if target_role == "M" else prepared.scene.environment_mask
                    if target_role == "E":
                        mask = mask & (prepared.scene.environment_measure > 0)
                    matches = (ids == int(target_id)) & mask
                    if not bool((matches.sum(-1) == 1).all()):
                        raise ValueError("Reassignment target must identify one present original member per scene.")
                    target_slot = matches.to(torch.long).argmax(-1)
                    if target_role == "E":
                        target_slot = target_slot + prepared.scene.num_modules
                    members = torch.where(hit, target_slot[b[read_id]], members)
                    original = torch.where(hit, original.new_full((), int(target_id)), original)
                    is_module = torch.where(hit, torch.full_like(is_module, target_role == "M"), is_module)
            else:
                raise ValueError("Unknown access intervention.")
            read_id, entries, members, prior, original, is_module = (
                value[keep] for value in (read_id, entries, members, prior, original, is_module))
        total = prepared.scene.num_modules + prepared.scene.num_environment_tokens
        pair_key = ((b[read_id] * queries + q[read_id]) * total + members)
        return {"reads": reads, "anchors": a, "weights": weights[b, q, k], "read_id": read_id,
                "entries": entries, "members": members, "prior": prior, "original": original,
                "is_module": is_module, "pair_key": pair_key}

    def _supports_checkpoint_integer_plan(self, intervention):
        """Only the standard directory expansion has the replay contract below."""
        return (self._packed_memberships.__func__ is AnchoredMemberRoutingCore._packed_memberships
                and intervention.get("access_intervention") is None
                and intervention.get("directory_intervention") is None)

    def _raw_union_scores(self, prepared, query, qstates, keys, *, query_terms=None, message_only=False):
        """Evaluate the unchanged factored scorer exactly once per union pair."""
        total = prepared.scene.num_modules + prepared.scene.num_environment_tokens
        query_index = torch.div(keys, total, rounding_mode="floor")
        member = keys.remainder(total)
        b = torch.div(query_index, query.num_queries, rounding_mode="floor")
        q = query_index.remainder(query.num_queries)
        module = member < prepared.scene.num_modules
        qnorm = self._routing_features(qstates)
        raw = qstates.new_zeros(keys.shape)
        counts = {}
        for role, use in (("M", module), ("E", ~module)):
            if message_only and role == "E":
                continue
            positions = use.nonzero(as_tuple=False).flatten()
            if query_terms is not None and positions.numel() == 0:
                counts[f"query_unique_union_raw_score_pairs_{role}"] = 0
                counts[f"query_{role}_member_query_affine_rows"] = query.batch_size * query.num_queries
                continue
            rb, rq, rm = b[positions], q[positions], member[positions]
            if role == "E":
                rm = rm - prepared.scene.num_modules
            scorer = self.member_router.member_M if role == "M" else self.member_router.member_E
            query_term = (F.linear(qnorm, scorer[0].weight[:, :self.context_dim], scorer[0].bias)
                          if query_terms is None else query_terms[role])
            key_term = prepared._anchored_affine_key_terms[f"member_{role}_{role}"]
            rows = torch.stack((rb, rq, rm), dim=-1)
            geometry = self._pair_geometry(prepared.scene, query, role, rows)
            if _fused_reader(query_term):
                from .training_kernels import gather_add
                projected = F.linear(geometry, scorer[0].weight[:, 2 * self.context_dim:])
                hidden = gather_add(query_term, key_term, rb, rq, rm, projected)
            else:
                hidden = query_term[rb, rq] + key_term[rb, rm]
                hidden = hidden + F.linear(geometry, scorer[0].weight[:, 2 * self.context_dim:])
            scores = scorer[2](scorer[1](hidden)).squeeze(-1)
            raw = raw.index_copy(0, positions, scores)
            counts[f"query_unique_union_raw_score_pairs_{role}"] = positions.numel()
            counts[f"query_{role}_member_query_affine_rows"] = query.batch_size * query.num_queries
        return raw, qnorm, counts

    def _selected_member_values(self, prepared, query, qstates, role, batch, query_index, slot):
        """Return values only for the selected original query/member pairs."""
        values = prepared.member_values_M if role == "M" else prepared.member_values_E
        return values[batch, slot], {}

    def _read_receiver_message(self, prepared, query, packed, union_index, uq, um, ub, beta, intervention):
        state = prepared.receiver_specific_message
        batch, queries = query.batch_size, query.num_queries
        mode = intervention.get("message_contrast", "native")
        if mode == "off":
            return beta.new_zeros((batch, queries, self.context_dim)), {}

        module_rows = packed["is_module"]
        if _training_execution.get():
            module_rows = module_rows.nonzero(as_tuple=False).flatten()
        row_index = packed["read_id"][module_rows]
        receiver = packed["anchors"][row_index]
        edge_batch = packed["reads"][row_index, 0]
        donor = packed["members"][module_rows]
        permutation = intervention.get("message_receiver_permutation")
        if permutation is not None:
            receiver = permutation[edge_batch, receiver]
        contrast = state.coefficients[edge_batch, receiver, donor] - state.receiver_mean[edge_batch, donor]
        contrast = contrast * state.receiver_mask.any(-1)[edge_batch, None]
        edge_weights = beta[module_rows, None]

        # Reduce scalar head moments first. The captured width-sized donor value
        # is gathered once for each selected query/member pair, never per address.
        module_ids = union_index[module_rows]
        if _training_execution.get():
            module_union, moment_index = _sorted_union_inverse(module_ids, uq.numel())
        else:
            module_union, moment_index = torch.unique(module_ids, sorted=True, return_inverse=True)
        values = state.donor_values[ub[module_union], um[module_union]]
        query_rows = uq[module_union]

        def project(coefficients):
            moments = self._segment_sum(edge_weights * coefficients, moment_index, module_union.numel())
            products = (moments[..., None] * values).flatten(1)
            result = self._segment_sum(products, query_rows, batch * queries)
            return F.linear(result, state.output_weight).reshape(batch, queries, self.context_dim)

        if mode == "native":
            message = project(contrast)
        else:
            message = project(contrast.mean(-1, keepdim=True).expand_as(contrast))
            if mode == "head_mean_norm_matched":
                native_norm = project(contrast).norm(dim=-1, keepdim=True)
                mean_norm = message.norm(dim=-1, keepdim=True)
                safe_norm = torch.where(mean_norm > 0, mean_norm, torch.ones_like(mean_norm))
                scale = torch.where((mean_norm > 0) & (native_norm > 0), native_norm / safe_norm, 1.)
                message = message * scale
        projections = 2 if mode == "head_mean_norm_matched" else 1
        return message, {
            "query_receiver_message_head_moment_entries": projections * contrast.numel(),
            "query_receiver_message_value_pairs": projections * module_union.numel(),
            "query_receiver_message_projection_rows": projections * batch * queries,
        }

    def _joint_field(self, encoded_query, module_context, environment_context):
        fused = torch.cat((encoded_query, module_context, environment_context), -1)
        return self.member_router.joint_head(self.member_router.joint_trunk(fused))

    def _receiver_prior(self, prepared, qnorm, packed, group, mass):
        """Tilt positive entries only within one query, receiver and donor role."""
        scene = prepared.scene
        batch, point, _ = packed["reads"].unbind(-1)
        rid, anchor, member = packed["read_id"], packed["anchors"], packed["members"]
        receiver = prepared._anchored_normalized_member_keys_E
        donor = torch.cat((prepared._anchored_normalized_member_keys_M, receiver), dim=1)
        coordinates = torch.cat((scene.module_coordinates, scene.environment_coordinates), dim=1)
        # Project first. Replicating the three full embeddings at every edge is expensive.
        first = self.receiver_score[0]
        rec, src, obs, sep = first.weight.split([self.context_dim] * 3 + [self.coordinate_dim], dim=1)
        rows = F.linear(receiver, rec, first.bias)[batch, anchor] + F.linear(qnorm, obs)[batch, point]
        delta = (coordinates[batch[rid], member] - scene.environment_coordinates[batch, anchor][rid])
        delta = delta / scene.coordinate_scale[batch[rid]]
        hidden = rows[rid] + F.linear(donor, src)[batch[rid], member] + F.linear(delta, sep)
        score = self.receiver_score[3](self.receiver_score[2](self.receiver_score[1](hidden))).squeeze(-1)
        prior = packed["prior"]
        denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
        mean = self._segment_sum(prior * score, group, len(mass)) / denominator
        # Broadcast the two roles. Indexing one gate per edge would accumulate
        # every edge gradient into just two addresses in the CUDA backward pass.
        module_gate, environment_gate = self.receiver_gate.tanh().unbind()
        gate = torch.where(packed["is_module"], module_gate, environment_gate)
        logits = .5 * gate * (score - mean[group])
        # expm1 gives exact identity at zero gate, including with non-deterministic sums.
        change = torch.expm1(logits)
        average_change = self._segment_sum(prior * change, group, len(mass)) / denominator
        return prior * ((1 + change) / (1 + average_change[group])), logits

    def _read_packed(self, prepared, query, qstates, qnorm, packed, union_keys, raw, *, return_trace,
                     value_cache=None, physical_value_counts=None, intervention=None, projection_cache=None,
                     directory=None, message_output=None):
        """Calibrate and normalize each located row/role, then coalesce values."""
        reads, rid = packed["reads"], packed["read_id"]
        read_count, groups = len(reads), 2 * len(reads)
        group = rid * 2 + (~packed["is_module"]).to(torch.long)
        union_index = (packed["union_index"] if "union_index" in packed else
                       torch.searchsorted(union_keys, packed["pair_key"]))
        scores, prior = _gather_scalar(raw, union_index), packed["prior"]
        tiny = torch.finfo(scores.dtype).tiny
        mass = self._segment_sum(prior, group, groups)
        if self.adaptive_receiver_read:
            prior, receiver_logits = self._receiver_prior(prepared, qnorm, packed, group, mass)
        if self.score_calibration == "bounded_tanh":
            ell = 4. * torch.tanh(scores / 4.)
        else:
            denominator = _gather_scalar(mass, group)
            if "source_ell" in packed:
                denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
            else:
                denominator = denominator.clamp_min(tiny)
            conditional = prior / denominator
            means = self._segment_sum(conditional * scores, group, groups)
            centered = scores - _gather_scalar(means, group)
            variance = self._segment_sum(conditional * centered.square(), group, groups)
            ell = 4. * torch.tanh(centered / (4. * torch.sqrt(_gather_scalar(variance, group) + 1.)))
        if "source_ell" in packed:
            ell = torch.where(packed["is_module"], packed["source_ell"], ell)
        if "source_ell" in packed:
            log_prior = torch.where(prior > 0, prior, torch.ones_like(prior)).log()
            log_weight = log_prior + torch.where(packed["is_module"], torch.zeros_like(ell), ell)
        else:
            log_weight = prior.clamp_min(tiny).log() + ell
        maximum = scores.new_full((groups,), -torch.inf).scatter_reduce(
            0, group, log_weight, reduce="amax", include_self=True)
        smallest = (torch.nextafter(scores.new_zeros(()), scores.new_ones(()))
                    if "source_ell" in packed else tiny)
        numerator = torch.exp(log_weight - _gather_scalar(maximum, group)).clamp_min(smallest)
        normalizer = self._segment_sum(numerator, group, groups)
        probabilities = numerator / _gather_scalar(normalizer, group).clamp_min(tiny)
        expectation = self._segment_sum(probabilities * ell, group, groups).reshape(read_count, 2)
        entropy = self._segment_sum(-probabilities * probabilities.clamp_min(tiny).log(), group, groups)
        entropy = entropy.reshape(read_count, 2)
        b, q, k = reads.unbind(-1)
        scene_count = torch.stack((prepared.scene.module_mask.sum(-1),
                                  (prepared.scene.environment_mask & (prepared.scene.environment_measure > 0)).sum(-1)), -1)
        eligible = scene_count[b].to(scores)
        entropy = torch.where(eligible > 1, entropy / eligible.clamp_min(2).log(), torch.zeros_like(entropy))
        agreement = None
        if message_output != "message" and self.environment_read_statistic == "access_prior_agreement":
            environment = ~packed["is_module"]
            log_q = _normalized_log_positive_prior(prior[environment], rid[environment], read_count)
            terms = _prior_agreement_terms(probabilities[environment], log_q)
            kl = self._segment_sum(terms, rid[environment], read_count)
            absolute_terms = self._segment_sum(terms.abs(), rid[environment], read_count)
            agreement = _agreement_from_kl(kl, absolute_terms, mass.reshape(read_count, 2)[:, 1] > 0)
        evidence = None
        if hasattr(self, "evidence_strength"):
            if self.score_calibration == "inherited":
                evidence_mean, evidence_variance = means, variance
            else:
                conditional_evidence = prior / _gather_scalar(mass, group).clamp_min(tiny)
                evidence_mean = self._segment_sum(conditional_evidence * scores, group, groups)
                evidence_variance = self._segment_sum(
                    conditional_evidence * (scores - _gather_scalar(evidence_mean, group)).square(), group, groups)
            evidence = torch.stack((mass.log1p(), evidence_mean.asinh(), evidence_variance.log1p()), -1)
            evidence = evidence.reshape(read_count, 2, 3)
        strength_parts, gate_parts = [], []
        for role_index, role in enumerate(("M", "E")):
            if message_output == "message" and role == "E":
                strength_parts.append(torch.zeros_like(strength_parts[0]))
                continue
            statistic = agreement if role == "E" and agreement is not None else entropy[:, role_index]
            gate_input = torch.cat((qnorm[b, q], expectation[:, role_index, None], statistic[:, None]), -1)
            logits = self.typed_read_gates[role](gate_input)
            contrast = logits[:, 0] - logits[:, 1]
            if evidence is not None:
                contrast = contrast + (evidence[:, role_index] * self.evidence_strength[role]).sum(-1)
            strength_parts.append(read_probability(contrast) * (mass.reshape(read_count, 2)[:, role_index] > 0))
            gate_parts.append(logits)
        strength = torch.stack(strength_parts, -1)
        if packed.get("suppress_module_values", False):
            strength = torch.stack((torch.zeros_like(strength[:, 0]), strength[:, 1]), dim=-1)
        beta = _gather_scalar(packed["weights"], rid) * _gather_scalar(strength.reshape(-1), group) * probabilities
        total = prepared.scene.num_modules + prepared.scene.num_environment_tokens
        uq = torch.div(union_keys, total, rounding_mode="floor")
        um = union_keys.remainder(total)
        ub = torch.div(uq, query.num_queries, rounding_mode="floor")
        contexts, counts = {}, {}
        message = None
        if self._captures_receiver_specific_message():
            message, counts = self._read_receiver_message(
                prepared, query, packed, union_index, uq, um, ub, beta, intervention or {})
        if message_output == "message":
            counts.update(query_anchor_member_pairs_M=beta.numel(),
                          query_anchor_normalization_rows_M=read_count,
                          query_anchor_typed_gate_rows_M=read_count)
            return message, None, counts

        coalesced = self._segment_sum(beta, union_index, len(union_keys))
        address_observer = _applied_address_read_observer.get()
        if address_observer is not None:
            path_columns = (reads, packed["anchors"], rid, packed["members"], packed["original"],
                            packed["is_module"], beta, union_index, coalesced)
            address_observer(prepared, query, *(column.detach() for column in path_columns))
            observe_message = getattr(address_observer, "observe_receiver_message", None)
            if observe_message is not None and message is not None:
                observe_message(prepared, query, message.detach(), *(column.detach() for column in path_columns))
        row_contexts = {} if getattr(self, "_uses_hyperedge_rows", False) else None
        for role_index, role in enumerate(("M", "E")):
            role_selected = ((um < prepared.scene.num_modules) if role == "M" else (um >= prepared.scene.num_modules))
            # Paired restricted reads share paid full scores, but reduce values
            # only for their own actual positive member coefficients.
            selected = role_selected & (coalesced > 0)
            positions = selected.nonzero(as_tuple=False).flatten()
            subset = None
            value_positions = positions
            if row_contexts is not None:
                # A row context precedes lambda. Even when a tiny coverage
                # coefficient underflows in H0's coalesced blend, G still needs
                # that row's actual messages and their rho/p gradients.
                in_rows = torch.zeros_like(coalesced, dtype=torch.bool).scatter(0, union_index, True)
                value_positions = (role_selected & in_rows).nonzero(as_tuple=False).flatten()
            slot = um[value_positions] - (prepared.scene.num_modules if role == "E" else 0)
            if value_cache is None:
                selected_values, value_counts = self._selected_member_values(
                    prepared, query, qstates, role, ub[value_positions],
                    uq[value_positions].remainder(query.num_queries), slot)
            else:
                cached = value_cache.get(role)
                if cached is None:
                    selected_values, value_counts = self._selected_member_values(
                        prepared, query, qstates, role, ub[value_positions],
                        uq[value_positions].remainder(query.num_queries), slot)
                    value_cache[role] = (value_positions, selected_values)
                else:
                    old_positions, old_values = cached
                    lookup = torch.searchsorted(old_positions, value_positions)
                    if old_positions.numel():
                        safe = lookup.clamp_max(old_positions.numel() - 1)
                        found = (lookup < old_positions.numel()) & (old_positions[safe] == value_positions)
                        selected_values = old_values
                    else:
                        found = torch.zeros_like(value_positions, dtype=torch.bool)
                        selected_values = qstates.new_zeros((value_positions.numel(), self.context_dim))
                    missing = (~found).nonzero(as_tuple=False).flatten()
                    value_counts = {}
                    if old_positions.numel():
                        # Positions are unique. A complete subset can read cached
                        # values directly, including in the gradient scatter.
                        if not missing.numel() and row_contexts is None and _fused_reader(old_values):
                            subset = safe
                        else:
                            selected_values = old_values[safe]
                    if missing.numel():
                        missing_values, value_counts = self._selected_member_values(
                            prepared, query, qstates, role, ub[value_positions[missing]],
                            uq[value_positions[missing]].remainder(query.num_queries), slot[missing])
                        selected_values = selected_values.index_copy(0, missing, missing_values)
                for name, value in value_counts.items():
                    physical_value_counts[name] = physical_value_counts.get(name, 0) + value
                value_counts = {}
            blended_values = (selected_values if row_contexts is None else
                              selected_values[torch.searchsorted(value_positions, positions)])
            if _fused_reader(blended_values) and row_contexts is None:
                from .training_kernels import blended_context
                weights = coalesced.index_select(0, positions).unsqueeze(1)
                context = blended_context(blended_values, weights, subset, uq[positions],
                                          query.batch_size * query.num_queries)
            else:
                contributions = blended_values * coalesced[positions, None]
                context = self._segment_sum(contributions, uq[positions], query.batch_size * query.num_queries)
            contexts[role] = context.reshape(query.batch_size, query.num_queries, self.context_dim)
            if row_contexts is not None:
                row_contexts[role], row_counts = self._hyperedge_role_rows(
                    role, packed, union_index, value_positions, selected_values, probabilities, strength,
                    projection_cache=projection_cache, physical_value_counts=physical_value_counts)
                counts.update(row_counts)
            memberships = packed["is_module"] if role == "M" else ~packed["is_module"]
            counts[f"query_anchor_member_pairs_{role}"] = memberships.sum().detach()
            counts[f"query_anchor_normalization_rows_{role}"] = read_count
            counts[f"query_anchor_typed_gate_rows_{role}"] = read_count
            counts[f"query_anchor_coalesced_value_pairs_{role}"] = positions.numel()
            counts[f"query_anchor_value_reduction_pairs_{role}"] = positions.numel()
            counts.update(value_counts)
        if message_output == "head_inputs":
            if message is None:
                message = torch.zeros_like(contexts["M"])
            return torch.cat((qstates, contexts["M"], contexts["E"], message), -1), None, counts
        module_context = contexts["M"] if message is None else contexts["M"] + message
        hyperedge_trace = None
        if hasattr(self, "_hyperedge_correction"):
            fused = torch.cat((qstates, module_context, contexts["E"]), -1)
            trunk = self.member_router.joint_trunk(fused)
            correction, hyperedge_counts, hyperedge_trace = self._hyperedge_correction(
                query, packed, contexts, row_contexts, intervention or {}, return_trace=return_trace)
            fields = self.member_router.joint_head(trunk + correction)
            counts.update(hyperedge_counts)
        else:
            fields = self._joint_field(qstates, module_context, contexts["E"])
        fields = fields * self._query_mask(query)[..., None].to(fields)
        counts["query_joint_field_head_rows"] = query.batch_size * query.num_queries
        observer = _applied_member_read_observer.get()
        if observer is not None:
            observer(prepared, query, union_keys, coalesced)
        trace = None
        if return_trace:
            trace = {"anchor_indices": query.anchor_indices, "anchor_weights": query.anchor_weights,
                     "anchor_read_indices": reads, "anchor_read_E_slots": packed["anchors"],
                     "anchor_read_member_read_index": rid, "anchor_read_member_index": packed["members"],
                     "anchor_read_original_id": packed["original"], "anchor_read_is_module": packed["is_module"],
                     "anchor_read_access_prior": prior, "anchor_read_probabilities": probabilities,
                     "anchor_read_calibrated_scores": ell, "anchor_read_strength": strength,
                     "anchor_read_coalesced_union_keys": union_keys,
                     "anchor_read_coalesced_member_coefficients": coalesced,
                     "original_module_ids": prepared.scene.module_ids,
                     "original_environment_ids": prepared.scene.environment_ids,
                     "anchored_applied_EM": prepared.anchored_applied_EM,
                     "anchored_applied_EE": prepared.anchored_applied_EE,
                     "context_M": contexts["M"], "context_E": contexts["E"], "joint_fields": fields}
            trace.update(self._directory_trace(prepared, directory))
            if self.adaptive_receiver_read:
                trace["anchor_read_original_prior"] = packed["prior"]
                trace["anchor_read_receiver_logits"] = receiver_logits
                trace["anchor_read_member_coefficients_before_coalescing"] = beta
            if message is not None:
                trace["receiver_specific_message"] = message
                trace["encoded_query"] = qstates
                trace["receiver_specific_message_stage"] = prepared.receiver_specific_message.stage_identity
                trace["anchor_read_member_coefficients_before_coalescing"] = beta
            if agreement is not None:
                trace["environment_read_statistic"] = self.environment_read_statistic
                trace["anchor_read_access_prior_agreement_E"] = agreement
            if hyperedge_trace is not None:
                trace.update(hyperedge_trace)
            if getattr(self, "reader_capability", None) == "all_native":
                trace["read_capability"] = "all_native"
            if evidence is not None:
                trace["anchor_read_strength_evidence"] = evidence
            for role_index, role in enumerate(("M", "E")):
                rho = fields.new_zeros(query.batch_size, query.num_queries, query.anchor_indices.shape[-1])
                rho = rho.index_put((b, q, k), strength[:, role_index])
                trace[f"anchor_read_strength_{role}"] = rho
                if getattr(self, "reader_capability", None) == "all_native":
                    trace[f"member_read_strength_{role}"] = rho.sum(-1)
                else:
                    trace[f"member_read_strength_{role}"] = (rho * query.anchor_weights).sum(-1)
                role_mask = um < prepared.scene.num_modules if role == "M" else um >= prepared.scene.num_modules
                positions = role_mask.nonzero(as_tuple=False).flatten()
                trace[f"member_score_union_indices_{role}"] = union_keys[positions]
                trace[f"member_score_union_values_{role}"] = raw[positions]
                trace[f"anchor_read_coalesced_member_coefficients_{role}"] = coalesced[positions]
                n = prepared.scene.num_modules if role == "M" else prepared.scene.num_environment_tokens
                slot = um[positions] - (prepared.scene.num_modules if role == "E" else 0)
                member_weights = fields.new_zeros(query.batch_size * query.num_queries, n)
                member_weights = member_weights.index_put((uq[positions], slot), coalesced[positions])
                trace[f"member_weights_{role}"] = member_weights.reshape(query.batch_size, query.num_queries, n)
                trace[f"candidate_mask_{role}"] = trace[f"member_weights_{role}"] > 0
        return fields, trace, counts

    def _decode_tile(self, prepared, query, read_modes, *, return_trace=False, intervention=None, directory=None,
                     integer_plan=None, message_output=None):
        controls = {} if intervention is None else dict(intervention)
        if set(controls) - ({"read_mode", "access_intervention", "directory_intervention", "member_role",
                            "member_id", "source_role", "source_id", "target_role", "target_id", "anchor_id",
                            "within_role_access_prior", "message_contrast", "message_receiver_permutation"}
                            | getattr(self, "_extra_read_interventions", set())):
            raise ValueError("Unsupported anchored read intervention.")
        qstates = self._query_states(prepared, query)
        directory = prepared.e_access_directory if directory is None else directory
        message_only = message_output == "message"
        if integer_plan:
            packed = {}
            for mode in read_modes:
                row = dict(integer_plan["memberships"][mode])
                b, q, k = row["reads"].unbind(-1)
                # Both floating inputs stay live during checkpoint recomputation.
                row["prior"] = _gather_scalar(getattr(directory, mode).access_weight, row["entries"])
                row["weights"] = query.anchor_weights[b, q, k]
                packed[mode] = row
            union_keys = integer_plan["union_keys"]
        else:
            packed = {mode: self._packed_memberships(prepared, query, getattr(directory, mode), controls)
                      for mode in read_modes}
            if message_only:
                for row in packed.values():
                    keep = row["is_module"]
                    for name in ("read_id", "entries", "members", "prior", "original", "is_module", "pair_key"):
                        row[name] = row[name][keep]
            keys = [row["pair_key"] for row in packed.values()]
            if _training_execution.get():
                members = prepared.scene.num_modules + prepared.scene.num_environment_tokens
                size = query.batch_size * query.num_queries * members
                union_keys, inverse = _sorted_union_inverse(torch.cat(keys), size)
                for row, ranks in zip(packed.values(), inverse.split([key.numel() for key in keys])):
                    row["union_index"] = ranks
            else:
                union_keys = torch.unique(torch.cat(keys), sorted=True)
            if integer_plan is not None:
                integer_plan["memberships"] = {}
                for mode, row in packed.items():
                    # Do not cache floating priors, anchor weights, scores, values,
                    # or their exact-positive selections across the replay.
                    indexes = {name: row[name].detach() for name in
                               ("reads", "anchors", "read_id", "entries", "members", "original",
                                "is_module", "pair_key")}
                    indexes["union_index"] = (row["union_index"] if "union_index" in row else
                                              torch.searchsorted(union_keys, row["pair_key"]))
                    row["union_index"] = indexes["union_index"]
                    integer_plan["memberships"][mode] = indexes
                integer_plan["union_keys"] = union_keys.detach()
        raw, qnorm, shared = self._raw_union_scores(prepared, query, qstates, union_keys,
                                                   message_only=message_only)
        outputs = {}
        share_values = len(read_modes) > 1 and getattr(self, "_share_paired_selected_values", False)
        value_cache = {} if share_values else None
        projection_cache = {} if share_values and getattr(self, "_uses_hyperedge_rows", False) else None
        for mode in read_modes:
            fields, trace, counts = self._read_packed(prepared, query, qstates, qnorm, packed[mode],
                                                     union_keys, raw, return_trace=return_trace,
                                                     value_cache=value_cache, physical_value_counts=shared,
                                                     intervention=controls, projection_cache=projection_cache,
                                                     directory=directory, message_output=message_output)
            if message_output is None:
                counts[f"query_{mode}_reader_head_rows"] = query.batch_size * query.num_queries
            outputs[mode] = (fields, trace, counts)
        return outputs, shared

    def _decode_requests(self, prepared, query, modes, *, intervention=None, return_trace=False,
                         message_output=None):
        self.validate_prepared_state(prepared, query)
        controls = {} if intervention is None else dict(intervention)
        message_contrast = controls.get("message_contrast", "native")
        permutation = controls.get("message_receiver_permutation")
        if (message_contrast not in _MESSAGE_CONTRAST_MODES
                or ((message_contrast != "native" or permutation is not None or message_output == "message")
                    and not self._captures_receiver_specific_message())):
            raise ValueError("Message contrast diagnostics and proposal reads require receiver-specific reuse.")
        if permutation is not None:
            measure = prepared.scene.environment_measure
            present = prepared.scene.environment_mask
            slots = torch.arange(measure.shape[-1], device=measure.device).expand_as(measure)
            if (not isinstance(permutation, Tensor) or permutation.dtype != torch.long
                    or permutation.shape != measure.shape or permutation.device != measure.device
                    or not torch.equal(permutation.sort(-1).values, slots)
                    or not torch.equal(measure.gather(1, permutation), measure)
                    or not torch.equal(present.gather(1, permutation), present)):
                raise ValueError("Receiver reassignment must permute equal-measure, equally present E records.")
        prior_override = controls.get("within_role_access_prior")
        if prior_override not in (None, "measure_only"):
            raise ValueError("The within-role access intervention must be 'measure_only'.")
        if prior_override is not None and (
                controls.get("access_intervention") is not None
                or controls.get("directory_intervention") is not None):
            raise ValueError("The fixed-support access intervention cannot change the selected members.")
        if prior_override is not None and getattr(self, "reader_capability", None) == "all_native":
            raise ValueError("All-native reads have no selected access rows to intervene on.")
        directory = prepared.e_access_directory
        intervention_entries = 0
        if prior_override == "measure_only" and self.within_role_access_prior == "learned":
            directory = _measure_only_access_directory(directory, prepared.scene, modes)
            intervention_entries = sum(getattr(directory, mode).member_index.numel() for mode in modes)
        execution = _decoder_execution.get()
        fraction = 0.0 if execution == "checkpoint" else float(execution)
        tile_count = (query.num_queries + self.query_tile_size - 1) // self.query_tile_size
        retained = set(retained_decoder_tile_indices(tile_count, fraction))
        if return_trace and query.num_queries > self.query_tile_size:
            raise ValueError("Anchored traces require an explicit query slice within query_tile_size.")
        fields = {mode: [] for mode in modes}
        counts = {mode: {} for mode in modes}
        shared_counts, traces = {}, {}
        count_keys = self._ANCHOR_COUNT_KEYS
        if self._captures_receiver_specific_message():
            count_keys = count_keys + _MESSAGE_COUNT_KEYS
        for tile_index, start in enumerate(range(0, query.num_queries, self.query_tile_size)):
            tile = slice_query_v1(query, start, min(start + self.query_tile_size, query.num_queries))
            if (self.training and torch.is_grad_enabled() and not return_trace
                    and (tile_index not in retained or not _below_retention_cutoff(tile.coordinates.device))):
                integer_plan = ({} if message_output is None and _checkpoint_integer_plans.get()
                                and self._supports_checkpoint_integer_plan(controls) else None)
                plan_versions = (tuple(_tensor_version(value) for value in
                                       (tile.anchor_indices, tile.anchor_weights)
                                       + (() if tile.query_mask is None else (tile.query_mask,))),
                                 self._directory_versions(directory)) if integer_plan is not None else None
                def execute(coordinates, anchor_weights, tile=tile, integer_plan=integer_plan,
                            plan_versions=plan_versions, indexed=_training_execution.get()):
                    if integer_plan:
                        current_versions = (tuple(_tensor_version(value) for value in
                                                  (tile.anchor_indices, tile.anchor_weights)
                                                  + (() if tile.query_mask is None else (tile.query_mask,))),
                                            self._directory_versions(directory))
                        if current_versions != plan_versions:
                            raise ValueError("Checkpoint membership changed before replay; rebuild the prediction.")
                    local = replace(tile, coordinates=coordinates, anchor_weights=anchor_weights)
                    # Backward can replay this closure after the caller leaves its execution scope.
                    with anchored_training_execution(indexed):
                        result, shared = self._decode_tile(prepared, local, modes, intervention=controls,
                                                           directory=directory, integer_plan=integer_plan,
                                                           message_output=message_output)
                    tensors = tuple(result[mode][0] for mode in modes)
                    packed_counts = tuple(_pack_work_counts(result[mode][2], count_keys, coordinates) for mode in modes)
                    return tensors + packed_counts + (_pack_work_counts(shared, count_keys, coordinates),)
                result = checkpoint(execute, tile.coordinates, tile.anchor_weights, use_reentrant=False)
                output_fields = result[:len(modes)]
                local_counts = result[len(modes):2 * len(modes)]
                local_shared = result[-1]
            else:
                result, shared = self._decode_tile(prepared, tile, modes, return_trace=return_trace,
                                                   intervention=controls, directory=directory,
                                                   message_output=message_output)
                output_fields = tuple(result[mode][0] for mode in modes)
                local_counts = tuple(_pack_work_counts(result[mode][2], count_keys, tile.coordinates) for mode in modes)
                local_shared = _pack_work_counts(shared, count_keys, tile.coordinates)
                if return_trace:
                    traces = {mode: result[mode][1] for mode in modes}
            for mode, output, local_count in zip(modes, output_fields, local_counts):
                fields[mode].append(output)
                counts[mode] = local_count.detach() if not isinstance(counts[mode], Tensor) else counts[mode] + local_count.detach()
            shared_counts = local_shared.detach() if not isinstance(shared_counts, Tensor) else shared_counts + local_shared.detach()
        def unpack(value):
            return ({name: int(number) for name, number in zip(count_keys, value.cpu().tolist())}
                    if isinstance(value, Tensor) else {})
        outputs = {}
        output_width = {None: self.output_dim, "message": self.context_dim,
                        "head_inputs": 4 * self.context_dim}[message_output]
        for mode in modes:
            output = (torch.cat(fields[mode], 1) if fields[mode]
                      else query.coordinates.new_zeros(query.batch_size, 0, output_width))
            outputs[mode] = InteractionJointOutput(output, traces.get(mode), unpack(counts[mode]))
        shared = unpack(shared_counts)
        if intervention_entries:
            shared["intervention_measure_only_access_entries"] = int(intervention_entries)
        return outputs, shared

    def decode(self, organization, query, controls=None, *, intervention=None, return_trace=False,
               trace_request=None, **kwargs):
        if controls is not None or any(value is not None and value is not False for value in kwargs.values()):
            raise ValueError("Anchored joint prediction accepts no historical affine controls.")
        intervention = {} if intervention is None else dict(intervention)
        mode = intervention.get("read_mode", self._read_execution_override or "full")
        validate_read_mode(mode)
        outputs, shared = self._decode_requests(organization, query, (mode,), intervention=intervention,
                                                return_trace=return_trace or trace_request is not None)
        output = outputs[mode]
        for key, value in shared.items():
            output.work_counts[key] = output.work_counts.get(key, 0) + value
        return output

    def decode_paired(self, organization, query, *, intervention=None, return_trace=False, trace_request=None):
        outputs, shared = self._decode_requests(organization, query, ("full", "restricted"),
                                                intervention=intervention,
                                                return_trace=return_trace or trace_request is not None)
        return outputs["full"], outputs["restricted"], shared

    def decode_head_inputs(self, prepared, query, *, read_mode=None, intervention=None):
        """Keep the ordinary head inputs separate for physical proposal evaluation."""
        if hasattr(self, "_hyperedge_correction"):
            raise ValueError("The ordinary head inputs do not include a nonlinear hyperedge correction.")
        output = self._decode_proposal_parts(prepared, query, read_mode, intervention, "head_inputs")
        encoded, module, environment, message = output.joint_fields.split(self.context_dim, dim=-1)
        return ReceiverMessageHeadInputs(encoded, module, environment, message, self._query_mask(query),
                                         output.work_counts)

    def decode_message_only(self, prepared, query, *, read_mode=None, intervention=None):
        """Compute the same receiver message without ordinary member values or the E read."""
        output = self._decode_proposal_parts(prepared, query, read_mode, intervention, "message")
        return ReceiverMessageRead(output.joint_fields, output.work_counts)

    def _decode_proposal_parts(self, prepared, query, mode, intervention, message_output):
        mode = validate_read_mode(mode or self._read_execution_override or "full")
        outputs, shared = self._decode_requests(prepared, query, (mode,), intervention=intervention,
                                                message_output=message_output)
        output = outputs[mode]
        for key, value in shared.items():
            output.work_counts[key] = output.work_counts.get(key, 0) + value
        return output

    def evaluate_head_inputs(self, inputs: ReceiverMessageHeadInputs, receiver_message: Tensor | None = None):
        """Apply the joint field head using a message at the same physical query positions."""
        message = inputs.receiver_message if receiver_message is None else receiver_message
        if message.shape != inputs.module_context.shape:
            raise ValueError("A substituted receiver message must match the baseline head inputs.")
        fields = self._joint_field(inputs.encoded_query, inputs.module_context + message, inputs.environment_context)
        return fields * inputs.query_mask[..., None].to(fields)

    def member_routing_intervention(self, probe_name, prepared, query, query_indices=None):
        if probe_name != "remove_contextual_message_recompute":
            raise ValueError("Legacy M-directory probes do not apply to anchored reads; use E-directory interventions.")
        return super().member_routing_intervention(probe_name, prepared, query, query_indices)


__all__ = [
    "AnchoredMemberRoutingCore",
    "anchored_decoder_execution",
    "anchored_training_execution",
    "anchored_checkpoint_integer_plans",
    "retained_decoder_tile_indices",
    "AnchoredRoleRead",
    "EAccessDirectory",
    "EAccessRow",
    "PackedEAccessRows",
    "anchored_row_read",
    "blend_anchored_contexts",
    "compile_e_access_directory",
]
