"""Thermal-specific units, quadrature and service-safe tensor encoding."""

import numpy as np
import torch

from honf_inverse_core.assembly.multiregion_support import MultiregionSupport

from .multiregion_operations import (
    AREA, CELLS, DY, INLET, LINEAR, NAMES, OUTLET, PRODUCT, SECTION, TARGET_MASK, XY, reductions,
)
from .redesign_bank_plan import draw_key

MAX_MEMBERS = 12
DIMENSIONS = {"member_dim": 4, "spatial_dim": 2, "channels": 5, "axes": 3, "width": 64}


def row_operators(normalization, bins=8):
    """Exact map from physical strip and public means, including the section product."""
    raw = np.zeros((len(NAMES), 32 + 3 * bins, 6))
    for op in (0, *range(8, len(NAMES))):
        raw[op, :32, :5] = LINEAR[op, :32]
    for i, sites in enumerate((INLET, OUTLET, SECTION)):
        rows = slice(32 + bins * i, 32 + bins * (i + 1))
        grouped = sites.reshape(bins, -1)
        for op in ((3,), (1, 2, 3, 7), (4, 5, 6))[i]:
            raw[op, rows, :5] = LINEAR[op, grouped].sum(1)
            raw[op, rows, 5] = PRODUCT[op, grouped].sum(1)
    channels = np.array(normalization["field"])
    factors = np.r_[channels, channels[0] * channels[4]]
    return raw * factors / np.asarray(normalization["level"])[:, None, None]


def make_support(normalization, device="cpu", *, bins=8, dtype=torch.float32):
    weight = np.full(len(CELLS), AREA)
    group = np.full(len(CELLS), -1, dtype=np.int64)
    field_group = np.zeros(len(CELLS), dtype=np.int64)
    for i, sites in enumerate((INLET, OUTLET, SECTION)):
        group[sites.reshape(bins, -1)] = 32 + bins * i + np.arange(bins)[:, None]
        field_group[sites] = i + 1
    group[:32] = np.arange(32)
    field_group[:32] = 0
    weight[:32] = 2.25
    weight[SECTION] = DY
    scale = np.asarray(normalization["field"])
    level = np.asarray(normalization["level"])[:, None, None]
    blocks = np.repeat(np.arange(4), (32, bins, bins, bins))

    def real(array):
        return torch.as_tensor(array, dtype=dtype)

    return MultiregionSupport(
        positions=real((XY - [1.45, 1]) / [9.1, 4]), group_index=torch.tensor(group),
        field_groups=torch.tensor(field_group), field_weight=real(weight), label_mask=torch.tensor(TARGET_MASK),
        reduction=real(reductions(bins)), proposal_block=torch.tensor(blocks),
        product_channels=torch.tensor([[0, 4]]), moment_rows=torch.tensor(blocks[:, None] == 3),
        operation_linear=real(LINEAR * scale / level),
        operation_product=real(PRODUCT[..., None] * scale[0] * scale[4] / level),
        operation_constant=real(np.zeros(len(NAMES))), operation_rows=real(row_operators(normalization, bins)),
    ).to(device)


def encode_members(members, reynolds, free, key, seed):
    raw = np.asarray(members, float)
    n = len(raw)
    features = np.zeros((MAX_MEMBERS, 4), np.float32)
    features[:n, :3] = (raw - [1.45, 1, .5]) / [9.1, 4, 1.5]
    features[:n, 3] = reynolds / 200
    editable = np.zeros((MAX_MEMBERS, 3), bool)
    editable[:n] = free if len(free) else True
    order = np.arange(MAX_MEMBERS)
    rng = np.random.default_rng(draw_key("correspondence", str(key), seed))
    for role in np.unique(editable[:n], axis=0):
        ids = np.flatnonzero((editable[:n] == role).all(1))
        if len(ids) > 1:
            shuffled = rng.permutation(ids)
            order[shuffled] = np.roll(shuffled, 1)
    return dict(members=features, active=order < n, free=editable, shuffle_index=order)


def encode_observation(obs, request, normalization, seed, key):
    """No outcome, witness, role, difficulty, future layout or target enters this call."""
    features = encode_members(obs.members, request.re, request.free, key, seed)
    shares = np.zeros((len(CELLS), MAX_MEMBERS), np.float32)
    shares[:, :len(obs.members)] = obs.shares
    mass = np.stack([obs.module_mass, obs.environment_mass, obs.organization_available], -1)
    values = np.where(obs.valid, obs.fields / normalization["field"], 0)
    return dict(**features, values=values.astype(np.float32), valid=obs.valid,
                mass=mass.astype(np.float32), shares=shares)


def encode_request(request, normalization, *, bins=8, remaining_reads=8, neutral=None):
    """No physical reference is required to construct a request."""
    n = len(NAMES)
    terms = np.zeros(n, bool)
    guards = terms.copy()
    bounds = np.tile(np.array([-np.inf, np.inf], np.float32), (n, 1))
    closure = np.ones((n, 2), bool)
    inset = np.zeros(n, np.float32)
    action = normalization["fixed_change" if request.fixed_total else "change"]
    for band in request.terms:
        k = band.index
        if terms[k]:
            raise ValueError("Combine repeated bounds on the same operation before encoding")
        scale = normalization["level"][k]
        terms[k], guards[k] = True, band.guard
        bounds[k] = band.lo / scale, band.hi / scale
        closure[k] = band.lower_closed, band.upper_closed
        inset[k] = min(.1, .4 * (band.hi - band.lo) / scale, .5 * action[k] / scale)
    required = (row_operators(normalization, bins)[terms] != 0).any(0)
    # A section transport proposal includes both colocated factors and their product.
    required[required[:, 5], 0] = True
    required[required[:, 5], 4] = True
    optional = np.zeros_like(required)
    ids = request.neutral if neutral is None else np.asarray(neutral, dtype=int)
    ids = ids[~request.required.any(-1)[ids]]
    optional[ids, :5] = TARGET_MASK[ids]
    return dict(terms=terms, guards=guards, bounds=bounds, closure=closure, inset=inset,
                neutral_rows=optional, required_rows=required, remaining_reads=np.float32(remaining_reads),
                distance_floor=np.float32(request.floor), fixed_total=np.bool_(request.fixed_total),
                history=np.zeros(required.shape, np.float32), tie=np.float32(1e-6))


def tensor_batch(rows, device):
    return {k: torch.as_tensor(np.stack([v[k] for v in rows]), device=device) for k in rows[0]}
