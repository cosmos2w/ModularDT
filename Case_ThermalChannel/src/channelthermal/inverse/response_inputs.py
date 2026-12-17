"""Physical state features and fixed response supervision for the Thermal adapter."""

import numpy as np
import torch
from scipy.spatial.distance import cdist

from .assembly_bank import FIELD_CHANNELS, MIN_CENTER_DISTANCE
from .local_assembly import conditions
from .transport_observations import AXES, LOW, SPAN

DIMENSIONS = {"member_dim": 15, "spatial_dim": 2, "channels": 5, "axes": 3}
FAMILIES = ("position", "power", "exchange", "mixed", "reused_mixed")
WITHHELD = ((12, 0), (20, 0), (14, 4), (22, 4))


def encode_state(obs, reynolds, free, physical, *, capacity=None):
    """The same encoding for a sensed public input and the parent of stored probes."""
    records = np.asarray(obs.members, dtype=np.float64)
    n = len(records)
    capacity = capacity or n
    unit = (records - LOW) / SPAN
    sep = cdist(records[:, :2], records[:, :2])
    np.fill_diagonal(sep, np.inf)
    members = np.zeros((capacity, DIMENSIONS["member_dim"]), np.float32)
    members[:n, :9] = np.column_stack((unit, free, np.minimum(unit, 1 - unit)))
    members[:n, 9] = sep.min(1) - MIN_CENTER_DISTANCE
    power = records[:, 2].mean()
    members[:n, 10:] = power - 1.0, 1.5 - power, n / 12.0, reynolds / 200.0, conditions(reynolds)["nu"] * 20.0
    valid = obs.valid & np.isfinite(obs.fields)
    values = np.where(valid, (obs.fields - physical["field_mean"]) / physical["field_std"], 0.0)
    positions = obs.positions / AXES
    relative = np.zeros((len(positions), capacity, 2), np.float32)
    relative[:, :n] = positions[:, None] - records[None, :, :2] / AXES
    free_mask = np.zeros((capacity, 3), bool)
    free_mask[:n] = free
    shares = np.zeros((len(positions), capacity), np.float32)
    mass = np.zeros((len(positions), 3), np.float32)
    if obs.shares is not None:
        shares[:, :n] = obs.shares
        mass[:] = np.column_stack((obs.module_mass, obs.environment_mass, obs.organization_available))
    shift_index = np.arange(capacity)
    order = sorted(range(n), key=lambda i: str(obs.member_ids[i]))
    shift_index[order] = np.roll(order, 1)
    return {
        "members": members,
        "active": np.arange(capacity) < n,
        "free": free_mask,
        "positions": positions.astype(np.float32),
        "values": values.astype(np.float32),
        "valid": valid,
        "relative": relative,
        "mass": mass,
        "shares": shares,
        "shift_index": shift_index,
    }


def stack_batch(rows, device):
    return {key: torch.as_tensor(np.stack([row[key] for row in rows]), device=device) for key in rows[0]}


def family_weights(valid, family):
    """Average locations then channels within edit, edits within family, families within base."""
    mask = valid.astype(np.float64)
    if mask.ndim == 3:
        mask /= np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    axes = tuple(range(1, mask.ndim))
    mask /= np.maximum(mask.sum(axis=axes, keepdims=True), 1.0)
    contributions = []
    for name in FAMILIES:
        section = family == name
        mass = mask[section].sum()
        if mass > 0:
            mask[section] /= mass
            contributions.append(name)
    if "reused_mixed" in contributions:
        # Auxiliary rows cannot create mixed-family mass when new mixed labels are unavailable.
        contributions.remove("reused_mixed")
        if "mixed" in contributions:
            mask[family == "mixed"] *= 0.75
            mask[family == "reused_mixed"] *= 0.25
        else:
            mask[family == "reused_mixed"] = 0
    return (mask / max(1, len(contributions))).astype(np.float32)


def _band_spec(bank, base, pair):
    def row(name):
        (term,) = bank.requests[pair[name]]["terms"]
        vector = np.zeros_like(bank.operation_matrix[0])
        for sign, support in zip((1, -1), term["supports"], strict=True):
            vector[int(support["name"][1:]), FIELD_CHANNELS.index(term["channel"])] = sign
        (index,) = np.nonzero((bank.operation_matrix == vector).all(axis=(1, 2)))[0]
        value = (base.fields[vector != 0] * vector[vector != 0]).sum()
        return index, [
            (bound - value) / bank.operation_scales[index] if bound is not None else missing
            for bound, missing in zip((term["lower"], term["upper"]), (-np.inf, np.inf))
        ]

    near, first = row("near")
    far, second = row("far")
    if near != far:
        raise ValueError("Both demands must address the same physical operation")
    return near, np.asarray([first, second], dtype=np.float32)


def training_row(bank, base, pair, physical, width, *, power_only=False):
    row = encode_state(base.observation, base.reynolds, base.free, physical, capacity=12)
    edits = [e for e in bank.edits_by_base.get(base.base_id, ()) if not power_only or e.family in ("power", "hold")]
    count = len(edits)
    motion = np.zeros((width, 12, 3), np.float32)
    field_target = np.zeros((width, 32, 5), np.float32)
    operation_target = np.zeros((width, 6), np.float32)
    field_valid = np.zeros_like(field_target, dtype=bool)
    operation_valid = np.zeros_like(operation_target, dtype=bool)
    band_available = np.zeros(width, bool)
    family = np.full(width, "", dtype="U16")
    if count:
        section = slice(0, count)
        family[section] = [e.family for e in edits]
        motion[section, : len(base.members)] = [e.normalized_motion for e in edits]
        field_valid[section] = [e.label_valid for e in edits]
        for query, channel in WITHHELD:
            field_valid[:, query, channel] = False
        operation_valid[section] = [e.operation_valid for e in edits]
        field_target[section] = np.where(
            field_valid[section], np.stack([e.field_delta for e in edits]) / bank.field_scales, 0.0
        )
        operation_target[section] = np.where(
            operation_valid[section], np.stack([e.operation_delta for e in edits]) / bank.operation_scales, 0.0
        )
    if not np.isfinite(field_target).all() or not np.isfinite(operation_target).all():
        raise ValueError(f"Non-finite supervised difference for {base.base_id}")
    band_index = 0
    bounds = np.zeros((2, 2), np.float32)
    if pair is not None and count:
        band_index, bounds = _band_spec(bank, base, pair)
        band_available[:] = operation_valid[:, band_index] & (family != "reused_mixed")
        if np.isnan(bounds).any():
            raise ValueError(f"Missing protected support for {base.base_id}")
        if (family == "hold").sum() != 1:
            raise ValueError(f"Expected exactly one hold in {base.base_id}")
    target = operation_target[:, band_index, None]
    distances = np.maximum(bounds[None, :, 0] - target, 0.0) + np.maximum(target - bounds[None, :, 1], 0.0)
    # Hold is an exact identity, not a fifth supervised perturbation family.
    field_valid[family == "hold"] = False
    operation_valid[family == "hold"] = False
    field_weight = family_weights(field_valid, family)
    operation_weight = family_weights(operation_valid, family)
    return dict(
        row,
        motion=motion,
        field_target=field_target,
        field_weight=field_weight,
        operation_target=operation_target,
        operation_weight=operation_weight,
        band_index=band_index,
        bounds=bounds,
        target_distance=distances,
        band_available=band_available,
        field_eligible=field_weight.any(),
        operation_eligible=operation_weight.any(),
        bands_eligible=band_available.any(),
    )


def pack(bank, physical, device, *, power_only=False):
    pairs = {p["base_id"]: p for p in (*bank.fit_pairs, *bank.dev_pairs)}
    populations = ("fit_factual", "fit_protected", "dev_factual", "dev_magnitude")
    width = max(len(edits) for edits in bank.edits_by_base.values())
    packed = []
    for population in populations:
        bases = [base for base in bank.bases if base.population == population]
        rows = [
            training_row(bank, base, pairs.get(base.base_id), physical, width, power_only=power_only) for base in bases
        ]
        packed.append(stack_batch(rows, device))
    train = tuple(packed[:2])
    masks = tuple({key: rows[key + "_eligible"] for key in ("field", "operation", "bands")} for rows in train)
    return train, tuple(packed[2:]), masks
