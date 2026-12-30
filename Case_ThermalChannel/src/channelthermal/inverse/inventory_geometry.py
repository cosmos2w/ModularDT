"""Static Thermal inventory feasibility and unordered physical separation."""

from __future__ import annotations

from hashlib import sha256
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

from .assembly_bank import COUNTS, MEMBER_HIGH, MEMBER_LOW, MIN_CENTER_DISTANCE

LOWER = np.asarray(MEMBER_LOW)
UPPER = np.asarray(MEMBER_HIGH)
RANGE = UPPER - LOWER
POWER_ATOL = 1e-8
REQUIRED_FLUID_DISTANCE = 0.45001
MAX_REPAIR = 0.03
MAX_REPAIR_ITERATIONS = 60
SUPPORTED_COUNTS = frozenset(COUNTS) - {1}
CUTOFF = 0.25


def physical_identity(members, reynolds, *, unordered=False):
    """Exact FP64 identity. Ordered equality is required for cache reuse."""
    members = np.asarray(members, dtype="<f8")
    if unordered:
        members = members[np.lexsort(members.T[::-1])]
    digest = sha256(np.asarray([reynolds], dtype="<f8").tobytes())
    digest.update(members.tobytes())
    return digest.hexdigest()


def project_power(p, total, *, lower=MEMBER_LOW[-1], upper=MEMBER_HIGH[-1]):
    """Euclidean projection onto bounded powers with the prescribed sum."""
    p = np.asarray(p, dtype=np.float64)
    low = np.broadcast_to(lower, p.shape)
    high = np.broadcast_to(upper, p.shape)
    if p.ndim != 1 or not np.isfinite(p).all() or not np.isfinite(total):
        raise ValueError("Expected finite powers and total")
    if np.any(low > high) or total < low.sum() - POWER_ATOL or total > high.sum() + POWER_ATOL:
        raise ValueError("Fixed total is outside adjustable power capacity")
    if not len(p):
        return p.copy()
    total = float(np.clip(total, low.sum(), high.sum()))
    if np.all(p >= low) and np.all(p <= high) and p.sum() == total:
        return p.copy()
    left, right = float(np.min(low - p)), float(np.max(high - p))
    for _ in range(60):
        middle = (left + right) / 2
        if np.clip(p + middle, low, high).sum() < total:
            left = middle
        else:
            right = middle
    projected = np.clip(p + (left + right) / 2, low, high)
    # Use the column with the most capacity to absorb the floating-point residual.
    residual = total - projected.sum()
    room = high - projected if residual > 0 else projected - low
    index = int(room.argmax())
    projected[index] = np.clip(projected[index] + residual, low[index], high[index])
    return projected


def static_failures(members, *, allowed_counts=SUPPORTED_COUNTS, fixed_total=None, required_xy=()):
    """Evaluate the decoded records in FP64, preserving the reason for a refusal."""
    members = np.asarray(members, dtype=np.float64)
    if members.ndim != 2 or members.shape[1] != 3 or not np.isfinite(members).all():
        return ("invalid_members",)
    count = len(members)
    if count not in SUPPORTED_COUNTS or count not in allowed_counts:
        return ("unsupported_count",)
    failures = []
    if np.any((members < LOWER) | (members > UPPER)):
        failures.append("member_bounds")
    total = members[:, 2].sum()
    if total < count - POWER_ATOL or total > 1.5 * count + POWER_ATOL:
        failures.append("count_power_capacity")
    if fixed_total is not None and (not np.isfinite(fixed_total) or abs(total - fixed_total) > POWER_ATOL):
        failures.append("fixed_total")
    left, right = np.triu_indices(count, 1)
    offset = members[left, :2] - members[right, :2]
    if (np.hypot(offset[:, 0], offset[:, 1]) < MIN_CENTER_DISTANCE).any():
        failures.append("disk_clearance")
    required = np.asarray(required_xy, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(required).all():
        raise ValueError("Required fluid coordinates must be finite")
    if len(required) and np.any(np.linalg.norm(members[:, None, :2] - required, axis=-1) < REQUIRED_FLUID_DISTANCE):
        failures.append("required_fluid")
    return tuple(failures)


def _repair_positions(raw, mutable, required):
    """One bounded closest-position solve with all relevant clearance inequalities."""
    lower = np.where(mutable, np.maximum(LOWER[:2], raw - MAX_REPAIR * RANGE[:2]), raw)
    upper = np.where(mutable, np.minimum(UPPER[:2], raw + MAX_REPAIR * RANGE[:2]), raw)
    if np.any(lower > upper) or np.any((~mutable) & ((raw < LOWER[:2]) | (raw > UPPER[:2]))):
        return None, 0
    left, right = np.triu_indices(len(raw), 1)
    pair_movable = (mutable[left] | mutable[right]).any(axis=-1)
    if np.any(~pair_movable & (np.linalg.norm(raw[left] - raw[right], axis=-1) < MIN_CENTER_DISTANCE)):
        return None, 0
    left, right = left[pair_movable], right[pair_movable]
    # Exclude protected sites that cannot be reached anywhere in the correction box.
    site_delta = np.maximum(lower[:, None] - required, required - upper[:, None]).clip(min=0)
    nearest = np.linalg.norm(site_delta, axis=-1)
    movable_rows = mutable.any(axis=-1)
    if np.any(nearest[~movable_rows] < REQUIRED_FLUID_DISTANCE):
        return None, 0
    rows, sites = np.nonzero(movable_rows[:, None] & (nearest < REQUIRED_FLUID_DISTANCE + 1e-8))
    if not mutable.any():
        return raw.copy(), 0

    def positions(delta):
        values = raw.copy()
        values[mutable] += delta * scales
        return values

    def margins(delta):
        values = positions(delta)
        pair_delta = values[left] - values[right]
        required_delta = values[rows] - required[sites]
        return np.r_[
            np.einsum("ij,ij->i", pair_delta, pair_delta) - (MIN_CENTER_DISTANCE + 1e-8) ** 2,
            np.einsum("ij,ij->i", required_delta, required_delta) - (REQUIRED_FLUID_DISTANCE + 1e-8) ** 2,
        ]

    scales = np.broadcast_to(RANGE[:2], raw.shape)[mutable]
    lo, hi = (lower - raw)[mutable] / scales, (upper - raw)[mutable] / scales
    start = np.clip(0.0, lo, hi)
    if not len(left) and not len(rows):
        return positions(start), 0
    initial = positions(start)
    if (initial[left] == initial[right]).all(axis=-1).any() or (initial[rows] == required[sites]).all(axis=-1).any():
        # A coincident pair has a zero squared-distance gradient.
        start = np.clip(start + np.linspace(1e-6, 2e-6, len(start)), lo, hi)
    result = minimize(
        lambda delta: 0.5 * (delta @ delta), start, jac=lambda delta: delta,
        method="SLSQP", bounds=list(zip(lo, hi)),
        constraints={"type": "ineq", "fun": margins},
        options={"maxiter": MAX_REPAIR_ITERATIONS, "ftol": 1e-12},
    )
    return np.clip(positions(result.x), lower, upper), int(result.nit)


def realize(
    source, member_ids, keep, active, proposal, *, fixed_total, required_xy=(), locked,
    must_keep, allowed_counts, birth_id=None, power_bounds=None,
):
    """Copy inactive axes, test an edit, and optionally make one bounded correction."""
    started = perf_counter()
    source = np.asarray(source, dtype=np.float64)
    proposal = np.asarray(proposal, dtype=np.float64)
    keep, active = np.asarray(keep, dtype=bool), np.asarray(active, dtype=bool)
    locked, must_keep = np.asarray(locked, dtype=bool), np.asarray(must_keep, dtype=bool)
    member_ids = tuple(member_ids)
    count = len(source)
    birth = len(proposal) - count
    if (
        source.shape != (count, 3) or keep.shape != (count,) or must_keep.shape != (count,)
        or proposal.shape != active.shape or proposal.ndim != 2 or proposal.shape[1] != 3
        or locked.shape != source.shape or len(member_ids) != count or len(set(member_ids)) != count
        or birth not in (0, 1)
    ):
        raise ValueError("Misaligned Thermal source or event dimensions")
    required = np.asarray(required_xy, dtype=np.float64).reshape(-1, 2)
    rows = np.r_[keep, np.ones(birth, dtype=bool)]
    mutable = active.copy()
    mutable[:count] &= ~locked
    raw = proposal.copy()
    raw[:count] = np.where(mutable[:count], raw[:count], source)
    raw = raw[rows]
    mutable = mutable[rows]
    ids = tuple(ident for ident, survives in zip(member_ids, keep) if survives) + ((birth_id,) if birth else ())

    def record(members, raw_failures, reason=None, iterations=0, correction=None):
        return {
            "legal": members is not None, "raw_legal": not raw_failures, "reason": reason,
            "members": members, "member_ids": ids, "raw_members": raw,
            "raw_failures": raw_failures, "correction": correction, "iterations": iterations,
            "repair_steps": int(bool(raw_failures) and correction is not None),
            "seconds": perf_counter() - started,
        }

    if np.any(must_keep & ~keep):
        return record(None, ("locked_deletion",), "locked_deletion")
    if np.any(active[:count] & locked & keep[:, None]):
        return record(None, ("locked_activity",), "locked_activity")
    if birth and (birth_id is None or birth_id in member_ids or not active[-1].all()):
        return record(None, ("invalid_birth_record",), "invalid_birth_record")
    if np.count_nonzero(~keep) > 1:
        return record(None, ("too_many_deletions",), "too_many_deletions")
    low, high = len(raw), 1.5 * len(raw)
    if power_bounds is not None:
        low, high = max(low, power_bounds[0]), min(high, power_bounds[1])

    def violations(values):
        issues = static_failures(values, allowed_counts=allowed_counts, fixed_total=fixed_total, required_xy=required)
        if power_bounds is not None and not low - POWER_ATOL <= values[:, 2].sum() <= high + POWER_ATOL:
            return (*issues, "power_bounds")
        return issues

    failures = violations(raw)
    if not failures:
        return record(raw.copy(), failures, correction=0.)
    if "unsupported_count" in failures or "invalid_members" in failures:
        return record(None, failures, failures[0])

    accepted = raw.copy()
    movable_power = mutable[:, 2]
    mutable_values = raw[movable_power, 2]
    power_low = np.maximum(LOWER[2], mutable_values - MAX_REPAIR * RANGE[2])
    power_high = np.minimum(UPPER[2], mutable_values + MAX_REPAIR * RANGE[2])
    if np.any(power_low > power_high):
        return record(None, failures, "power_repair_limit")
    clamped = np.clip(mutable_values, power_low, power_high)
    immutable_sum = raw[~movable_power, 2].sum()
    target = np.clip(immutable_sum + clamped.sum(), low, high) if fixed_total is None else fixed_total
    try:
        accepted[movable_power, 2] = project_power(
            mutable_values, target - immutable_sum, lower=power_low, upper=power_high,
        )
    except ValueError:
        return record(None, failures, "power_repair_infeasible")
    positions, iterations = _repair_positions(raw[:, :2], mutable[:, :2], required)
    if positions is None:
        return record(None, failures, "position_repair_infeasible", iterations)
    accepted[:, :2] = positions
    correction = float(np.max(np.abs(accepted - raw) / RANGE))
    repaired_failures = violations(accepted)
    if repaired_failures or correction > MAX_REPAIR + 1e-12:
        return record(None, failures, "repair_failed", iterations, correction)
    return record(accepted, failures, iterations=iterations, correction=correction)


def separation(left, right, *, left_ids=None, right_ids=None):
    """Compare unordered physical members and retain the parts of the capped score."""
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if any(arr.ndim != 2 or arr.shape[1] != 3 or not len(arr) or not np.isfinite(arr).all() for arr in (left, right)):
        raise ValueError("Separation requires two nonempty physical member tables")
    n, m = len(left), len(right)
    normalizer = max(n, m)
    err = np.square((left[:, None] - right[None]) / RANGE)
    pos = err[..., :2].sum(axis=-1)
    total = pos + err[..., 2]
    rows, cols = linear_sum_assignment(np.minimum(total, CUTOFF**2))
    matched = total[rows, cols]
    fraction = CUTOFF**2 / np.maximum(matched, CUTOFF**2)
    position_sq = float(np.dot(fraction, pos[rows, cols]) / normalizer)
    power_sq = float(np.dot(fraction, err[rows, cols, 2]) / normalizer)
    unmatched_sq = 0.5 * CUTOFF**2 * abs(n - m) / normalizer
    spatial_cost = np.minimum(pos, CUTOFF**2)
    spatial_rows, spatial_cols = linear_sum_assignment(spatial_cost)
    result = {
        "distance": float(np.sqrt(position_sq + power_sq + unmatched_sq)),
        "spatial": float(np.sqrt(spatial_cost[spatial_rows, spatial_cols].sum() / normalizer + unmatched_sq)),
        "position_sq": position_sq, "power_sq": power_sq, "unmatched_sq": unmatched_sq,
        "duplicate": n == m and bool(np.all(matched == 0.)),
        "r7_position": None, "births": None, "deaths": None, "id_displacement": None,
    }
    if n == m:
        physical = np.square(left[:, None, :2] - right[None, :, :2]).sum(axis=-1)
        old_rows, old_cols = linear_sum_assignment(physical)
        result["r7_position"] = float(np.sqrt(pos[old_rows, old_cols].sum() / (2 * n)))
    if left_ids is not None and right_ids is not None:
        previous, current = dict(zip(left_ids, left, strict=True)), dict(zip(right_ids, right, strict=True))
        result.update(
            births=len(current.keys() - previous.keys()), deaths=len(previous.keys() - current.keys()),
            id_displacement={key: (current[key] - previous[key]).tolist() for key in previous if key in current},
        )
    return result
