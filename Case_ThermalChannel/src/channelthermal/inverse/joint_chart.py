"""Case-owned joint power projection and event-specific physical origins."""

import numpy as np

from honf_inverse_core.assembly.joint_coordinates import tangent

from .inventory_encoding import CENTER, SLOTS
from .inventory_geometry import LOWER, UPPER, POWER_ATOL, SUPPORTED_COUNTS, project_power


def project(source, final, active, values):
    """Enforce locks and resource constraints in FP64 without contact repair."""
    final, active = np.asarray(final, bool), np.asarray(active, bool)
    current = np.asarray(source["members"], float)
    n = len(current)
    count = int(final.sum())
    if (final.shape != (SLOTS,) or active.shape != (SLOTS, 3) or final[n:-1].any()
            or count not in SUPPORTED_COUNTS or count not in source["allowed_counts"]
            or (~final[:n]).sum() > 1 or (source["locked_survival"] & ~final[:n]).any()
            or (active[:n] & source["locked_axes"] & final[:n, None]).any()
            or (final[-1] and not active[-1].all())):
        raise ValueError("Illegal inventory or axis permissions")
    values = np.asarray(values, float)
    if values.shape != active.shape or not np.isfinite(values[final]).all():
        raise ValueError("Expected finite joint coordinates")
    result = np.zeros_like(values)
    result[:n] = current
    moving = active & final[:, None]
    np.copyto(result, np.clip(values, LOWER, UPPER), where=moving)
    low, high = source["power_bounds"]
    if source["power_mode"] == "fixed":
        if abs(low - high) > POWER_ATOL:
            raise ValueError("A fixed resource needs an exact initial total")
        high = low
    elif source["power_mode"] != "bounded":
        raise ValueError("Expected fixed or bounded resources")
    low, high = max(count, low), min(1.5 * count, high)
    if low > high + POWER_ATOL:
        raise ValueError("Infeasible count under the original power budget")
    total = result[final, 2].sum()
    target = np.clip(total, low, high)
    if total != target:
        free = moving[:, 2]
        copied = result[final & ~free, 2].sum()
        result[free, 2] = project_power(values[free, 2], target - copied)
    if abs(result[final, 2].sum() - target) > POWER_ATOL:
        raise ValueError("Power projection missed the original resource budget")
    return result


def chart(source, final, active, scales):
    """Fund a birth or rebalance a deletion before sampling any free motion."""
    final, active = np.asarray(final, bool), np.asarray(active, bool)
    reference = np.zeros((SLOTS, 3))
    reference[:len(source["members"])] = source["members"]
    if final[-1]:
        reference[-1] = CENTER
        reference[-1, 2] = reference[:-1, 2].sum() / final.sum()
    reference = project(source, final, active, reference)
    rows = []
    if source["power_mode"] == "fixed":
        rows.append(np.broadcast_to([0., 0., 1.], reference.shape))
    return reference, tangent(active & final[:, None], scales, rows)
