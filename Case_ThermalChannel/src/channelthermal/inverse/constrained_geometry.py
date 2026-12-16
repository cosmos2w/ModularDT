"""Local disk clearance planes and resource constraints in Thermal units."""

from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.constrained_sampling import AffineRegion

from .local_assembly import MEMBER_HIGH, MEMBER_LOW, MIN_CENTER_DISTANCE, ThermalLocalScales, thermal_geometry


def disk_region(start: np.ndarray, budget: tuple[float, float]) -> AffineRegion:
    left, right = np.triu_indices(len(start), 1)
    delta = start[left, :2] - start[right, :2]
    distance = np.linalg.norm(delta, axis=1)
    normal = delta / distance[:, None]
    rows = np.arange(len(left))
    matrix = np.zeros((len(rows) + 2, *start.shape))
    matrix[rows, left, :2] = normal
    matrix[rows, right, :2] = -normal
    matrix[-2, :, 2], matrix[-1, :, 2] = 1, -1
    total = start[:, 2].sum()
    slack = np.r_[distance - MIN_CENTER_DISTANCE, total - budget[0], budget[1] - total]
    names = tuple(f"pair_{i}_{j}" for i, j in zip(left, right, strict=True)) + ("budget_lower", "budget_upper")
    return AffineRegion(
        np.asarray(MEMBER_LOW), np.asarray(MEMBER_HIGH), matrix.reshape(len(slack), -1), slack, names, 1e-5
    )


class DiskProtection:
    """Project only when necessary, preserving IDs and checking the FP32 round trip."""

    def __init__(self, request):
        self.request = request

    def __call__(self, public, current, proposed, step):
        active = public.active[0]
        free = public.free[0, active].cpu().numpy()

        def decode(state):
            return ThermalLocalScales.decode_members(state[0, active]).double().cpu().numpy()

        start, raw = decode(current), decode(proposed)
        count = self.request.count
        if thermal_geometry(start, count)[1] or not np.array_equal(raw[~free], start[~free]):
            raise ArithmeticError("Infeasible start or changed fixed record")
        region = disk_region(start, self.request.budget)
        accepted, final = proposed, raw
        step.update(proposed_increment=(raw - start).tolist())
        if thermal_geometry(raw, count)[1] or (region.margins(start, raw) < 0).any():
            step["solve"] = True
            before = perf_counter()
            try:
                candidate = start + region.project(start, raw, free)
                encoded = torch.as_tensor(
                    ThermalLocalScales.encode_members(candidate), device=current.device, dtype=current.dtype
                )
                accepted = current.clone()
                accepted[0, active] = torch.where(public.free[0, active], encoded, current[0, active])
                final = decode(accepted)
            finally:
                step["solve_seconds"] = perf_counter() - before
        margins, failures = thermal_geometry(final, count)
        affine = region.margins(start, final)
        if failures or (affine < -1e-9).any() or not np.array_equal(final[~free], start[~free]):
            raise ArithmeticError("Invalid decoded projection")
        width = region.upper - region.lower
        tight = [name for name, gap in zip(region.names, affine, strict=True) if gap <= 2e-5]
        for label, gap in (("lower", final - region.lower), ("upper", region.upper - final)):
            tight.extend(f"{label}_{i}_{j}" for i, j in np.argwhere(gap <= 2e-5))
        step.update(
            accepted_increment=(final - start).tolist(),
            active=tight,
            margins=margins,
            correction_rms=float(np.sqrt(np.mean(((final - raw) / width) ** 2))),
            zero=bool(np.array_equal(start, final)),
        )
        return accepted
