"""Three weighted inflows and six separate per-angle protections."""
import numpy as np

from honf_inverse_core.assembly.field_control import FieldLimits
from honf_inverse_core.assembly.relocation import RelocationRequest


def inflow_limits(priority, *, wind_weights=None):
    """Apply absolute speed floors to a wind-major 3 × 2 × 8 strip observation."""
    if priority not in ("lower", "upper"):
        raise ValueError("Choose the lower or upper receiver priority")
    flip = priority == "upper"
    rows = np.eye(48).reshape(3, 2, 8, 48)
    if wind_weights is None:
        weighted = rows.mean(0)
    else:
        weights = np.asarray(wind_weights, dtype=float)
        if (weights.shape != (3,) or not np.isfinite(weights).all()
                or np.any(weights < 0) or not np.isclose(weights.sum(), 1., rtol=0., atol=1.e-12)):
            raise ValueError("Wind weights must be nonnegative for three winds and sum to one")
        weighted = rows.mean(0) if np.all(weights == weights[0]) else np.einsum("w,wrsi->rsi", weights, rows)
    sectors = weighted.reshape(8, 2, 48).mean(1)
    per_wind = rows.mean(2).reshape(6, 48)
    floors = np.array([8.13, 8.12, 8., 7.95] + [7.78] * 4)
    bound = -np.r_[floors[::-1] if flip else floors, np.full(6, 7.25)]
    return FieldLimits(-np.vstack((sectors, per_wind)), bound,
                       np.r_[np.full(8, .20), np.full(6, .25)],
                       np.r_[np.repeat([flip, not flip], 4), np.ones(6, bool)])


def maintenance_case(case, priority):
    """Lock the nearest eligible upstream turbine in the 270-degree frame."""
    if priority not in ("lower", "upper"):
        raise ValueError("Choose the lower or upper receiver priority")
    layout = np.asarray(case["xy"], dtype=float)
    receiver = case["receivers"][int(priority == "upper")]
    member_ids = case.get("member_ids", list(range(len(layout))))
    eligible = [index for index in case["available"] if layout[index, 0] < layout[receiver, 0]]
    if not eligible:
        raise ValueError("The priority receiver has no eligible upstream turbine at 270 degrees")
    locked = min(eligible, key=lambda index: (np.linalg.norm(layout[index] - layout[receiver]), member_ids[index]))
    return dict(case, lock=locked, available=[index for index in case["available"] if index != locked])


def inflow_request(priority):
    """Select the first or second receiver in the observation's original order."""
    if priority not in (0, 1):
        raise ValueError("Choose one of the two named receivers")
    guards = np.eye(6) / .05
    target = guards[3*priority:3*priority+3].mean(axis=0)
    return RelocationRequest(np.vstack((target, guards)), (False,)*6, .05)


def strip_request(kind):
    """Signed rows over [wind, receiver, lateral strip], in positive inflow m/s."""
    unit = np.eye(48).reshape(3, 2, 8, 48)
    if kind in ("legacy", "receiver_first", "receiver_second"):
        whole = unit.mean(axis=2)
        # These 48 strip readings are wind-major. The six-value inflow request is receiver-major.
        priority = int(kind == "receiver_second")
        return RelocationRequest(np.vstack((whole[:, priority].mean(0), whole.reshape(6, 48))) / .05,
                                 (False,) * 6, .05)
    masks = {"center": [2, 3, 4, 5], "sides": [0, 1, 6, 7],
             "monitor_first": [0, 1, 4, 5], "monitor_second": [2, 3, 6, 7]}
    if kind not in masks:
        raise ValueError("Unknown spatial inflow request")
    mask = np.isin(np.arange(8), masks[kind])
    requested = unit[:, 0, mask].mean(1)
    other = unit[:, 0, ~mask].mean(1)
    guards = np.stack((requested, other, unit[:, 1].mean(1)), axis=1).reshape(9, 48)
    return RelocationRequest(np.vstack((requested.mean(0), guards)) / .05, (False,) * 9, .05)
