"""Three equally weighted inflows and six separate per-angle protections."""
import numpy as np

from honf_inverse_core.assembly.relocation import RelocationRequest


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
