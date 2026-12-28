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
