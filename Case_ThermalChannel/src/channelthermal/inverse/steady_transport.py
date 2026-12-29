"""Stationary temperature screening given a velocity field on channel cells.

This is an optional inverse-design calculation. It does not change the field
predictor. Convergence in this discrete balance is not physical verification.
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu


def stationary_temperature(velocity, diffusivity, generation, *, spacing):
    """Solve upwind advection and face-averaged diffusion on square cells.

    All arrays are in [y, x] order, with physical (u, v) in the last axis
    of velocity. The caller specifies the material masks through diffusivity
    and generation, and must impose zero velocity inside stationary solids.
    The inlet and wall temperatures are zero. Outlet cells copy their left
    neighbor. Generation is a volumetric source, not total cell energy.
    """
    flow = np.asarray(velocity, dtype=float)
    alpha = np.asarray(diffusivity, dtype=float)
    heat = np.asarray(generation, dtype=float)
    if (heat.ndim != 2 or min(heat.shape) < 3 or flow.shape != (*heat.shape, 2)
            or alpha.shape != heat.shape or not np.isfinite(flow).all()
            or not np.isfinite(heat).all() or not np.isfinite(alpha).all()
            or (alpha <= 0).any() or not 0 < spacing < np.inf):
        raise ValueError("Expected finite paired channel cells with positive spacing and diffusivity")
    if heat[[0, -1]].any() or heat[:, [0, -1]].any():
        raise ValueError("Prescribed temperature boundaries cannot contain a source")
    _, width = heat.shape
    u, v = flow[1:-1, 1:-1].transpose(2, 0, 1)
    own = alpha[1:-1, 1:-1]
    # Build A for -div(alpha grad T) + velocity . grad T = generation.
    diagonal = np.ones_like(heat)
    diagonal[1:-1, 1:-1] = 0
    order = [-width, -1, 1, width]
    off = []
    for offset, neighbor, incident in zip(
        order,
        (alpha[:-2, 1:-1], alpha[1:-1, :-2], alpha[1:-1, 2:], alpha[2:, 1:-1]),
        (v, u, -u, -v),
        strict=True,
    ):
        rate = (own + neighbor) / (2 * spacing ** 2) + np.maximum(incident, 0.) / spacing
        diagonal[1:-1, 1:-1] += rate
        data = np.zeros_like(heat)
        data[1:-1, 1:-1] = -rate
        if offset == -1:
            data[1:-1, -1] = -1.
        off.append(data.ravel()[max(0, -offset):heat.size - max(0, offset)])
    matrix = diags([diagonal.ravel(), *off], [0, *order], format="csc")
    solution = splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(heat.ravel())
    if not np.isfinite(solution).all():
        raise ArithmeticError("Nonfinite transport solution")
    return solution.reshape(heat.shape)


def screen_intake(members, receivers, native_velocity, *, refined):
    """Predict the channel's 19 relocation measurements from one candidate flow.

    Use the same member order and physical layout that produced native_velocity.
    The native and doubled calculations use the benchmark's material parameters.
    Reconstruct the disk boundaries on each mesh. Before doubling the number of
    cells, extend the nearest fluid velocity through the old solid cells to keep
    a fictitious zero from entering a newly resolved fluid cell. No temperature
    prediction, original load change or independently measured field is needed.
    """
    from scipy.ndimage import distance_transform_edt, zoom

    from .assembly_bank import DOMAIN
    from .inventory_geometry import static_failures
    from .spatial_verification import intake_reference

    members = np.asarray(members, dtype=float)
    flow = np.array(native_velocity, copy=True)
    height, width = DOMAIN["ny"], DOMAIN["nx"]
    if (static_failures(members) or flow.shape != (height, width, 2)
            or flow.dtype.kind != "f" or not np.isfinite(flow).all()):
        raise ValueError("Expected a legal channel layout and finite native (u, v) fields")

    def owners(scale):
        x = (np.arange(width * scale) + .5) * (DOMAIN["lx"] / width / scale)
        y = (np.arange(height * scale) + .5) * (DOMAIN["ly"] / height / scale)
        labels = np.full((len(y), len(x)), -1, dtype=int)
        for index, (cx, cy, _) in enumerate(members):
            labels[np.hypot(x[None] - cx, y[:, None] - cy) <= DOMAIN["module_radius"]] = index
        return labels

    ids = owners(1)
    if refined:
        nearest = distance_transform_edt(ids >= 0, return_distances=False, return_indices=True)
        flow = zoom(flow[tuple(nearest)], (2, 2, 1), order=1, grid_mode=True, mode="nearest")
        ids = owners(2)
    solid = ids >= 0
    flow[solid] = 0.
    temperature = stationary_temperature(
        flow, np.where(solid, .01, .02), np.where(solid, members[ids, 2], 0.),
        spacing=DOMAIN["ly"] / len(ids),
    )
    field = np.zeros((*ids.shape, 5))
    field[..., :2] = flow
    field[..., 4] = temperature
    return intake_reference(field, ids, members, receivers)["values"]
