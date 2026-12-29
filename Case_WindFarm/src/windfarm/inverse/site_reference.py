"""Independent structured CFD extraction for paired upstream inflow measurements.

Never import a predictor or a field file from the search. The job fixes which
physical boxes to integrate. Native faces are distinct from midpoint estimates.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .site_design import WINDS, inflow_boxes, inflow_quadrature, rotation

SCHEMA = "wind-site-inflow-v1"
FRAME = "downstream-crosswind-height"
UNITS = "m,m/s,D"


def _validate_job(job):
    if job.get("schema") != SCHEMA:
        raise ValueError("Unsupported site prescription version")
    ids = np.asarray(job["member_ids"])
    n = len(ids)
    site = np.asarray(job["original_site_xyz_270_D"], float)
    if (n < 5 or ids.dtype.kind not in "iu" or not np.array_equal(ids, np.arange(n)) or site.shape != (n, 3)
            or not np.isfinite(site).all() or not np.all(site[:, 2] == .875)):
        raise ValueError("Expected original site geometry in turbine order")
    receivers = tuple(job["receiver_ids_target_then_guard"])
    if len(receivers) != 2 or len(set(receivers)) != 2 or not set(receivers) <= set(range(n)):
        raise ValueError("Invalid receiver identities")
    delta = np.zeros((n, 2))
    moved = set()
    for edit in job["displacements_in_270_axes_D"]:
        i = edit["id"]
        if i in moved or i in receivers or i not in range(n):
            raise ValueError("Duplicate, locked or unknown turbine displacement")
        moved.add(i)
        delta[i] = edit["dx"], edit["dy"]
    if len(moved) > 2 or not np.isfinite(delta).all() or np.max(np.linalg.norm(delta, axis=1)) > 1 + 1.e-12:
        raise ValueError("Site displacement exceeds the motion budget")
    nominal = np.asarray(job["nominal_all_xyz_wind_D"], float)
    expected = np.column_stack(((site[:, :2] + delta) @ rotation(job["direction_deg"]), site[:, 2]))
    if (nominal.shape != expected.shape or not np.isfinite(nominal).all()
            or np.max(np.abs(nominal - expected)) > 1.e-6):
        raise ValueError("Prescribed coordinates disagree with the physical site")
    i, j = np.triu_indices(n, 1)
    if (np.max(np.abs(nominal[:, :2])) > 15
            or np.min(np.linalg.norm(nominal[i, :2] - nominal[j, :2], axis=1)) < 2.5):
        raise ValueError("Outside the site boundary or provisional spacing screen")
    boxes, quarters = inflow_boxes(nominal[list(receivers)])
    if not np.array_equal(boxes, job["proposed_inflow_boxes_xyz_D"]):
        raise ValueError("Fixed receiver support changed")
    if (job["D_m"], job["hub_height_m"], job["reference_wind_mps"]) != (80, 70, 9):
        raise ValueError("Unsupported operating point")
    return nominal, quarters


def _weights(axis, limits, method, face, ramp):
    """Integrate a constant cell or a piecewise-linear basis times an optional linear ramp."""
    low, high = limits
    if method == "midpoint":
        mids = .5 * (axis[:-1] + axis[1:])
        face = np.r_[2 * axis[0] - mids[0], mids, 2 * axis[-1] - mids[-1]]
    nodes = axis if method == "trilinear" else face
    left, right = nodes[:-1], nodes[1:]
    lower, upper = np.maximum(left, low), np.minimum(right, high)
    width = np.maximum(upper - lower, 0)
    midpoint = .5 * (lower + upper)
    slope = 1 / (high - low) if ramp else 0.
    weight = width * (1 + slope * (midpoint - .5 * (low + high)))
    if method != "trilinear":
        return weight
    # Exact product integral, including the centered second moment of each interval.
    upper_weight = ((midpoint - left) * weight + slope * width**3 / 12) / (right - left)
    return np.r_[weight - upper_weight, 0.] + np.r_[0., upper_weight]


def _mean(velocity, valid, axes, faces, box, method, ramp):
    weights = [_weights(axis, limits, method, face, ramp and i == 0)
               for i, (axis, face, limits) in enumerate(zip(axes, faces, box, strict=True))]
    index = np.ix_(*(np.flatnonzero(w > 0) for w in reversed(weights)))
    speeds = velocity[index]
    if not np.isfinite(speeds).all() or (valid is not None and not valid[index].all()):
        raise ValueError("Invalid CFD cell inside a measurement")
    volume = np.prod(box[:, 1] - box[:, 0])
    tensor = np.einsum("i,j,k->ijk", *(w[w > 0] for w in reversed(weights)))
    if not np.isclose(tensor.sum(), volume, rtol=1.e-10, atol=0):
        raise ValueError("Incomplete physical overlap")
    return float(np.sum(tensor * speeds) / volume)


def measure_site(data, job, *, archive=False, strips=False):
    """Validate one job and measure its streamwise field on the prescribed support.

    Only historical archive replays may omit faces, run ID and cell validity.
    Return four quadrants by default, or eight lateral strips per receiver.
    Retain independent integration checks for either readout.
    """
    nominal, regions = _validate_job(job)
    if strips:
        from .strip_design import STRIP_ORDERS, lateral_strips

        regions = lateral_strips(nominal[job["receiver_ids_target_then_guard"]])
    label = "strips" if strips else "quarters"
    count = len(regions)
    for key, expected in (("schema", SCHEMA), ("frame", FRAME), ("units", UNITS),
                          *((key, job[key]) for key in ("job", "source_case", "member_ids", "direction_deg",
                                                       "D_m", "hub_height_m", "reference_wind_mps"))):
        if key not in data or not np.array_equal(data[key], expected):
            raise ValueError(f"Mismatched {key}")
    if np.asarray(data["member_ids"]).dtype.kind not in "iu":
        raise ValueError("Turbine IDs must be integers")
    actual = np.asarray(data["centers_D"], float)
    if actual.shape != nominal.shape or not np.isfinite(actual).all():
        raise ValueError("Invalid center table")
    discrepancy = float(np.max(np.abs(actual - nominal)))
    if discrepancy > 1.e-6:
        raise ValueError("Coordinate discrepancy exceeds source rounding allowance")
    axes = [np.asarray(data[f"{name}_m"], float) for name in "xyz"]
    faces = []
    legacy = job["legacy_parity_boxes_xyz_D"]
    if legacy is None:
        legacy = np.empty((0, 3, 2))
    elif np.asarray(legacy).shape != (5, 3, 2):
        raise ValueError("Expected five original parity regions")
    bounds = np.concatenate((regions, legacy)) * job["D_m"]
    if not np.isfinite(bounds).all() or np.any(bounds[:, :, 0] >= bounds[:, :, 1]):
        raise ValueError("Invalid volume boundaries")
    for i, (name, axis) in enumerate(zip("xyz", axes, strict=True)):
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)
                or axis[0] > bounds[:, i, 0].min() or axis[-1] < bounds[:, i, 1].max()):
            raise ValueError("Unsupported box or invalid cell-center axis")
        face = None if archive else np.asarray(data[f"{name}_faces_m"], float)
        if face is not None and (face.shape != (len(axis) + 1,) or not np.isfinite(face).all()
                                 or np.any(face[:-1] >= axis) or np.any(face[1:] <= axis)):
            raise ValueError("Cell faces do not bracket the source centers")
        faces.append(face)
    velocity = np.asarray(data["velocity_mps"])
    if velocity.shape != tuple(len(a) for a in reversed(axes)) + (3,) or velocity.dtype.kind != "f":
        raise ValueError("Expected native floating-point velocity[z,y,x,component]")
    valid = None if archive else np.asarray(data["valid"])
    if valid is not None and (valid.dtype.kind != "b" or valid.shape != velocity.shape[:3]):
        raise ValueError("Expected a Boolean native-cell validity mask")
    if not archive:
        for key in ("run_id", "solver_id", "mesh_id"):
            val = np.asarray(data[key])
            if val.shape != () or val.dtype.kind != "U" or not str(val).strip():
                raise ValueError(f"Expected nonempty {key}")
    methods = ["midpoint", "trilinear"] if archive else ["faces", "midpoint", "trilinear"]
    result = dict(job=job["job"], source_case=job["source_case"], direction_deg=job["direction_deg"],
                  max_coordinate_error_D=discrepancy, archive=archive, measurements={})
    if not archive:
        result.update({key: str(data[key]) for key in ("run_id", "solver_id", "mesh_id")})
        result.update(original_site_xyz_270_D=np.asarray(job["original_site_xyz_270_D"]).tolist(),
                      receiver_ids=list(job["receiver_ids_target_then_guard"]),
                      displacements=sorted([[item["id"], item["dx"], item["dy"]]
                                            for item in job["displacements_in_270_axes_D"]]))
    for method in methods:
        values = np.array([_mean(velocity[..., 0], valid, axes, faces, box, method, count <= i < count + 4)
                           for i, box in enumerate(bounds)])
        means = values[:count].reshape(2, -1)
        result["measurements"][method] = {label: means.tolist(), "inflow": means.mean(1).tolist(),
                                          "legacy": values[count:].tolist()}
    # Positive trilinear support and finite streamwise values have already been verified above.
    q, weights, labels = inflow_quadrature(regions, job["D_m"], STRIP_ORDERS if strips else (4, 3, 3))
    interp = RegularGridInterpolator(tuple(reversed(axes)), velocity[..., 0], bounds_error=True)
    samples = interp(q[:, ::-1].astype(float) * job["D_m"])
    if not np.isfinite(samples).all():
        raise ValueError("Missing velocity at a quadrature point")
    values = (np.bincount(labels, weights=samples * weights) / np.bincount(labels, weights=weights)).reshape(2, -1)
    result["measurements"]["quadrature"] = {label: values.tolist(), "inflow": values.mean(1).tolist()}
    return result


def site_changes(roots, edits, method="faces", *, field="inflow"):
    """Combine one site's paired results without pooling unmatched runs or angles."""
    if ([row["direction_deg"] for row in roots] != list(WINDS)
            or [row["direction_deg"] for row in edits] != list(WINDS)):
        raise ValueError("A complete ordered set of three winds is required")
    if any(row["archive"] for row in (*roots, *edits)):
        raise ValueError("A stored archive cannot replace a solver return")
    for key in ("original_site_xyz_270_D", "receiver_ids"):
        if any(not np.array_equal(row[key], roots[0][key]) for row in (*roots, *edits)):
            raise ValueError("All six results must use the same physical site and receiver IDs")
    if any(row["displacements"] for row in roots):
        raise ValueError("Root must be the unedited site")
    if any(row["displacements"] != edits[0]["displacements"] for row in edits):
        raise ValueError("Each wind must evaluate one common physical edit")
    if len({row["run_id"] for row in (*roots, *edits)}) != 6:
        raise ValueError("A CFD run was used more than once")
    if len({row["solver_id"] for row in (*roots, *edits)}) != 1:
        raise ValueError("Mismatched CFD solvers")
    differences = []
    for root, edit in zip(roots, edits, strict=True):
        if root["source_case"] != edit["source_case"]:
            raise ValueError("Root and edit are from different source cases")
        differences.append(np.subtract(edit["measurements"][method][field],
                                       root["measurements"][method][field]))
    return np.stack(differences, axis=0 if field == "strips" else 1)


def screened_decisions(changes, epsilon):
    """Bound outcomes across integration rules and a declared state error in m/s.

    Each state contributes at most epsilon to a difference. Numerical evidence
    for the allowance, including solver convergence, must be supplied separately.
    A setup check alone cannot establish a bound for a new site or angle.
    """
    gains = np.stack([changes[key] for key in ("faces", "midpoint", "trilinear", "quadrature")])
    allowance = np.asarray(epsilon, float)
    if (gains.shape != (4, 2, 3) or allowance.shape != (2, 3)
            or not np.isfinite(gains).all() or not np.isfinite(allowance).all() or np.any(allowance < 0)):
        raise ValueError("Expected finite changes and nonnegative allowances for two receivers and three winds")
    result = {}
    for name, state_error in (("nominal", allowance), ("double", 2 * allowance)):
        adequate = bool((2 * state_error < .025).all())
        lower, upper = gains - 2 * state_error, gains + 2 * state_error
        status = {}
        for threshold in (.05, .10):
            certain_hit = (lower.mean(2) >= threshold) & (lower.min((1, 2))[:, None] >= -.05)
            possible_hit = (upper.mean(2) >= threshold) & (upper.min((1, 2))[:, None] >= -.05)
            status[f"{threshold:.2f}"] = [
                "unresolved" if not adequate else
                "hit" if certain_hit[:, i].all() else
                "miss" if not possible_hit[:, i].any() else "unresolved" for i in range(2)
            ]
        result[name] = dict(adequate=adequate, difference_allowance_mps=(2 * state_error).tolist(),
                            joint_excess_allowance_mps=(4 * state_error).tolist(), decisions=status)
    return result


def screen_strip_changes(changes, epsilon_mps):
    """Screen spatial choices against all four readouts and a common state allowance.

    The bound applies to a scalar region mean in each wind. Propagating it
    through a center-minus-sides change costs four allowances, then differencing
    the two single actions, the joint action and the root costs eight.
    """
    gains = np.stack([changes[method] for method in ("faces", "midpoint", "trilinear", "quadrature")])
    if (gains.shape != (4, 3, 2, 8) or not np.isfinite(gains).all()
            or not np.isfinite(epsilon_mps) or epsilon_mps < 0):
        raise ValueError("Expected three winds, two receivers, eight strips and a finite state allowance")
    first = gains[:, :, 0]
    center = first[:, :, 2:6].mean(2)
    sides = first[:, :, [0, 1, 6, 7]].mean(2)
    protected = np.stack((center, sides, gains[:, :, 1].mean(2)), axis=-1)
    worst = protected.min((1, 2))
    results = {}
    for name, limit in (("nominal", epsilon_mps), ("double", 2 * epsilon_mps)):
        adequate = bool(2 * limit < .025)
        decisions = {}
        for target in (.05, .10):
            choices = {}
            for role, values in (("center", center), ("sides", sides)):
                slack = np.minimum(values.mean(1) - target, worst + .05)
                if adequate and np.all(slack >= 2 * limit):
                    choices[role] = "hit"
                elif adequate and np.all(slack < -2 * limit):
                    choices[role] = "miss"
                else:
                    choices[role] = "unresolved"
            decisions[f"{target:.2f}"] = choices
        results[name] = dict(adequate=adequate, difference_allowance_mps=2 * limit,
                             contrast_change_allowance_mps=4 * limit,
                             contrast_joint_excess_allowance_mps=8 * limit, decisions=decisions)
    return results
