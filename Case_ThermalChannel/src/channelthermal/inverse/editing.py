"""Absolute cooling limits and fixed-inventory scenes for field-guided editing."""

from time import time_ns

import numpy as np

from honf_inverse_core.assembly.field_control import FieldLimits
from honf_inverse_core.assembly.field_slope import EditorScene

from .assembly_bank import DOMAIN
from .inventory_geometry import LOWER, UPPER
from .relocation import CoolingObserver, INTAKE, INTAKE_PATCH

DIAMETER = 2 * DOMAIN["module_radius"]


def thermal_limits(priority, held=False, *, profile=False):
    """Measure both downstream halves and the two named devices, speeds and flux."""
    if priority not in ("lower", "upper"):
        raise ValueError("Expected lower or upper cooling priority")
    flip = priority == "upper"
    eye = np.eye(19)
    if held:
        temperature = np.stack([np.array([.25, .5, .25]) @ eye[i:i + 3] for i in (0, 1, 4, 5)])
    else:
        temperature = eye[:8].reshape(4, 2, 19).mean(1)
    matrix = np.vstack([temperature, eye[16:18], -eye[8:16].reshape(2, 4, 19).mean(1), -eye[18]])
    ceiling = [14., 16., 21., 21.]
    bound = np.r_[ceiling[::-1] if flip else ceiling, [20., 17.] if flip else [17., 20.], -.72, -.72, -3.95]
    scales = np.r_[np.full(6, 3.), .09, .09, .16]
    guard = [flip, flip, not flip, not flip, flip, not flip, True, True, True]
    if profile:
        if held:
            raise ValueError("Profile bounds use the standard strip measurements")
        target = [2, 3] if flip else [0, 1]
        lower = -bound[target] + 1.5
        bound[target] += 1.5
        matrix = np.vstack((matrix, -matrix[target]))
        bound = np.r_[bound, lower]
        scales = np.r_[scales, scales[target]]
        guard.extend((False, False))
    return FieldLimits(matrix, bound, scales, guard)


THERMAL_SETTINGS = (
    "standard", "held_weighting", "unseen_patch", "maintenance_lock", "temperature_profile",
    "unseen_patch_maintenance_lock",
)


def thermal_uses_patch(setting):
    """Share the selected temperature support across forecast and physical readback."""
    if setting not in THERMAL_SETTINGS:
        raise ValueError(f"Unknown Thermal design setting: {setting}")
    return setting in ("unseen_patch", "unseen_patch_maintenance_lock")


def thermal_design_case(case, setting):
    """Choose permissions using the original loads and persistent IDs."""
    if setting not in THERMAL_SETTINGS:
        raise ValueError(f"Unknown Thermal design setting: {setting}")
    if setting not in ("maintenance_lock", "unseen_patch_maintenance_lock") or not case["available"]:
        return case
    locked = min(case["available"], key=lambda index: (-case["members"][index][2], case["member_ids"][index]))
    return dict(case, lock=locked, available=[index for index in case["available"] if index != locked])


def thermal_design_limits(priority, setting):
    if setting not in THERMAL_SETTINGS:
        raise ValueError(f"Unknown Thermal design setting: {setting}")
    return thermal_limits(priority, held=setting == "held_weighting", profile=setting == "temperature_profile")


def thermal_source(case):
    members = np.asarray(case["members"], float)
    locked = np.ones_like(members, dtype=bool)
    locked[case["available"], :2] = False
    names = [case["member_ids"][i] for i in case["receivers"]]
    return dict(members=members, member_ids=case["member_ids"], reynolds=case["reynolds"],
                allowed_counts=[len(members)], locked_axes=locked, locked_survival=[True] * len(members),
                power_mode="fixed", power_bounds=[float(members[:, 2].sum())] * 2, named_member_ids=names)


def make_observer(reader, case, *, patch=False):
    source = thermal_source(case)
    return CoolingObserver(reader, source, source["named_member_ids"], key=f"{case['id']}_{time_ns()}",
                           intake=True, cumulative=True, patch=patch)


def thermal_scene(case, observation, delta=None):
    """Map one cumulative physical layout and its captured forecast to the editor."""
    members = np.asarray(case["members"], float)
    xy = members[:, :2] / DIAMETER
    if delta is not None:
        xy = xy + np.asarray(delta, float)
    lo = xy - LOWER[:2] / DIAMETER
    hi = UPPER[:2] / DIAMETER - xy
    bounds = np.column_stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]])
    index = np.arange(len(members))
    measures = np.r_[np.full(16, .75 * 4.5 / 8 / DIAMETER**2), np.full(2, np.pi * .35**2), 6 / DIAMETER]
    if "intake_temperature_cells" in observation:
        if not np.array_equal(observation["intake_temperature_cells"], INTAKE_PATCH):
            raise ValueError("Thermal patch support changed")
        measures[:8] *= INTAKE_PATCH.shape[1] / INTAKE.shape[1]
    return EditorScene(
        xy=xy, allowed=np.isin(index, case["available"]), bounds=bounds,
        power=members[:, 2] / 2., named=np.isin(index, case["receivers"]), flow=case["reynolds"] / 100.,
        quantities=np.r_[np.zeros(8, int), np.ones(8, int), 0, 0, 2],
        measures=measures,
        strips=np.r_[np.tile(np.arange(8) + .5, 2) / 8 - .5, 0, 0, 0],
        frames=np.broadcast_to(np.eye(2), (19, 2, 2)), values=np.asarray(observation["values"], float),
        measurement_xy=np.asarray(observation["measurement_xy"], float),
        receiver_xy=np.asarray(observation["receiver_xy"], float),
        receiver_mass=np.asarray(observation["receiver_mass"], float),
    )


class ThermalReservations:
    """Exclude fresh installations and all neutral variants from FIT acquisition."""

    def __init__(self, cases, neutral, *, fixed=None):
        from ..data.coverage_sampling import CenterHistory

        roots = {case["id"]: np.asarray(case["members"], float) for case in cases}
        if (not roots or len(roots) != len(cases) or len(neutral) != len(cases)
                or set(roots) != {row["id"] for row in neutral}):
            raise ValueError("Expected exactly one neutral family per reserved installation")
        self.inventories = {uid: tuple(sorted(members[:, 2])) for uid, members in roots.items()}
        layouts = list(roots.values())
        for row in neutral:
            if len(row["layouts"]) != 3 and not (not row["layouts"] and row.get("missing_reason")):
                raise ValueError("Incomplete neutral family")
            for delta in row["layouts"].values():
                members = roots[row["id"]].copy()
                displacement = np.asarray(delta, float)
                if displacement.shape != members[:, :2].shape or not np.isfinite(displacement).all():
                    raise ValueError("Neutral movement shape or units")
                members[:, :2] += DIAMETER * displacement
                layouts.append(members)
        if fixed is not None:
            if len(fixed) != len({row["id"] for row in fixed}) or any(row["id"] not in roots for row in fixed):
                raise ValueError("Fixed controls require distinct reserved installations")
            for row in fixed:
                for action in row["actions"]:
                    members = roots[row["id"]].copy()
                    displacement = np.asarray(action["move"], float)
                    if displacement.shape != members[:, :2].shape or not np.isfinite(displacement).all():
                        raise ValueError("Fixed control movement shape or units")
                    members[:, :2] += DIAMETER * displacement
                    layouts.append(members)
        self.history = CenterHistory(layouts)

    def for_owner(self, case):
        members = np.asarray(case["members"], float)
        if case["id"] in self.inventories or tuple(sorted(members[:, 2])) in self.inventories.values():
            raise ValueError(f"Reserved installation or inventory {case['id']}")

        def conflict(delta):
            return self.history(members[:, :2] + DIAMETER * delta)

        return conflict
