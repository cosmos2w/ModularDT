"""Physical reach and control magnitudes for same-count Thermal edits."""

from typing import NamedTuple

import numpy as np

from .inventory_geometry import separation

THERMAL_SCALE_CLASSES = ("hold", "close", "wide")
CLOSE_LIMIT = .10


class ThermalEditScale(NamedTuple):
    index: int
    spatial_distance: float
    control_magnitude: float
    control_only: bool


def edit_scale(source, members):
    """Classify literal physical geometry in the existing unordered distance convention."""
    distance = separation(source["members"], members)
    spatial = distance["spatial"]
    control = float(np.sqrt(distance["power_sq"]))
    reach = control if np.asarray(source["locked_axes"], bool)[:, :2].all() else spatial
    index = 0 if distance["duplicate"] else (1 if reach <= CLOSE_LIMIT else 2)
    return ThermalEditScale(index, spatial, control, not distance["duplicate"] and spatial == 0 and control > 0)


def bank_scales(source, layouts):
    values = [edit_scale(source, layout) for layout in layouts]
    return (np.asarray([value.index for value in values], dtype=np.int64),
            np.asarray([value.control_only for value in values], dtype=bool))
