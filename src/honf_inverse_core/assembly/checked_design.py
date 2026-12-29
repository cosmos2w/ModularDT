"""Allocate a pair of checks and report outcomes relative to a measured hold."""
from dataclasses import dataclass

import numpy as np

from .relocation import RelocationRequest


@dataclass(frozen=True)
class CheckedDesign:
    """Indices into the checked edits, with index zero reserved for the hold."""

    closest: int
    protected: int
    distances: np.ndarray

    @property
    def progress(self):
        return 1. - np.minimum.accumulate(self.distances)

    @property
    def passed(self):
        return self.distances[self.closest] == 0.


def review(request: RelocationRequest, measurements):
    """Keep the earliest closest design and a separate guard-compliant option.

    Rows are in check order and include the original installation first.
    """
    measurements = np.asarray(measurements, dtype=float)
    if measurements.ndim != 2 or not len(measurements):
        raise ValueError("A hold and an ordered measurement matrix are required")
    residuals = request.residuals(measurements - measurements[0])
    distances = np.linalg.norm(residuals, axis=1)
    safe = (residuals[:, 1:] == 0.).all(axis=1)
    protected = np.argmin(np.where(safe, distances, np.inf))
    return CheckedDesign(int(distances.argmin()), int(protected), distances)


def _layouts(layouts):
    layouts = np.asarray(layouts, dtype=float)
    if (layouts.ndim != 3 or layouts.shape[-1] != 2 or not layouts.shape[1]
            or not np.isfinite(layouts).all()):
        raise ValueError("Expected planar displacements with a common member order")
    return layouts


def correct_changes(layouts, forecast, checked_layouts, errors, *, width=.45, penalty=.3):
    """Use only earlier checks on this installation to correct field changes.

    Layouts are member displacements from the hold in diameters. Each error
    is a measured change minus the predicted change from the same hold.
    Subtracting the kernel component at zero pins the correction there.
    """
    layouts, checked = _layouts(layouts), _layouts(checked_layouts)
    forecast, errors = np.asarray(forecast, float), np.asarray(errors, float)
    if (not 0. < width < np.inf or not 0. < penalty < np.inf
            or forecast.ndim != 2 or len(layouts) != len(forecast)
            or layouts.shape[1:] != checked.shape[1:]
            or errors.shape != (len(checked), forecast.shape[1])
            or not np.isfinite(forecast).all() or not np.isfinite(errors).all()):
        raise ValueError("Invalid kernel settings or misaligned changes and errors")
    if not len(checked):
        return forecast.copy()
    origin = np.zeros_like(checked[:1])

    def kernel(left, right):
        squared = ((left[:, None] - right[None]) ** 2).sum(axis=(-1, -2))
        return np.exp(-squared / (2 * width ** 2))

    def centered(left):
        return kernel(left, checked) - kernel(left, origin) @ kernel(origin, checked)

    weights = np.linalg.solve(centered(checked) + penalty * np.eye(len(checked)), errors)
    return forecast + centered(layouts) @ weights


def nominate_pair(request: RelocationRequest, layouts, changes, *, separation=.25):
    """Rank eligible edits by remaining distance, guard severity and gain.

    Prefer a second design at least separation diameters away in the joint
    displacement coordinates. The caller owns legality and eligibility.
    """
    layouts = _layouts(layouts)
    changes = np.asarray(changes, float)
    if (changes.ndim != 2 or len(changes) != len(layouts) or len(layouts) < 2
            or not 0. <= separation < np.inf):
        raise ValueError("Expected aligned alternatives and a nonnegative separation")
    gaps = np.linalg.norm(request.residuals(changes), axis=1)
    projected = changes @ request.operator.T
    guards = projected[:, 1:]
    severity = np.where(request.two_sided, abs(guards), -guards).max(axis=1)
    order = np.lexsort((-projected[:, 0], severity, gaps))
    first = order[0]
    diff = np.linalg.norm(layouts - layouts[first], axis=(1, 2))
    second = next((j for j in order[1:] if diff[j] >= separation), order[1])
    return int(first), int(second)
