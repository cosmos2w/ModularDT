"""Allocate a pair of checks and report outcomes relative to a measured hold."""
from dataclasses import dataclass

import numpy as np

from .relocation import RelocationRequest


@dataclass(frozen=True)
class FieldRequest:
    """Request simultaneous changes at several locations with shared protections.

    Each row of projection maps a field change to improvement at one location,
    in the same unit as the positive entries of desired. Zero entries impose
    no target. Only the guard rows of protections are used. The target error
    is relative to the norm of the requested field, so the hold has gap one.
    """

    projection: np.ndarray
    desired: np.ndarray
    protections: RelocationRequest

    def __post_init__(self):
        matrix = np.asarray(self.projection, float)
        target = np.asarray(self.desired, float)
        if (target.ndim != 1 or matrix.shape != (len(target), self.protections.operator.shape[1])
                or not np.isfinite(matrix).all() or not np.isfinite(target).all()
                or (target < 0.).any() or not (target > 0.).any()
                or (abs(matrix[target > 0.]).sum(axis=1) == 0.).any()):
            raise ValueError("Expected aligned field rows and a nonzero improvement profile")
        object.__setattr__(self, "projection", matrix)
        object.__setattr__(self, "desired", target)

    def residuals(self, changes):
        """Return one shortfall per location followed by all guard excesses."""
        guards = self.protections.residuals(changes)[..., 1:]
        target = self.desired
        error = np.maximum(0., target - np.asarray(changes, float) @ self.projection.T)
        deficits = np.where(target > 0., error / np.linalg.norm(target), 0.)
        return np.concatenate((deficits, guards), axis=-1)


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


def review(request: RelocationRequest | FieldRequest, measurements):
    """Keep the earliest closest design and a separate guard-compliant option.

    Rows are in check order and include the original installation first.
    """
    measurements = np.asarray(measurements, dtype=float)
    if measurements.ndim != 2 or not len(measurements):
        raise ValueError("A hold and an ordered measurement matrix are required")
    residuals = request.residuals(measurements - measurements[0])
    distances = np.linalg.norm(residuals, axis=1)
    guards = len(request.protections.two_sided if isinstance(request, FieldRequest) else request.two_sided)
    safe = (residuals[:, -guards:] == 0.).all(axis=1)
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


def proposal_order(request: RelocationRequest | FieldRequest, changes):
    """Rank by gap, preserving input order for ties on a spatial profile.

    For a single aggregate goal, break ties by the worst guard severity and
    then the gain. Each row of changes is relative to the same installation.
    """
    changes = np.asarray(changes, float)
    if changes.ndim != 2:
        raise ValueError("Expected a matrix of forecast changes")
    gaps = np.linalg.norm(request.residuals(changes), axis=1)
    if isinstance(request, FieldRequest):
        return np.argsort(gaps, kind="stable")
    projected = changes @ request.operator.T
    guards = projected[:, 1:]
    severity = np.where(request.two_sided, abs(guards), -guards).max(axis=1)
    return np.lexsort((-projected[:, 0], severity, gaps))


def nominate_pair(request: RelocationRequest | FieldRequest, layouts, changes, *, separation=.25):
    """Nominate two eligible edits using their predicted field changes.

    Prefer a second design at least separation diameters away in the joint
    displacement coordinates. The caller owns legality and eligibility.
    """
    layouts = _layouts(layouts)
    changes = np.asarray(changes, float)
    if (changes.ndim != 2 or len(changes) != len(layouts) or len(layouts) < 2
            or not 0. <= separation < np.inf):
        raise ValueError("Expected aligned alternatives and a nonnegative separation")
    order = proposal_order(request, changes)
    first = order[0]
    diff = np.linalg.norm(layouts - layouts[first], axis=(1, 2))
    second = next((j for j in order[1:] if diff[j] >= separation), order[1])
    return int(first), int(second)
