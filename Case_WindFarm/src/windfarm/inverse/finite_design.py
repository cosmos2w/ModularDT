"""Physical coordinates and fixed wind-frame measurements for finite layout search."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .field_observation import WindFieldObserver


class WindMotionChart:
    """Horizontal edits in fractions of the legal range, with original turbine IDs."""

    linear = None

    def __init__(self, observer: WindFieldObserver):
        self.observer = observer
        self.root = observer.initial
        self.projector = observer.projector
        self.width = observer.upper.astype(float) - observer.lower
        if not np.all(self.width > 0) or not np.all(observer.scales == self.width):
            raise ValueError("Wind motion must use the intersection of design and native ranges")
        self.lower = self.motion(observer.lower)
        self.upper = self.motion(observer.upper)

    def motion(self, layout):
        return ((np.asarray(layout, dtype=float) - self.root) / self.width).ravel()

    def realize(self, offset):
        action = np.asarray(offset, dtype=float).reshape(self.root.shape)
        return self.observer.realize(SimpleNamespace(state=self.root), None, action).state

    def distance(self, first, second):
        return float(np.sqrt(np.mean(np.square(self.motion(first) - self.motion(second)))))


@dataclass(frozen=True)
class FixedWindVolumes:
    """Average streamwise velocity on fixed boxes with optional downstream ramps.

    A selected box gives the far face three times the weight of its near face.
    Coverage weights use physical volume only, independently of ramp and target.
    """

    positions: np.ndarray
    measure: np.ndarray
    labels: np.ndarray
    coverage: np.ndarray
    averaging: np.ndarray

    @classmethod
    def from_boxes(cls, positions, measure, labels, bounds, ramp):
        points = np.array(positions, dtype=np.float32, copy=True)
        volume = np.array(measure, dtype=float, copy=True)
        groups = np.array(labels, copy=True)
        extents = np.asarray(bounds, dtype=float)
        ramped = np.asarray(ramp, dtype=bool)
        if (ramped.ndim != 1 or not len(ramped) or extents.shape != (len(ramped), 3, 2)
                or not np.isfinite(extents).all() or np.any(extents[:, :, 1] <= extents[:, :, 0])
                or points.shape != (len(groups), 3) or not np.isfinite(points).all()
                or volume.shape != (len(groups),) or not np.isfinite(volume).all() or np.any(volume <= 0)
                or groups.shape != volume.shape or not np.issubdtype(groups.dtype, np.integer)
                or not np.array_equal(np.unique(groups), np.arange(len(ramped)))):
            raise ValueError("Expected finite 3D quadrature covering each positive-volume box")
        low, high = extents[groups].transpose(2, 0, 1)
        if np.any(points < low) or np.any(points > high):
            raise ValueError("Wind quadrature must lie inside its original boxes")
        coverage = volume / np.bincount(groups, weights=volume)[groups] / len(ramped)
        downstream = (points[:, 0] - low[:, 0]) / (high[:, 0] - low[:, 0])
        weights = volume * np.where(ramped[groups], .5 + downstream, 1.)
        averaging = weights / np.bincount(groups, weights=weights)[groups]
        for array in (points, volume, groups, coverage, averaging):
            array.setflags(write=False)
        return cls(points, volume, groups, coverage, averaging)

    def streamwise(self, observation):
        if (not np.array_equal(observation.positions, self.positions)
                or not np.array_equal(observation.measure, self.measure)):
            raise ValueError("The physical volume locations and measures must remain fixed")
        velocity = np.asarray(observation.values)[:, 0]
        if not observation.valid[:, 0].all() or not np.isfinite(velocity).all():
            return None
        return np.bincount(self.labels, weights=self.averaging * velocity)

    def turbine_paths(self, scene):
        """Sum actual applied paths by receiver and editable original donor."""
        if scene.paths is None or self.streamwise(scene.observation) is None:
            raise ValueError("A supported original observation and applied paths are required")
        turbines = len(scene.member_positions)
        sites, receivers, donors = scene.paths.indices.T
        if (np.any(scene.paths.indices < 0) or np.any(sites >= len(self.positions))
                or np.any(receivers >= len(scene.receivers))
                or np.any(donors >= turbines + len(scene.receivers))
                or not np.isfinite(scene.paths.weights).all() or np.any(scene.paths.weights < 0)):
            raise ValueError("Applied Wind path indices or weights do not match the observed scene")
        editable = donors < turbines
        mass = np.zeros((len(scene.receivers), turbines))
        np.add.at(mass, (receivers[editable], donors[editable]),
                  self.coverage[sites[editable]] * scene.paths.weights[editable])
        distance = np.linalg.norm(np.asarray(scene.receivers, float)[:, None] - scene.member_positions, axis=-1)
        return mass, distance
