"""Absolute engineering limits on observations of a physical field."""

import numpy as np


class FieldLimits:
    """Rows impose upper bounds on linear measurements in physical units.

    Use negative rows for lower bounds. Each scale is the physical error
    corresponding to one unit of violation. Protection rows contribute to
    the joint distance and are also reported separately.
    """

    def __init__(self, matrix, bound, scale, protection):
        self.matrix = np.asarray(matrix, dtype=float)
        self.bound = np.asarray(bound, dtype=float)
        self.scale = np.asarray(scale, dtype=float)
        self.protection = np.asarray(protection, dtype=bool)
        if (self.matrix.ndim != 2 or not self.matrix.size
                or any(a.shape != (len(self.matrix),)
                       for a in (self.bound, self.scale, self.protection))
                or not all(np.isfinite(a).all() for a in (self.matrix, self.scale, self.bound))
                or (self.scale <= 0).any()):
            raise ValueError("Expected finite coefficients and positive scales for every limit")

    def _error(self, values):
        x = np.asarray(values, dtype=float)
        if x.ndim < 1 or x.shape[-1] != self.matrix.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected one finite reading per field observation")
        return (x @ self.matrix.T - self.bound) / self.scale

    def measure(self, values, *, tolerance=1.e-10, near=.25):
        signed = self._error(values)
        violation = np.maximum(signed, 0.)
        distance = np.linalg.norm(violation, axis=-1)
        return dict(distance=distance, worst=violation.max(axis=-1),
                    protection=np.linalg.norm(violation[..., self.protection], axis=-1),
                    exact=distance <= tolerance, near=distance <= near, violation=violation,
                    physical=violation * self.scale, signed=signed)

    def request(self, values, response_scale):
        """Negative gradient of half the squared distance in response units.

        Preserve direction across quantities, returning zero for feasible
        states. Recompute at the current state after each accepted change.
        """
        scale = np.asarray(response_scale, dtype=float)
        if (scale.shape != (self.matrix.shape[1],) or (scale <= 0).any()
                or not np.isfinite(scale).all()):
            raise ValueError("Expected a positive response scale per observation")
        deficit = np.maximum(self._error(values), 0.)
        weight = -scale * ((deficit / self.scale) @ self.matrix)
        return weight / np.maximum(np.abs(weight).sum(axis=-1, keepdims=True), 1.e-12)
