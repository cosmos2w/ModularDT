"""Estimate and lift finite field changes on the public observation coordinates."""

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChangeCovariance:
    """Covariance in scaled units, flattened in position then channel order."""

    scaled: np.ndarray
    channel_scale: np.ndarray
    supported: np.ndarray
    support_count: np.ndarray
    support_weight: np.ndarray
    mean_scaled_change: np.ndarray
    bases: int
    edits: int

    def to_record(self):
        return {
            "scaled": self.scaled.tolist(),
            "channel_scale": self.channel_scale.tolist(),
            "supported": self.supported.tolist(),
            "support_count": self.support_count.tolist(),
            "support_weight": self.support_weight.tolist(),
            "mean_scaled_change": self.mean_scaled_change.tolist(),
            "bases": self.bases,
            "edits": self.edits,
            "missing_data_method": "Valid weighted centering and zero-filled centered exclusions with one denominator",
            "support_bias": "Incomplete rows shrink toward zero covariance. "
            "Rare co-occurring rows have less influence.",
        }

    @classmethod
    def from_record(cls, record):
        values = (
            np.asarray(record[key], dtype=dtype)
            for key, dtype in (
                ("scaled", float),
                ("channel_scale", float),
                ("supported", bool),
                ("support_count", int),
                ("support_weight", float),
                ("mean_scaled_change", float),
            )
        )
        return cls(*values, bases=int(record["bases"]), edits=int(record["edits"]))


def fit_change_covariance(changes, valid, base_ids, channel_scale):
    """Fit a PSD block per channel with uniform total mass for every usable base."""
    changes = np.asarray(changes)
    valid = np.asarray(valid, dtype=bool)
    base_ids = tuple(base_ids)
    channel_scale = np.asarray(channel_scale, dtype=float)
    if (
        changes.ndim != 3
        or valid.shape != changes.shape
        or len(base_ids) != len(changes)
        or channel_scale.shape != changes.shape[2:]
        or not np.isfinite(channel_scale).all()
        or (channel_scale <= 0).any()
    ):
        raise ValueError("Covariance needs a physical change, validity mask and FIT base for each edit")
    usable = valid.any(axis=(1, 2))
    group_counts = Counter(key for key, used in zip(base_ids, usable, strict=True) if used)
    weights = np.asarray([1.0 / group_counts[key] if use else 0.0 for key, use in zip(base_ids, usable, strict=True)])
    denominator = weights.sum()
    positions, channels = changes.shape[1:]
    flat = np.arange(positions * channels).reshape(positions, channels)
    matrix = np.zeros((flat.size, flat.size))
    supported = np.zeros_like(flat, dtype=bool)
    population = valid.sum(axis=0)
    support_weight = np.zeros_like(flat, dtype=float)
    mean = np.zeros_like(flat, dtype=float)
    for channel, scale in enumerate(channel_scale):
        if not denominator:
            break
        observed = valid[:, :, channel]
        values = np.where(observed, changes[:, :, channel], 0.0).astype(float) / scale
        if not np.isfinite(values).all():
            raise ValueError("An eligible change must be finite")
        valid_weight = weights @ observed
        support_weight[:, channel] = valid_weight / denominator
        origin = values[observed.argmax(axis=0), np.arange(positions)]
        offsets = np.where(observed, values - origin, 0.0)
        center = np.divide(weights @ offsets, valid_weight, out=np.zeros(positions), where=valid_weight > 0)
        mean[:, channel] = origin + center
        centered = np.where(observed, offsets - center, 0.0)
        unweighted = centered * np.sqrt(weights[:, None] / denominator)
        empirical = unweighted.T @ unweighted
        diagonal = empirical.diagonal()
        positive = diagonal > 0
        if not positive.any():
            continue
        supported[:, channel] = valid_weight > 0
        indices = flat[:, channel]
        ridge = 1e-4 * diagonal[positive].mean() * supported[:, channel]
        matrix[np.ix_(indices, indices)] = 0.9 * empirical + np.diag(0.1 * diagonal + ridge)
    return ChangeCovariance(
        matrix, channel_scale, supported, population, support_weight, mean, len(group_counts), int(usable.sum())
    )


def lift_change(covariance, operation_rows, required_change, operation_scale):
    """Return a standardized lift and the reproduction error in original operation order."""
    shape = covariance.supported.shape
    channel_scale = np.broadcast_to(covariance.channel_scale, shape).ravel()
    physical = np.asarray(operation_rows, dtype=float).reshape(len(required_change), -1)
    rows = physical * channel_scale / operation_scale[:, None]
    projected = covariance.scaled @ rows.T
    weights = np.linalg.pinv(rows @ projected, hermitian=True, rcond=1e-12) @ (required_change / operation_scale)
    lifted = projected @ weights
    residual = rows @ lifted - required_change / operation_scale
    return lifted.reshape(shape), residual
