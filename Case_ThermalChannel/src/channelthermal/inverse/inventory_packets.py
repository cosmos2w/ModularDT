"""Thermal field operations and public request rows for inventory assembly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import multiregion_operations as native


@dataclass(frozen=True)
class Operation:
    name: str
    unit: str
    support: np.ndarray
    weights: np.ndarray
    channels: tuple[int, ...]
    required: np.ndarray
    reference_shift: float = 0.0

    @property
    def product(self):
        return len(self.channels) == 2

    def values(self, fields, valid):
        selected = fields[..., self.support[:, None], self.channels]
        observed = valid[..., self.support[:, None], self.channels].all(axis=(-2, -1))
        if self.product:
            levels = selected[..., 0] * (selected[..., 1] - self.reference_shift)
        else:
            levels = selected[..., 0]
        return np.where(observed, (levels * self.weights).sum(axis=-1), np.nan)

    def signed_weights(self):
        weights = np.zeros(len(native.CELLS), dtype=np.float64)
        weights[self.support] = self.weights
        return weights


def _operation(name, unit, support, weights, channels):
    support = np.asarray(support, dtype=np.int64).ravel()
    weights = np.broadcast_to(weights, (len(support),)).astype(np.float64)
    required = np.zeros_like(native.TARGET_MASK)
    required[support[:, None], channels] = True
    if not len(support) or not native.TARGET_MASK[required].all():
        raise ValueError(f"Missing or embargoed factor in {name}")
    support.setflags(write=False)
    weights.setflags(write=False)
    required.setflags(write=False)
    return Operation(name, unit, support, weights, channels, required)


def _operations():
    for name, unit, linear, product in zip(native.NAMES, native.UNITS, native.LINEAR, native.PRODUCT, strict=True):
        if product.any():
            support = np.flatnonzero(product)
            yield _operation(name, unit, support, product[support], (0, 4))
        else:
            support, channel = np.nonzero(linear)
            # An omega point entails a stencil. This campaign omits that target.
            if not (channel == 3).any():
                yield _operation(name, unit, support, linear[support, channel], (int(channel[0]),))
    for prefix, outlet, section in (
        ("lower", native.OUTLET[:32], native.SECTION[:32]),
        ("upper", native.OUTLET[32:], native.SECTION[32:]),
    ):
        yield _operation(f"{prefix}_temperature", "temperature", outlet, 1 / outlet.size, (4,))
        yield _operation(f"{prefix}_velocity", "velocity", outlet, 1 / outlet.size, (0,))
        yield _operation(f"{prefix}_transport", native.UNITS[5], section, native.DY, (0, 4))


OPERATIONS = {operation.name: operation for operation in _operations()}
OPERATION_NAMES = tuple(OPERATIONS)
OPERATION_INDEX = {name: i for i, name in enumerate(OPERATION_NAMES)}
NEUTRAL_SUPPORT = tuple(int(index) for index in native.NEUTRAL)
TRANSPORT_COMPONENTS = frozenset(("transport", "split", "upper_transport", "lower_transport"))
SCALE_FLOOR = 1.0e-8  # each operation's own physical unit


def evaluate(fields, valid=None):
    """Evaluate complete products on native sites, then reduce in physical units."""
    fields = np.asarray(fields, dtype=np.float64)
    if fields.shape[-2:] != native.TARGET_MASK.shape:
        raise ValueError("Expected fields on the R7 union of 1,304 native sites in channel order")
    valid = np.isfinite(fields) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(fields)
    valid = valid & native.TARGET_MASK
    return np.stack([operation.values(fields, valid) for operation in OPERATIONS.values()], axis=-1)


def transport_covariance(fields, valid):
    """Line-weighted velocity/temperature covariance in each outlet half."""
    fields, valid = np.asarray(fields, dtype=np.float64), np.asarray(valid, dtype=bool)
    results = {}
    for name, sites in (("lower", native.SECTION[:32]), ("upper", native.SECTION[32:])):
        u, temperature = (fields[..., sites, channel] for channel in (0, 4))
        complete = valid[..., sites[:, None], (0, 4)].all(axis=(-2, -1))
        covariance = (u * temperature).mean(-1) - u.mean(-1) * temperature.mean(-1)
        results[name] = np.where(complete & np.isfinite(covariance), covariance, np.nan)
    return results


def check_packet(rows, *, fitting=False):
    if not 1 <= len(rows) <= 4 or len({row["op"] for row in rows}) != len(rows):
        raise ValueError("Expected one to four distinct physical operations")
    names = {row["op"] for row in rows}
    if fitting and "pressure_drop" in names and len(names & TRANSPORT_COMPONENTS) >= 2:
        raise ValueError("Pressure and a rank-two transport specification are held out")
    for row in rows:
        operation = OPERATIONS[row["op"]]
        low, high = row["low"], row["high"]
        for bound in (low, high):
            if bound is not None and not np.isfinite(bound):
                raise ValueError("Use an absent bound flag instead of a non-finite limit")
        if (row["kind"] not in {"demand", "guard"} or not np.isfinite(row["scale"])
                or row["scale"] <= 0 or row["unit"] != operation.unit):
            raise ValueError("A request has invalid roles, scale or physical units")
        if (low is None and high is None) or (low is not None and high is not None and low > high):
            raise ValueError("A request row needs an ordered interval or one bound")
        if row["kind"] == "demand" and not ((low is not None and low > 0) or (high is not None and high < 0)):
            raise ValueError("An active change cannot contain zero")


def request_row(op, scale, low, high, *, kind="demand", low_closed=True, high_closed=True):
    return {
        "op": op, "kind": kind, "scale": float(scale), "unit": OPERATIONS[op].unit,
        "low": None if low is None else float(low), "high": None if high is None else float(high),
        "low_closed": bool(low_closed) if low is not None else False,
        "high_closed": bool(high_closed) if high is not None else False,
    }


def compatible(rows, changes):
    """Every active or guard row must pass, with its bounds and factor mask intact."""
    check_packet(rows)
    changes = np.asarray(changes, dtype=np.float64)
    success = np.ones(changes.shape[:-1], dtype=bool)
    for row in rows:
        values = changes[..., OPERATION_INDEX[row["op"]]]
        success &= np.isfinite(values)
        if row["low"] is not None:
            success &= values >= row["low"] if row["low_closed"] else values > row["low"]
        if row["high"] is not None:
            success &= values <= row["high"] if row["high_closed"] else values < row["high"]
    return success


def judge_fields(rows, source_field, source_valid, child_field, child_valid):
    source = evaluate(source_field, source_valid)
    child = evaluate(child_field, child_valid)
    changes = child - source
    return compatible(rows, changes), {
        row["op"]: float(changes[OPERATION_INDEX[row["op"]]])
        for row in rows
    }


def reverse_row(row):
    """Re-express a physical delta interval for the reverse of the same operation."""
    low, high = row["low"], row["high"]
    return request_row(
        row["op"], row["scale"], None if high is None else -high, None if low is None else -low,
        kind=row["kind"], low_closed=row["high_closed"], high_closed=row["low_closed"],
    )
