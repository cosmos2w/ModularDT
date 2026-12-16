"""Public numerical demands and fit-only scale calibration for Thermal assembly."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from honf_inverse_core.assembly.constrained_types import Demand

from .assembly_bank import DOMAIN, FIELD_CHANNELS, MEMBER_HIGH, MEMBER_LOW, MIN_CENTER_DISTANCE
from .local_assembly import (
    AXIS_LENGTHS,
    LOCAL_COUNTS,
    QUERY_IDS,
    ThermalLocalCompiler,
    ThermalLocalRequest,
    ThermalSupport,
    ThermalTerm,
)
from .local_assembly_data import STENCILS, _signed_band

CONTRAST_SUPPORTS = (
    *(stencil.points + (stencil.primary,) for stencil in STENCILS),
    (11, 19, "temperature"),
    (9, 17, "p"),
    (12, 20, "u"),
    (14, 22, "temperature"),
)
FIT_CONTRAST_SUPPORTS = CONTRAST_SUPPORTS[:6]


def contrast_request(
    count: int,
    re: float,
    stencil_index: int,
    level: int,
    *,
    threshold: float,
    edges: tuple[float, float] | None = None,
) -> ThermalLocalRequest:
    """Build a broad contrast or disjoint absolute-magnitude band in native units."""
    if not 0 <= stencil_index < len(CONTRAST_SUPPORTS):
        raise ValueError("Unknown Thermal contrast support")
    if edges is None or level == 0:
        bounds = _signed_band(threshold, level)
    else:
        if not 1 <= abs(level) <= 3 or not 0 < threshold < edges[0] < edges[1]:
            raise ValueError("Invalid Thermal magnitude band")
        magnitude = abs(level)
        sides = (threshold, *edges, None)
        lower, upper = sides[magnitude - 1 : magnitude + 1]
        if level > 0:
            bounds = {"lower": lower}
            if upper is not None:
                bounds.update(upper=upper, upper_closed=False)
        else:
            bounds = {"upper": -lower}
            if upper is not None:
                bounds.update(lower=-upper, lower_closed=False)
    first, second, channel = CONTRAST_SUPPORTS[stencil_index]
    supports = (ThermalSupport("point", QUERY_IDS[first]), ThermalSupport("point", QUERY_IDS[second]))
    return ThermalLocalRequest(count, re, (ThermalTerm("difference", channel, supports, **bounds),))


def fit_demand_scales(fields: np.ndarray, valid: np.ndarray) -> dict:
    """Interquartile ranges of native points and ordered differences on measured fit supports."""
    fields = fields.astype(np.float64, copy=False)
    _, queries, width = fields.shape

    def iqr(values):
        if not len(values):
            return 0.0
        lower, upper = np.quantile(values, (0.25, 0.75))
        return float(upper - lower)

    point = np.empty((queries, width), dtype=np.float64)
    difference = np.zeros((queries, queries, width), dtype=np.float64)
    for left in range(queries):
        for channel in range(width):
            point[left, channel] = iqr(fields[valid[:, left, channel], left, channel])
        for right in range(left + 1, queries):
            available = valid[:, left] & valid[:, right]
            delta = fields[:, left] - fields[:, right]
            difference[left, right] = [iqr(delta[available[:, field], field]) for field in range(width)]
            difference[right, left] = difference[left, right]
    return {"point_iqr": point.tolist(), "difference_iqr": difference.tolist()}


def compile_demand(
    compiler: ThermalLocalCompiler,
    requests: Sequence[ThermalLocalRequest],
    normalization: Mapping,
) -> Demand:
    """Compile public requests and saved statistics without loading any target or source."""
    parsed = tuple(compiler.parse(request.to_record()) for request in requests)
    return _compile_demand(compiler, parsed, normalization)


def _compile_demand(
    compiler: ThermalLocalCompiler,
    requests: Sequence[ThermalLocalRequest],
    normalization: Mapping,
) -> Demand:
    """Compile validated, canonically ordered requests shared with the public encoder."""
    if not requests:
        raise ValueError("At least one Thermal request is needed to compile numerical demands")
    batch = len(requests)
    count = max(1, max(len(request.terms) for request in requests))
    max_members = max(LOCAL_COUNTS)
    query_index = {name: index for index, name in enumerate(compiler.query_ids)}
    statistics = normalization["demand"]
    point = statistics["point_iqr"]
    difference = statistics["difference_iqr"]
    channel = np.zeros((batch, count), dtype=np.int64)
    bounds = np.zeros((batch, count, 2), dtype=np.float32)
    present = np.zeros((batch, count, 2), dtype=bool)
    closed = np.zeros_like(present)
    scale = np.zeros((batch, count), dtype=np.float32)
    local = np.zeros((batch, count), dtype=bool)
    exact = np.zeros_like(local)
    for row, request in enumerate(requests):
        for index, term in enumerate(request.terms):
            field = FIELD_CHANNELS.index(term.channel)
            channel[row, index] = field
            if term.value is None:
                for side, (value, inclusive) in enumerate(
                    ((term.lower, term.lower_closed), (term.upper, term.upper_closed))
                ):
                    if value is not None:
                        bounds[row, index, side] = value
                        present[row, index, side] = True
                        closed[row, index, side] = inclusive
            else:
                bounds[row, index] = (term.value - term.tolerance, term.value + term.tolerance)
                present[row, index] = closed[row, index] = exact[row, index] = True
            if all(support.kind == "point" for support in term.supports):
                indices = [query_index[support.name] for support in term.supports]
                if term.reducer == "point":
                    scale[row, index] = term.tolerance if term.value is not None else point[indices[0]][field]
                elif term.reducer == "difference":
                    scale[row, index] = difference[indices[0]][indices[1]][field]
                else:
                    raise ValueError(f"Unsupported Thermal point demand reducer {term.reducer!r}")
                local[row, index] = True

    def per_batch(values):
        return torch.as_tensor(values, dtype=torch.float32).expand(batch, -1)

    low, high = np.asarray(MEMBER_LOW[:2]), np.asarray(MEMBER_HIGH[:2])
    active = torch.arange(max_members) < torch.tensor([request.count for request in requests])[:, None]
    pairs = active[:, :, None] & active[:, None, :] & ~torch.eye(max_members, dtype=torch.bool)
    return Demand(
        channel=torch.from_numpy(channel),
        bounds=torch.from_numpy(bounds),
        present=torch.from_numpy(present),
        closed=torch.from_numpy(closed),
        scale=torch.from_numpy(scale),
        local=torch.from_numpy(local),
        field_offset=per_batch(compiler.scales.field_mean),
        field_scale=per_batch(compiler.scales.field_std),
        axes=per_batch(AXIS_LENGTHS),
        member_offset=per_batch((low + high) * 0.5),
        member_scale=per_batch((high - low) * 0.5),
        size=active.to(torch.float32) * DOMAIN["module_radius"],
        clearance=pairs.to(torch.float32) * MIN_CENTER_DISTANCE,
        length=torch.full((batch,), MIN_CENTER_DISTANCE, dtype=torch.float32),
        geometry=torch.ones(batch, dtype=torch.bool),
        exact=torch.from_numpy(exact),
    )
