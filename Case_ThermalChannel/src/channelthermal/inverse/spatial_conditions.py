"""Thermal native coordinates, units, factor permissions and named R8 adapters."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import (
    SpatialCondition, SpatialRow, SpatialTerm, coefficient_audit, coefficients, compile_rows,
    condition_values, passes, row_levels,
)

from . import multiregion_operations as legacy
from .inventory_geometry import REQUIRED_FLUID_DISTANCE
from .inventory_packets import OPERATIONS


NY, NX = 64, 128
DX = DY = legacy.DY
AREA = DX * DY
GRID = np.arange(NY * NX).reshape(NY, NX)
XY = (np.column_stack((GRID.ravel() % NX, GRID.ravel() // NX)) + 0.5) * DX
FACTOR_MASK = np.ones((len(XY), 5), dtype=bool)
FACTOR_MASK[legacy.CELLS] &= legacy.TARGET_MASK
FACTOR_MASK[:, 3] = False
NEUTRAL_SITES = tuple(int(site) for site in legacy.CELLS[legacy.NEUTRAL])
DIMENSIONS = ("velocity", "velocity", "pressure", "vorticity", "temperature")
for _constant in (GRID, XY, FACTOR_MASK):
    _constant.setflags(write=False)


def _sites(sites):
    sites = tuple(int(site) for site in sites)
    if not sites or min(sites) < 0 or max(sites) >= len(XY):
        raise ValueError("Required support lies outside the Thermal native cell centers")
    return sites


def rectangle_sites(x_low, y_low, x_high, y_high):
    """Select physical cell centers from a lower-inclusive, upper-exclusive rectangle."""
    corners = np.asarray([[x_low, y_low], [x_high, y_high]], dtype=np.float64)
    if not np.isfinite(corners).all() or not np.all(corners[0] < corners[1]):
        raise ValueError("Expected finite, ordered rectangle corners")
    return _sites(np.flatnonzero(((XY >= corners[0]) & (XY < corners[1])).all(axis=1)))


def cell_rectangle(x, y, width, height):
    """Return row-major IDs for an exact rectangle on the native array."""
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > NX or y + height > NY:
        raise ValueError("A cell rectangle must be nonempty and inside the Thermal array")
    return _sites(GRID[y:y + height, x:x + width].ravel())


def polygon_sites(vertices):
    """Use a half-open even-odd ray crossing at native centers, including boundary ties."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected at least three finite physical polygon vertices")
    inside = np.zeros(len(XY), dtype=bool)
    x, y = XY.T
    for first, second in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        if first[1] == second[1]:
            continue
        crossing = (first[1] > y) != (second[1] > y)
        edge = first[0] + (y - first[1]) * (second[0] - first[0]) / (second[1] - first[1])
        inside ^= crossing & (x < edge)
    return _sites(np.flatnonzero(inside))


def mask_sites(mask):
    mask = np.asarray(mask)
    if mask.shape != GRID.shape or mask.dtype != bool:
        raise ValueError("A native Thermal mask must be a 64 by 128 Boolean array")
    return _sites(np.flatnonzero(mask))


def point_site(*, site=None, coordinate=None, tolerance=None):
    """Nearest native center with lower native ID breaking an exact distance tie."""
    if site is not None and coordinate is None:
        return _sites([site])[0]
    point = np.asarray(coordinate, dtype=np.float64)
    if (site is not None or point.shape != (2,) or not np.isfinite(point).all()
            or tolerance is None or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Specify an exact native ID or a finite point with a nonnegative tolerance")
    distances = np.linalg.norm(XY - point, axis=-1)
    site = int(distances.argmin())
    if distances[site] > tolerance:
        raise ValueError("No native Thermal cell center lies within the point tolerance")
    return site


def linear_row(sites, factor, *, scale=1.0, low=0.0, high=0.0, role="demand", measure="mean",
               opposing=(), low_closed=True, high_closed=True, mode="relative"):
    """Compile a mean, integral, line measure or difference of independently measured supports."""
    sites = _sites(dict.fromkeys(sites))
    opposing = _sites(dict.fromkeys(opposing)) if opposing else ()
    if factor not in (0, 1, 2, 4) or measure not in {"mean", "area", "length"}:
        raise ValueError("Unsupported Thermal linear quantity or measure")
    dimension = DIMENSIONS[factor] + (f" {measure}" if measure != "mean" else "")
    terms = []
    for locations, sign in ((sites, 1), (opposing, -1)):
        if not locations:
            continue
        weight = {"mean": 1.0 / len(locations), "area": AREA, "length": DY}[measure]
        terms.extend(SpatialTerm(site, (factor,), sign * weight, dimension=dimension) for site in locations)
    return SpatialRow(tuple(terms), dimension, scale, low, high, role, low_closed, high_closed, mode=mode)


@lru_cache(maxsize=len(OPERATIONS))
def _legacy_functional(name):
    operation = OPERATIONS[name]
    terms = tuple(SpatialTerm(int(legacy.CELLS[idx]), operation.channels, float(weight), operation.reference_shift,
                              operation.unit)
                  for idx, weight in zip(operation.support, operation.weights, strict=True))
    return SpatialRow(terms, operation.unit, 1.0, 0.0, 0.0)


def legacy_row(record):
    """Convert any of the 22 R8 reference operations without changing its physical scale."""
    row = _legacy_functional(record["op"])
    if row.dimension != record["unit"]:
        raise ValueError("The named Thermal row has different physical units")
    return replace(row, scale=record["scale"], low=record["low"], high=record["high"], role=record["kind"],
                   low_closed=record["low_closed"], high_closed=record["high_closed"])


def legacy_functional(name):
    """The physical terms of one named Thermal quantity before interval selection."""
    return _legacy_functional(name)


_WITHHELD = tuple(_legacy_functional(name) for name in ("pressure_drop", "lower_transport", "upper_transport"))
_WITHHELD_SUPPORT = frozenset().union(*(coefficients(row) for row in _WITHHELD))
_RATIO = tuple(coefficients(_legacy_functional(name)) for name in ("transport", "flow"))


def _ratio_inequality(weights):
    product, flow = _RATIO
    if weights.keys() != product.keys() | flow.keys():
        return False
    for ingredient in (product, flow):
        first = next(iter(ingredient))
        factor = weights[first] / ingredient[first]
        if factor == 0 or not all(np.isclose(weights[key], factor * value, rtol=1e-12, atol=0.0)
                                  for key, value in ingredient.items()):
            return False
    return True


def fitting_allowed(condition):
    """Keep the pressure/two-half-transport span and ratio inequalities out of fitting."""
    if any(_ratio_inequality(coefficients(row)) for row in condition.rows):
        return False
    if len(condition.rows) >= 3:
        support = set().union(*(coefficients(row) for row in condition.rows))
        if _WITHHELD_SUPPORT <= support:
            _, recoverable = coefficient_audit(condition.rows, _WITHHELD)
            if all(recoverable):
                return False
    return True


def compile_condition(rows, required_sites=(), *, fitting=False):
    condition = compile_rows(rows, required_sites)
    if max(condition.required_sites, default=-1) >= len(XY):
        raise ValueError("Required support lies outside the Thermal native cell centers")
    for site, factor in condition.required_factors:
        if factor >= FACTOR_MASK.shape[1] or not FACTOR_MASK[site, factor]:
            raise ValueError(f"Thermal field factor {factor} is unavailable at native cell {site}")
    for row in condition.rows:
        for term in row.terms:
            if len(term.factors) == 2 and term.factors != (0, 4):
                raise ValueError("Only streamwise velocity times shifted temperature is a Thermal product")
    if fitting and not fitting_allowed(condition):
        raise ValueError("This physical coefficient composition is held out from fitting")
    return condition


def native_observations(field, material, members):
    """Apply native fluid clearance and the fixed factor permissions before any feature or label."""
    field = np.asarray(field)
    material = np.asarray(material)
    members = np.asarray(members, dtype=np.float64)
    if (field.shape not in ((*GRID.shape, 5), (len(XY), 5)) or material.shape not in (GRID.shape, (len(XY),))
            or members.ndim != 2 or members.shape[1] != 3 or not len(members)):
        raise ValueError("Unexpected Thermal field, material or member coordinates")
    values = field.reshape(-1, 5)
    fluid = material.ravel() if material.dtype == bool else material.ravel() < 0
    distance = np.hypot(XY[:, None, 0] - members[:, 0], XY[:, None, 1] - members[:, 1]).min(axis=1)
    available = (fluid & (distance >= REQUIRED_FLUID_DISTANCE))[:, None] & FACTOR_MASK & np.isfinite(values)
    return np.where(available, values, 0), available
