"""Stationary regional transport and matched temperature comparisons."""
from dataclasses import replace
from itertools import combinations

import numpy as np

from honf_inverse_core.assembly.field_encoding import FieldRequest

from .field_redistribution import CONTRASTS, redistribution_request
from .inventory_geometry import static_failures
from .spatial_bank import family_scale
from .spatial_conditions import (
    DX, FACTOR_MASK, XY, SpatialRow, SpatialTerm, cell_rectangle, compile_condition, legacy_functional,
)
from .spatial_templates import rectangle_reservations


def transport_support(source):
    """Maximize the closest center distance among triples with both factors clear."""
    windows = (cell_rectangle(*box) for box in sorted(rectangle_reservations()[0]) if box[2:] == (8, 8))
    clear = [sites for sites in windows if FACTOR_MASK[list(sites)][:, [0, 4]].all()
             and not static_failures(source["members"], required_xy=XY[list(sites)])]
    centers = XY[np.asarray(clear, int)].mean(axis=1) if clear else []

    def separation(indices):
        return min(np.linalg.norm(centers[i] - centers[j]) for i, j in combinations(indices, 2))

    chosen = max(combinations(range(len(clear)), 3), key=separation, default=None)
    if chosen is None or separation(chosen) < 16 * DX:
        return dict(sites=None, reason="insufficient_separated_support", clear_count=len(clear))
    return dict(sites=[clear[i] for i in chosen], centers=centers[list(chosen)].tolist(), count=3)


def rotated_directions(ordinal):
    phase = np.random.default_rng([2026122613, ordinal]).uniform(0, 2 * np.pi / 3)
    angles = phase + np.arange(3) * (2 * np.pi / 3)
    return np.column_stack((np.cos(angles), np.sin(angles)))


def transport_request(support, scales, orientation, ordinal, *, temperature=False):
    """Change only the two demands for the matched hard temperature comparison."""
    if orientation not in range(3):
        raise ValueError("Expected one of three rotated directions")
    groups = support["sites"]
    if not groups:
        return None
    if np.shape(groups) != (3, 64) or np.unique(groups).size != 192:
        raise ValueError("Expected three disjoint 8 by 8 regions")
    amplitude = .5 * family_scale(scales, "temperature", 8, 8)
    speed = np.hypot(scales["field_mean"][0], scales["field_std"][0])
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Positive FIT RMS velocity required")
    reference = legacy_functional("transport").terms[0].reference

    def regional(weights, target, width, guard=False):
        product = guard or not temperature
        scale = amplitude * speed if product else amplitude
        dimension = "velocity temperature" if product else "temperature"
        # All native cells have the same physical area.
        terms = tuple(SpatialTerm(int(site), (0, 4) if product else (4,), float(weight) / 64,
                                  reference if product else 0., dimension)
                      for group, weight in zip(groups, weights, strict=True) if weight for site in group)
        return SpatialRow(terms, dimension, scale, scale * (target - width), scale * (target + width),
                          role="guard" if guard else "demand")

    flow = scales["operations"]["flow"]
    rows = [regional([1/3] * 3, 0., .5, guard=True),
            replace(legacy_functional("flow"), role="guard", low=-.5 * flow, high=.5 * flow, scale=flow)]
    direction = rotated_directions(ordinal)[orientation]
    rows.extend(regional(weights, target, .25) for weights, target in zip(CONTRASTS, direction, strict=True))
    return FieldRequest(compile_condition(rows))


def soft_temperature_request(support, scales, orientation, ordinal):
    """Rotate only the preference while retaining the original temperature guards."""
    request = redistribution_request(support, scales, orientation, soft=True)
    if request is None:
        return None
    pref, = request.preferences
    target = pref.scale * (CONTRASTS.T @ rotated_directions(ordinal)[orientation])
    by_site = {i: level for group, level in zip(support["sites"], target, strict=True) for i in group}
    return replace(request, preferences=(replace(pref, desired=[by_site[i] for i in pref.sites]),))


def moment_modes(support, ordinal):
    """Equal-area unit modes for a regional and a within-region transport change."""
    groups = np.asarray(support["sites"], dtype=int)
    if groups.shape != (3, 64) or np.unique(groups).size != groups.size:
        raise ValueError("Expected three disjoint 8 by 8 regions")
    xy = XY[groups]
    local = (xy - xy.mean(1, keepdims=True)) / np.ptp(xy, axis=1, keepdims=True)
    angle = np.random.default_rng([2026122811, ordinal]).uniform(0., 2 * np.pi)
    slope = local @ np.array([np.cos(angle), np.sin(angle)])
    slope -= slope.mean(1, keepdims=True)
    modes = np.column_stack((np.repeat(CONTRASTS[0], 64) * np.sqrt(3),
                             slope.ravel() / np.sqrt(np.mean(slope**2))))
    return groups.ravel(), modes


def moment_request(support, scales, orientation, ordinal):
    """Preserve both engineering guards and replace only the second transport axis."""
    request = transport_request(support, scales, orientation, ordinal)
    if request is None:
        return None
    sites, modes = moment_modes(support, ordinal)
    reference = legacy_functional("transport").terms[0].reference
    scale = .5 * family_scale(scales, "temperature", 8, 8) * np.hypot(
        scales["field_mean"][0], scales["field_std"][0])
    rows = [row for row in request.hard.rows if row.role == "guard"]
    for weights, target in zip(modes.T, rotated_directions(ordinal)[orientation], strict=True):
        terms = tuple(SpatialTerm(int(site), (0, 4), float(weight), reference, "velocity temperature")
                      for site, weight in zip(sites, np.sqrt(3) * weights / sites.size, strict=True) if weight)
        rows.append(SpatialRow(terms, "velocity temperature", scale, scale * (target - .25),
                               scale * (target + .25)))
    return FieldRequest(compile_condition(rows))


def relock(source):
    """Protect the first freely movable heater, or the first available axis."""
    locked = np.array(source["locked_axes"], bool)
    movable = np.flatnonzero(~locked[:, :2].any(axis=1))
    if movable.size:
        locked[movable[0], :2] = True
    elif (~locked).any():
        locked.flat[np.flatnonzero(~locked)[0]] = True
    return dict(source, locked_axes=locked.tolist())
