"""Thermal redistribution requests on three fixed Eulerian temperature regions."""
from dataclasses import replace

import numpy as np

from honf_inverse_core.assembly.field_encoding import FieldPreference, FieldRequest

from .inventory_geometry import static_failures
from .spatial_bank import family_scale
from .spatial_conditions import (
    DX, FACTOR_MASK, XY, SpatialRow, SpatialTerm, cell_rectangle, compile_condition, legacy_functional, linear_row,
)
from .spatial_templates import rectangle_reservations

REDISTRIBUTION = "temperature_redistribution"
CONTRASTS = np.array([[1., -1., 0.], [1., 1., -2.]]) / np.sqrt([[2.], [6.]])
DIRECTIONS = CONTRASTS.T / np.linalg.norm(CONTRASTS, axis=0)[:, None]


def redistribution_support(source):
    """Choose three clear reserved squares by farthest placement before any read."""
    windows = [cell_rectangle(*box) for box in sorted(rectangle_reservations()[0]) if box[2:] == (8, 8)]
    allowed = [sites for sites in windows if FACTOR_MASK[list(sites), 4].all()
               and not static_failures(source['members'], required_xy=XY[list(sites)])]
    centers = XY[np.asarray(allowed, int)].mean(axis=1) if allowed else []
    selected = [0] if allowed else []
    while 0 < len(selected) < 3:
        distances = np.linalg.norm(centers[:, None] - centers[selected], axis=2).min(1)
        if distances.max() < 16 * DX:
            break
        selected.append(int(np.argmax(distances)))
    if len(selected) != 3:
        return dict(sites=None, reason='insufficient_separated_support', count=len(selected))
    selected.sort()
    return dict(sites=[allowed[i] for i in selected], centers=centers[selected].tolist(), count=3)


def redistribution_request(support, scales, orientation, *, soft=False):
    """Move the preferred region without changing the guard or fit-derived amplitude."""
    if orientation not in range(3):
        raise ValueError("Expected one of three target regions")
    if not support['sites']:
        return None
    groups = support['sites']
    sites = tuple(int(i) for region in groups for i in region)
    if len(groups) != 3 or any(len(region) != 64 for region in groups) or len(set(sites)) != 192:
        raise ValueError("Three nonoverlapping 8 by 8 temperature regions required")
    amplitude = .5 * family_scale(scales, "temperature", 8, 8)
    flow = scales['operations']['flow']
    rows = [linear_row(sites, 4, role='guard', low=-.5 * amplitude, high=.5 * amplitude, scale=amplitude),
            replace(legacy_functional('flow'), role='guard', low=-.5 * flow, high=.5 * flow, scale=flow)]
    direction = DIRECTIONS[orientation]
    if soft:
        target = np.repeat(amplitude * (CONTRASTS.T @ direction), 64)
        preference = FieldPreference(sites, 4, target, np.ones(len(sites)), amplitude,
                                     projection='full', specified_mean=True, mandatory=True)
        return FieldRequest(compile_condition(rows), (preference,))
    for weights, target in zip(CONTRASTS, direction, strict=True):
        terms = tuple(SpatialTerm(int(site), (4,), weight / len(group), dimension="temperature")
                      for weight, group in zip(weights, groups, strict=True) if weight for site in group)
        rows.append(SpatialRow(terms, "temperature", amplitude, amplitude * (target - .25),
                               amplitude * (target + .25)))
    return FieldRequest(compile_condition(rows))
