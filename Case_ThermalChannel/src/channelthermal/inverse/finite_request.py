"""Bind fixed physical briefs to an archive of Thermal observations."""
from dataclasses import replace

import numpy as np

from honf_inverse_core.assembly.field_encoding import FieldRequest
from honf_inverse_core.assembly.field_feedback_goals import evaluate_field_goal, validate_field_alignment
from honf_inverse_core.assembly.finite_search import Assessment
from honf_inverse_core.assembly.spatial_conditions import compile_rows

from ..native_design import native_material_coordinates
from .spatial_conditions import XY, SpatialRow, SpatialTerm, legacy_functional


def material_request(scales, side):
    """Demand at least one unit of cooling on the selected moving half disk."""
    x = native_material_coordinates(64)[0][:, 0]
    sites = np.flatnonzero(x < 0 if side == 0 else x > 0) + len(XY)
    terms = tuple(SpatialTerm(int(i), (4,), 1. / len(sites), dimension="temperature") for i in sites)
    flow = scales["operations"]["flow"]
    guard = replace(legacy_functional("flow"), role="guard", low=-.5 * flow, high=.5 * flow, scale=flow)
    return FieldRequest(compile_rows([SpatialRow(terms, "temperature", 1., None, -1.), guard]))


def observation_weights(request):
    """Give each distinct physical support equal total weight, including soft-only sites."""
    groups = {tuple(sorted({t.site for t in row.terms})) for row in request.hard.rows}
    groups.update(tuple(sorted(p.sites)) for p in request.preferences)
    result = dict.fromkeys(request.hard.required_sites, 0.)
    for group in sorted(groups):
        for i in group:
            result[i] = result.get(i, 0.) + 1. / (len(groups) * len(group))
    return result


def assessment(request, original, observation):
    score = evaluate_field_goal(request, original, observation)
    if not score.available:
        return None
    rows = request.hard.rows
    scales = np.array([r.scale for r in rows])
    bounds = np.array([[r.low if r.low is not None else -np.inf,
                        r.high if r.high is not None else np.inf] for r in rows])
    shape = {}
    if request.preferences:
        preference, = request.preferences
        if preference.projection != "full":
            raise ValueError("Expected a full pointwise preference")
        sites = np.asarray(preference.sites)
        weights = original.measure[sites] * preference.importance
        change = (observation.values[sites, preference.factor].astype(float)
                  - original.values[sites, preference.factor])
        shape = dict(shape=change / preference.scale, target=np.asarray(preference.desired) / preference.scale,
                     weights=weights / weights.sum())
    return Assessment(np.array(score.values) / scales, bounds / scales[:, None],
                      [r.role == "guard" for r in rows], **shape)


class CentroidAssessment:
    """Use original flow and first moment for linearization, exact ratios for decisions."""

    def __init__(self, scales, orientation):
        self.scales = scales
        self.orientation = orientation
        self.request = None

    def __call__(self, original, observation):
        from .field_goals import centroid_condition, centroid_verdict, outlet_moments

        validate_field_alignment(original, observation)
        first = original.values, original.valid
        last = observation.values, observation.valid
        if self.request is None:
            self.request = FieldRequest(centroid_condition(first, first, self.scales, self.orientation))
            self.initial_flow = outlet_moments(*first)[0]
        affine = assessment(self.request, original, observation)
        if affine is None:
            return None
        verdict = centroid_verdict(first, last, self.scales, self.orientation)
        if not verdict["available"]:
            return None
        low = max(-.5, (self.scales["flow_floor"] - self.initial_flow) / self.scales["operations"]["flow"])
        shift, flow = verdict["values"]
        exact = Assessment([(1 - 2 * self.orientation) * shift, flow], [[.5, 1.5], [low, .5]], [False, True])
        return replace(affine, exact=exact)

    def rebase(self, anchor, measurements):
        # The physical limiting centroids are absolute. At a new origin only
        # their normalization changes, by q0/q, for every archived row.
        flow = self.initial_flow + anchor.exact.values[1] * self.scales["operations"]["flow"]
        factors = np.where(anchor.guards, 1., self.initial_flow / flow)
        return [replace(m, values=m.values * factors, bounds=m.bounds * factors[:, None]) for m in measurements]


def interior_summary(local, temperatures):
    """Integrate both halves and diagonal pairs, then repeat on a fitted affine field."""
    local, temperatures = np.asarray(local, float), np.asarray(temperatures, float)
    x, y = local.T
    masks = np.stack([x < 0, x > 0, x*y < 0, x*y > 0])
    if (temperatures.ndim != 2 or temperatures.shape[1] != len(local)
            or not masks.any(axis=1).all() or not np.isfinite(temperatures).all()):
        raise ValueError("Expected finite temperatures on both material halves and diagonal pairs")
    basis = np.column_stack([np.ones(len(x)), local])
    fit, _, rank, _ = np.linalg.lstsq(basis, temperatures.T, rcond=None)
    if rank < 3:
        raise ValueError("Cannot determine both material first moments")
    weights = masks / masks.sum(1, keepdims=True)
    return dict(mean=temperatures.mean(axis=1), peak=temperatures.max(axis=1),
                regions=temperatures @ weights.T, plane=fit.T @ (weights @ basis).T, coefficients=fit.T)
