"""Physical residual intervals and source-only tile preferences for Thermal edits."""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize


def bounds(row):
    return (-np.inf if row.low is None else row.low, np.inf if row.high is None else row.high)


def step_band(row, achieved, alpha):
    lo, hi = bounds(row)
    gap = np.clip(achieved, lo, hi) - achieved
    offset = achieved + (1. - alpha) * gap
    return replace(row, low=None if row.low is None else float(lo - offset),
                   high=None if row.high is None else float(hi - offset), mode="relative")


def residual(condition, initial, current, alpha=1.):
    """Damp the remaining gap, preserving width and the initial protection budget."""
    from honf_inverse_core.assembly.spatial_conditions import row_levels

    rows = []
    for row in condition.rows:
        achieved = row_levels(row, current)
        if row.mode == "relative":
            achieved -= row_levels(row, initial)
        rows.append(step_band(row, achieved, alpha))
    return replace(condition, rows=tuple(rows))


@lru_cache(maxsize=2048)
def _tiles(terms):
    # Partition the union for each factor in physical coordinates. An overlap
    # always receives one change, including factors shared by two ratio rows.
    by_factor = {}
    for row in terms:
        for site, factors in row:
            for factor in factors:
                by_factor.setdefault(factor, set()).add(site)
    tiles = []
    for factor, sites in sorted(by_factor.items()):
        site = np.array(sorted(sites))
        x, y = site % 128, site // 128
        # Bisect the longer side twice for a section. Split rectangles in two axes.
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            u = y if np.ptp(x) == 0 else x
            group = (4 * (u - u.min())) // (np.ptp(u) + 1)
        else:
            group = 2 * (2 * x > x.max() + x.min()) + (2 * y > y.max() + y.min())
        for key in np.unique(group):
            tiles.append((factor, tuple(map(int, site[group == key]))))
    return tuple(tiles)


def tile_keys(condition):
    return _tiles(tuple(tuple((t.site, t.factors) for t in row.terms) for row in condition.rows))


def _derivatives(condition, fields, std, tiles):
    """Return linear and quadratic coefficients of the exact physical change."""
    index = {(site, c): i for i, (c, sites) in enumerate(tiles) for site in sites}
    linear = np.zeros((len(condition.rows), len(tiles)))
    cross = np.zeros((len(condition.rows), len(tiles), len(tiles)))
    offsets = []
    for k, row in enumerate(condition.rows):
        ids = []
        for term in row.terms:
            site, factors = term.site, term.factors
            cols = tuple(index[site, c] for c in factors)
            ids.append(cols)
            a = factors[0]
            weight = term.weight / row.scale
            if len(cols) == 1:
                linear[k, cols[0]] += weight * std[a]
            elif len(cols) == 2:
                b = factors[1]
                linear[k, cols[0]] += weight * std[a] * (fields[site, b] - term.reference)
                linear[k, cols[1]] += weight * std[b] * fields[site, a]
                cross[k, cols[0], cols[1]] += weight * std[a] * std[b]
            else:
                raise ValueError("Unsupported spatial transformation")
        offsets.append(ids)
    return linear, cross, offsets


def allocate(condition, fields, field_std, *, bias=0, history=None):
    """Solve the convex field problem, then check the true product changes."""
    tiles = tile_keys(condition)
    if not tiles or condition.impossible:
        return condition, {"amplitude": 0., "reason": "no_feasible_request"}
    std = np.asarray(field_std, float)
    linear, cross, offsets = _derivatives(condition, np.asarray(fields, float), std, tiles)
    low, high = np.asarray([np.asarray(bounds(row)) / row.scale for row in condition.rows]).T
    gamma = np.array([4. if row.role == "guard" else 1. for row in condition.rows])
    effort = np.array([1. + (history or {}).get(tile, 0.) for tile in tiles])
    if bias:
        effort *= [1 + .5 * bias * (np.mean(np.asarray(sites) % 128) / 63.5 - 1) for _, sites in tiles]

    def objective(z):
        y = linear @ z
        delta = y - np.clip(y, low, high)
        grad = 2 * ((gamma * delta) @ linear) + .1 * effort * z
        return (gamma * delta) @ delta + .05 * (effort * z) @ z, grad

    result = minimize(objective, np.zeros(len(tiles)), jac=True, method="L-BFGS-B",
                      bounds=[(-2., 2.)] * len(tiles), options={"ftol": 1.e-12, "gtol": 1.e-8})
    z = result.x
    tangent = linear @ z
    quadratic = z @ (cross @ z).T
    amplitudes = np.array([0., .5, 1.])
    values = np.outer(amplitudes, tangent) + np.outer(amplitudes ** 2, quadratic)
    errors = np.abs(values - np.clip(values, low, high)).max(1)
    chosen = int(np.argmin(errors)) if result.success and np.isfinite(errors).all() else 0
    strength = float(amplitudes[chosen])
    step = strength * z
    info = dict(amplitude=strength, converged=bool(result.success), standardized=step.tolist(),
                nominal=values[chosen].tolist(), worst=errors.tolist(), effort=effort.tolist(),
                linear_shortfall=float(abs(tangent - np.clip(tangent, low, high)).max()))
    if not strength:
        return condition, info
    rows = []
    for row, ids in zip(condition.rows, offsets, strict=True):
        terms = tuple(replace(term, preference=tuple(float(step[i] * std[c])
                      for i, c in zip(cols, term.factors, strict=True)))
                      for term, cols in zip(row.terms, ids, strict=True))
        rows.append(replace(row, terms=terms, hint_strength=strength))
    return replace(condition, rows=tuple(rows)), info


def observed_tiles(condition, before, after, field_std):
    return np.array([np.mean(after[list(sites), c] - before[list(sites), c]) / field_std[c]
                     for c, sites in tile_keys(condition)])


def update_effort(condition, hint, actual, errors, history):
    if not hint["amplitude"]:
        return history
    gap = np.maximum(abs(actual - hint["standardized"]) - np.asarray(errors), 0.)
    return {key: float(.75 * history.get(key, 0.) + .25 * min(9., err**2))
            for key, err in zip(tile_keys(condition), gap, strict=True)}
