"""Input-only support sampling and quantized spatial field questions."""

from dataclasses import replace
from math import fsum

import numpy as np

from .field_encoding import FieldPreference
from .spatial_conditions import SpatialRow, SpatialTerm


BANDS = ((.25, .75), (.5, 1.5), (1., 2.))
PREFERENCE_AMPLITUDES = (.25, .5, 1.)


def weighted_neighborhood(observation, factor, measure, rng, *, allowed=None, excluded=()):
    """Draw a seed by physical measure and expand its nearest-position neighborhood."""
    eligible = observation.valid[:, factor] & (observation.measure > 0)
    if allowed is not None:
        eligible &= np.asarray(allowed, bool)
    if len(excluded):
        eligible[np.asarray(excluded, int)] = False
    sites = np.flatnonzero(eligible)
    if len(sites) == 0 or observation.measure[sites].sum() + 1e-12 < measure:
        return ()
    weights = observation.measure[sites]
    center = int(rng.choice(sites, p=weights / weights.sum()))
    distance = np.square(observation.positions[sites] - observation.positions[center]).sum(1)
    order = np.lexsort((sites, distance))
    cumulative = np.cumsum(weights[order])
    end = min(len(order), int(np.searchsorted(cumulative, measure - 1e-12)) + 1)
    return tuple(map(int, np.sort(sites[order[:end]])))


def measured_row(observation, dimension, factor, first, *, second=(), scale=1.):
    """Construct a weighted mean or a signed difference of two physical means."""
    terms = []
    for sites, sign in ((first, 1.), (second, -1.)):
        if not len(sites):
            continue
        sites = tuple(map(int, sites))
        weights = observation.measure[list(sites)]
        if (len(set(sites)) != len(sites) or np.any(weights <= 0)
                or not observation.valid[list(sites), factor].all()):
            raise ValueError("Training supports must have measured factors and positive physical weights")
        total = fsum(weights)
        terms.extend(SpatialTerm(site, (factor,), sign * float(weight) / total, dimension=dimension)
                     for site, weight in zip(sites, weights, strict=True))
    if not terms:
        raise ValueError("Field requests require at least one supported physical term")
    return SpatialRow(tuple(terms), dimension, scale, 0., 0.)


def weighted_pattern(observation, sites, factor, scale, rng, *, kind=None, amplitude=None):
    """Return a continuous centered ramp, bump or coarse tile mode in physical units."""
    sites = tuple(map(int, sites))
    positions = observation.positions[list(sites)]
    weights = observation.measure[list(sites)].astype(float)
    if len(sites) < 2 or not observation.valid[list(sites), factor].all() or weights.sum() <= 0.:
        return None
    weights /= weights.sum()
    center = weights @ positions
    span = float(np.linalg.norm(np.ptp(positions, axis=0)))
    if span <= 1e-12:
        return None
    direction = rng.normal(size=positions.shape[1])
    direction /= np.linalg.norm(direction)
    kind = str(rng.choice(("ramp", "bump", "tiles"))) if kind is None else kind
    if kind == "ramp":
        variation = (positions - center) @ direction
    elif kind == "bump":
        center = positions[int(rng.choice(len(sites), p=weights))]
        width = rng.uniform(.15, .55) * span
        variation = np.exp(-.5 * np.square((positions - center) / width).sum(1))
    elif kind == "tiles":
        offset = (positions - center) @ direction
        cuts = np.quantile(offset, (.25, .5, .75))
        variation = rng.choice((-1., 1.), size=4)[np.searchsorted(cuts, offset, side="right")]
    else:
        raise ValueError(f"Unsupported field preference family {kind}")
    variation -= float(weights @ variation)
    rms = float(np.sqrt(weights @ np.square(variation)))
    if rms <= 1e-12:
        return None
    amplitude = float(rng.choice(PREFERENCE_AMPLITUDES)) if amplitude is None else amplitude
    return FieldPreference(sites, factor, variation * (amplitude * scale / rms), 1., scale)


def interval(row, band, sign, *, role="demand"):
    low, high = sorted((sign * band[0] * row.scale, sign * band[1] * row.scale))
    return replace(row, low=low, high=high, role=role)


def occupied_bands(normalized_values, *, bands=BANDS):
    """Map field changes to the common interval library without retaining exact values."""
    result = []
    for low, high in bands:
        for sign in (-1, 1):
            result.append(np.isfinite(normalized_values) & (sign * normalized_values >= low)
                          & (sign * normalized_values <= high))
    return np.column_stack(result)


def request_key(request):
    """Canonicalize the public request independently of the identities of compatible edits."""
    hard = request.hard
    rows = tuple((row.functional_key, row.scale, row.low, row.high, row.roles, row.role, row.low_closed, row.high_closed,
                  row.required_sites, row.required_factors) for row in hard.rows)
    preferences = tuple((pref.sites, pref.factor, tuple(pref.desired), tuple(pref.importance), pref.scale,
                         pref.projection, pref.specified_mean) for pref in request.preferences)
    return rows, hard.required_sites, hard.required_factors, hard.impossible, preferences
