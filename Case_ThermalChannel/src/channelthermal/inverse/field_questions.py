"""Bind the shared field-question library to permitted Thermal native supports."""

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import islice

import numpy as np

from honf_inverse_core.assembly.field_encoding import FieldRequest
from honf_inverse_core.assembly.field_questions import BANDS, interval, measured_row, request_key, weighted_neighborhood, weighted_pattern
from honf_inverse_core.assembly.spatial_conditions import canonical_row, coefficient_audit, coefficients

from . import multiregion_operations as native
from .spatial_bank import family_scale
from .spatial_conditions import AREA, FACTOR_MASK, XY, cell_rectangle, compile_condition, fitting_allowed, legacy_functional
from .spatial_templates import TRAIN_SIZES, WITHHELD_SIZES, _origins, rectangle_reservations


FIELDS = ((0, "velocity"), (4, "temperature"))
OUTLET = frozenset(map(int, native.CELLS[native.OUTLET].ravel()))
SECTION = tuple(map(int, native.CELLS[native.SECTION]))
OUTLET_MOMENT = canonical_row(replace(legacy_functional("flow"), terms=tuple(
    replace(term, weight=term.weight * XY[term.site, 1]) for term in legacy_functional("flow").terms)))
_LEGACY_OUTLET = tuple(map(lambda name: coefficients(canonical_row(legacy_functional(name))), (
    "flow", "velocity_mean", "lower_velocity", "upper_velocity", "transport", "split", "lower_transport", "upper_transport",
)))


@lru_cache(maxsize=1)
def _supports():
    reserved, _ = rectangle_reservations()
    historical = {size: tuple(cell_rectangle(*origin) for origin in
                              ((x, y, *size) for x, y in _origins(*size)) if origin not in reserved)
                  for size in TRAIN_SIZES}
    withheld = {frozenset(cell_rectangle(*origin)) for origin in reserved}
    withheld.update(frozenset(cell_rectangle(x, y, *size)) for size in WITHHELD_SIZES for x, y in _origins(*size))
    return historical, withheld


@lru_cache(maxsize=1)
def _reserved_squares():
    return tuple(frozenset(cell_rectangle(*box)) for box in rectangle_reservations()[0] if box[2:] == (8, 8))


def covers_held_redistribution(request):
    """Exclude even a re-basing of all three 8-by-8 regional measurements.

    Recovering the joint operator requires each of 192 temperature coordinates.
    Conservatively exclude their entire footprint regardless of row rank or units.
    """
    sites = {term.site for row in request.hard.rows for term in row.terms if 4 in term.factors}
    for preference in request.preferences:
        if preference.factor == 4:
            sites.update(preference.sites)
    if len(sites) < 192:
        return False
    covered = [square for square in _reserved_squares() if square <= sites]
    for i, first in enumerate(covered):
        for j in range(i + 1, len(covered)):
            second = covered[j]
            if first.isdisjoint(second) and any((first | second).isdisjoint(last) for last in covered[j + 1:]):
                return True
    return False


def thermal_training_allowed(request):
    """Preserve historical restrictions and exclude direct equivalents of new outer terms."""
    hard = request.hard
    if not fitting_allowed(hard) or covers_held_redistribution(request):
        return False
    active = set()
    for row in hard.rows:
        if row.role == "demand":
            active.update(factor for term in row.terms for factor in term.factors)
        keys = coefficients(row)
        if any(site in OUTLET and 0 in factors for site, factors in keys) and keys not in _LEGACY_OUTLET:
            return False
        # Native signed terms can refer to two disjoint regions. Check either region's complete footprint.
        for sign in (-1, 1):
            sites = frozenset(term.site for term in row.terms if sign * term.weight > 0)
            if sites in _supports()[1]:
                return False
    if {0, 2, 4} <= active:
        return False
    for pref in request.preferences:
        if OUTLET.intersection(pref.sites) or frozenset(pref.sites) in _supports()[1]:
            return False
    # Only legacy rows can mention outlet velocity, and no eligible soft group covers the outlet.
    # Includes product decompositions through the shared expansion of physical coefficients.
    keys = set().union(*(coefficients(row) for row in hard.rows))
    if set(coefficients(OUTLET_MOMENT)) <= keys and coefficient_audit(hard.rows, (OUTLET_MOMENT,))[1][0]:
        return False
    return True


@dataclass(frozen=True, slots=True)
class ThermalQuestionTemplate:
    hard: object
    preference: object
    law: str
    key: int
    stratum: str
    preservation: bool


def _draw_support(observation, factor, size, rng, *, general, exclude=()):
    historical, withheld = _supports()
    exclusions = np.asarray(exclude, int)
    if general:
        permit = FACTOR_MASK[:, factor].copy()
        permit[list(OUTLET)] = False
        for _ in range(6):
            sites = weighted_neighborhood(observation, factor, size[0] * size[1] * AREA, rng,
                                          allowed=permit, excluded=exclusions)
            if sites and frozenset(sites) not in withheld:
                return sites
    else:
        options = historical[size]
        for index in rng.permutation(len(options)):
            sites = options[index]
            if observation.valid[list(sites), factor].all() and not np.isin(sites, exclusions).any():
                return sites
    return ()


def _legacy_row(scales, name, *, guard=False):
    scale = scales["operations"][name]
    row = replace(legacy_functional(name), scale=scale)
    return replace(row, role="guard", low=-.5 * scale, high=.5 * scale) if guard else row


def _template(observation, scales, rng, key, general):
    law = "fixed" if key % 3 == 2 else "bounded"
    category = key % 16
    if category == 12:
        name = "pressure_drop"
    elif category == 13:
        name = str(rng.choice(("transport", "split", "lower_transport", "upper_transport")))
    else:
        name = None
    preference = None
    preservation = category in (0, 15)
    if name is not None:
        rows = [_legacy_row(scales, name)]
    else:
        factor, dimension = FIELDS[int(rng.integers(len(FIELDS)))]
        size = TRAIN_SIZES[int(rng.integers(len(TRAIN_SIZES)))]
        primary = _draw_support(observation, factor, size, rng, general=general)
        if not primary:
            return None
        scale = family_scale(scales, dimension, *size)
        if category in (3, 4, 5):
            other = _draw_support(observation, factor, size, rng, general=general, exclude=primary)
            if not other:
                return None
            difference = family_scale(scales, dimension, *size, measure="difference")
            rows = [measured_row(observation, dimension, factor, primary, second=other, scale=difference)]
        else:
            rows = [measured_row(observation, dimension, factor, primary, scale=scale)]
        if category in (7, 8, 9, 10, 11):
            other_factor, other_dimension = FIELDS[1 if factor == 0 else 0]
            other = _draw_support(observation, other_factor, size, rng, general=general, exclude=primary)
            if not other:
                return None
            rows.append(measured_row(observation, other_dimension, other_factor, other,
                                     scale=family_scale(scales, other_dimension, *size)))
        if not preservation and rng.random() < 2. / 3.:
            preference = weighted_pattern(observation, primary, factor, scale, rng)
    if category in (2, 5, 9, 10, 11, 14):
        rows.append(_legacy_row(scales, "flow", guard=True))
    hard = compile_condition(rows, fitting=True)
    request = FieldRequest(hard, (preference,) if preference is not None else ())
    if not thermal_training_allowed(request):
        return None
    return ThermalQuestionTemplate(hard, preference, law, key,
                                   "mixed_or_guarded" if len(hard.rows) > 1 else "independent", preservation)


def thermal_question_templates(observation, scales, key):
    """Build 128 historical and 128 weighted-neighborhood support templates from the parent only."""
    rng = np.random.default_rng(key)
    result = []
    for general in (False, True):
        seen = set()
        attempts = 0
        while len(seen) < 128 and attempts < 768:
            ordinal = attempts * 2 + int(general)
            attempts += 1
            template = _template(observation, scales, rng, ordinal // 2, general)
            if template is None:
                continue
            signature = (tuple(row.functional_key for row in template.hard.rows), template.law, template.preservation)
            if signature in seen:
                continue
            seen.add(signature)
            result.append(replace(template, key=ordinal))
    return tuple(result)


def thermal_field_question_table(observation, scales, ordinal, seed, measured, common_weak, eligibility):
    """Canonicalize independent and occupied requests once, using the common weak first 16 slots."""
    templates = thermal_question_templates(observation, scales, (seed, ordinal, 73))
    requests, laws, by_key = [], [], {}
    strata = {name: set() for name in ("independent", "occupied", "preference", "mixed_or_guarded")}
    pairs = {"hard_reversal": [], "preference": []}
    base_indices = {}
    occupied_choices = []

    def register(question, law, stratum):
        signature = (law, request_key(question))
        index = by_key.get(signature)
        if index is None:
            index = len(requests)
            by_key[signature] = index
            requests.append(question)
            laws.append(law)
        strata[stratum].add(index)
        return index

    for template in templates:
        rng = np.random.default_rng([seed, ordinal, 1, template.key])
        directions = rng.choice((-1, 1), size=len(template.hard.rows))
        band_index = int(rng.integers(len(BANDS)))

        def make(band, sign):
            rows = []
            for row, direction in zip(template.hard.rows, directions, strict=True):
                if row.role == "guard":
                    rows.append(row)
                elif template.preservation:
                    rows.append(replace(row, low=-.25 * row.scale, high=.25 * row.scale))
                else:
                    rows.append(interval(row, band, int(direction) * sign))
            return FieldRequest(replace(template.hard, rows=tuple(rows)))

        for sign in (1, -1) if not template.preservation else (1,):
            question = make(BANDS[band_index], sign)
            index = register(question, template.law, template.stratum)
            if sign == 1:
                first = index
            elif first != index:
                pairs["hard_reversal"].append((first, index))
        if template.preference is not None:
            question = requests[first]
            positive = register(replace(question, preferences=(template.preference,)), template.law, "preference")
            negative = register(replace(question, preferences=(replace(template.preference, desired=-template.preference.desired),)),
                                template.law, "preference")
            base_indices[positive] = base_indices[negative] = first
            pairs["preference"].append((positive, negative))
        if not template.preservation:
            for option in rng.permutation(len(BANDS)):
                if option == band_index:
                    continue
                for sign in (1, -1):
                    occupied_choices.append((make(BANDS[option], sign), template.law))
    rng = np.random.default_rng([seed, ordinal, 102])
    qualified = []
    for idx in rng.permutation(len(occupied_choices)):
        question, law = occupied_choices[idx]
        measured_ok, weak_ok = eligibility[law]
        if len(measured.join(question, eligible=measured_ok).indices) or len(common_weak.join(question, eligible=weak_ok).indices):
            qualified.append((question, law))
            if len(qualified) >= 256:
                break
    for question, law in qualified:
        register(question, law, "occupied")
    return tuple(requests), tuple(laws), strata, pairs, base_indices, len(templates), len(qualified)
