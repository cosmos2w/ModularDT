"""Sparse physical functionals, endpoint masks and interval conjunctions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from math import fsum, isclose, isfinite

import numpy as np


@dataclass(frozen=True, slots=True)
class SpatialTerm:
    """One identity factor or one first-factor times shifted second-factor atom."""

    site: int
    factors: tuple[int, ...]
    weight: float
    reference: float = 0.0
    dimension: str = ""
    preference: tuple[float, ...] | None = None

    @property
    def atom(self):
        return self.site, self.factors, self.reference


@dataclass(frozen=True, slots=True)
class SpatialRow:
    terms: tuple[SpatialTerm, ...]
    dimension: str
    scale: float
    low: float | None
    high: float | None
    role: str = "demand"
    low_closed: bool = True
    high_closed: bool = True
    required_sites: tuple[int, ...] = ()
    mode: str = "relative"
    hint_strength: float = 0.0
    required_factors: tuple[tuple[int, int], ...] = ()
    roles: tuple[str, ...] = ()
    physical_multiplier: float = field(default=1.0, compare=False, repr=False)

    @property
    def functional_key(self):
        return (self.mode, self.dimension,
                tuple((term.atom, round(term.weight, 14)) for term in self.terms))


@dataclass(frozen=True, slots=True)
class SpatialCondition:
    rows: tuple[SpatialRow, ...]
    required_sites: tuple[int, ...] = ()
    impossible: bool = False
    required_factors: tuple[tuple[int, int], ...] = ()


def _closed_bound(value, closed):
    if value is None:
        return None, False
    if not isfinite(value):
        raise ValueError("An unbounded interval end must be None")
    return float(value), bool(closed)


def _empty(row):
    return (row.low is not None and row.high is not None
            and (row.low > row.high or row.low == row.high and not (row.low_closed and row.high_closed)))


def interval_contains(values, row):
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(values)
    if row.low is not None:
        valid &= values >= row.low if row.low_closed else values > row.low
    if row.high is not None:
        valid &= values <= row.high if row.high_closed else values < row.high
    return valid


def canonical_row(row):
    """Coalesce identical atoms and put weight, scale and bounds in the same signed basis."""
    if (not row.dimension or not isfinite(row.scale) or row.scale <= 0
            or row.role not in {"demand", "guard"} or row.mode not in {"relative", "absolute"}
            or not isfinite(row.hint_strength) or row.hint_strength < 0):
        raise ValueError("Invalid physical dimension, scale, row role, mode or hint strength")
    low, low_closed = _closed_bound(row.low, row.low_closed)
    high, high_closed = _closed_bound(row.high, row.high_closed)
    if low is None and high is None:
        raise ValueError("Every physical row requires at least one bound")
    roles = set(row.roles) | {row.role}
    if not roles <= {"demand", "guard"}:
        raise ValueError("Unsupported row role")
    required_sites = set(row.required_sites)
    required_factors = set(row.required_factors)
    weights = defaultdict(list)
    preferences = defaultdict(set)
    for term in row.terms:
        if (term.site < 0 or len(term.factors) not in (1, 2) or min(term.factors) < 0
                or not isfinite(term.weight) or not isfinite(term.reference)
                or len(term.factors) == 1 and term.reference != 0):
            raise ValueError("Unsupported or invalid physical atom")
        if term.dimension and term.dimension != row.dimension:
            raise ValueError("Incompatible physical units in the same row")
        if term.preference is not None:
            if len(term.preference) != len(term.factors) or not all(map(isfinite, term.preference)):
                raise ValueError("A preference must supply one finite physical change per factor")
            preferences[term.atom].add(term.preference)
        required_sites.add(term.site)
        required_factors.update((term.site, factor) for factor in term.factors)
        weights[term.atom].append(term.weight)
    joined = [(atom, fsum(weights[atom])) for atom in sorted(weights)]
    joined = [(atom, weight) for atom, weight in joined if weight != 0]
    norm = fsum(abs(weight) for _, weight in joined) or 1.0
    if isclose(norm, 1.0, rel_tol=1e-14, abs_tol=0.0):
        norm = 1.0
    sign = -1.0 if joined and joined[0][1] < 0 else 1.0
    if sign < 0:
        low, high = (None if high is None else -high), (None if low is None else -low)
        low_closed, high_closed = high_closed, low_closed
    terms = tuple(SpatialTerm(site, factors, sign * weight / norm, reference, row.dimension,
                              next(iter(preferences[atom])) if len(preferences[atom]) == 1 else None)
                  for atom, weight in joined for site, factors, reference in (atom,))
    required_sites.update(site for site, _ in required_factors)
    if any(site < 0 for site in required_sites) or any(factor < 0 for _, factor in required_factors):
        raise ValueError("Required support must use nonnegative native indices")
    return replace(row, terms=terms, scale=row.scale / norm, low=None if low is None else low / norm,
                   high=None if high is None else high / norm, low_closed=low_closed, high_closed=high_closed,
                   required_sites=tuple(sorted(required_sites)), required_factors=tuple(sorted(required_factors)),
                   role="guard" if "guard" in roles else "demand", roles=tuple(sorted(roles)),
                   physical_multiplier=row.physical_multiplier * sign * norm)


def _intersection(first, second):
    low, low_closed = first.low, first.low_closed
    if second.low is not None:
        if low is None or second.low > low:
            low, low_closed = second.low, second.low_closed
        elif second.low == low:
            low_closed &= second.low_closed
    high, high_closed = first.high, first.high_closed
    if second.high is not None:
        if high is None or second.high < high:
            high, high_closed = second.high, second.high_closed
        elif second.high == high:
            high_closed &= second.high_closed
    roles = tuple(sorted(set(first.roles) | set(second.roles)))
    terms = tuple(replace(a, preference=a.preference if a.preference == b.preference else None)
                  for a, b in zip(first.terms, second.terms, strict=True))
    return replace(first, low=low, high=high, low_closed=low_closed, high_closed=high_closed, terms=terms,
                   scale=min(first.scale, second.scale), role="guard" if "guard" in roles else "demand", roles=roles,
                   hint_strength=min(first.hint_strength, second.hint_strength),
                   required_sites=tuple(sorted(set(first.required_sites) | set(second.required_sites))),
                   required_factors=tuple(sorted(set(first.required_factors) | set(second.required_factors))))


def compile_rows(rows, required_sites=()):
    """Canonicalize a conjunction without losing physical requirements on canceled atoms."""
    by_function = {}
    for raw in rows:
        row = canonical_row(raw)
        key = row.functional_key
        by_function[key] = _intersection(by_function[key], row) if key in by_function else row
    if not by_function:
        raise ValueError("A spatial condition requires at least one physical row")
    ordered = tuple(by_function[key] for key in sorted(by_function))
    sites = tuple(sorted(set(required_sites).union(*(set(row.required_sites) for row in ordered))))
    if any(site < 0 for site in sites):
        raise ValueError("Required clearance must use nonnegative native indices")
    factors = tuple(sorted(set().union(*(set(row.required_factors) for row in ordered))))
    impossible = any(_empty(row) or not row.terms and not interval_contains(0.0, row) for row in ordered)
    return SpatialCondition(ordered, sites, bool(impossible), factors)


def _support_valid(fields, valid, sites, required_factors):
    observed = np.ones(fields.shape[:-2], dtype=bool)
    if sites:
        observed &= valid[..., sites, :].any(axis=-1).all(axis=-1)
    if required_factors:
        site, factor = zip(*required_factors, strict=True)
        observed &= (valid[..., site, factor] & np.isfinite(fields[..., site, factor])).all(axis=-1)
    return observed


def _values(row, fields, valid):
    result = np.zeros(fields.shape[:-2], dtype=np.float64)
    good = _support_valid(fields, valid, row.required_sites, row.required_factors)
    for arity in (1, 2):
        terms = tuple(term for term in row.terms if len(term.factors) == arity)
        if not terms:
            continue
        sites = [term.site for term in terms]
        factors = [term.factors[0] for term in terms]
        first = fields[..., sites, factors]
        first_valid = valid[..., sites, factors] & np.isfinite(first)
        good &= first_valid.all(axis=-1)
        values = np.where(first_valid, first, 0)
        if arity == 2:
            factors = [term.factors[1] for term in terms]
            second = fields[..., sites, factors]
            second_valid = valid[..., sites, factors] & np.isfinite(second)
            good &= second_valid.all(axis=-1)
            values = values * (np.where(second_valid, second, 0) - [term.reference for term in terms])
        result += np.sum(values * [term.weight for term in terms], axis=-1, dtype=np.float64)
    return np.where(good, result, np.nan)


def row_levels(row, fields, valid=None):
    """Evaluate exact physical levels in FP64. Unavailable factors yield NaN."""
    fields = np.asarray(fields, dtype=np.float64)
    valid = np.isfinite(fields) if valid is None else np.asarray(valid, dtype=bool)
    if fields.ndim < 2 or valid.shape != fields.shape:
        raise ValueError("Expected matching native site and factor axes in field and validity arrays")
    return _values(row, fields, valid)


def condition_values(condition, fields, valid=None, *, initial=None, initial_valid=None):
    """Return each row in its declared comparison mode, with common endpoint clearance."""
    fields = np.asarray(fields, dtype=np.float64)
    valid = np.isfinite(fields) if valid is None else np.asarray(valid, dtype=bool)
    if initial is None and any(row.mode == "relative" for row in condition.rows):
        raise ValueError("An initial field is required to score relative rows")
    good = _support_valid(fields, valid, condition.required_sites, condition.required_factors)
    if initial is not None:
        initial = np.asarray(initial, dtype=np.float64)
        initial_valid = np.isfinite(initial) if initial_valid is None else np.asarray(initial_valid, dtype=bool)
        good = good & _support_valid(initial, initial_valid, condition.required_sites, condition.required_factors)
    levels = []
    for row in condition.rows:
        value = row_levels(row, fields, valid)
        if row.mode == "relative":
            value = value - row_levels(row, initial, initial_valid)
        levels.append(value)
    return np.where(good[..., None], np.stack(levels, axis=-1), np.nan)


def passes(condition, values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1] != len(condition.rows):
        raise ValueError("Expected one change or level per physical row")
    success = np.full(values.shape[:-1], not condition.impossible, dtype=bool)
    for idx, row in enumerate(condition.rows):
        success &= interval_contains(values[..., idx], row)
    return success


def coefficients(row):
    """Expand shifted products onto a shared, unshifted polynomial basis."""
    weights = defaultdict(list)
    for term in row.terms:
        weights[term.site, tuple(sorted(term.factors))].append(term.weight)
        if len(term.factors) == 2 and term.reference:
            weights[term.site, (term.factors[0],)].append(-term.weight * term.reference)
    return {key: weight for key, items in weights.items() if (weight := fsum(items)) != 0}


def coefficient_audit(rows, targets=()):
    """Report coefficient rank and which physical rows are in the supplied span."""
    rows, targets = tuple(map(coefficients, rows)), tuple(map(coefficients, targets))
    basis = sorted(set().union(*rows, *targets))
    if not basis or not rows:
        return 0, tuple(not target for target in targets)
    matrix = np.array([[row.get(key, 0.0) for row in rows] for key in basis], dtype=np.float64)
    reference = np.array([[row.get(key, 0.0) for row in targets] for key in basis], dtype=np.float64)
    magnitudes = np.linalg.norm(matrix, axis=0)
    matrix /= np.where(magnitudes > 0, magnitudes, 1.0)
    solution, _, rank, _ = np.linalg.lstsq(matrix, reference, rcond=1e-12)
    errors = np.linalg.norm(matrix @ solution - reference, axis=0)
    return int(rank), tuple(bool(error <= 1e-11 * magnitude) for error, magnitude in
                            zip(errors, np.linalg.norm(reference, axis=0), strict=True))
