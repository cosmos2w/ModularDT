"""Physical request lattice, masked interval checks, and frozen-reader reliability."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import condition_values

from .joint_bank_teacher import owner, window_levels
from .spatial_bank import _condition_support, _row_band, family_scale
from .spatial_conditions import SpatialCondition, compile_condition, fitting_allowed, legacy_functional, linear_row
from .spatial_response_pairs import _window_pool
from .spatial_templates import BANDS


FAMILIES = (
    "moving_temperature", "moving_temperature_flow", "moving_temperature_protected_flow",
    "opposed_temperature", "opposed_temperature_flow", "opposed_mixed", "opposed_mixed_flow",
    "opposed_mixed_pressure", "signed_temperature", "signed_velocity", "single_temperature", "single_velocity",
)
JUNCTIONS = frozenset((2, 3, 4, 5, 6, 7))
MARGIN_NAMES = ("temperature", "velocity", "flow", "pressure_drop", "temperature_difference", "velocity_difference")


def _recipe(family, band, request):
    low, high = BANDS[band]
    up, down = (low, high), (-high, -low)
    primary, other = (up, down) if request == 0 else (down, up)
    if family < 3:
        rows = [(request, up, "demand")]
        if family == 2:
            rows.append((1 - request, (-0.25, 0.25), "guard"))
    elif family < 8:
        rows = [(0, primary, "demand"), (1 if family <= 4 else 3, other, "demand")]
    else:
        rows = [((4, 5, 0, 3)[family - 8], primary, "demand")]
    if family in (1, 2, 4, 6, 7):
        rows.append((7 if family == 7 else 6, (-0.5, 0.5), "guard"))
    return rows


def lattice_bounds(family, band, request):
    recipe = _recipe(family, band, request)
    return tuple(row[0] for row in recipe), np.asarray([row[1] for row in recipe], dtype=np.float64)


@lru_cache(maxsize=16384)
def _templates(pair):
    windows, a, b, _ = _window_pool()
    first, second = tuple(windows[a[pair]]), tuple(windows[b[pair]])
    rows = (linear_row(first, 4), linear_row(second, 4), linear_row(first, 0), linear_row(second, 0),
            linear_row(first, 4, opposing=second), linear_row(first, 0, opposing=second),
            legacy_functional("flow"), legacy_functional("pressure_drop"))
    return rows, (*first, *second)


@lru_cache(maxsize=16384)
def _functional(pair, column):
    """Reuse an immutable canonical row across band widths, signs and sources."""
    templates, _ = _templates(pair)
    return compile_condition([templates[column]], fitting=True).rows[0]


@lru_cache(maxsize=32768)
def _skeleton(pair, columns):
    _, both = _templates(pair)
    rows = [_functional(pair, column) for column in columns]
    sites, factors = _condition_support(tuple((r.required_sites, r.required_factors) for r in rows), both)
    order = sorted(range(len(rows)), key=lambda i: rows[i].functional_key)
    frame = SpatialCondition(tuple(rows[i] for i in order), sites, False, factors)
    if not fitting_allowed(frame):
        raise ValueError("Held-out composition in training lattice")
    return frame, order


def lattice_condition(scales, family, pair, band, request):
    temperature = family_scale(scales, "temperature", 8, 8)
    velocity = family_scale(scales, "velocity", 8, 8)
    units = (temperature, temperature, velocity, velocity, temperature, velocity,
             scales["operations"]["flow"], scales["operations"]["pressure_drop"])
    recipe = _recipe(family, band, request)
    frame, order = _skeleton(pair, tuple(record[0] for record in recipe))
    rows = []
    for template, index in zip(frame.rows, order, strict=True):
        column, (lo, hi), kind = recipe[index]
        scale = units[column]
        rows.append(_row_band(template, scale, lo * scale, hi * scale, kind))
    return replace(frame, rows=tuple(rows))


def lattice_values(levels, pairs):
    """Reduce to the two window means for each factor, contrasts and section guards."""
    windows, a, b, _ = _window_pool()
    size = len(windows)
    left, right = a[pairs], b[pairs]
    first, second = levels[..., left], levels[..., right]
    u_first, u_second = levels[..., size + left], levels[..., size + right]
    q = np.broadcast_to(levels[..., -2:-1], first.shape)
    p = np.broadcast_to(levels[..., -1:], first.shape)
    return np.stack((first, second, u_first, u_second, first - second, u_first - u_second, q, p), axis=-1)


def interval_outcomes(changes, radii, bounds, closed=True):
    """Return feasibility and worst/best possible maximum scaled violation.

    Infinity represents an absent band bound. A missing quantity or uncertainty
    invalidates the conjunction, while a finite zero is an ordinary prediction.
    """
    changes = np.asarray(changes, dtype=np.float64)
    radii = np.broadcast_to(np.asarray(radii, dtype=np.float64), changes.shape)
    lower, upper = changes - radii, changes + radii
    low, high = np.moveaxis(np.asarray(bounds, dtype=np.float64), -1, 0)
    closed_low, closed_high = np.moveaxis(np.broadcast_to(closed, np.shape(bounds)), -1, 0)
    valid = (np.isfinite(changes) & np.isfinite(radii) & (radii >= 0)).all(axis=-1)
    inside_low = (lower > low) | ((lower == low) & closed_low)
    inside_high = (upper < high) | ((upper == high) & closed_high)
    compatible = valid & (inside_low & inside_high).all(axis=-1)
    best = np.maximum(np.maximum(low - upper, lower - high), 0).max(axis=-1)
    worst = np.maximum(np.maximum(low - lower, upper - high), 0).max(axis=-1)
    return compatible, np.where(valid, best, np.nan), np.where(valid, worst, np.nan)


def qualified_order(lower, upper, hold, first, second):
    """Order two proposed actions using both opposing requests and the fixed 0.25 gap."""
    return ((upper[0, first] + 0.25 <= lower[0, second]) & (upper[0, first] < hold[0])
            & (upper[1, second] + 0.25 <= lower[1, first]) & (upper[1, second] < hold[1]))


def _window_quantities(scales, fields, masks):
    return window_levels(fields, masks, scales)


def monitor_errors(sources, begin, end, physical, physical_mask, frozen, frozen_mask, scales):
    """Reproduce the 35-source held-geometry pilot and collect same-quantity error observations."""
    monitor = np.flatnonzero([row["monitor"] for row in sources])
    transitions = np.flatnonzero((begin != end) & np.isin(begin, monitor))
    if len(monitor) != 35 or len(transitions) != 108:
        raise ValueError("The frozen teacher pilot requires the exact 35-source, 108-edge monitor")
    start, child = begin[transitions], end[transitions]
    owners = [owner(source) for source in sources]
    edge_owners = [{owners[a], owners[b]} for a, b in zip(start, child, strict=True)]
    common = physical_mask & frozen_mask
    values = [_window_quantities(scales, fields, common) for fields in (physical, frozen)]
    measured, predicted = (item[child] - item[start] for item in values)
    windows, a, b, _ = _window_pool()
    count = len(windows)
    entries = {
        "temperature": (measured[:, :count], predicted[:, :count]),
        "velocity": (measured[:, count:2 * count], predicted[:, count:2 * count]),
        "flow": (measured[:, -2:-1], predicted[:, -2:-1]),
        "pressure_drop": (measured[:, -1:], predicted[:, -1:]),
        "temperature_difference": (measured[:, a] - measured[:, b], predicted[:, a] - predicted[:, b]),
        "velocity_difference": (measured[:, count + a] - measured[:, count + b],
                                predicted[:, count + a] - predicted[:, count + b]),
    }
    errors = {name: np.abs(honf - actual) for name, (actual, honf) in entries.items()}
    window_reports = {}
    for name in MARGIN_NAMES[:4]:
        actual, honf = entries[name]
        error = errors[name]
        radius = np.asarray([float(np.nanquantile(error[[not key.intersection(other) for other in edge_owners]], .90))
                             for key in edge_owners])[:, None]
        guard = name in ("flow", "pressure_drop")
        bounds = (-.5, .5) if guard else (.5, 1.5)
        oriented_honf = honf if guard else np.abs(honf)
        oriented_actual = actual if guard else np.sign(honf) * actual
        finite = np.isfinite(error)
        measured_pass = finite & (oriented_actual >= bounds[0]) & (oriented_actual <= bounds[1])
        passed = {}
        for label, multiplier in (("nominal", 0.), ("guarded", 1.), ("radius_1_5", 1.5)):
            retained = finite & (oriented_honf - multiplier * radius >= bounds[0])
            retained &= oriented_honf + multiplier * radius <= bounds[1]
            passed[label] = {"retained": int(retained.sum()), "physical_matches": int((retained & measured_pass).sum())}
        sign = np.sign(honf) * np.sign(actual) > 0
        confident = finite & (np.abs(honf) > radius)
        window_reports[name] = {"valid_changes": int(finite.sum()), "median_abs_error": float(np.nanmedian(error)),
                                "q90_abs_error": float(np.nanquantile(error, .90)), **passed,
                                "retained_signs": int(confident.sum()), "correct_retained_signs": int((confident & sign).sum())}
    report = dict(monitor_sources=len(monitor), monitor_source_cases=[sources[i]["capture_id"] for i in monitor],
                  monitor_source_geometries=len({owners[i] for i in monitor}), measured_directed_changes=len(start),
                  source_indices=start.tolist(), child_indices=child.tolist(), windows=window_reports)
    return report, (tuple(owners[index] for index in start), tuple(edge_owners), errors)


def source_radii(sources, observations):
    """Get 90th-percentile radii excluding any monitor edge touching the anchor geometry."""
    start, edge_owners, errors = observations
    radii = np.full((len(sources), len(MARGIN_NAMES)), np.nan, dtype=np.float64)
    evidence = np.zeros(radii.shape, dtype=np.int64)
    for index, source in enumerate(sources):
        geometry = owner(source)
        exclude = np.array([geometry not in pair for pair in edge_owners])
        for column, key in enumerate(MARGIN_NAMES):
            values = errors[key]
            participating = {start[row] for row in np.flatnonzero(exclude & np.isfinite(values).any(axis=1))}
            evidence[index, column] = len(participating)
            if len(participating) >= 12:
                radii[index, column] = np.nanquantile(values[exclude], 0.90)
    return radii, evidence


def lattice_radii(radius):
    """Map the six supported error quantities onto the eight physical lattice rows."""
    return np.asarray(radius)[..., [0, 0, 1, 1, 4, 5, 2, 3]]


def audit_intervals(condition, teacher_start, teacher_child, physical_start, physical_child, radii):
    """Compare public and independent endpoint fields on common row support.

    Each observation is a (native fields, factor validity) pair. Radii use the
    row's scaled physical units. The caller keeps these labels out of fitting.
    """
    common_start = np.asarray(teacher_start[1]) & np.asarray(physical_start[1])
    common_child = np.asarray(teacher_child[1]) & np.asarray(physical_child[1])
    teacher = condition_values(condition, teacher_child[0], common_child,
                               initial=teacher_start[0], initial_valid=common_start)
    physical = condition_values(condition, physical_child[0], common_child,
                                initial=physical_start[0], initial_valid=common_start)
    scales = np.asarray([row.scale for row in condition.rows])
    bounds = np.asarray([(-np.inf if row.low is None else row.low, np.inf if row.high is None else row.high)
                         for row in condition.rows]) / scales[:, None]
    closed = [(row.low_closed, row.high_closed) for row in condition.rows]
    teacher, physical = teacher / scales, physical / scales
    actual, _, _ = interval_outcomes(physical, 0, bounds, closed)
    nominal, _, _ = interval_outcomes(teacher, 0, bounds, closed)
    kept, lower, upper = interval_outcomes(teacher, radii, bounds, closed)
    stress, _, _ = interval_outcomes(teacher, 1.5 * np.asarray(radii), bounds, closed)
    return dict(teacher_change=teacher, physical_change=physical, signed_error=teacher - physical,
                known=np.isfinite(teacher) & np.isfinite(physical) & np.isfinite(radii), actual=bool(actual),
                nominal=bool(nominal), guarded=bool(kept), guarded_1_5=bool(stress),
                lower_violation=float(lower), upper_violation=float(upper))
