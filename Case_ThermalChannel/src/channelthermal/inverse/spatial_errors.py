"""Empirical damping scales fitted solely on the admitted physical TRAIN comparisons."""

from collections import defaultdict

import numpy as np

from .spatial_conditions import legacy_functional, row_levels
from .spatial_templates import TRAIN_SIZES, rectangle_reservations


def _summary(errors, begin, end):
    """Each archived source supplies one median regardless of outgoing degree."""
    by_owner = defaultdict(list)
    for a, b in zip(begin, end, strict=True):
        if a != b:
            by_owner[a].append(np.abs(errors[b] - errors[a]))

    def quantile(items):
        samples = [np.median(x[np.isfinite(x)]) for x in items if np.isfinite(x).any()]
        return dict(sources=len(samples), value=max(1.e-8, float(np.quantile(samples, .9))) if samples else None)
    return dict(level=quantile(errors), paired=quantile([np.asarray(x) for x in by_owner.values()]))


def fit_errors(fields, valid, observed, observed_valid, begin, end):
    """Use only permitted patches and named ingredients, never assessment outcomes."""
    mask = valid & observed_valid
    result = {}
    for op in ("pressure_drop", "flow", "transport", "upper_transport", "lower_transport"):
        row = legacy_functional(op)
        e = row_levels(row, observed, mask) - row_levels(row, fields, mask)
        result[op] = _summary(e[:, None], begin, end)
    reserved = rectangle_reservations()[0]
    for factor in (0, 1, 2, 4):
        delta = np.where(mask[..., factor], observed[..., factor] - fields[..., factor], np.nan)
        result[str(factor)] = _summary(delta, begin, end)
        if factor not in (0, 4):
            continue
        for w, h in TRAIN_SIZES:
            patches = []
            for y in range(8, 57 - h, 6):
                for x in range(16, 113 - w, 8):
                    if (x, y, w, h) not in reserved:
                        patches.append(delta.reshape(-1, 64, 128)[:, y:y+h, x:x+w].mean((1, 2)))
            result[f"{factor}_{w*h}"] = _summary(np.stack(patches, 1), begin, end)
    return result


def error_vector(goal, table, scales):
    def paired(key):
        return table[key]["paired"]["value"]

    out = []
    for row in goal.physical.rows:
        if row.dimension == "pressure":
            value = paired("pressure_drop") / 2
        elif row.dimension == "velocity length":
            value = paired("flow") / 6
        elif row.dimension == "velocity temperature length":
            name = "upper_transport" if min(t.site for t in row.terms) >= 4096 else "lower_transport"
            value = paired(name) / 3
        else:
            factor = row.terms[0].factors[0]
            key = f"{factor}_{len(row.terms)}"
            value = paired(key) if key in table and table[key]["paired"]["sources"] >= 12 else paired(str(factor))
        out.append(value / row.scale)
    if goal.ratio_scale is not None:
        value = (paired("transport") + abs(scales["ratio_median"]) * paired("flow")) / goal.flow_floor
        out.extend((value / goal.ratio_scale, table["flow"]["level"]["value"] / scales["operations"]["flow"]))
    if goal.minimum_distance is not None:
        out.append(0.)
    return np.asarray(out)
