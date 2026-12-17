"""Offline comparisons of finite Thermal edits, with one inference unit per source."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .response_menu import _pass
from .transport_geometry import MEMBER_RANGE


def layout_distances(source, candidates):
    """Match by squared physical centre distance, carrying heat with each disk.

    The three columns are position RMS, power RMS and the historical maximum.
    Scaling before the assignment would change the matching problem.
    """
    source, candidates = np.asarray(source, float), np.asarray(candidates, float)
    if source.ndim != 2 or source.shape[1] != 3 or candidates.shape[1:] != source.shape:
        raise ValueError("Expected a source and an array of same-count layouts")
    if not np.isfinite(source).all() or not np.isfinite(candidates).all():
        raise ValueError("A layout contains nonfinite physical records")
    if not len(candidates):
        return np.empty((0, 3))
    delta = candidates[:, None, :, :2] - source[None, :, None, :2]
    costs = np.einsum("...d,...d->...", delta, delta)
    assignment = np.stack([linear_sum_assignment(cost)[1] for cost in costs])
    matched = candidates[np.arange(len(candidates))[:, None], assignment]
    errors = np.square((matched - source) / MEMBER_RANGE)
    position = np.sqrt(errors[..., :2].mean((1, 2)))
    power = np.sqrt(errors[..., 2].mean(1))
    return np.stack([position, power, np.maximum(position, power)], axis=1)


class LayoutLibrary:
    """Search one disk count, separately minimizing each metric and optionally matching Re."""

    def __init__(self, members, reynolds, keys):
        self.members = np.asarray(members, dtype=float)
        self.reynolds = np.asarray(reynolds, dtype=float)
        self.keys = list(keys)
        if self.members.ndim != 3 or len(self.keys) != len(self.members) or self.reynolds.shape != (len(self.keys),):
            raise ValueError("Library records, conditions and identifiers must align")
        self.sorted = np.sort(self.members, axis=1)

    def nearest(self, design, reynolds):
        # Sorting each coordinate separately optimizes over a superset of the
        # allowed assignments. Only exclude candidates worse for every metric.
        squares = np.square((self.sorted - np.sort(design, axis=0)) / MEMBER_RANGE)
        pos = np.sqrt(squares[:, :, :2].mean((1, 2)))
        power = np.sqrt(squares[:, :, 2].mean(1))
        bounds = np.stack([pos, power, np.maximum(pos, power)], axis=1)
        same = self.reynolds == reynolds
        subsets = [np.ones(len(same), bool), same]
        measured = np.full_like(bounds, np.inf)
        # Seed each search with a few small lower bounds. A reference excluded
        # by these bounds cannot improve the final, possibly tighter, minima.
        seed = set()
        for eligible in subsets:
            idx = np.flatnonzero(eligible)
            if len(idx):
                n = min(8, len(idx))
                seed.update(idx[np.argpartition(bounds[idx], n - 1, axis=0)[:n]].ravel())
        seed = sorted(seed)
        measured[seed] = layout_distances(design, self.members[seed])
        keep = np.zeros(len(same), bool)
        for eligible in subsets:
            if eligible.any():
                keep |= eligible & (bounds <= measured[eligible].min(0) + 1e-12).any(1)
        keep[seed] = False
        measured[keep] = layout_distances(design, self.members[keep])

        def result(eligible):
            if not eligible.any():
                return None
            indices = np.flatnonzero(eligible)
            winners = indices[measured[eligible].argmin(axis=0)]
            return {
                "eligible": len(indices),
                **{
                    metric: {"id": self.keys[k], "value": float(measured[k, j]), "re": float(self.reynolds[k])}
                    for j, (metric, k) in enumerate(zip(("position", "power", "legacy"), winners, strict=True))
                },
            }

        return {"same_count": result(subsets[0]), "same_reynolds": result(same)}


def interval_scores(terms, values, scales):
    """Signed nearest inward margin, worst normalized violation and exact native pass."""
    values = np.asarray(values, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(terms) or scales.shape != (len(terms),):
        raise ValueError("Expected one column and one scale per requested operation")
    if not np.isfinite(values).all() or not np.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Expected measured finite values and positive operation scales")
    bounds = [
        (term.value - term.tolerance, term.value + term.tolerance)
        if term.value is not None
        else (-np.inf if term.lower is None else term.lower, np.inf if term.upper is None else term.upper)
        for term in terms
    ]
    lo, hi = np.array(bounds).T
    margin = (np.minimum(values - lo, hi - values) / scales).min(1)
    return margin, np.maximum(0.0, -margin), _pass(values, terms)


def menu_choice(terms, measured, predicted, scales, motion, *, hold=0, chosen=None):
    """Compare supplied choices on identical support. Include hold and treat ties as sets."""
    margin, cost, passed = interval_scores(terms, measured, scales)
    predicted_margin, estimate, declared = interval_scores(terms, predicted, scales)
    if len(estimate) != len(cost) or len(motion) != len(cost):
        raise ValueError("Measured and predicted menus must have identical actions")
    effort = np.square(motion).reshape(len(cost), -1).sum(1)
    order = np.lexsort((np.arange(len(cost)), effort, estimate, ~declared))
    if chosen is None:
        chosen = int(order[0])
    # A zero miss at an open boundary can coexist with a legal pass.
    optimum = passed if passed.any() else (cost <= cost.min() + 1e-10)
    rank = int(np.flatnonzero(optimum[order])[0]) + 1
    progress = cost[hold] - cost.min()
    useful = bool(progress > 1e-10 or (not passed[hold] and passed.any()))
    return {
        "chosen": chosen,
        "best_set": np.flatnonzero(optimum).tolist(),
        "rank": rank,
        "top_one": bool(optimum[chosen]),
        "top_three": rank <= 3,
        "opportunity": float(progress),
        "useful": useful,
        "predicted_useful": bool(estimate[hold] - estimate.min() > 1e-10 or (not declared[hold] and declared.any())),
        "regret": float(cost[chosen] - cost.min()),
        "gain": float(cost[hold] - cost[chosen]),
        "attainable": bool(passed.any()),
        "predicted_attainable": bool(declared.any()),
        "hold_pass": bool(passed[hold]),
        "selected_pass": bool(passed[chosen]),
        "best_margin": float(margin.max()),
        "estimated_best_margin": float(predicted_margin.max()),
        "selected_margin": float(margin[chosen]),
        "selected_cost": float(cost[chosen]),
        "best_cost": float(cost.min()),
    }


def paired_effect(treatment, control, *, groups=None, seed=20261217, samples=2000):
    """Resample complete roots, keeping both seeds and all dependent outcomes together.

    In the sensitivity analysis, resample connected components and retain the
    root-weighted estimand, even when component sizes differ.
    """
    treatment, control = np.asarray(treatment, float), np.asarray(control, float)
    if treatment.shape != control.shape or not treatment.size:
        raise ValueError("Expected a complete matched panel with roots on the first axis")
    delta = (treatment - control).reshape(len(treatment), -1).mean(axis=1)
    if not np.isfinite(delta).all():
        raise ValueError("Missing pairs must be resolved or reported separately")
    if groups is None:
        groups = np.arange(len(delta))
    if len(groups) != len(delta):
        raise ValueError("Each root needs its group label")
    _, inverse, size = np.unique(groups, return_inverse=True, return_counts=True)
    total = np.bincount(inverse, weights=delta)
    keys = np.random.default_rng(seed).integers(0, len(total), (samples, len(total)))
    means = total[keys].sum(1) / size[keys].sum(1)
    return {
        "roots": len(delta),
        "groups": len(total),
        "higher": int((delta > 0).sum()),
        "lower": int((delta < 0).sum()),
        "equal": int((delta == 0).sum()),
        "mean_difference": float(delta.mean()),
        "interval": np.quantile(means, [0.025, 0.975]).tolist(),
    }
