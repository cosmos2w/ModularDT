"""Thermal finite forecasts for correction selection and public verification."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.field_feedback_goals import evaluate_field_goal
from honf_inverse_core.assembly.field_verification import (
    blend_change, protected_progress, screen_features, screen_order,
)

from .inventory_geometry import RANGE
from .joint_response import Potential
from .spatial_conditions import XY
from .spatial_response_fit import FACTORS, ORIGIN


@torch.no_grad()
def forecast_change(source, guidance, layouts, sites):
    """Use identical queries and member binding for both ends of each displacement."""
    potential = Potential(source, guidance)
    members = potential.tensor(np.asarray([source["members"], *layouts]))
    present = members.new_ones(members.shape[:2], dtype=torch.bool)
    predictions = potential(members, present, potential.tensor(XY[sites] - ORIGIN))
    return (predictions[1:] - predictions[:1]).cpu().numpy()


def _updated(observation, sites, values):
    result = observation.values.astype(float, copy=True)
    result[np.ix_(sites, FACTORS)] = values
    return replace(observation, values=result)


def _guard_deficits(request, score):
    for row, value in zip(request.hard.rows, score.values, strict=True):
        if row.role == "guard":
            yield max([bound for bound in (None if row.low is None else row.low - value,
                                            None if row.high is None else value - row.high)
                       if bound is not None], default=0.) / row.scale


class ThermalVerification:
    """Apply the same FIT-selected screen and decision rule to all proposal origins."""

    def __init__(self, path, service):
        self.recipe = json.loads(Path(path).read_text()) if path is not None else {"rule": "original"}
        self.guidance = service.linear.guidance
        if self.recipe["rule"] == "residual":
            with np.load(Path(path).parent / self.recipe["residuals"]) as saved:
                self.bank = {key: saved[key] for key in saved.files}
        self.work = {"screen_batches": 0, "forecast_layouts": 0, "forecast_queries": 0}

    def _forecast(self, source, layouts, sites):
        self.work["forecast_layouts"] += len(layouts) + 1
        self.work["forecast_queries"] += (len(layouts) + 1) * len(sites)
        return forecast_change(source, self.guidance, layouts, sites)

    def screen(self, parent, request, motions, *, forecasts=None, evaluate=None):
        self.work["screen_batches"] += 1
        positions = [i for i, motion in enumerate(motions) if motion["initial"]["members"] is not None]
        features = [None] * len(motions)
        if not positions:
            return [], features
        layouts = [motions[i]["initial"]["members"] for i in positions]
        sites = list(request.hard.required_sites)
        observation = parent.observation
        baseline = observation.values[np.ix_(sites, FACTORS)]
        if forecasts is None:
            changes = self._forecast(parent.state, layouts, sites)
        else:
            # Reuse only this batch's finite checks about this same parent.
            # A shortened motion has a different physical key.
            keys = [np.asarray(layout, dtype=float).tobytes() for layout in layouts]
            missing = {key: layout for key, layout in zip(keys, layouts, strict=True) if key not in forecasts}
            if missing:
                extra = self._forecast(parent.state, list(missing.values()), sites)
                forecasts.update(zip(missing, extra, strict=True))
            self.work['screen_reused'] = self.work.get('screen_reused', 0) + len(keys) - len(missing)
            changes = [forecasts[key] for key in keys]
        for index, layout, delta in zip(positions, layouts, changes, strict=True):
            motion = motions[index]
            candidate = _updated(observation, sites, baseline + delta)
            score = (evaluate_field_goal(request, observation, candidate) if evaluate is None else evaluate(candidate))
            if score.available:
                scale = np.linalg.norm((np.asarray(layout) - parent.state["members"]) / RANGE)
                features[index] = screen_features(
                    max(score.deficits, default=0.), _guard_deficits(request, score), motion.get("prior", 0.),
                    scale, motion["initial"]["legal"], motion.get("novelty", 0.),
                ).tolist()
        eligible = [i for i in positions if features[i] is not None]
        order = screen_order([features[i] for i in eligible], self.recipe.get("ridge"),
                             guard_first=self.recipe.get("guard_first", False))
        return [eligible[i] for i in order], features

    def verify(self, goal, root_read, child_read):
        root, child = root_read.scene.observation, child_read.scene.observation
        raw = goal.evaluate(root, child)
        if self.recipe["rule"] == "original":
            return raw, None
        initial = goal.evaluate(root, root)
        if not raw.available or root_read.identity == child_read.identity:
            return raw, protected_progress(initial, raw)
        sites = list(goal.compile(root, root).hard.required_sites)
        source = root_read.scene.snapshot.source
        layout = child_read.scene.snapshot.source["members"]
        potential, = self._forecast(source, [layout], sites)
        index = np.ix_(sites, FACTORS)
        baseline = root.values[index]
        delta = blend_change(child.values[index] - baseline, potential, self.recipe["weights"])
        estimate = _updated(child, sites, baseline + delta)
        score = goal.evaluate(root, estimate)
        if self.recipe["rule"] == "residual" and score.available and score.guards_preserved:
            request = goal.compile(root, root)
            disagreement = disagreement_score(request, child.values[index] - baseline, potential,
                                               self.recipe["scale"])
            progress, count = risk_adjusted_progress(goal, root, estimate, initial, score, self.bank,
                                                     request, disagreement)
            self.work["residual_draws"] = self.work.get("residual_draws", 0) + count
            return score, progress
        return score, protected_progress(initial, score)


def residual_draws(bank, request):
    """Choose the same complete, jointly observed factor errors for every candidate."""
    sites, factors = zip(*request.hard.required_factors, strict=True)
    columns = [FACTORS.index(factor) for factor in factors]
    complete = bank["valid"][:, sites, columns].all(axis=1)
    candidates = np.flatnonzero(complete)
    _, first = np.unique(bank["owners"][candidates], return_index=True)
    if len(first) < 8:
        return ()
    return candidates[np.sort(first)[:32]]


def risk_adjusted_progress(goal, root, estimate, initial, score, bank, request, disagreement):
    """Propagate co-observed residuals through the original physical goal including products."""
    indices = residual_draws(bank, request)
    if not len(indices):
        return protected_progress(initial, score), 0
    # Add errors only where all required atoms have support. The nonlinear
    # operation, including the centroid denominator, is evaluated afterwards.
    sites, factors = zip(*request.hard.required_factors, strict=True)
    columns = [FACTORS.index(factor) for factor in factors]
    values = estimate.values.astype(float, copy=True)
    outcomes = []
    for index in indices:
        values[sites, factors] = estimate.values[sites, factors] + bank["residual"][index, sites, columns]
        outcomes.append(protected_progress(initial, goal.evaluate(root, replace(estimate, values=values))))
    # Condition the common draw table on disagreement. Pool the two bins
    # when fewer than eight different owners can support the comparison.
    high = bank["disagreement"][indices] >= bank["median"]
    matched = high == (disagreement >= bank["median"])
    values = np.asarray(outcomes)
    if matched.sum() >= 8:
        values = values[matched]
    return float(np.mean(values)), len(outcomes)


def disagreement_score(request, observed, potential, scale):
    sites, factors = zip(*request.hard.required_factors, strict=True)
    positions = np.searchsorted(request.hard.required_sites, sites)
    columns = [FACTORS.index(factor) for factor in factors]
    standardized = (observed - potential) / np.asarray(scale)
    return float(np.sqrt(np.mean(np.square(standardized[positions, columns]))))
