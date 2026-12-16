"""Credit for finite, projected trajectories under detached physical observations."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial.distance import cdist
from torch.nn import functional as F


def linear_lift(values, rows, lower, upper, weights):
    """Nearest feasible field increment for closed *planning* sides, in metric W.

    The case first applies any open-side inset. Native acceptance is tested independently.
    """
    y, a, lo, hi, w = (np.asarray(x, dtype=float) for x in (values, rows, lower, upper, weights))
    if np.any(w <= 0) or np.any(hi < lo) or np.any(~np.isfinite(y)):
        raise ValueError("Invalid metric, field or inconsistent planning interval")
    lo, hi = lo - a @ y, hi - a @ y
    gram = (a / w) @ a.T
    if np.all(np.diag(gram) > 0) and not np.any(gram - np.diag(np.diag(gram))):
        return (np.clip(0.0, lo, hi) / np.diag(gram)) @ (a / w)
    fit = minimize(
        lambda x: (0.5 * (w * x) @ x, w * x),
        np.zeros_like(y),
        jac=True,
        constraints=LinearConstraint(a, lo, hi),
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 100},
    )
    if not fit.success or np.any(a @ fit.x < lo - 1e-8) or np.any(a @ fit.x > hi + 1e-8):
        raise ValueError("Inconsistent or unresolved joint field projection")
    return fit.x


def kernel_distance2(x, y, inner, *, types_x=None, types_y=None):
    """Squared distance of empirical record means. Arrays use common range units."""
    if inner <= 0:
        raise ValueError("Expected positive inner bandwidth")

    def similarity(left, right, lt, rt):
        kernel = np.exp(cdist(left, right, metric="sqeuclidean") * (-0.5 / inner**2))
        if lt is not None or rt is not None:
            kernel *= np.equal.outer(lt, rt)
        return kernel.mean()

    squared = similarity(x, x, types_x, types_x) + similarity(y, y, types_y, types_y)
    squared -= 2 * similarity(x, y, types_x, types_y)
    return float(max(0.0, squared))


@dataclass(frozen=True)
class Reference:
    records: tuple
    weights: np.ndarray
    groups: int
    inner: float
    outer: float

    def kernel(self, x, y):
        if x is None or y is None:
            return float(x is y)
        return np.exp(-kernel_distance2(x, y, self.inner) / (2 * self.outer**2))

    def mean(self, x):
        return sum(w * self.kernel(x, y) for w, y in zip(self.weights, self.records, strict=True))

    def score(self, first, second):
        """Exact factual expectation, including diagonal terms, and both score coefficients."""
        if self.groups < 2:
            return 0.0, np.zeros(2)
        joint = self.kernel(first, second)
        expected = np.array([self.mean(first), self.mean(second)])
        constant = np.dot(self.weights, [self.mean(x) for x in self.records])
        return float(joint - expected.sum() + constant), joint - expected


def realized_cost(passed, violation):
    if passed:
        return 0.0
    if violation is None:
        return 4.0
    return 0.25 + min(3.0, violation)


def group_credit(cost, passed, paired, kernel_credit, kernel_score):
    """Inputs indexed by group and independent replicate. Pairs index *groups*.

    Each pair contributes once to the loss and to both bands' log-density terms.
    """
    credit = 0.5 * np.asarray(cost) + 0.2 * kernel_credit
    penalty = 0.0
    for near, far in paired:
        misses = ~(passed[near] & passed[far])
        penalty += 0.5 * misses.mean()
        credit[[near, far]] += 0.25 * misses
    terms = {"task": float(np.mean(cost)), "kernel": float(np.mean(kernel_score)), "pair": float(penalty / len(cost))}
    return terms, credit


def gaussian_log_density(mean, sample, sigma, free):
    """Likelihood is on detached pre-tanh actions, never the constrained displacement."""
    centered = (sample.detach() - mean) / sigma
    density = -0.5 * centered.square() - np.log(np.sqrt(2 * np.pi) * sigma)
    return density.masked_fill(~free, 0).sum(dim=(-1, -2))


def local_loss(mean, target, free, weights):
    loss = F.smooth_l1_loss(mean.tanh(), target, reduction="none")
    per_example = loss.masked_fill(~free, 0).sum((1, 2)) / free.sum((1, 2)).clamp_min(1)
    return torch.dot(per_example, weights) / weights.sum().clamp_min(1e-12)
