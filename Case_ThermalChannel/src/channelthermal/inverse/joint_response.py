"""Frozen local derivatives and finite changes for Thermal interval requests."""

from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.spatial_response import RequestedChanges

from .inventory_encoding import SLOTS
from .spatial_conditions import FACTOR_MASK, XY
from .spatial_response_fit import FACTORS, ORIGIN, model_inputs


def bounds(rows, levels):
    """Convert absolute bounds once, aiming just inside open faces."""
    intervals = []
    for row, level in zip(rows, levels, strict=True):
        offset = level if row.mode == "absolute" else 0.
        low = -np.inf if row.low is None else (row.low - offset) / row.scale
        high = np.inf if row.high is None else (row.high - offset) / row.scale
        step = min(1.e-6, .25 * (high - low))
        intervals.append((low if row.low_closed else low + step, high if row.high_closed else high - step))
    return np.asarray(intervals, dtype=np.float32)


class Potential:
    def __init__(self, source, guidance):
        self.source, self.guidance = source, guidance
        self.members = self.tensor(source["members"])
        self.control = self.tensor(model_inputs(source["members"], [source["reynolds"]])[1])
        self.origin = self.tensor([*ORIGIN, 1.25])
        self.units = self.tensor([1., 1., .75])

    def tensor(self, x):
        return torch.as_tensor(x, device=self.guidance.device, dtype=torch.float32)

    def __call__(self, values, final, query):
        return self.guidance.model((values - self.origin) / self.units, final,
                                   self.control.expand(len(values), -1),
                                   query.expand(len(values), -1, -1)) * self.guidance.scale

    @torch.inference_mode(False)
    @torch.enable_grad()
    def derivatives(self, sites, valid):
        """Independent input views per query give the site Jacobians in four backward calls."""
        variable = self.members.expand(len(sites), -1, -1).clone().requires_grad_()
        final = variable.new_ones(variable.shape[:2], dtype=torch.bool)
        predicted = self(variable, final, self.tensor(XY[sites] - ORIGIN)[:, None])
        permitted = torch.as_tensor(valid[sites][:, FACTORS] & FACTOR_MASK[sites][:, FACTORS],
                                    device=variable.device)
        predicted = predicted[:, 0].masked_fill(~permitted, 0.)
        gradient = torch.stack([
            torch.autograd.grad(column.sum(), variable, retain_graph=i + 1 < len(FACTORS))[0]
            for i, column in enumerate(predicted.unbind(-1))
        ], 1)
        return gradient.cpu().numpy()

    def cache(self, root, valid, *, create=False):
        source = self.source
        path = Path(root) / f"seed_{self.guidance.seed}" / (source["capture_id"] + ".npz")
        checkpoint = str(Path(self.guidance.checkpoint).resolve())
        if create and not path.exists():
            sites = np.flatnonzero(valid[:, FACTORS].any(1))
            gradient = np.zeros((len(XY), len(FACTORS), len(self.members), 3), np.float32)
            gradient[sites] = self.derivatives(sites, valid)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, jacobian=gradient, members=source["members"], reynolds=source["reynolds"],
                     valid=valid, checkpoint=checkpoint)
            temp.replace(path)
        with np.load(path, allow_pickle=False) as saved:
            if (not np.array_equal(saved["members"], source["members"])
                    or not np.array_equal(saved["valid"], valid)
                    or saved["reynolds"].item() != source["reynolds"]
                    or saved["checkpoint"].item() != checkpoint):
                raise ValueError(f"Frozen derivative source or checkpoint changed at {path}")
            return saved["jacobian"]


def contract(row, fields, gradient):
    """Differentiate the complete row before any comparison to its bounds."""
    result = np.zeros((SLOTS, 3), np.float32)
    if not all(f in FACTORS for t in row.terms for f in t.factors):
        return result, False
    if row.terms:
        sites = np.array([t.site for t in row.terms])
        first = [FACTORS.index(t.factors[0]) for t in row.terms]
        derivative = gradient[sites, first].astype(np.float64)
        products = np.array([len(t.factors) == 2 for t in row.terms])
        if products.any():
            subset = sites[products]
            ref = np.array([t.reference for t in row.terms])[products]
            derivative[products] *= (fields[subset, 4] - ref)[:, None, None]
            derivative[products] += fields[subset, 0, None, None] * gradient[subset, FACTORS.index(4)]
        weights = np.array([t.weight for t in row.terms]) / row.scale
        result[:gradient.shape[2]] = np.einsum("i,ijk->jk", weights, derivative)
    return result, True


class Response:
    """Use the current HONF observation for the product rule, including the cross term."""

    def __init__(self, potential, condition, physical, levels):
        self.potential = potential
        self.low, self.high = potential.tensor(bounds(condition.rows, levels)).T
        self.supported = torch.tensor([bool(row.terms) and all(
            f in FACTORS for term in row.terms for f in term.factors) for row in condition.rows],
            dtype=torch.bool, device=self.low.device)
        sites = sorted({t.site for row in condition.rows for t in row.terms})
        self.query = potential.tensor(XY[sites] - ORIGIN)
        start = potential.tensor(physical[np.ix_(sites, FACTORS)])
        self.rows = RequestedChanges(condition, FACTORS, start, sites)
        n = len(potential.members)
        self.old = potential(potential.members[None], start.new_ones((1, n), dtype=torch.bool), self.query)
        self.initial = self.rows.levels(start.double())

    @torch.inference_mode(False)
    @torch.enable_grad()
    def evaluate(self, values, final):
        variable = values.detach().clone().float().requires_grad_()
        delta = self.potential(variable, final.clone(), self.query) - self.old
        changes = (self.rows.levels(self.rows.start.double() + delta) - self.initial).float()
        jac = torch.stack([
            torch.autograd.grad(value.sum(), variable, retain_graph=i + 1 < changes.size(1))[0]
            for i, value in enumerate(changes.unbind(1))
        ], 1)
        return changes.detach(), jac
