"""Deployment of one field-conditioned motion editor, including its own calibration."""

import numpy as np
import torch

from .competitive_motion import CompetitiveMotion
from .field_slope import BASIS, ROUTES
from .relocation_context import group_index

SCHEMA = "honf_calibrated_field_editor_v1"


def project_request(limits, values, scale):
    """Return relief coefficients, signed deficits and protection on the same rows."""
    return (-limits.matrix * scale[None, :] / limits.scale[:, None],
            limits.measure(values)["signed"], limits.protection)


def feasible_motion(vector, legal):
    """Clip individual radii and backtrack the entire increment along one ray."""
    vector = np.asarray(vector, dtype=float)
    if (not np.isfinite(vector).all() or vector.ndim != 2 or vector.shape[1] != 2
            or np.count_nonzero(vector.any(axis=1)) > 2):
        raise ValueError("Expected a finite single-member or joint two-member movement")
    clipped = vector / np.maximum(1., np.linalg.norm(vector, axis=-1, keepdims=True))
    if clipped.any():
        for fraction in (1., .75, .5, .25, .125, .0625):
            if legal(fraction * clipped):
                return fraction * clipped, fraction
    return np.zeros_like(vector), 0.


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1.e-10)


def adjust_motion(force, vectors, legal, *, angle=30):
    """Coordinate ascent along legal directions with at most 30 degrees of rotation.

    The caller supplies a geometry test on the increment at the current
    position. Negative projected gain can drop a partner. An empty adjustment
    falls back to the raw proposal for ordinary joint backtracking.
    """
    if not 0 <= angle <= 30:
        raise ValueError("Correction angle must be between 0 and 30 degrees")
    heading, drive = _unit(vectors), _unit(force)
    cross = heading[..., 0] * drive[:, 1] - heading[..., 1] * drive[:, 0]
    limit = np.deg2rad(angle)
    turn = np.arctan2(cross, (heading * drive).sum(-1)).clip(-limit, limit)
    normal = np.stack([-heading[..., 1], heading[..., 0]], -1)
    rotated = heading * np.cos(turn)[..., None] + normal * np.sin(turn)[..., None]
    result = np.zeros_like(rotated)
    for raw, directions, motion in zip(vectors, rotated, result, strict=True):
        benefit = (directions * force).sum(-1)
        active = np.flatnonzero(np.any(raw, axis=-1))
        for member in active[np.argsort(-benefit[active], kind="stable")]:
            if benefit[member] < 0 and motion.any():
                continue
            rays = [directions[member]]
            if angle:
                initial = np.arctan2(raw[member, 1], raw[member, 0])
                for phase in (initial, initial + limit, initial - limit):
                    rays.append(np.array([np.cos(phase), np.sin(phase)]))
            best = 0.
            trial = motion.copy()
            for ray in rays:
                trial[member] = ray
                radius = 1.
                if not legal(trial):
                    low, high = 0., 1.
                    for _ in range(6):
                        mid = (low + high) / 2
                        trial[member] = mid * ray
                        if legal(trial):
                            low = mid
                        else:
                            high = mid
                    radius = low
                value = radius * (ray @ force[member])
                if value > best:
                    best = value
                    motion[member] = radius * ray
                if radius == 1. and value >= 0:
                    break
        if not motion.any():
            motion[:] = raw
    return result


class CalibratedMotion(CompetitiveMotion):
    """The two controls change the routing and prior used by the proposal only."""

    def __init__(self, channels, width=40, *, pooling="original", route="applied", zero_prior=False,
                 receiver_transport=False):
        super().__init__(channels, width, pooling=pooling)
        if route not in ROUTES:
            raise ValueError("Unknown proposal route")
        self.route = route
        self.zero_prior = zero_prior
        self.receiver_transport = receiver_transport


class FieldEditor:
    """Inference uses only the supplied editor state and current frozen observations."""

    def __init__(self, model, normalization):
        if normalization["basis"] != BASIS:
            raise ValueError("The stored motion basis differs from the current basis")
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.normalization = normalization

    @classmethod
    def load(cls, path, device="cpu"):
        from honf_runtime.compat import load_trusted_checkpoint

        state = load_trusted_checkpoint(path)
        if state["schema"] != SCHEMA:
            raise ValueError("Expected a calibrated field editor checkpoint")
        model = CalibratedMotion(**state["dimensions"])
        model.load_state_dict(state["model"])
        return cls(model.to(device), state["normalization"])

    def force(self, scene, limits):
        """The same applied-path linear response drives correction for all controls."""
        tangent = scene.slope(self.normalization, "applied")
        weight = limits.request(scene.values, scene.scale(self.normalization))
        return np.einsum("npd,p->nd", tangent, weight)

    def correction(self, scene, limits, vectors, legal, angle=30):
        return adjust_motion(self.force(scene, limits), vectors, legal, angle=angle)

    @torch.no_grad()
    def propose(self, scene, limits, *, offset=0, count=4, feature_route=None, slope_route=None,
                transport_route=None, exact_offset=False):
        """Return raw member vectors and the ranks, groups and responses behind them."""
        if count < 1 or offset < 0:
            raise ValueError("Expected a positive proposal count and nonnegative offset")
        route = feature_route or self.model.route
        slope = slope_route or ("zero" if self.model.zero_prior else self.model.route)
        residual_route = self.model.route if slope == "zero" else slope
        edges, overlap = scene.edges(self.normalization, route)
        prior = scene.slope(self.normalization, slope)
        benefit, signed, guard = project_request(limits, scene.values, scene.scale(self.normalization))
        members = len(scene.xy)
        groups = group_index(members)
        groups = groups[scene.allowed[groups].all(-1)]
        size = len(groups)
        remaining = size - offset if exact_offset else size
        if remaining <= 0:
            return np.empty((0, members, 2)), dict(groups=groups[:0], probabilities=np.empty(0), tangent=prior)
        count = min(remaining, count)
        start = offset if exact_offset else min(offset % (count * ((size + count - 1) // count)), size - count)

        def array(item, dtype=torch.float32):
            return torch.as_tensor(item, dtype=dtype, device=self.device).unsqueeze(0)

        residual_edges = None
        if route != residual_route:
            residual_edges = array(scene.edges(self.normalization, residual_route)[0])
        paths = array(scene.paths(transport_route or route)) if self.model.receiver_transport else None
        logits, motion, response = self.model(
            array(edges), array(prior), array(overlap), array(benefit)[None], array(signed)[None], array(guard)[None],
            array(scene.xy), torch.as_tensor(groups, device=self.device), array(scene.allowed, torch.bool),
            response_edges=residual_edges, receiver_paths=paths,
        )
        index = logits[0, 0].argsort(descending=True, stable=True)[start:start + count]
        chosen = groups[index.cpu().numpy()]
        raw = motion[0, 0, index].cpu().numpy()
        vectors = np.zeros((count, members, 2))
        for member, delta, result in zip(chosen, raw, vectors, strict=True):
            np.add.at(result, member, delta)
        details = dict(groups=chosen, probabilities=logits[0, 0].softmax(-1)[index].cpu().numpy(),
                       response=response[0].cpu().numpy(), tangent=prior, feature_route=route, slope_route=slope,
                       supplied_deficit=signed, supplied_guard=guard)
        return vectors, details
