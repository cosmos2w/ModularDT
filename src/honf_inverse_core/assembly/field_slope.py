"""Fit a linear field-change response to joint, legal movements on FIT layouts."""

from dataclasses import dataclass

import numpy as np
import torch

from .guarded_motion import routing_features
from .path_moments import independent_paths, receiver_moments

ROUTES = ("applied", "distance", "independent")
BASIS = {
    "relative": ["one", "x/10", "y/10", "tanh(x/2)", "tanh(y/2)", "tanh(2x)", "tanh(2y)",
                 "1/(1+x²)", "1/(1+y²)", "1/(1+x²+y²)", "tanh(x/5)tanh(y)", "tanh(y)/(1+y²)",
                 "tanh(x)/(1+y²)", "tanh(y)/(1+x²)", "exp(-x²/10-y²/2)", "tanh(y/4)"],
    "context": ["one", "nearest/5", "power", "loaded", "named", "flow", "log_measure", "strip", "strip²",
                "normalized_value", "left/10", "right/10", "bottom/10", "top/10", "log1p(n_mass)",
                "asinh(n_x)", "asinh(n_y)", "asinh(n_xx)", "asinh(n_xy)", "asinh(n_yy)"],
    "order": "Local movement coordinate, relative feature, context feature. Coordinates in diameters.",
}


@dataclass(frozen=True)
class EditorScene:
    """One forecast in common coordinates. Only group selection consumes permissions."""

    xy: np.ndarray
    allowed: np.ndarray
    bounds: np.ndarray
    power: np.ndarray | None
    named: np.ndarray
    flow: float
    quantities: np.ndarray
    measures: np.ndarray
    strips: np.ndarray
    frames: np.ndarray
    values: np.ndarray
    measurement_xy: np.ndarray
    receiver_xy: np.ndarray
    receiver_mass: np.ndarray

    def __post_init__(self):
        members, readings = len(self.xy), len(self.values)
        if (self.xy.shape != (members, 2) or self.bounds.shape != (members, 4)
                or self.allowed.shape != (members,) or self.allowed.dtype != bool
                or self.values.shape != (readings,) or self.quantities.shape != (readings,)
                or self.frames.shape != (readings, 2, 2) or self.measurement_xy.shape != (readings, 2)
                or self.receiver_mass.ndim != 3 or self.receiver_mass.shape[::2] != (readings, members)
                or np.any(self.measures <= 0) or np.any(self.quantities < 0)
                or not all(np.isfinite(x).all() for x in vars(self).values() if x is not None)):
            raise ValueError("Invalid physical scene, measure or forecast support")

    def paths(self, route):
        if route == "applied":
            return self.receiver_mass
        if route == "independent":
            return independent_paths(self.receiver_mass)
        if route != "distance":
            raise ValueError(f"Unknown receiver distribution {route!r}")
        # Compute both stages solely from positions, without donor marginals.
        xy = np.broadcast_to(self.receiver_xy, self.receiver_mass.shape[:2] + (2,))
        separation = np.linalg.norm(xy - self.measurement_xy[:, None], axis=-1)
        access = np.exp(-separation / np.maximum(.1, np.median(separation, axis=1, keepdims=True)))
        distance = np.linalg.norm(xy[:, :, None] - self.xy[None, None], axis=-1)
        donor = np.exp(-distance / 1.6)
        return (access / access.sum(1, keepdims=True))[..., None] * donor / donor.sum(-1, keepdims=True)

    def physical_features(self, normalization):
        n, p = len(self.xy), len(self.values)
        sep = np.linalg.norm(self.xy[:, None] - self.xy[None], axis=-1)
        np.fill_diagonal(sep, np.inf)
        nearest = sep.min(1) / 5 if n > 1 else np.zeros(1)
        attributes = np.column_stack([nearest, np.zeros(n) if self.power is None else self.power,
                                      np.full(n, self.power is not None), self.named, np.full(n, self.flow)])
        center, scale = [np.asarray(normalization[k])[self.quantities] for k in ("center", "scale")]
        observed = np.column_stack([np.log(self.measures), self.strips, self.strips**2, (self.values-center)/scale])
        offset = self.measurement_xy[None] - self.xy[:, None]
        relative = np.einsum("pij,npj->npi", self.frames, offset)
        position = np.concatenate([relative / 10, np.tanh(relative / 2), np.tanh(2 * relative),
                                   1 / (1 + relative**2), 1 / (1 + (relative**2).sum(-1, keepdims=True))], -1)

        def broadcast(x):
            return np.broadcast_to(x, (n, p, x.shape[-1]))

        context = np.concatenate([broadcast(attributes[:, None]), broadcast(observed[None]),
                                  broadcast(self.bounds[:, None] / 10)], -1)
        quantity = np.eye(len(normalization["center"]))[self.quantities]
        edges = np.concatenate([position, context, broadcast(quantity[None]),
                                broadcast(self.frames.reshape(1, p, 4)), offset / 10], -1)
        return edges, position, relative, context

    def basis(self, normalization, route):
        _, position, relative, context = self.physical_features(normalization)
        mass, centered = receiver_moments(self.paths(route), self.receiver_xy, self.measurement_xy)
        n = len(self.xy)
        center = centered.transpose(1, 0, 2)
        rotation = self.frames
        mean = np.einsum("pij,npj->npi", rotation, center[..., :2])
        xx, yy, xy = np.moveaxis(center[..., 2:], -1, 0)
        second = np.stack([xx, xy, xy, yy], -1).reshape(*mass.T.shape, 2, 2)
        local = rotation @ second @ rotation.swapaxes(-2, -1)
        moments = np.concatenate([mean, local[..., 0, :], local[..., 1, 1:]], -1)
        x, y = relative[..., :1], relative[..., 1:]
        one = np.ones_like(x)
        spatial = np.concatenate([one, position, np.tanh(x / 5) * np.tanh(y), np.tanh(y) / (1 + y*y),
                                  np.tanh(x) / (1 + y*y), np.tanh(y) / (1 + x*x),
                                  np.exp(-.1*x*x - .5*y*y), np.tanh(y / 4)], -1)
        physical = np.concatenate([one, context, np.log1p(n * mass.T)[..., None], np.arcsinh(n * moments)], -1)
        return (spatial[..., :, None] * physical[..., None, :]).reshape(n, len(self.values), -1)

    def edges(self, normalization, route):
        feature, overlap = routing_features(self.paths(route), self.receiver_xy, self.measurement_xy)
        return np.concatenate([self.physical_features(normalization)[0], feature], -1), overlap

    def slope(self, normalization, route):
        if route == "zero":
            return np.zeros((len(self.xy), len(self.values), 2))
        basis = self.basis(normalization, route)
        result = np.empty((*basis.shape[:2], 2))
        for channel in np.unique(self.quantities):
            mask = self.quantities == channel
            coefficient = normalization["linear"][route][str(channel)]["coefficient"]
            result[:, mask] = np.einsum("npf,kf->npk", basis[:, mask], coefficient)
        return np.einsum("npk,pki->npi", result, self.frames)

    def scale(self, normalization):
        return np.asarray(normalization["response"])[self.quantities]


def calibrate(menus, *, device="cpu"):
    """Use the coverage bank only, keeping the prior fixed across collection conditions."""
    if not menus or any(menu["split"] != "fit" or menu["depth"] != -1 for menu in menus):
        raise ValueError("Calibration requires only FIT coverage movements")
    channels = sorted(set(np.concatenate([m["scene"].quantities for m in menus]).tolist()))
    if channels != list(range(len(channels))):
        raise ValueError("Quantity IDs must start at zero and be contiguous")
    norm = dict(center=[], scale=[], response=[], basis=BASIS, linear={})
    for channel in channels:
        roots, changes = [], []
        for menu in menus:
            scene = menu["scene"]
            mask = scene.quantities == channel
            roots.extend(scene.values[mask])
            changes.extend((menu["values"][:, mask] - scene.values[mask]).ravel())
        norm["center"].append(float(np.mean(roots)))
        norm["scale"].append(float(np.std(roots)))
        norm["response"].append(float(np.std(changes)))
    if not np.all(np.asarray([norm["scale"], norm["response"]]) > 0):
        raise ValueError("Degenerate FIT field or finite change scale")
    for route in ROUTES:
        grams = {}
        for menu in menus:
            scene = menu["scene"]
            design = np.einsum("ani,pki->apnk", menu["moves"], scene.frames)
            basis = scene.basis(norm, route)
            target = (menu["values"] - scene.values) / scene.scale(norm)
            for channel in np.unique(scene.quantities):
                mask = scene.quantities == channel
                delta = torch.as_tensor(design[:, mask], device=device, dtype=torch.float64)
                fields = torch.as_tensor(basis[:, mask], device=device, dtype=torch.float64)
                rows = torch.einsum("apnk,npf->apkf", delta, fields).flatten(0, 1).flatten(1)
                values = torch.as_tensor(target[:, mask].ravel(), device=device, dtype=torch.float64)
                gram, rhs = rows.T @ rows, rows.T @ values
                if channel not in grams:
                    grams[channel] = [gram, rhs, len(values)]
                else:
                    grams[channel][0] += gram
                    grams[channel][1] += rhs
                    grams[channel][2] += len(values)
        norm["linear"][route] = {}
        for channel, (gram, rhs, count) in grams.items():
            penalty = .002 * gram.diag().mean()
            if not penalty > 0:
                raise ValueError("No supported local motion basis")
            spectrum = torch.linalg.eigvalsh(gram).clamp_min(0)
            coefficient = torch.linalg.solve(gram + penalty * torch.eye(len(gram), device=device, dtype=gram.dtype), rhs)
            norm["linear"][route][str(channel)] = dict(
                coefficient=coefficient.reshape(2, -1).tolist(), count=count, penalty=penalty.item(),
                rank=int((spectrum > spectrum.max() * len(gram) * torch.finfo(gram.dtype).eps).sum()),
                effective_rank=(spectrum / (spectrum + penalty)).sum().item(),
                regularized_condition=((spectrum[-1] + penalty) / (spectrum[0] + penalty)).item(),
            )
    return norm
