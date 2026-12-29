"""A single physical site's horizontal offsets and two fixed inflow measurements."""

from itertools import combinations, product

import numpy as np
from numpy.polynomial.legendre import leggauss

from .field_observation import WindFieldObserver
from .finite_design import FixedWindVolumes

WINDS = (270, 285, 300)


def rotation(direction_deg):
    """Rotate row vectors in the original 270-degree axes into a source wind frame."""
    if direction_deg not in WINDS:
        raise ValueError("Unknown source wind")
    angle = np.deg2rad(direction_deg - 270)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(((cosine, sine), (-sine, cosine)))


def choose_receivers(wind_xy):
    """Choose receivers from geometric incidence alone, before any field reads."""
    xy = np.asarray(wind_xy, dtype=float)
    if xy.ndim != 3 or xy.shape[0] != len(WINDS) or xy.shape[2] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected a finite set of horizontal centers for all three winds")
    n = xy.shape[1]
    downstream, lateral = (xy[:, :, None] - xy[:, None, :]).transpose(3, 0, 1, 2)
    incident = (downstream >= 2) & (downstream <= 15) & (np.abs(lateral) <= 1.5)
    counts = incident.sum((0, 2))
    movers = [set(np.flatnonzero(row).tolist()) for row in incident.any(0)]
    choices = []
    for i, j in combinations(range(n), 2):
        first, second = movers[i] - {i, j}, movers[j] - {i, j}
        if first and second and n - 2 >= 3:
            choices.append((int(counts[i] + counts[j]), bool(first & second), -i, -j))
    result = dict(eligible_pairs=len(choices), exposure=float(counts.sum() / n))
    if choices:
        _, _, neg_first, neg_second = max(choices)
        ids = [-neg_first, -neg_second]
        distance = np.linalg.norm(xy[0, ids[0]] - xy[0, ids[1]])
        eligible = sorted(set(range(n)) - set(ids))
        relevant = incident[:, ids][:, :, eligible]
        radii = np.linalg.norm(xy[0, ids, None] - xy[0, eligible], axis=-1)
        result.update(receivers=ids, separation_D=float(distance),
                      affected_winds=relevant.any(2).sum(0).tolist(),
                      shared_movers=sorted(movers[ids[0]] & movers[ids[1]] - set(ids)),
                      farther_movers=[np.array(eligible)[active & (d > d.min())].tolist()
                                      for active, d in zip(relevant.any(0), radii, strict=True)])
    return result


def inflow_boxes(centers):
    """Full upstream boxes, then lateral-major, height-minor quadrants, in diameters."""
    centers = np.asarray(centers, dtype=float)
    if centers.shape != (2, 3) or not np.isfinite(centers).all():
        raise ValueError("Expected two fixed receiver hubs")
    bounds = centers[:, :, None] + np.array(((-1.5, -.5), (-.5, .5), (-.5, .5)))
    return bounds, np.array([((x - 1.5, x - .5), (y + i * .5, y + (i + 1) * .5),
                               (z + j * .5, z + (j + 1) * .5))
                              for x, y, z in centers for i, j in product((-1, 0), repeat=2)])


def inflow_quadrature(quarters, diameter_m, orders=(4, 3, 3)):
    """Tensor Gauss points in D and integration measures in cubic metres."""
    rules = [leggauss(order) for order in orders]
    points = np.stack(np.meshgrid(*(x for x, _ in rules), indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.einsum("i,j,k->ijk", *(w for _, w in rules)).ravel()
    half_width = np.diff(quarters, axis=2)[:, :, 0] / 2
    coords = quarters.mean(2)[:, None] + half_width[:, None] * points
    mass = np.prod(half_width * diameter_m, axis=1)[:, None] * weights
    return (coords.reshape(-1, 3).astype(np.float32), mass.ravel(),
            np.repeat(np.arange(len(quarters)), len(points)))


class WindSite:
    """Read both receivers in each wind after applying one 270-degree site edit."""

    def __init__(self, model, cases, receivers):
        if (tuple(c.wind_direction_deg for c in cases) != WINDS
                or len({c.layout_index for c in cases}) != 1
                or len({c.n_turbines for c in cases}) != 1):
            raise ValueError("Expected three ordered winds for the same physical site")
        self.receivers = tuple(receivers)
        n = cases[0].n_turbines
        if (len(self.receivers) != 2 or len(set(self.receivers)) != 2
                or not set(self.receivers) <= set(range(n))):
            raise ValueError("Expected two distinct original receiver IDs")
        self.observers, self.volumes, self.planes = [], [], []
        self.origins = np.stack([c.module_centers[:, :2] for c in cases]).astype(float)
        self.rotations = np.stack([rotation(angle) for angle in WINDS])
        if np.max(np.abs(self.origins[0] @ self.rotations - self.origins)) > 1.e-6:
            raise ValueError("Source turbine order or site transform changed")
        for case in cases:
            if (case.diameter_m != 80 or case.hub_height_m != 70
                    or not np.all(case.module_centers[:, 2] == .875)):
                raise ValueError("Unexpected rotor or hub geometry")
            hubs = case.module_centers[list(receivers)].astype(float)
            boxes, quarters = inflow_boxes(hubs)
            if np.any(boxes[:, :, 0] < case.support.lower_D) or np.any(boxes[:, :, 1] > case.support.upper_D):
                raise ValueError("Receiver box exceeds native support")
            points, weights, labels = inflow_quadrature(quarters, case.diameter_m)
            keys = tuple((int(label), i) for i, label in enumerate(labels))
            observer = WindFieldObserver(model, case, points, weights, keys, np.ones(2))
            self.observers.append(observer)
            volumes = FixedWindVolumes.from_boxes(points, weights, labels, quarters, [False] * 8)
            self.volumes.append(volumes)
            # Integrate the fitted affine field over the four requested halves.
            offsets = points.reshape(2, -1, 3) - boxes.mean(2)[:, None]
            basis = np.concatenate((np.ones_like(offsets[:, :, :1]), offsets), axis=2)
            w = weights.reshape(2, -1, 1)
            fit = np.linalg.solve(basis.transpose(0, 2, 1) @ (basis * w),
                                  (basis * w).transpose(0, 2, 1))
            self.planes.append(np.array(((1, 0, -.25, 0), (1, 0, .25, 0),
                                          (1, 0, 0, -.25), (1, 0, 0, .25))) @ fit)
        if not self.legal(np.zeros_like(self.origins[0])):
            raise ValueError("The root site is outside the shared envelope")

    def coordinates(self, delta):
        return self.origins + np.asarray(delta, dtype=float) @ self.rotations

    def legal(self, delta):
        delta = np.asarray(delta, dtype=float)
        if delta.shape != self.origins[0].shape or not np.isfinite(delta).all():
            return False
        lengths = np.linalg.norm(delta, axis=1)
        if (np.any(delta[list(self.receivers)] != 0) or np.count_nonzero(lengths) > 2
                or lengths.max() > 1 + 1.e-12):
            return False
        layouts = self.coordinates(delta)
        i, j = np.triu_indices(len(delta), k=1)
        if np.any(np.linalg.norm(layouts[:, i] - layouts[:, j], axis=2) < 2.5):
            return False
        return all(observer.is_legal(xy) for observer, xy in zip(self.observers, layouts, strict=True))

    def read(self, deltas, paths=False):
        return [self._read_site(delta, paths) for delta in deltas]

    def _read_site(self, delta, paths):
        if not self.legal(delta):
            raise ValueError("Site violates permissions, spacing, motion or support")
        quarters, planes, masses, distances = [], [], [], []
        for obs, volumes, plane, xy in zip(self.observers, self.volumes, self.planes,
                                            self.coordinates(delta), strict=True):
            scene = obs.observe(xy).scene
            speeds = volumes.streamwise(scene.observation)
            if speeds is None:
                raise ValueError("Unsupported wind observation")
            quarters.append(speeds.reshape(2, 4))
            planes.append(np.einsum("ijk,ik->ij", plane, scene.observation.values[:, 0].reshape(2, -1)))
            if paths:
                query, receiver, donor = scene.paths.indices.T
                live = donor < len(xy)
                mass = np.zeros((2, len(scene.receivers), len(xy)))
                weights = volumes.averaging[query] * scene.paths.weights / 4
                np.add.at(mass, (volumes.labels[query[live]] // 4, receiver[live], donor[live]), weights[live])
                distances.append(np.linalg.norm(np.asarray(scene.receivers, float)[:, None]
                                                - scene.member_positions, axis=2))
                masses.append(mass)
        quadrants = np.stack(quarters, axis=1).reshape(6, 4)
        result = dict(values=quadrants.mean(1).tolist(), quarters=quadrants.tolist(),
                      plane_halves=np.stack(planes, axis=1).reshape(6, 4).tolist())
        if paths:
            mass = np.stack(masses, axis=1).reshape(6, -1, len(delta))
            distance = np.tile(np.stack(distances), (2, 1, 1))
            result.update(receiver_mass=mass.tolist(), receiver_distance=distance.tolist(),
                          mass=mass.sum(1).tolist(),
                          distance=np.linalg.norm(self.origins[0, list(self.receivers), None]
                                                  - self.origins[0], axis=2).repeat(3, axis=0).tolist())
        return result
