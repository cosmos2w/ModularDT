"""Two moving material interiors and one fixed outlet for guarded relocation."""
from itertools import count

import numpy as np

from honf_inverse_core.assembly.relocation import RelocationRequest

from .assembly_bank import DOMAIN
from .finite_request import interior_summary
from .frozen_design import ThermalChart, _material
from .material_observation import interior_temperatures
from .spatial_conditions import DY, XY


def cooling_request(priority):
    """Cool the selected disk by one unit, limiting warming and absolute flux change."""
    if priority not in (0, 1):
        raise ValueError("Choose one of the two named receivers")
    operator = -np.eye(3)[[priority, 1-priority, 2]] / np.array([1., .25, .09629155])[:, None]
    return RelocationRequest(operator, (False, True), 1.)


class CoolingObserver:
    """Bind a dense frozen reader and both original IDs before switching priorities."""

    def __init__(self, reader, source, receivers, *, key):
        if reader.mode != "dense" or reader.query.batch_size < 8:
            raise ValueError("Use a dense reader with capacity for eight simultaneous layouts")
        self.names = tuple(receivers)
        if len(set(self.names)) != 2 or len(self.names) != 2:
            raise ValueError("Choose two distinct original member IDs")
        indices = [list(source["member_ids"]).index(name) for name in self.names]
        self.reader = reader
        self.key = key
        self.calls = count()
        nx = DOMAIN["nx"]
        self.outlet = np.arange(nx-1, len(XY), nx)
        self.chart = ThermalChart(source, self.outlet)
        self.centers = self.chart.root[indices, :2]
        self.xy = self.chart.root[:, :2] / (2 * DOMAIN["module_radius"])
        self.available = np.flatnonzero(self.chart.active[:len(self.xy), :2].all(1)).tolist()

    def legal(self, delta):
        return self.chart.relocate(delta) is not None

    def read(self, deltas, paths=False):
        layouts = [self.chart.relocate(delta) for delta in deltas]
        if any(layout is None for layout in layouts):
            raise ValueError("Invalid cumulative edit")
        key = f"{self.key}:{next(self.calls)}"
        source = self.chart.source
        diameter = 2 * DOMAIN["module_radius"]
        if paths:
            if len(layouts) != 1 or not np.array_equal(layouts[0], self.chart.root):
                raise ValueError("Capture applied paths only at the unedited root")
            distances = np.linalg.norm(XY[:, None] - self.centers[None], axis=2)
            cells = np.flatnonzero(distances.min(1) <= diameter/2)
            capture = self.reader.paths(source, np.union1d(cells, self.outlet), key=key)
            observations = [_material(capture.field, source, self.names)]
        else:
            observations = self.reader.materials(source, layouts, self.names, key=key)
        results = []
        for layout, obs in zip(layouts, observations, strict=True):
            if not np.array_equal(layout, obs.members) or not obs.field.valid[self.outlet, 0].all():
                raise ValueError("Changed material identity or missing outlet")
            local, temperature, weights = interior_temperatures(obs, self.names, domain=DOMAIN)
            row = interior_summary(local, temperature)
            flux = DY * obs.field.values[self.outlet, 0].astype(float).sum()
            row["values"] = np.r_[row.pop("mean"), flux]
            if paths:
                weights.append(dict.fromkeys(self.outlet, 1 / len(self.outlet)))
                mass, distance = map(np.stack, zip(*(self.reader.mass(capture, w) for w in weights)))
                locations = np.vstack((self.centers, XY[self.outlet].mean(0)))
                row.update(receiver_mass=mass, receiver_distance=distance / diameter, mass=mass.sum(1),
                           distance=np.linalg.norm(locations[:, None] - layout[None, :, :2], axis=2) / diameter)
            results.append(row)
        return results
