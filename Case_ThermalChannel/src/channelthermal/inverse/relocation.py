"""Two moving material interiors and one fixed outlet for guarded relocation."""
from itertools import count

import numpy as np

from honf_inverse_core.assembly.relocation import RelocationRequest

from .assembly_bank import DOMAIN
from .finite_request import interior_summary
from .frozen_design import ThermalChart, _material
from .material_observation import interior_temperatures
from .inventory_geometry import physical_identity
from .spatial_conditions import DY, XY


def cooling_request(priority):
    """Cool the selected disk by one unit, limiting warming and absolute flux change."""
    if priority not in (0, 1):
        raise ValueError("Choose one of the two named receivers")
    operator = -np.eye(3)[[priority, 1-priority, 2]] / np.array([1., .25, .09629155])[:, None]
    return RelocationRequest(operator, (False, True), 1.)


INTAKE = np.arange(len(XY)).reshape(DOMAIN["ny"], DOMAIN["nx"])[8:56, 120:128].reshape(8, 48)
INTAKE_PATCH = INTAKE.reshape(8, 6, 8)[:, 2:4, :4].reshape(8, 8)


def intake_request(target, protected, *, cooling=.5, device=0, protect_both=False):
    """Reduce weighted intake temperature while guarding cooling, speed and throughput.

    Fields are eight strip temperatures, eight mean streamwise velocities,
    two moving interior temperatures and the outlet flux, in that order.
    Set protect_both to limit warming on both named interiors independently.
    """
    weights = np.asarray([target, protected], dtype=float)
    if (weights.shape != (2, 8) or not np.isfinite(weights).all() or (weights < 0).any()
            or not (weights.sum(1) > 0).all() or device not in (0, 1)):
        raise ValueError("Expected two positive intake measures and a named protection")
    weights /= weights.sum(1, keepdims=True)
    rows = np.zeros((6, 19))
    rows[0, :8] = -weights[0] / cooling
    rows[1, :8] = -weights[1] / .25
    rows[2, 16 + device] = -1 / .25
    rows[3:5, 8:16] = weights / .03
    rows[5, 18] = -1 / .09629155
    two_sided = (False, False, False, False, True)
    if protect_both:
        other = np.zeros(19)
        other[16 + (1 - device)] = -1 / .25
        rows = np.vstack((rows, other))
        two_sided += (False,)
    return RelocationRequest(rows, two_sided, cooling)


def intake_summary(temperature, velocity):
    """Report strip means, integrated advective heat and within-strip peaks."""
    temperature, velocity = np.asarray(temperature, float), np.asarray(velocity, float)
    if (temperature.ndim != 2 or temperature.shape[0] != 8 or temperature.shape != velocity.shape
            or not np.isfinite(temperature).all() or not np.isfinite(velocity).all()):
        raise ValueError("Expected eight finite, equally sampled intake strips")
    return dict(strip_max=temperature.max(1), strip_heat=(temperature * velocity).mean(1),
                strips=np.r_[temperature.mean(1), velocity.mean(1)])


class CoolingObserver:
    """Bind a dense frozen reader and both original IDs before switching priorities."""

    def __init__(self, reader, source, receivers, *, key, intake=False, cumulative=False, patch=False):
        if reader.mode != "dense" or reader.query.batch_size < 8:
            raise ValueError("Use a dense reader with capacity for eight simultaneous layouts")
        if patch and not intake:
            raise ValueError("Thermal patches require intake observations")
        self.intake = intake
        self.patch = patch
        self.temperature_cells = INTAKE_PATCH if patch else INTAKE
        self.cumulative = cumulative
        self.names = tuple(receivers)
        self.last_work = {}
        if len(set(self.names)) != 2 or len(self.names) != 2:
            raise ValueError("Choose two distinct original member IDs")
        indices = [list(source["member_ids"]).index(name) for name in self.names]
        self.reader = reader
        self.key = key
        self.calls = count()
        nx = DOMAIN["nx"]
        self.outlet = np.arange(nx-1, len(XY), nx)
        self.chart = ThermalChart(source, self.outlet)
        self.indices = indices
        self.centers = self.chart.root[indices, :2]
        self.xy = self.chart.root[:, :2] / (2 * DOMAIN["module_radius"])
        self.available = np.flatnonzero(self.chart.active[:len(self.xy), :2].all(1)).tolist()

    def layout(self, delta):
        if self.cumulative:
            return self.chart.relocate(delta, cumulative=True)
        return self.chart.relocate(delta)

    def legal(self, delta):
        return self.layout(delta) is not None

    def physical_id(self, delta):
        layout = self.layout(delta)
        if layout is None:
            raise ValueError("Cannot identify an inadmissible displacement")
        return physical_identity(layout, self.chart.source["reynolds"])

    def read(self, deltas, paths=False):
        layouts = [self.layout(delta) for delta in deltas]
        if any(layout is None for layout in layouts):
            raise ValueError("Invalid cumulative edit")
        key = f"{self.key}:{next(self.calls)}"
        source = self.chart.source
        diameter = 2 * DOMAIN["module_radius"]
        if paths:
            if len(layouts) != 1 or (not self.intake and not np.array_equal(layouts[0], self.chart.root)):
                raise ValueError("Capture applied paths only at the unedited root")
            centers = layouts[0][self.indices, :2]
            distances = np.linalg.norm(XY[:, None] - centers[None], axis=2)
            cells = np.flatnonzero(distances.min(1) <= diameter/2)
            if self.intake:
                cells = np.union1d(cells, INTAKE)
                source = dict(source, members=layouts[0])
            capture = self.reader.paths(source, np.union1d(cells, self.outlet), key=key)
            observations = [_material(capture.field, source, self.names)]
        else:
            observations = self.reader.materials(source, layouts, self.names, key=key)
        results = []
        material_samples = 0
        for layout, obs in zip(layouts, observations, strict=True):
            if not np.array_equal(layout, obs.members) or not obs.field.valid[self.outlet, 0].all():
                raise ValueError("Changed material identity or missing outlet")
            local, temperature, weights = interior_temperatures(obs, self.names, domain=DOMAIN)
            material_samples += int(np.size(temperature))
            row = interior_summary(local, temperature)
            flux = DY * obs.field.values[self.outlet, 0].astype(float).sum()
            row["values"] = np.r_[row.pop("mean"), flux]
            if self.intake:
                if not obs.field.valid[INTAKE][:, :, [4, 0]].all():
                    raise ValueError("Missing outlet intake support")
                row.update(intake_summary(obs.field.values[INTAKE, 4], obs.field.values[INTAKE, 0]))
                readings = row.pop("strips")
                if self.patch:
                    temperature = obs.field.values[self.temperature_cells, 4].astype(float)
                    readings[:8] = temperature.mean(1)
                    row["patch_max"] = temperature.max(1)
                row["values"] = np.r_[readings, row["values"]]
                row["physical_id"] = physical_identity(layout, source["reynolds"])
            if paths:
                weights.append(dict.fromkeys(self.outlet, 1 / len(self.outlet)))
                mass, distance = map(np.stack, zip(*(self.reader.mass(capture, w) for w in weights)))
                locations = np.vstack((centers, XY[self.outlet].mean(0)))
                if self.intake:
                    strips = np.stack([self.reader.mass(capture, dict.fromkeys(cells, 1 / len(cells)))[0]
                                       for cells in INTAKE])
                    temperature_mass = strips
                    if self.patch:
                        temperature_mass = np.stack([self.reader.mass(capture, dict.fromkeys(cells, 1 / len(cells)))[0]
                                                     for cells in self.temperature_cells])
                    mass = np.concatenate((temperature_mass, strips, mass))
                    distance = np.broadcast_to(distance[0], mass.shape)
                    positions = XY[INTAKE].mean(1)
                    locations = np.vstack((XY[self.temperature_cells].mean(1), positions, locations))
                    row.update(receiver_xy=capture.environment_positions / diameter,
                               receiver_role=np.ones(len(capture.environment_ids), dtype=int),
                               measurement_xy=locations / diameter)
                    if self.patch:
                        row["intake_temperature_cells"] = self.temperature_cells.copy()
                    self.last_capture = capture
                row.update(receiver_mass=mass, receiver_distance=distance / diameter, mass=mass.sum(1),
                           distance=np.linalg.norm(locations[:, None] - layout[None, :, :2], axis=2) / diameter)
            results.append(row)
        native = getattr(self.reader, "native", None)
        self.last_work = dict(getattr(native, "last_batch_work", {}), material_readback_samples=material_samples)
        return results


def intake_context(prefix, *, xy, power, reynolds, **options):
    """Encode the channel intake, two named interiors and the fixed outlet in diameters."""
    from honf_inverse_core.assembly.relocation_context import physical_context

    xy = np.asarray(xy)
    diameter = 2 * DOMAIN["module_radius"]
    bounds = np.column_stack((xy[:, 0] - 1.45 / diameter, 10.55 / diameter - xy[:, 0],
                              xy[:, 1] - 1 / diameter, 5 / diameter - xy[:, 1]))
    strips = np.r_[np.tile(np.arange(8) + .5, 2) / 8 - .5, 0, 0, 0]
    measures = np.r_[np.full(16, .75 * 4.5 / 8 / diameter**2), np.full(2, np.pi * .35**2), 6 / diameter]
    return physical_context(prefix, xy=xy, bounds=bounds, power=power, flow=reynolds / 100,
                            quantities=np.array([0]*8 + [1]*8 + [0, 0, 2]), angles=np.zeros(19),
                            measures=measures, strips=strips, **options)
