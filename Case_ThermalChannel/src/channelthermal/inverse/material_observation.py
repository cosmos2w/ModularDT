"""Observe temperatures that move with prescribed Thermal members."""

from dataclasses import dataclass

import numpy as np
import torch

from honf_inverse_core.assembly.field_encoding import FieldObservation
from honf_inverse_core.assembly.field_feedback_goals import FieldSupportUnavailable

from ..native_design import native_material_coordinates
from ..native_observations import interpolate_native, native_cell_center_stencil
from .field_reader import ProjectedValueReader, _ProjectedCapture
from .inventory_reader import _interpolate_paths
from .transport_reader import _member_identity


@dataclass(frozen=True, slots=True)
class ThermalMaterialObservation:
    """Paired coordinates and the native cell IDs and weights used for temperature."""

    field: FieldObservation
    corner_ids: np.ndarray
    corner_weights: np.ndarray
    members: np.ndarray
    member_ids: tuple
    native_count: int

    def applied_paths(self, captured, sites):
        """Interpolate the measured receiver and donor path weights for selected material rows."""
        native = captured.field
        if (native.member_ids != self.member_ids or not np.array_equal(native.members, self.members)
                or not np.array_equal(native.cell_indices, np.arange(self.native_count))):
            raise FieldSupportUnavailable("Material and captured paths must belong to the same full native scene")
        sites = np.asarray(sites, dtype=int)
        exterior_count = len(self.field.values) - len(self.corner_ids)
        if (sites.ndim != 1 or not len(sites) or len(set(sites)) != len(sites)
                or (sites < exterior_count).any() or (sites >= len(self.field.values)).any()
                or not self.field.valid[sites, 4].all()):
            raise FieldSupportUnavailable("Applied paths require distinct supported material rows")
        environment = len(captured.environment_ids)
        rows = sites - exterior_count
        paths, weights = _interpolate_paths(
            captured.indices, captured.coefficients, self.corner_ids[rows], self.corner_weights[rows],
            addresses=environment, donors=environment + len(self.member_ids), native_count=self.native_count,
        )
        paths[:, 0] = sites[paths[:, 0]]
        return paths, weights


def bind_material_temperature(native_fields, members, member_ids, *, domain, scenario,
                              requested_members=None, local_size=64, exterior=None):
    """Gather the dense-reader material stencil from a complete unmasked native read.

    Rows follow the requested member IDs across updates. With an exterior read,
    its fixed world rows lead the combined field in their original order.
    """
    nx, ny = (int(domain[name]) for name in ("nx", "ny"))
    lx, ly, radius = (float(domain[name]) for name in ("lx", "ly", "module_radius"))
    if nx < 2 or ny < 2 or min(lx, ly, radius) <= 0 or not np.isfinite([lx, ly, radius]).all():
        raise ValueError("Expected positive finite material geometry and a native cell map")
    native = np.asarray(native_fields)
    members = np.asarray(members, dtype=np.float64)
    if (native.shape != (nx * ny, 5) or not np.issubdtype(native.dtype, np.floating)
            or members.ndim != 2 or members.shape[1] != 3 or not len(members)
            or not np.isfinite(members).all()):
        raise ValueError("Expected unmasked native Thermal fields and physical [x, y, power] members")
    member_ids, _ = _member_identity(member_ids, len(members))
    requested = member_ids if requested_members is None else tuple(requested_members)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("Expected distinct requested Thermal members")
    slots = {identity: i for i, identity in enumerate(member_ids)}
    if not set(requested) <= slots.keys():
        raise FieldSupportUnavailable("A requested Thermal member is absent")
    centers = members[[slots[identity] for identity in requested], :2]
    local, local_model = native_material_coordinates(local_size)
    positions = (centers[:, None] + radius * local[None]).reshape(-1, 2)
    # Match the exact FP32 construction used for the dense model's material role.
    dtype = torch.from_numpy(native).dtype
    centers_model = torch.as_tensor(centers, dtype=dtype)
    points_model = centers_model[:, None] + torch.as_tensor(radius, dtype=dtype) * torch.from_numpy(local_model)[None]
    stencil = native_cell_center_stencil(points_model[None], points_model.new_tensor([[lx, ly]]), nx=nx, ny=ny)
    corners = stencil.indices[0].numpy()
    weights = stencil.weights[0].numpy()
    temperature = native[:, 4]
    finite = np.isfinite(temperature)
    safe = torch.from_numpy(np.where(finite, temperature, 0.))
    sampled = interpolate_native(safe[None, :, None], stencil)[0, :, 0].numpy()
    inset = np.array([lx / (2 * nx), ly / (2 * ny)])
    valid = (stencil.valid[0].numpy() & (finite[corners] | (weights == 0)).all(-1)
             & ((positions >= inset) & (positions <= [lx, ly] - inset)).all(-1))
    fields = np.zeros((len(positions), 5), dtype=native.dtype)
    fields[:, 4] = sampled
    factors = np.zeros(fields.shape, dtype=bool)
    factors[:, 4] = valid
    area = np.full(len(positions), (2 * radius / (local_size - 1)) ** 2)
    site_ids = tuple(f"{identity}:solid:{i}" for identity in requested for i in range(len(local)))
    owners = tuple(identity for identity in requested for _ in local)
    local_positions = np.tile(local, (len(requested), 1))
    frame = "thermal_material_disk"
    if exterior is not None:
        if (exterior.scenario != scenario or exterior.attachment_ids is not None or exterior.values.shape[1] != 5
                or exterior.positions.shape[1] != 2):
            raise FieldSupportUnavailable("Exterior support must be in the same scenario and fixed world frame")
        exterior_count = len(exterior.values)
        fields = np.concatenate((exterior.values, fields))
        factors = np.concatenate((exterior.valid, factors))
        positions = np.concatenate((exterior.positions, positions))
        area = np.concatenate((exterior.measure, area))
        site_ids = exterior.site_ids + site_ids
        owners = (None,) * exterior_count + owners
        local_positions = np.concatenate((np.zeros((exterior_count, 2)), local_positions))
        frame = exterior.frame
    field = FieldObservation(fields, factors, positions, area, site_ids, frame,
                             (scenario, lx, ly, nx, ny, radius), owners, local_positions)
    return ThermalMaterialObservation(field, corners, weights, members.copy(), member_ids, nx * ny)


class _MaterialCapture(_ProjectedCapture):
    def readout(self, observations):
        # Keep the decoded temperature beneath the solids before the
        # exterior observation contract masks and clears those cells.
        native = [item.fields for item in observations]
        return super().readout(observations), native


class ThermalMaterialReader(ProjectedValueReader):
    """Optionally return native fields from the same paid projected-value read."""

    capture_type = _MaterialCapture

    def read(self, keys, members, reynolds, member_ids, *, include_native=False):
        observations, native = super().read(keys, members, reynolds, member_ids)
        return (observations, native) if include_native else observations


def interior_temperatures(material, requested_members, *, domain, radius_fraction=.70):
    """Gather equal-area interior samples and their native quadrature for applied paths.

    The enclosing disk uses unit-radius local coordinates. A nonzero corner
    outside the named solid invalidates the observation, even if it is inside
    a different solid. The final rows of the field are the attached samples.
    """
    if not 0. < radius_fraction <= 1.:
        raise ValueError("Expected a positive fraction of the module radius")
    names = tuple(requested_members)
    count = len(material.corner_ids)
    if not names or len(set(names)) != len(names) or count % len(names):
        raise ValueError("Expected the distinct attached member IDs in observation order")
    field = material.field
    n = count // len(names)
    if field.attachment_ids[-count:] != tuple(name for name in names for _ in range(n)):
        raise ValueError("Material support and original member IDs disagree")
    local = field.local_positions[-count:].reshape(len(names), n, 2)
    selected = np.linalg.norm(local[0], axis=1) <= radius_fraction
    if not selected.any() or not (local == local[0]).all():
        raise FieldSupportUnavailable("Expected a shared interior stencil with positive measure")
    retained = np.tile(selected, len(names))
    if not field.valid[-count:, 4][retained].all():
        raise FieldSupportUnavailable("A required material sample is invalid")
    corners = material.corner_ids[retained].reshape(len(names), -1, 4)
    weights = material.corner_weights[retained].reshape(corners.shape)
    nx, ny = domain["nx"], domain["ny"]
    xy = (np.stack((corners % nx, corners // nx), axis=-1) + .5) * [domain["lx"]/nx, domain["ly"]/ny]
    centers = material.members[[material.member_ids.index(name) for name in names], :2]
    radii = np.linalg.norm(xy - centers[:, None, None, :], axis=-1)
    if ((weights != 0.) & (radii > domain["module_radius"])).any():
        raise FieldSupportUnavailable("A weighted native cell falls outside its named solid")
    quadrature = []
    for index, coeff in zip(corners, weights, strict=True):
        total = np.bincount(index.ravel(), weights=coeff.ravel()) / len(index)
        active = np.flatnonzero(total)
        quadrature.append(dict(zip(active.tolist(), total[active].tolist(), strict=True)))
    return local[0, selected], field.values[-count:, 4][retained].reshape(len(names), -1), quadrature
