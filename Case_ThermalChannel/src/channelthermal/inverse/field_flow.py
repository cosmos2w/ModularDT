"""Bind the shared field-edit flow to native Thermal observations and constraints."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from honf_inverse_core.assembly.field_encoding import (
    ALIGNED_RESPONSE, DERIVATIVE, ORGANIZED, FieldDerivatives, FieldObservation, FieldPaths, FieldScene,
    prepare_field_scene, prepare_response_scene,
)
from honf_inverse_core.assembly.field_recipes import DONOR_CONTROL
from honf_inverse_core.assembly.spatial_conditions import SpatialCondition

from .inventory_encoding import CAPACITY, CENTER, RANGE, SLOTS, source_arrays
from .inventory_routes import DOMAIN
from .inventory_solver import physical_identity
from .joint_chart import chart
from .spatial_conditions import AREA, FACTOR_MASK, XY


def thermal_field_observation(observation, *, reynolds=None):
    """Keep native fields, masks, measures and source-independent frame identity."""
    current = observation.field
    if (current.fields.shape != FACTOR_MASK.shape or not np.array_equal(current.positions, XY)
            or not np.array_equal(current.cell_indices, np.arange(len(XY)))):
        raise ValueError("Field edits require all Thermal native cells in their physical order")
    valid = current.valid & FACTOR_MASK & np.isfinite(current.fields)
    return FieldObservation(current.fields, valid, XY, np.full(len(XY), AREA),
                            site_ids=tuple(current.cell_indices), frame="thermal_native_cell_centers",
                            scenario=None if reynolds is None else float(reynolds))


@dataclass(frozen=True)
class ThermalFieldBinding:
    """One immutable current observation with its same-count edit chart."""

    source: dict
    prepared: object
    reference: np.ndarray
    projector: np.ndarray
    scales: np.ndarray
    padded_scales: np.ndarray
    final: np.ndarray
    active: np.ndarray
    derivatives: Callable[[SpatialCondition], FieldDerivatives] | None = None

    def pack(self, request):
        derivative = None if self.derivatives is None else self.derivatives(request.hard)
        return self.prepared.pack(request, derivative=derivative)

    def decode(self, request, standardized, *, slot=0):
        from .field_correction import projected_draws

        standardized = np.asarray(standardized)
        if standardized.shape != self.reference.shape or not np.isfinite(standardized).all():
            raise ValueError("Expected one finite displacement per current Thermal axis")
        return projected_draws(
            self.source, request.hard, self.padded_scales, [standardized], first_slot=slot,
        )[0]["initial"]

    def realize(self, request, projected_members, *, slot=0):
        from .field_correction import _realized

        projected_members = np.asarray(projected_members, dtype=float)
        if projected_members.shape != self.reference.shape:
            raise ValueError("Expected a projected layout with the incumbent member order")
        padded = np.zeros((SLOTS, 3))
        padded[self.final] = projected_members
        return _realized(self.source, self.final, self.active, padded, XY[list(request.hard.required_sites)], slot)


def prepare_thermal_field(snapshot, normalization, *, contrast=None, treatment=ORGANIZED, derivatives=None,
                          relation_seed=None, projected_values=None, response_treatment=None):
    """Reuse the FP64 inventory chart without a birth slot in the learned action."""
    source, observed = snapshot.source, snapshot.observation
    if (treatment == DERIVATIVE) != (derivatives is not None):
        raise ValueError("Only the derivative-assisted configuration requires source derivatives")
    observation = thermal_field_observation(observed, reynolds=source["reynolds"])
    inputs = source_arrays(source)
    members = np.asarray(source["members"])
    count = len(members)
    active = inputs["free"]
    final = np.arange(SLOTS) < count
    coordinate_scale = np.broadcast_to(np.asarray(normalization["coordinate_scales"], dtype=float), (SLOTS, 3))
    reference, projection = chart(source, final, active, coordinate_scale)
    axes = members.size
    projector = projection[:axes, :axes]
    paths, measure, geometry_length = _thermal_paths(observed, count, contrast, projected_values)
    scales = coordinate_scale[:count]
    scene = FieldScene(
        observation, inputs["members"][:count, :-1], members[:, :2], active[:count], scales, projector,
        observed.environment_positions, paths, context=inputs["context"][[0, 1, 2, 3, 5, 6]],
        member_ids=tuple(source["member_ids"]), position_scale=DOMAIN,
        field_scale=normalization["field_std"], field_center=normalization["field_mean"],
        geometry_length=geometry_length,
        receiver_measure=measure, owner_classes=np.asarray(source["locked_survival"]),
        axis_reference=(reference[:count] - CENTER) / RANGE,
        contrast_heads=None if contrast is not None else normalization.get("contrast_heads", 4),
    )
    key = source.get("capture_id", source.get("source_id", ""))
    if treatment == DONOR_CONTROL:
        if relation_seed is None:
            raise ValueError("Reassignment requires the matched model seed")
        key = (key, int(relation_seed))
    prepared = prepare_field_scene(scene, treatment, key=key)
    if response_treatment is not None:
        response = prepare_thermal_response_scene(
            snapshot, normalization, contrast=contrast, projected_values=projected_values,
            treatment=response_treatment, relation_seed=0 if relation_seed is None else relation_seed,
            _observation=observation, _paths=(paths, measure, geometry_length),
        )
        prepared.attach_response(response)
    return ThermalFieldBinding(
        source, prepared, reference[:count], projector, scales, coordinate_scale, final, active, derivatives,
    )


def _thermal_paths(observed, count, contrast, projected_values):
    measure = np.asarray(observed.environment_measure, dtype=float)
    positive = measure[measure > 0.]
    contrast_valid = None
    if contrast is not None:
        contrast = np.asarray(contrast)
        if contrast.ndim != 3 or contrast.shape[:2] != (len(observed.environment_ids), count):
            raise ValueError("Captured contrast does not share the native Thermal receiver and module indices")
        contrast_valid = np.full(contrast.shape[:2], bool(len(positive)))
    paths = FieldPaths(observed.indices, observed.coefficients, contrast, contrast_valid,
                       environment_donors=observed.environment_positions, projected_values=projected_values)
    return paths, measure, np.sqrt(np.median(positive) / DOMAIN.prod()) if len(positive) else None


def prepare_thermal_response_scene(snapshot, normalization, *, contrast=None, projected_values=None,
                                   treatment=ALIGNED_RESPONSE, relation_seed=0, _observation=None, _paths=None):
    """Prepare steady Thermal physics from the current prescribed flow and actual heater state."""
    source, observed = snapshot.source, snapshot.observation
    members = np.asarray(source["members"], dtype=float)
    count = len(members)
    observation = (_observation if _observation is not None
                   else thermal_field_observation(observed, reynolds=source["reynolds"]))
    paths, measure, geometry_length = (_paths if _paths is not None
                                       else _thermal_paths(observed, count, contrast, projected_values))
    positions = members[:, :2]
    separation = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    np.fill_diagonal(separation, 99.)
    space = (separation.min(-1) - 1.1) / 4.
    physical_axes = np.ones_like(members, dtype=bool)
    attributes = (members - CENTER) / RANGE
    # Retain matched widths. The available axes and member type describe heaters,
    # including the power coordinate when a designer temporarily locks it.
    descriptors = np.column_stack((attributes, physical_axes, np.ones(count), np.zeros(count), space))
    context = np.array([source["reynolds"] / 100., count / CAPACITY, members[:, 2].sum() / 12., 0., 0., 0.])
    scales = np.broadcast_to(np.asarray(normalization["coordinate_scales"], dtype=float), (SLOTS, 3))[:count]
    scene = FieldScene(
        observation, descriptors, positions, physical_axes, scales, np.eye(members.size),
        observed.environment_positions, paths, context=context, member_ids=tuple(source["member_ids"]),
        position_scale=DOMAIN, field_scale=normalization["field_std"], field_center=normalization["field_mean"],
        geometry_length=geometry_length, receiver_measure=measure, axis_reference=attributes,
        contrast_heads=None if contrast is not None else normalization.get("contrast_heads", 4),
    )
    key = (physical_identity(members, source["reynolds"], unordered=True), int(relation_seed))
    return prepare_response_scene(scene, treatment, key=key)


def predict_thermal_response(predictor, snapshot, normalization, child_members, *, contrast=None,
                             projected_values=None, site_ids=None, site_chunk=256, action_chunk=8):
    """Predict native signed changes for supplied realized layouts on this current observation."""
    import torch

    from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites

    encoder, decoder, metadata = predictor
    for scale in ("coordinate_scales", "field_std", "field_mean"):
        if not np.array_equal(normalization[scale], metadata["normalization"][scale]):
            raise ValueError(f"Thermal response inference normalization differs for {scale}")
    if metadata["physical_view"]:
        prepared = prepare_thermal_response_scene(
            snapshot, normalization, contrast=contrast, projected_values=projected_values,
            treatment=metadata["relation_treatment"], relation_seed=metadata["seed"],
        )
    else:
        prepared = prepare_thermal_field(snapshot, normalization, contrast=contrast,
                                        projected_values=projected_values).prepared
    origin = np.asarray(snapshot.source["members"], dtype=float)
    children = np.asarray(child_members, dtype=float)
    if children.ndim != 3 or children.shape[1:] != origin.shape or not np.isfinite(children).all():
        raise ValueError("Expected finite realized Thermal layouts in the parent's member order")
    indices = np.arange(len(prepared.position)) if site_ids is None else np.asarray(site_ids, dtype=int)
    if (indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(prepared.position))
            or site_chunk < 1 or action_chunk < 1):
        raise ValueError("Expected native site indices and positive inference chunk sizes")
    valid = np.broadcast_to(prepared.observation.valid[indices], (len(children), len(indices), len(prepared.field_scale)))
    changes = np.empty(valid.shape, dtype=float)
    device = next(encoder.parameters()).device
    actions = torch.as_tensor((children - origin) / prepared.scales, dtype=torch.float32, device=device)[None]
    with torch.inference_mode():
        for first in range(0, len(indices), site_chunk):
            sites = indices[first:first + site_chunk]
            batch = stack_effect_sites([prepared], [sites], device=device,
                                       receiver_value_dim=metadata["dimensions"]["receiver_value_dim"])
            features = encoder(batch)
            for start in range(0, len(children), action_chunk):
                part = actions[:, start:start + action_chunk]
                estimate = decoder(encoder, batch, part, features=features)[0].cpu().numpy()
                changes[start:start + len(part[0]), first:first + len(sites)] = estimate * prepared.field_scale
    return np.where(valid, changes, np.nan), valid


class ThermalFieldDerivatives:
    """Read the frozen local derivatives only when fitting the matched assisted control."""

    def __init__(self, snapshot, guidance, cache_root):
        from .joint_response import Potential

        self.observation = thermal_field_observation(snapshot.observation, reynolds=snapshot.source["reynolds"])
        self.gradient = Potential(snapshot.source, guidance).cache(cache_root, self.observation.valid)
        self.count = len(snapshot.source["members"])

    def __call__(self, hard):
        from .joint_response import contract

        derivatives, available = zip(*(contract(row, self.observation.values, self.gradient)
                                       for row in hard.rows), strict=True)
        return FieldDerivatives(np.asarray(derivatives)[:, :self.count], np.asarray(available))
