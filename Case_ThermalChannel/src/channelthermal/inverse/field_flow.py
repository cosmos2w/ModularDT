"""Bind the shared field-edit flow to native Thermal observations and constraints."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from honf_inverse_core.assembly.field_encoding import (
    DERIVATIVE, ORGANIZED, FieldDerivatives, FieldObservation, FieldPaths, FieldScene, prepare_field_scene,
)
from honf_inverse_core.assembly.field_recipes import DONOR_CONTROL
from honf_inverse_core.assembly.spatial_conditions import SpatialCondition

from .inventory_encoding import CENTER, RANGE, SLOTS, source_arrays
from .inventory_routes import DOMAIN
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
                          relation_seed=None, projected_values=None):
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
    contrast_valid = None
    measure = np.asarray(observed.environment_measure, dtype=float)
    positive_measure = measure[measure > 0]
    if contrast is not None:
        contrast = np.asarray(contrast)
        if contrast.shape[:2] != (len(observed.environment_ids), count) or contrast.ndim != 3:
            raise ValueError("Captured contrast does not share the native Thermal receiver and module indices")
        # The Thermal native adapter marks every environment record present.
        # Positive measures define the receiver mean, not the available receivers.
        contrast_valid = np.full(contrast.shape[:2], bool(len(positive_measure)))
    paths = FieldPaths(observed.indices, observed.coefficients, contrast, contrast_valid,
                       environment_donors=observed.environment_positions, projected_values=projected_values)
    scales = coordinate_scale[:count]
    scene = FieldScene(
        observation, inputs["members"][:count, :-1], members[:, :2], active[:count], scales, projector,
        observed.environment_positions, paths, context=inputs["context"][[0, 1, 2, 3, 5, 6]],
        member_ids=tuple(source["member_ids"]), position_scale=DOMAIN,
        field_scale=normalization["field_std"], field_center=normalization["field_mean"],
        geometry_length=np.sqrt(np.median(positive_measure) / DOMAIN.prod()) if len(positive_measure) else None,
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
    return ThermalFieldBinding(
        source, prepared, reference[:count], projector, scales, coordinate_scale, final, active, derivatives,
    )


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
