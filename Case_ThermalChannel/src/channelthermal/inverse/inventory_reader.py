"""Sparse address-to-donor paths of the frozen full-access Thermal reader."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import coo_matrix

from honf_forward_core.interaction_reused_member_routing.anchored import observe_applied_address_reads

from .multiregion_reader import MultiregionReader
from .transport_reader import TransportObservation, _member_identity


@dataclass(frozen=True)
class InventoryObservation:
    """The present field and its actual query, receiver slot, donor slot paths.

    The donor axis concatenates the original M order and the native E order.
    E receivers have the same physical ID axis as E donors, but a path keeps
    receiver and donor identities separate. No source path belongs to a birth.
    """

    field: TransportObservation
    indices: np.ndarray
    coefficients: np.ndarray
    module_numeric_ids: np.ndarray
    environment_ids: np.ndarray
    environment_positions: np.ndarray
    environment_measure: np.ndarray
    stages: dict[str, str]
    audit: dict[str, float | int]


def _interpolate_paths(indices, coefficients, corners, weights, *, addresses, donors, native_count):
    """Apply the same stencil as the observation reader, before collapsing addresses."""
    if (native_count == len(corners) and np.array_equal(corners[:, 0], np.arange(native_count))
            and np.all(weights[:, 0] == 1)):
        return indices, coefficients
    groups = addresses * donors
    path_cols = indices[:, 1].astype(np.int64) * donors + indices[:, 2]
    raw = coo_matrix((coefficients, (indices[:, 0], path_cols)), shape=(native_count, groups)).tocsr()
    live = weights > 0
    rows = np.broadcast_to(np.arange(len(corners))[:, None], corners.shape)
    stencil = coo_matrix((weights[live], (rows[live], corners[live])), shape=(len(corners), native_count)).tocsr()
    sampled = (stencil @ raw).tocoo()
    return np.column_stack((sampled.row, sampled.col // donors, sampled.col % donors)), sampled.data


class _AddressCapture:
    """Keep only paths incident to the observation stencil and audit live coalescing."""

    def __init__(self, targets):
        self.lookup, self.positions, self.corners, self.weights = targets
        self.scene = None
        self.parts = []
        self.tiles = 0

    def __call__(self, prepared, query, reads, anchors, read_index, donor_slot, original, is_module,
                 coefficient, union_index, coalesced):
        self.tiles += 1
        if self.scene is None:
            self.scene = prepared.scene
            self.stages = {role: stage["stage_identity"] for role, stage in prepared.anchored_route_provenance.items()}
            self.stages["receiver_message"] = prepared.receiver_specific_message.stage_identity
            self.maximum_error = coefficient.new_zeros(())
            self.ids_match = torch.ones((), dtype=torch.bool, device=coefficient.device)
        batch, row, _ = reads.unbind(-1)
        targets = self.lookup[query.query_ids[batch, row]]
        seen = (targets[read_index] >= 0).nonzero(as_tuple=True)[0]
        read = read_index[seen]
        source_batch = batch[read]
        target = targets[read]
        receiver = anchors[read]
        donor = donor_slot[seen]
        values = coefficient[seen]
        groups = union_index[seen]
        # Every selected query uses the complete live union for its original
        # donors. Summing the captured pre-coalescing coefficients should give
        # the same value for each union key, before a stencil is ever applied.
        unique, inverse = torch.unique(groups, sorted=True, return_inverse=True)
        if unique.numel():
            reconstructed = values.new_zeros(len(unique)).index_add_(0, inverse, values)
            self.maximum_error = torch.maximum(self.maximum_error, (coalesced[unique] - reconstructed).abs().amax())
        scene = self.scene
        slots = torch.cat((scene.module_ids, scene.environment_ids), dim=-1)
        id_ok = slots[source_batch, donor] == original[seen]
        role_ok = (donor < scene.num_modules) == is_module[seen]
        present = torch.cat((scene.module_mask, scene.environment_mask), dim=-1)
        coords_ok = query.coordinates[source_batch, row[read]] == self.positions[target]
        self.ids_match.logical_and_((id_ok & role_ok & present[source_batch, donor]).all() & coords_ok.all())
        # Retain exact positive FP32 paths. Numerical zeros contribute no mass.
        positive = (values > 0).nonzero(as_tuple=True)[0]
        self.parts.append((torch.stack((source_batch, target, receiver, donor), -1)[positive].to(torch.int32),
                           values[positive]))

    def readout(self, observations):
        if self.scene is None or not bool(self.ids_match):
            raise ValueError("Native address capture lost original donor or query identity.")
        pre_error = float(self.maximum_error)
        if pre_error > 2e-7:
            raise ValueError(f"Address capture differs from native coalescing by {pre_error:.3g} before interpolation.")
        scene = self.scene
        all_indices = torch.cat([part[0] for part in self.parts]).cpu().numpy()
        all_values = torch.cat([part[1] for part in self.parts]).cpu().numpy()
        env_ids = scene.environment_ids.detach().cpu().numpy()
        env_xy = scene.environment_coordinates.detach().cpu().numpy()
        env_measure = scene.environment_measure.detach().cpu().numpy()
        module_ids = scene.module_ids.detach().cpu().numpy()
        corners, weights = self.corners.cpu().numpy(), self.weights.cpu().numpy()
        serialized = []
        for source_index, field in enumerate(observations):
            rows = all_indices[:, 0] == source_index
            indices = all_indices[rows, 1:]
            coefficient = all_values[rows]
            modules = len(field.member_ids)
            environment = len(env_ids[source_index])
            donors = modules + environment
            numeric_ids = module_ids[source_index, :modules]
            _, original_ids = _member_identity(field.member_ids, modules)
            if (not np.array_equal(numeric_ids, original_ids)
                    or not np.array_equal(env_ids[source_index], field.environment_ids)):
                raise ValueError("Address and coalesced capture do not share original member and environment IDs.")
            indices[:, 2] -= (indices[:, 2] >= scene.num_modules) * (scene.num_modules - modules)
            indices, coefficient = _interpolate_paths(indices, coefficient, corners, weights,
                                                       addresses=environment, donors=donors,
                                                       native_count=len(self.positions))
            order = np.lexsort((indices[:, 2], indices[:, 1], indices[:, 0]))
            indices, coefficient = indices[order], coefficient[order]
            flat = indices[:, 0] * donors + indices[:, 2]
            live = np.concatenate((field.module_coefficients, field.environment_coefficients), axis=1)
            check = np.bincount(flat, weights=coefficient, minlength=live.size).reshape(live.shape)
            errors = [float(np.max(np.abs(part))) for part in (
                check[:, :modules] - live[:, :modules], check[:, modules:] - live[:, modules:],
                check[:, :modules].sum(-1) - field.module_mass, check[:, modules:].sum(-1) - field.environment_mass,
            )]
            if not np.isfinite(coefficient).all() or max(errors) > 2e-7:
                raise ValueError(f"Sparse paths differ from applied donor coefficients or role masses: {errors}.")
            audit = dict(
                donor_error_before_interpolation=pre_error, M_donor_error=errors[0], E_donor_error=errors[1],
                M_mass_error=errors[2], E_mass_error=errors[3], omitted_mass=0.0,
                M_paths=int((indices[:, 2] < modules).sum()), E_paths=int((indices[:, 2] >= modules).sum()),
                E_rows_without_M=int(((field.environment_mass > 0) & (field.module_mass == 0)).sum()),
                tiles=self.tiles,
            )
            if max(len(field.fields), donors, environment) > np.iinfo(np.uint16).max:
                raise ValueError("Address capture axes exceed the compact Thermal storage range.")
            serialized.append(InventoryObservation(field, indices.astype(np.uint16), coefficient, numeric_ids,
                                                    env_ids[source_index], env_xy[source_index],
                                                    env_measure[source_index], dict(self.stages), audit))
        return serialized


class InventoryReader(MultiregionReader):
    """Capture actual M and E address paths during one full native read per layout."""

    capture_type = _AddressCapture

    def read(self, keys, members, reynolds, member_ids):
        captured = self.capture_type(self.native._capture_targets)
        with observe_applied_address_reads(captured):
            observations = super().read(keys, members, reynolds, member_ids)
        start = perf_counter()
        result = captured.readout(observations)
        self.native.last_batch_timing["address_readout"] = perf_counter() - start
        self.native.last_batch_timing["total"] += self.native.last_batch_timing["address_readout"]
        return result
