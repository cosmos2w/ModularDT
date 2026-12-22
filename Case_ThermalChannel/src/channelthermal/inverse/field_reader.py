"""Bind current-source receiver contrasts to Thermal applied paths, without child inputs."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.field_relations import check_message, receiver_contrasts

from .inventory_reader import _AddressCapture, InventoryReader
from .spatial_reader import SpatialReader, visible_observation


class _ContrastCapture(_AddressCapture):
    contrast = None

    def observe_receiver_message(self, prepared, query, message, *edges):
        if self.contrast is None:
            self.contrast = receiver_contrasts(prepared)
            self.errors = []
            self.stage = prepared.receiver_specific_message.stage_identity
        if self.scene is not prepared.scene or self.stage != prepared.receiver_specific_message.stage_identity:
            raise ValueError("Receiver message and address paths have different scene or stage")
        self.errors.append(check_message(prepared, query, message, self.contrast, *edges))

    def readout(self, observations):
        if self.contrast is None or len(self.errors) != self.tiles:
            raise ValueError("The current reader did not expose each applied receiver message")
        error = max(float(value) for value in self.errors)
        contrasts = self.contrast.cpu().numpy()
        result = []
        for obs, gamma in zip(super().readout(observations), contrasts, strict=True):
            if obs.stages["receiver_message"] != self.stage:
                raise ValueError("Receiver stage identity changed")
            audit = dict(obs.audit, message_max_abs_error=error, heads=int(gamma.shape[-1]))
            result.append((visible_observation(replace(obs, audit=audit)),
                           gamma[:, :len(obs.module_numeric_ids)].copy()))
        return result


class ContrastReader(SpatialReader):
    """One charged read of all native sites with applied paths and final E-from-M contrasts."""

    capture_type = _ContrastCapture

    def read(self, keys, members, reynolds, member_ids):
        return InventoryReader.read(self, keys, members, reynolds, member_ids)


def _identity(observation):
    return dict(modules=observation.module_numeric_ids, environment=observation.environment_ids,
                measure=observation.environment_measure, positions=observation.environment_positions,
                members=observation.field.members, stage=observation.stages["receiver_message"])


def save_contrast(root, source_id, observation, gamma):
    folder = Path(root) / "contrasts"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (source_id + ".npz")
    with path.with_suffix(".tmp").open("xb") as stream:
        np.savez(stream, gamma=gamma, **_identity(observation))
    path.with_suffix(".tmp").replace(path)


def load_contrast(root, source_id, observation):
    with np.load(Path(root) / "contrasts" / (source_id + ".npz"), allow_pickle=False) as data:
        for key, expected in _identity(observation).items():
            if not np.array_equal(expected, data[key]):
                raise ValueError(f"Receiver contrast differs in {key} for {source_id}")
        gamma = data["gamma"]
    if gamma.shape[:2] != (len(observation.environment_ids), len(observation.module_numeric_ids)):
        raise ValueError("Receiver contrast dimensions differ from the captured scene")
    return gamma


class _ProjectedCapture(_ContrastCapture):
    """Retain one value per donor and head. Queries only verify the reconstruction."""

    def observe_receiver_message(self, prepared, query, message, *edges):
        from honf_inverse_core.assembly.field_relations import check_projected_message, projected_donor_values

        if self.contrast is None:
            self.projected = projected_donor_values(prepared)
            self.projected_errors = []
        super().observe_receiver_message(prepared, query, message, *edges)
        error = check_projected_message(query, message, self.contrast, self.projected, *edges)
        self.projected_errors.append(error)

    def readout(self, observations):
        values = self.projected.cpu().numpy()
        error = max(map(float, self.projected_errors))
        return [(replace(obs, audit=dict(obs.audit, projected_message_max_abs_error=error)), gamma,
                 value[:len(obs.module_numeric_ids)].copy())
                for (obs, gamma), value in zip(super().readout(observations), values, strict=True)]


class ProjectedValueReader(ContrastReader):
    """Read native fields, applied path contrasts and detached module values together."""

    capture_type = _ProjectedCapture


def save_projected_values(root, source_id, observation, values):
    folder = Path(root) / "projected_values"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (source_id + ".npz")
    if path.exists():
        raise FileExistsError(path)
    with path.with_suffix(".tmp").open("xb") as stream:
        np.savez(stream, values=values, **_identity(observation))
    path.with_suffix(".tmp").replace(path)


def load_projected_values(root, source_id, observation):
    with np.load(Path(root) / "projected_values" / (source_id + ".npz"), allow_pickle=False) as data:
        for key, expected in _identity(observation).items():
            if not np.array_equal(expected, data[key]):
                raise ValueError(f"Projected values differ in {key} for {source_id}")
        values = data["values"]
    if values.ndim != 3 or values.shape[0] != len(observation.module_numeric_ids) or not np.isfinite(values).all():
        raise ValueError("Invalid projected donor values")
    return values
