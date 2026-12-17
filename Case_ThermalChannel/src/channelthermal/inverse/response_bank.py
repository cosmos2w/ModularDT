"""Read the shared Thermal finite-response bank without opening the teacher."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .assembly_bank import FIELD_CHANNELS
from .constrained_requests import CONTRAST_SUPPORTS, FIT_CONTRAST_SUPPORTS
from .local_assembly import QUERY_IDS, conditions
from .local_assembly_assessment import read_records
from .transport_reader import TransportObservation

SCHEMA = "thermal_signed_member_response_bank_v1"
OPERATION_SUPPORTS = tuple(
    (left, right, FIELD_CHANNELS.index(channel)) for left, right, channel in FIT_CONTRAST_SUPPORTS
)
FIELD_LABEL_MASK = np.ones((len(QUERY_IDS), len(FIELD_CHANNELS)), dtype=bool)
for _left, _right, _name in CONTRAST_SUPPORTS[len(FIT_CONTRAST_SUPPORTS) :]:
    FIELD_LABEL_MASK[[_left, _right], FIELD_CHANNELS.index(_name)] = False
FIELD_LABEL_MASK.setflags(write=False)
OPERATION_MATRIX = np.zeros((len(OPERATION_SUPPORTS), *FIELD_LABEL_MASK.shape), dtype=np.float64)
for _row, (_left, _right, _field) in enumerate(OPERATION_SUPPORTS):
    OPERATION_MATRIX[_row, [_left, _right], _field] = (1.0, -1.0)
OPERATION_MATRIX.setflags(write=False)


def response_scales(normalization):
    """Use the recorded FIT channel deviations and operation interquartile ranges."""
    field = np.asarray(normalization["physical"]["field_std"], dtype=np.float64)
    iqr = np.asarray(normalization["demand"]["difference_iqr"], dtype=np.float64)
    operation = np.asarray([iqr[left, right, channel] for left, right, channel in OPERATION_SUPPORTS])
    floor = 1e-8
    original = {"field": field, "operation": operation}
    floored = {
        kind: np.flatnonzero(~np.isfinite(values) | (values < floor)).tolist() for kind, values in original.items()
    }
    values = tuple(np.where(np.isfinite(value) & (value >= floor), value, floor) for value in original.values())
    return *values, {"floor_native_units": floor, "floored": floored}


def response_labels(base, child):
    """Return finite changes with an explicit mask for every saved field and operation."""
    valid = base.valid & child.valid & FIELD_LABEL_MASK
    delta = np.where(valid, child.fields.astype(np.float64) - base.fields.astype(np.float64), 0.0)
    operations = np.empty(len(OPERATION_SUPPORTS), dtype=np.float64)
    operation_valid = np.empty(len(OPERATION_SUPPORTS), dtype=bool)
    for index, (left, right, channel) in enumerate(OPERATION_SUPPORTS):
        operations[index] = delta[left, channel] - delta[right, channel]
        operation_valid[index] = valid[left, channel] and valid[right, channel]
    return delta, valid, np.where(operation_valid, operations, 0.0), operation_valid


@dataclass(frozen=True)
class ResponseBase:
    base_id: str
    partition: str
    population: str
    reynolds: float
    free: np.ndarray
    required_queries: tuple[str, ...]
    request_ids: tuple[str, ...]
    observation: TransportObservation

    @property
    def members(self):
        return self.observation.members

    @property
    def member_ids(self):
        return self.observation.member_ids

    @property
    def fields(self):
        return self.observation.fields

    @property
    def valid(self):
        return self.observation.valid

    @property
    def fluid(self):
        return self.observation.fluid

    @property
    def native_support(self):
        return self.observation.native_support

    @property
    def module_mass(self):
        return self.observation.module_mass

    @property
    def environment_mass(self):
        return self.observation.environment_mass

    @property
    def organization_available(self):
        return self.observation.organization_available

    @property
    def shares(self):
        return self.observation.shares

    @property
    def positions(self):
        return self.observation.positions

    @property
    def cell_ids(self):
        return self.observation.cell_indices

    @property
    def controls(self):
        return conditions(self.reynolds)


@dataclass(frozen=True)
class ResponseEdit:
    edit_id: str
    base_id: str
    family: str
    radius: float
    sign: int
    axis: str | None
    pair_id: str | None
    members: np.ndarray
    normalized_motion: np.ndarray
    fields: np.ndarray
    valid: np.ndarray
    fluid: np.ndarray
    native_support: np.ndarray
    field_delta: np.ndarray
    label_valid: np.ndarray
    operation_delta: np.ndarray
    operation_valid: np.ndarray


class ResponseBank:
    """Keep current-state tensors and private edit outcomes in distinct records."""

    @classmethod
    def load(cls, root):
        root = Path(root)
        bank = cls()
        bank.root = root
        bank.metadata = json.loads((root / "bank.json").read_text(encoding="utf-8"))
        if bank.metadata["schema"] != SCHEMA:
            raise ValueError("Unrecognized Thermal response bank schema")
        bank.audit = json.loads((root / "preparation.json").read_text(encoding="utf-8"))
        bank.base_attempts = tuple(read_records(root / "base_attempts.jsonl"))
        with np.load(root / "current_observations.npz", allow_pickle=False) as archive:
            current = dict(archive)
        with np.load(root / "edit_labels.npz", allow_pickle=False) as archive:
            labels = {name: archive[name] for name in archive.files if not name.startswith("scaled_")}
        bank.field_scales = np.asarray(bank.metadata["field_scales"], dtype=np.float64)
        bank.operation_scales = np.asarray(bank.metadata["operation_scales"], dtype=np.float64)
        bank.field_label_mask = FIELD_LABEL_MASK
        bank.operation_matrix = OPERATION_MATRIX
        bank.fit_diagnostic_ids = tuple(bank.metadata["fit_diagnostic_ids"])
        bank.requests = {row["request_id"]: row["request"] for row in read_records(root / "public_requests.jsonl")}
        bank.fit_pairs = tuple(bank.metadata["fit_pairs"])
        bank.dev_pairs = tuple(bank.metadata["dev_pairs"])
        bank.dev_joints = tuple(bank.metadata["dev_joints"])
        bank.bases = tuple(
            bank._load_base(record, current) for record in bank.base_attempts if record["status"] == "measured"
        )
        bank.base_by_id = {base.base_id: base for base in bank.bases}
        bank.edits = tuple(bank._load_edit(record, labels) for record in read_records(root / "usable_edits.jsonl"))
        by_base = defaultdict(list)
        for edit in bank.edits:
            by_base[edit.base_id].append(edit)
        bank.edits_by_base = {key: tuple(edits) for key, edits in by_base.items()}
        return bank

    @cached_property
    def edit_attempts(self):
        """Open detailed incidence only when requested by an audit."""
        return tuple(read_records(self.root / "edit_attempts.jsonl"))

    def _load_base(self, record, arrays):
        index, count = record["observation_row"], len(record["member_ids"])
        observation = TransportObservation(
            fields=arrays["fields"][index],
            valid=arrays["valid"][index],
            fluid=arrays["fluid"][index],
            native_support=arrays["native_support"][index],
            members=arrays["members"][index, :count],
            member_ids=tuple(record["member_ids"]),
            query_ids=tuple(self.metadata["query_ids"]),
            cell_indices=arrays["cell_indices"],
            positions=arrays["positions"],
            identity=self.metadata["teacher"],
            timing_seconds={},
            work={},
            shares=arrays["shares"][index, :, :count],
            module_mass=arrays["module_mass"][index],
            environment_mass=arrays["environment_mass"][index],
            organization_available=arrays["organization_available"][index],
        )
        return ResponseBase(
            record["base_id"],
            record["partition"],
            record["population"],
            record["reynolds"],
            arrays["free"][index, :count],
            tuple(record["required_queries"]),
            tuple(record["request_ids"]),
            observation,
        )

    def _load_edit(self, record, arrays):
        index = record["label_row"]
        count = len(self.base_by_id[record["base_id"]].member_ids)
        return ResponseEdit(
            record["edit_id"],
            record["base_id"],
            record["family"],
            record["radius"],
            record["sign"],
            record["axis"],
            record["pair_id"],
            arrays["members"][index, :count],
            arrays["normalized_motion"][index, :count],
            *[
                arrays[name][index]
                for name in (
                    "fields",
                    "valid",
                    "fluid",
                    "native_support",
                    "field_delta",
                    "label_valid",
                    "operation_delta",
                    "operation_valid",
                )
            ],
        )
