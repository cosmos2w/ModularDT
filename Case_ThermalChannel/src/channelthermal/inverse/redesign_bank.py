"""Read the Round 6 Thermal FIT bank and its independent development references."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np

from .local_assembly import AXIS_LENGTHS, ThermalLocalCompiler, conditions
from .local_assembly_assessment import read_records
from .redesign_bank_arrays import take_npz_rows
from .redesign_bank_capture import OBSERVATION_COLUMNS, SCHEMA, file_receipt
from .redesign_bank_plan import position_distance, read_json
from .response_bank import FIELD_LABEL_MASK, OPERATION_MATRIX, response_scales
from .transport_geometry import MEMBER_RANGE
from .transport_reader import TransportObservation


def proposal_site_mask(required_indices, positions, mode="plus_eight"):
    """Seed the proposal locations with required sites and add farthest neutral sites by geometry."""
    position = np.asarray(positions, dtype=float) / np.asarray(AXIS_LENGTHS)
    required = np.asarray(tuple(required_indices), dtype=np.int64)
    if position.ndim != 2 or position.shape[1] != 2 or not np.isfinite(position).all():
        raise ValueError("Thermal proposal sites need finite physical coordinates")
    if mode not in ("required", "plus_eight", "all") or np.any(required < 0) or np.any(required >= len(position)):
        raise ValueError("Expected native proposal sites and required, plus_eight, or all")
    selected = np.zeros(len(position), dtype=bool)
    selected[required] = True
    if mode == "all":
        selected[:] = True
    elif mode == "plus_eight":
        pair_distance = ((position[:, None, :] - position[None, :, :]) ** 2).sum(-1)
        nearest = pair_distance[:, selected].min(axis=1) if selected.any() else np.full(len(position), np.inf)
        for _ in range(min(8, int((~selected).sum()))):
            key = np.where(selected, -np.inf, nearest).argmax()
            selected[key] = True
            nearest = np.minimum(nearest, pair_distance[:, key])
    return selected


@dataclass(frozen=True)
class PhysicalObservation:
    fields: np.ndarray
    valid: np.ndarray
    fluid: np.ndarray
    native_support: np.ndarray
    physical_id: str


@dataclass(frozen=True)
class RedesignState:
    state_id: str
    root_id: str
    owner_id: str
    role: str
    population: str
    depth: int
    reynolds: float
    free: np.ndarray
    required_queries: tuple[str, ...]
    observation: TransportObservation
    physical: PhysicalObservation | None
    physical_id: str | None = None

    @property
    def members(self):
        return self.observation.members

    @property
    def member_ids(self):
        return self.observation.member_ids

    @property
    def controls(self):
        return conditions(self.reynolds)


@dataclass(frozen=True)
class RedesignAction:
    action_id: str
    base_id: str
    child_id: str
    family: str
    kind: str
    comparison: str
    provenance: str
    motion: np.ndarray
    proposed_motion: np.ndarray | None
    distance: float
    response_valid: np.ndarray | None = None
    operation_valid: np.ndarray | None = None


def _observation(record, arrays, index, plan):
    members = np.asarray(record["members"], dtype=float)
    values = {column: arrays[column][index] for column in OBSERVATION_COLUMNS if column in arrays}
    if "shares" in values:
        values["shares"] = values["shares"][:, :len(members)]
    return TransportObservation(
        **values, members=members, member_ids=tuple(record["member_ids"]), query_ids=tuple(plan["query_ids"]),
        positions=np.asarray(plan["positions"], dtype=float), cell_indices=np.asarray(plan["cell_indices"], dtype=np.int64),
        identity=plan["teacher"], timing_seconds={}, work={},
    )


def _array_or_none(record, name, dtype):
    value = record.get(name)
    return None if value is None else np.asarray(value, dtype=dtype)


def _action(record):
    return RedesignAction(
        **{name: record[name] for name in ("action_id", "base_id", "child_id", "family", "kind", "comparison", "provenance")},
        motion=np.asarray(record["motion"], dtype=float), proposed_motion=_array_or_none(record, "proposed_motion", float),
        distance=float(record["distance"]), response_valid=_array_or_none(record, "response_valid", bool),
        operation_valid=_array_or_none(record, "operation_valid", bool),
    )


def _state(record, observation, physical):
    names = ("state_id", "root_id", "owner_id", "role", "population", "depth", "reynolds", "physical_id")
    return RedesignState(**{name: record[name] for name in names}, observation=observation,
                         free=np.asarray(record["free"], dtype=bool), required_queries=tuple(record["required_queries"]),
                         physical=physical)


def _load_physical(path, plan, include_calibration):
    """Read only the physical roles requested by the caller."""
    if path is None:
        return {}, {"reference_cache_unbound": len(plan["cases"])}
    expected = {row["id"]: row for row in plan["cases"]}
    cells = np.asarray(plan["cell_indices"], dtype=np.int64)
    labels, counts = {}, Counter()
    with h5py.File(path, "r") as archive:
        if not np.array_equal(archive["positions"][...], plan["positions"]) or not np.array_equal(archive["query_cell_indices"][...], cells):
            raise ValueError("The solver cache uses different physical observation coordinates")
        if set(archive["cases"].keys()) - expected.keys():
            raise ValueError("The independent reference cache contains inputs outside the development plan")
        for key, record in expected.items():
            role = record["role"]
            if role == "calibration" and not include_calibration:
                counts["calibration_not_opened"] += 1
                continue
            if role not in ("learning", "calibration") or record["root_id"] in plan["terminal_ids"]:
                raise ValueError(f"Physical label {key} is outside its permitted role")
            group = archive["cases"].get(key)
            if group is None:
                counts[f"{role}_unresolved"] += 1
                continue
            reynolds = group.attrs["reynolds"]
            if reynolds != record["re"] or not np.array_equal(group["members"][...], record["members"]):
                raise ValueError(f"Solver labels do not belong to the planned state {key}")
            fields = group["query_fields"][...]
            fluid = group["query_fluid"][...].astype(bool)
            if fields.shape != FIELD_LABEL_MASK.shape or fluid.shape != (len(cells),):
                raise ValueError(f"The solver result changed the physical query or field dimensions at {key}")
            valid = np.isfinite(fields) & fluid[:, None] & FIELD_LABEL_MASK
            labels[key] = PhysicalObservation(fields, valid, fluid, fluid, key)
            counts[f"{role}_measured"] += 1
    return labels, dict(counts)


class RedesignBank:
    """Serve native current observations and explicit finite-action labels by identity."""

    @classmethod
    def load(cls, root, *, include_calibration=False, include_physical=True):
        root = Path(root)
        metadata = read_json(root / "bank.json")
        if metadata["schema"] != SCHEMA:
            raise ValueError("Unrecognized Round 6 Thermal bank schema")
        plan_path = Path(metadata["plan"])
        if (file_receipt(plan_path) != metadata["plan_receipt"]
                or file_receipt(root / "observations.npz") != metadata["observations_receipt"]
                or file_receipt(root / "inherited_rollout.json") != metadata["inherited_rollout_receipt"]):
            raise ValueError("A frozen Round 6 bank constituent changed after capture")
        plan = read_json(plan_path)
        rollout = read_json(root / "inherited_rollout.json")
        references, counts = _load_physical(metadata["physical"], plan, include_calibration) if include_physical else ({}, {})
        bank = cls()
        bank.root = root
        bank.metadata = {**metadata, "teacher": plan["teacher"], "physical_resolution": counts}
        if include_physical and metadata["physical"] is not None:
            bank.metadata["physical_receipt"] = file_receipt(metadata["physical"])
        bank.normalization = plan["normalization"]
        bank.operation_matrix = OPERATION_MATRIX
        bank.field_label_mask = FIELD_LABEL_MASK
        bank.field_scales, bank.operation_scales, bank.scale_receipt = response_scales(bank.normalization)
        bank.root_states = plan["root_states"]
        bank.tasks_by_root = plan["tasks_by_root"]
        bank.monitor_ids = {key: tuple(values) for key, values in plan["monitor_ids"].items()}
        bank.mixed = {key: tuple(tuple(ids) for ids in values) for key, values in plan["mixed"].items()}
        bank.successors = {key: tuple(values) for key, values in plan["successors"].items()}
        bank.calibration_paths = {key: tuple(values) for key, values in plan["calibration_paths"].items()}
        bank.terminal_ids = tuple(plan["terminal_ids"])
        bank.witness_component = plan["witness_component"]
        bank.compiler = ThermalLocalCompiler(plan["round1"], bank.normalization["physical"])
        bank.states, bank.actions = {}, {}
        bank.failed_actions = tuple(row for row in plan["actions"].values() if row["child_id"] is None)
        bank._import_inherited(plan, references)
        bank._import_capture(root, plan, rollout, references)
        by_base = defaultdict(list)
        for action in bank.actions.values():
            by_base[action.base_id].append(action)
        bank.actions_by_state = {key: tuple(values) for key, values in by_base.items()}
        bank.metadata["state_counts"] = dict(Counter(state.role for state in bank.states.values()))
        bank.metadata["action_provenance_counts"] = dict(Counter(row.provenance for row in bank.actions.values()))
        return bank

    def _import_inherited(self, plan, references):
        original = Path(plan["round5"]) / "bank"
        old = read_json(original / "bank.json")
        if old["teacher"] != plan["teacher"] or old["physical_normalization"] != self.normalization["physical"]:
            raise ValueError("The inherited measurement identity changed")
        root_rows = [row for row in read_records(original / "base_attempts.jsonl")
                     if row["partition"] == "FIT" and row["base_id"] in self.root_states]
        if len(root_rows) != len(self.root_states):
            raise ValueError("A planned FIT root is absent from the inherited measurement bank")
        measured = take_npz_rows(original / "current_observations.npz", (*OBSERVATION_COLUMNS, "members", "free"),
                                 [row["observation_row"] for row in root_rows])
        for index, row in enumerate(root_rows):
            key = row["base_id"]
            record = plan["states"][self.root_states[key]]
            count = len(record["member_ids"])
            if (row["status"] != "measured" or tuple(row["member_ids"]) != tuple(record["member_ids"])
                    or not np.array_equal(measured["members"][index, :count], record["members"])
                    or not np.array_equal(measured["free"][index, :count], record["free"])):
                raise ValueError(f"The archived root {key} does not match its accepted physical records")
            observation = _observation(record, measured, index, plan)
            self.states[key] = _state(record, observation, references.get(record["physical_id"]))
        rows = [row for row in read_records(original / "usable_edits.jsonl") if row["base_id"] in self.states]
        columns = ("fields", "valid", "fluid", "native_support", "members", "normalized_motion", "label_valid", "operation_valid")
        labels = take_npz_rows(original / "edit_labels.npz", columns, [row["label_row"] for row in rows])
        for index, row in enumerate(rows):
            key = row["base_id"]
            base = self.states[key]
            if row["family"] == "hold" and f"{key}:hold" in plan["actions"]:
                continue
            child_id = key if row["family"] == "hold" else f"{row['edit_id']}:inherited_result"
            child_members = labels["members"][index, :len(base.member_ids)]
            if child_id != key:
                record = {**plan["states"][key], "state_id": child_id, "depth": 1,
                          "members": child_members, "physical_id": None}
                observation = _observation(record, labels, index, plan)
                self.states[child_id] = _state(record, observation, None)
            motion = labels["normalized_motion"][index, :len(base.member_ids)]
            self.actions[row["edit_id"]] = RedesignAction(
                action_id=row["edit_id"], base_id=key, child_id=child_id, family=row["family"], kind="inherited_probe",
                comparison="both", provenance="inherited_r5_base", motion=motion, proposed_motion=None,
                distance=position_distance(base.members, child_members), response_valid=labels["label_valid"][index],
                operation_valid=labels["operation_valid"][index],
            )

    def _import_capture(self, root, plan, rollout, references):
        with np.load(root / "observations.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        all_records = {**plan["states"], **rollout["states"]}
        for index, key in enumerate(arrays["state_ids"]):
            if key in self.states or key not in all_records:
                raise ValueError(f"Unexpected captured Thermal scene {key}")
            row = all_records[key]
            observation = _observation(row, arrays, index, plan)
            self.states[key] = _state(row, observation, references.get(row["physical_id"]))
        if len(set(all_records) - self.states.keys()):
            raise ValueError("The observation archive does not cover all planned scenes")
        for key, row in (plan["actions"] | rollout["actions"]).items():
            if row["child_id"] is None:
                continue
            action = _action(row)
            base, child = (self.states[state] for state in (action.base_id, action.child_id))
            if base.root_id != child.root_id or base.member_ids != child.member_ids or base.reynolds != child.reynolds:
                raise ValueError(f"Action {key} changes the fixed Thermal inventory, source or environment")
            realized = (child.members - base.members) / MEMBER_RANGE
            if not np.array_equal(action.motion, realized):
                raise ValueError(f"Action {key} does not record the accepted physical displacement")
            if key in self.actions:
                raise ValueError(f"Repeated finite action ID {key}")
            if base.role == "calibration":
                action = replace(action, comparison="calibration")
            self.actions[key] = action
