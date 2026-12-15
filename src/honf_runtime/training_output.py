"""Loss-curve rendering and historical training-record serialization.

The training engine owns when records and checkpoints are committed. These
helpers only serialize supplied records or render them without evaluating a
model, changing objective assembly, or managing recovery.
"""

from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


def _atomic_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=indent, sort_keys=True, allow_nan=False,
                                    separators=(',', ':') if indent is None else None) + "\n", encoding="utf-8")
    os.replace(temporary, path)


_OBJECTIVE_METADATA_FIELDS = (
    "aggregation", "comparability_note", "definition", "is_full_training_objective_note",
    "training_prediction_mode", "training_reduction", "validation_prediction_mode",
    "validation_reduction", "term_definitions", "parameter_scope", "representation_scope",
)


def _compact_training_history(
    history: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Use stable run defaults and append-only objective definitions."""
    rows = copy.deepcopy(list(history))
    if metadata is None:
        metadata = {"schema": "training_history_metadata_v1", "shared": {},
                    "reader_context": {}, "zero_work_counts": {}, "objectives": []}
        if rows:
            for key in ("arm", "phase"):
                if all(key in row and row[key] == rows[0].get(key) for row in rows):
                    metadata["shared"][key] = rows[0][key]
            contexts = [row.get("reader_epoch_context") for row in rows]
            if all(isinstance(context, dict) for context in contexts):
                metadata["reader_context"] = {
                    key: value for key, value in contexts[0].items()
                    if all(key in context and context[key] == value for context in contexts)
                }
            counts = [row.get("work_counts") for row in rows]
            if all(isinstance(count, dict) for count in counts):
                metadata["zero_work_counts"] = {
                    key: value for key, value in counts[0].items()
                    if type(value) in (int, float) and value == 0
                    and all(key in count and type(count[key]) is type(value) and count[key] == 0 for count in counts)
                }
    else:
        metadata = copy.deepcopy(dict(metadata))
    if not rows:
        return rows, metadata
    for row in rows:
        absent = []
        for key, value in metadata["shared"].items():
            if key not in row:
                absent.append(key)
            elif row[key] == value:
                del row[key]
        if absent:
            row["history_absent_shared"] = absent
        for field, defaults, marker in (
            ("reader_epoch_context", metadata["reader_context"], "history_absent_context"),
            ("work_counts", metadata["zero_work_counts"], "history_absent_zero_counts"),
        ):
            item = row.get(field)
            if not isinstance(item, dict):
                continue
            absent = []
            for key, value in defaults.items():
                if key not in item:
                    absent.append(key)
                elif type(item[key]) is type(value) and item[key] == value:
                    del item[key]
            if absent:
                row[marker] = absent
    for row, original in zip(rows, history):
        paired = row.get("paired_reader_native_losses")
        if (isinstance(paired, dict) and "epoch_context" in paired
                and paired["epoch_context"] == original.get("reader_epoch_context")):
            del paired["epoch_context"]
            paired["epoch_context_is_reader_context"] = True
        validation = row.get("validation")
        objective = validation.get("loss_objective") if isinstance(validation, dict) else None
        if isinstance(objective, dict):
            if row.get("validation_objective") == objective:
                del row["validation_objective"]
                row["validation_objective_is_loss_objective"] = True
            definitions = {key: objective.pop(key) for key in _OBJECTIVE_METADATA_FIELDS if key in objective}
            if definitions:
                entries = metadata["objectives"]
                if definitions not in entries:
                    entries.append(definitions)
                objective["metadata_index"] = entries.index(definitions)
    rows[0]["history_metadata_version"] = 1
    return rows, metadata


def _expand_training_history(rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Restore the ordinary history view for maintained readers."""
    expanded = copy.deepcopy(list(rows))
    if expanded:
        expanded[0].pop("history_metadata_version", None)
    for row in expanded:
        absent_shared = set(row.pop("history_absent_shared", ()))
        for key, value in metadata.get("shared", {}).items():
            if key not in absent_shared:
                row.setdefault(key, value)
        context = row.get("reader_epoch_context")
        counts = row.get("work_counts")
        for item, defaults, marker in (
            (context, metadata.get("reader_context", {}), "history_absent_context"),
            (counts, metadata.get("zero_work_counts", {}), "history_absent_zero_counts"),
        ):
            absent = set(row.pop(marker, ()))
            if isinstance(item, dict):
                for key, value in defaults.items():
                    if key not in absent:
                        item.setdefault(key, value)
        paired = row.get("paired_reader_native_losses")
        if isinstance(paired, dict) and paired.pop("epoch_context_is_reader_context", False):
            paired["epoch_context"] = copy.deepcopy(context)
        validation = row.get("validation")
        objective = validation.get("loss_objective") if isinstance(validation, dict) else None
        if isinstance(objective, dict) and "metadata_index" in objective:
            index = objective.pop("metadata_index")
            objective.update(metadata["objectives"][index])
        if row.pop("validation_objective_is_loss_objective", False):
            row["validation_objective"] = copy.deepcopy(objective)
    return expanded


def _write_training_history(path: Path, history: Sequence[Mapping[str, Any]], *, compact: bool,
                            omit_stream_hashes: bool = False) -> None:
    if omit_stream_hashes:
        history = [{key: value for key, value in row.items()
                    if key not in {"case_order_sha256", "query_sampling_sha256"}} for row in history]
    if not compact:
        _atomic_json(path, history)
        return
    metadata_path = path.parent / "history_metadata.json"
    prior_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else None
    rows, metadata = _compact_training_history(history, prior_metadata)
    _atomic_json(metadata_path, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text("[\n" + ",\n".join(
        json.dumps(row, separators=(",", ":"), sort_keys=True, allow_nan=False) for row in rows
    ) + "\n]\n", encoding="utf-8")
    os.replace(temporary, path)


def read_training_history(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        from .scalar_history import read_csv_training_history

        return read_csv_training_history(path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    sidecar = path.parent / "history_metadata.json"
    if rows and rows[0].get("history_metadata_version") == 1:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        if metadata.get("schema") != "training_history_metadata_v1":
            raise ValueError("Compact history metadata has an unsupported schema.")
        return _expand_training_history(rows, metadata)
    return rows


def _curve_provider_identity(provider_identity: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Pass saved validation coverage and metadata for profile-specific labels."""
    if (provider_identity.get('thermal_state_response')
            or provider_identity.get('state_response', {}).get('enabled', False)
            or provider_identity.get('recipe', {}).get('r16_10_family')
            or provider_identity.get('local_response')
            or provider_identity.get('observation_response')
            or provider_identity.get('factual_response')
            or provider_identity.get('field_response')
            or provider_identity.get('validation_case_ids')):
        return provider_identity
    return None


def _native_reader_history_intervals(
    receipt: Mapping[str, Any], metrics_dir: Path, *, current_terms: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Read the saved definition for each native-reader history interval.

    Earlier child receipts describe one inherited interval and one current
    interval. Newer receipts retain the source's complete ordered intervals.
    Definition files remain run-owned; numerical history is never rewritten.
    """
    boundary = receipt.get("inherited_through_epoch")
    parent_policy = receipt.get("inherited_reader_policy")
    child_policy = receipt.get("child_reader_policy")
    inherited_name = receipt.get("inherited_recording_definitions")
    policies = {"sampled_equal_probability", "dual"}
    if (type(boundary) is not int or boundary < 1 or parent_policy not in policies
            or child_policy not in policies or not isinstance(inherited_name, str)
            or not inherited_name or Path(inherited_name).name != inherited_name
            or receipt.get("child_definitions_begin_epoch", boundary + 1) != boundary + 1):
        raise ValueError("Invalid native-reader history branch receipt")

    legacy = "recording_definition_intervals" not in receipt
    intervals = receipt.get("recording_definition_intervals")
    if legacy:
        intervals = [
            {"start_epoch": 1, "end_epoch": boundary, "reader_policy": parent_policy,
             "recording_definitions": inherited_name},
            {"start_epoch": boundary + 1, "end_epoch": None, "reader_policy": child_policy,
             "recording_definitions": receipt.get("child_recording_definitions", "../configs/metric_definitions.json")},
        ]
    if not isinstance(intervals, list) or len(intervals) < 2:
        raise ValueError("Native-reader history requires ordered recording-definition intervals")
    result: list[dict[str, Any]] = []
    expected_start = 1
    for index, raw in enumerate(intervals):
        if not isinstance(raw, Mapping):
            raise ValueError("Invalid native-reader recording-definition interval")
        start, end = raw.get("start_epoch"), raw.get("end_epoch")
        policy, name = raw.get("reader_policy"), raw.get("recording_definitions")
        final = index == len(intervals) - 1
        if (type(start) is not int or start != expected_start
                or (end is None) != final
                or (end is not None and (type(end) is not int or end < start))
                or policy not in policies or not isinstance(name, str) or not name
                or (Path(name).name != name and name != "../configs/metric_definitions.json")):
            raise ValueError("Invalid or noncontiguous native-reader recording-definition intervals")
        path = Path(metrics_dir) / name
        if path.is_file():
            definitions = json.loads(path.read_text(encoding="utf-8"))
        elif legacy and final and current_terms is not None:
            # The legacy rendering API also accepts current term metadata in
            # memory before a current definition file has been written. Saved
            # interval consumers without current_terms require the file.
            definitions = {"terms": dict(current_terms)}
        else:
            raise FileNotFoundError(path)
        if not isinstance(definitions, Mapping) or not isinstance(definitions.get("terms"), Mapping):
            raise ValueError(f"Recording definitions must contain loss terms: {path}")
        result.append({"start_epoch": start, "end_epoch": end, "reader_policy": policy,
                       "recording_definitions": name, "definitions": definitions})
        if end is not None:
            expected_start = end + 1
    if (result[-2]["end_epoch"] != boundary
            or (not legacy and result[-2]["reader_policy"] != parent_policy)
            or result[-1]["start_epoch"] != boundary + 1
            or result[-1]["reader_policy"] != child_policy):
        raise ValueError("Native-reader definition intervals disagree with the immediate parent boundary")
    return result



def _field_response_history_intervals(receipt: Mapping[str, Any], metrics_dir: Path) -> list[dict[str, Any]]:
    """Read objective definitions without describing a response change as reader scheduling."""
    boundary = receipt.get("inherited_through_epoch")
    intervals = receipt.get("recording_definition_intervals")
    if (type(boundary) is not int or boundary < 1 or receipt.get("child_definitions_begin_epoch") != boundary + 1
            or not isinstance(intervals, list) or len(intervals) < 2):
        raise ValueError("Invalid field-response objective intervals")
    result = []
    expected_start = 1
    for index, raw in enumerate(intervals):
        if not isinstance(raw, Mapping):
            raise ValueError("Invalid field-response objective interval")
        start, end = raw.get("start_epoch"), raw.get("end_epoch")
        multiplier, name, stage = (raw.get("difference_contribution_multiplier"),
                                   raw.get("recording_definitions"), raw.get("objective_stage"))
        final = index == len(intervals) - 1
        if (type(start) is not int or start != expected_start or (end is None) != final
                or (end is not None and (type(end) is not int or end < start))
                or stage not in ("native_only", "field_response")
                or (stage == "native_only" and multiplier is not None)
                or (stage == "field_response" and (type(multiplier) not in (int, float) or multiplier not in (0, 1)))
                or not isinstance(name, str) or not name
                or (Path(name).name != name and name != "../configs/metric_definitions.json")):
            raise ValueError("Invalid or noncontiguous field-response objective interval")
        path = Path(metrics_dir) / name
        definitions = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(definitions, Mapping) or not isinstance(definitions.get("terms"), Mapping):
            raise ValueError(f"Recording definitions must contain loss terms: {path}")
        result.append({**dict(raw), "definitions": definitions})
        if end is not None:
            expected_start = end + 1
    if result[-2]['end_epoch'] != boundary or result[-1]['start_epoch'] != boundary + 1:
        raise ValueError("Field-response objective intervals disagree with the parent boundary")
    return result


def _render_loss_curves(history: Sequence[Mapping[str, Any]], output: Path, field_metric: str,
                        loss_metadata: Mapping[str, Mapping[str, str]] | None = None,
                        provider_identity: Mapping[str, Any] | None = None,
                        metadata_output: Path | None = None, separate_totals: bool = False,
                        history_branch: Mapping[str, Any] | None = None) -> None:
    """Write grouped TRAIN/VALIDATION curves and preserve historical metric meaning."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    metadata_output = output if metadata_output is None else metadata_output
    if history_branch is None:
        for name in ("native_reader_branch.json", "field_response_branch.json"):
            receipt_path = metadata_output / name
            if receipt_path.is_file():
                history_branch = json.loads(receipt_path.read_text(encoding="utf-8"))
                break
    field_response_branch = bool(history_branch and history_branch.get("kind") in ("field_response_child", "scientific_child"))
    inherited_terms: Mapping[str, Any] | None = None
    history_intervals: list[dict[str, Any]] = []
    if history_branch is not None:
        history_intervals = (_field_response_history_intervals(history_branch, metadata_output)
                             if field_response_branch else
                             _native_reader_history_intervals(history_branch, metadata_output,
                                                              current_terms=loss_metadata or {}))
        boundary = history_branch["inherited_through_epoch"]
        child_policy = None if field_response_branch else history_branch["child_reader_policy"]
        inherited_terms = history_intervals[-2]["definitions"]["terms"]
    legacy_history_branch = history_branch is not None and "recording_definition_intervals" not in history_branch

    def interval_contains(interval: Mapping[str, Any], epoch: int) -> bool:
        return (epoch >= interval["start_epoch"] and
                (interval["end_epoch"] is None or epoch <= interval["end_epoch"]))

    def interval_style(index: int, interval: Mapping[str, Any]) -> str:
        if index == len(history_intervals) - 1:
            return "-"
        return ":" if field_response_branch or legacy_history_branch or interval["reader_policy"] == "sampled_equal_probability" else "-."

    def reader_description(policy: str) -> str:
        return ("TRAIN averages full and restricted reader losses at equal weight." if policy == "dual" else
                "TRAIN executes one sampled full or restricted reader with equal probability per effective batch.")

    def interval_span(interval: Mapping[str, Any]) -> str:
        end = interval["end_epoch"]
        return (f"epochs {interval['start_epoch']}–{end}" if end is not None else
                f"from epoch {interval['start_epoch']}")

    joint_run = any(row.get("phase") == "joint" for row in history)
    joint_member_routing_arm_prefixes = ("R13-5-", "R13-5A-", "R13-5B-")
    joint_member_routing_run = any(
        str(row.get("arm", "")).startswith(joint_member_routing_arm_prefixes) for row in history
    )
    anchored_member_routing_run = any(
        row.get("arm") in ("R13-8-A-EAnchor", "R13-8-L-LocalECover", "R14-Detail-LocalECover") for row in history
    )
    paired_member_routing_run = joint_member_routing_run or anchored_member_routing_run
    scratch_family_run = bool(provider_identity and
                              provider_identity.get("recipe", {}).get("r16_10_family"))
    legacy_response_run = bool(provider_identity and provider_identity.get("thermal_state_response"))
    state_response_run = bool(provider_identity and
                              provider_identity.get("state_response", {}).get("enabled", False))
    response_run = legacy_response_run or scratch_family_run or state_response_run
    local_response_run = bool(provider_identity and provider_identity.get('local_response'))
    observation_response_run = bool(provider_identity and provider_identity.get('observation_response'))
    observation_spec = provider_identity['observation_response'] if observation_response_run else {}
    sampled_native_reader_run = bool(
        observation_spec.get('mode') == 'coupled_native'
        and observation_spec.get('reader_policy',
            'sampled_equal_probability' if observation_spec.get('variant') == 'sampled_reader_response'
            else 'dual') == 'sampled_equal_probability')
    factual_response_run = bool(provider_identity and provider_identity.get("factual_response", {}).get("pairs"))
    auxiliary_validation_missing = factual_response_run or local_response_run or (
        observation_response_run and not provider_identity['observation_response'].get('validation_objective_complete', False))
    priority_run = bool((local_response_run and provider_identity['local_response'].get('state_priority'))
                        or (observation_response_run and
                            provider_identity['observation_response'].get('response_gradient_composition')))
    member_routing_run = any(
        str(row.get("arm", "")) in {"R13-3-Full", "R13-3-Route", "R13-3-Relative",
                                      "R13-4-Full", "R13-4-Guide"}
        or str(row.get("arm", "")).startswith(joint_member_routing_arm_prefixes)
        or row.get("arm") in ("R13-8-A-EAnchor", "R13-8-L-LocalECover", "R14-Detail-LocalECover") for row in history
    )
    validation_counts: set[int] = set()
    for row in history:
        validation = row.get("validation")
        if not isinstance(validation, Mapping):
            continue
        try:
            count = float(validation.get("case_count"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(count) and count > 0 and count.is_integer():
            validation_counts.add(int(count))
    validation_ids = provider_identity.get("validation_case_ids", ()) if provider_identity else ()
    if not validation_counts and isinstance(validation_ids, Sequence) and not isinstance(validation_ids, str):
        if validation_ids:
            validation_counts.add(len(validation_ids))
    # Older full-data histories may lack both the count and the saved case IDs.
    # Retain their established label only when actual coverage is unavailable.
    canonical_val89_joint = (validation_counts == {89} if validation_counts else any(
        (isinstance(row.get("validation"), Mapping)
         and row["validation"].get("scope") == "canonical_VAL89_exposed")
        or (str(row.get("arm", "")).startswith(
                ("R13-3-", "R13-4-", "R13-8-", "R14-", *joint_member_routing_arm_prefixes))
            and row.get("case_visits") == 600)
        for row in history
    ))
    explicit_validation_label = None
    historical_dev22 = (validation_counts == {22} and any(
        isinstance(row.get("validation"), Mapping)
        and row["validation"].get("scope") == "fixed25_v1_DEV22_exposed" for row in history))
    if validation_counts and not canonical_val89_joint and not historical_dev22:
        if len(validation_counts) > 1:
            explicit_validation_label = "validation panels with varying case counts"
        else:
            count = next(iter(validation_counts))
            evaluation = (provider_identity.get("recipe", {}).get("evaluation", {})
                          if provider_identity else {})
            split = str(evaluation.get("validation_split", ""))
            if (split.startswith("input_selected_") and f"VAL{count}_of_89" in split):
                explicit_validation_label = f"input-selected VAL{count} of 89"
            elif provider_identity and provider_identity.get("validation_scope") == "explicit_input_selected_validation":
                explicit_validation_label = f"input-selected validation panel ({count} cases)"
            else:
                explicit_validation_label = f"validation panel ({count} cases)"
    joint_validation_label = "exposed VAL89" if canonical_val89_joint else "exposed DEV"
    if explicit_validation_label:
        joint_validation_label = explicit_validation_label
    if scratch_family_run:
        joint_validation_label = "sampled VAL9/89"
    elif observation_response_run:
        joint_validation_label = "checkpoint selector panel"
    elif state_response_run:
        joint_validation_label = "configured validation panel"
    if field_response_branch and provider_identity:
        cases = provider_identity.get("validation_case_ids", ())
        joint_validation_label = f"routine validation ({len(cases)} cases)" if cases else "routine validation"
    budgeted_native_run = any(isinstance(row.get("native_budgeted_routing_state"), Mapping) for row in history)
    member_routing_native_terms = {
        "flow/u", "flow/v", "flow/p", "flow/omega",
        "temperature/fluid", "temperature/surface", "temperature/material", "q_proxy",
    }

    def objective_at(row: Mapping[str, Any]) -> Mapping[str, Any]:
        objective = row.get("validation_objective")
        if not isinstance(objective, Mapping):
            validation = row.get("validation", {})
            objective = validation.get("loss_objective") if isinstance(validation, Mapping) else None
        return objective if isinstance(objective, Mapping) else {}

    def term_group(name: str) -> int:
        if scratch_family_run and name.startswith("family/"):
            return 1
        if name in member_routing_native_terms:
            return 0
        if loss_metadata and name in loss_metadata:
            return {"native_prediction": 0, "physics": 1, "routing": 2}.get(
                loss_metadata[name].get("panel", "native_prediction"), 0)
        if name in {"operator_residual", "response"}:
            return 1
        if name in {"base_loss", "router_importance_loss", "expected_work", "budget_work_penalty"}:
            return 2
        if name == "reconstruction" or name.startswith("native_role/"):
            return 0
        return 2

    def term_label(name: str) -> str:
        if loss_metadata and name in loss_metadata:
            return loss_metadata[name].get("label", name.replace("_", " "))
        if name == "reconstruction":
            return "Field prediction loss"
        if name == "response":
            return "Response prediction loss"
        if name == "operator_residual":
            return "Heat-balance residual loss"
        if name == "base_loss":
            return "Coarse-vs-fine prediction loss"
        if name == "router_importance_loss":
            return "Router probability loss"
        if name == "expected_work":
            return "Expected selected-read penalty"
        if name == "budget_work_penalty":
            return "Equal-case macro work-constraint penalty"
        if name.startswith("native_role/"):
            role = name.split("/", 1)[1]
            role_labels = {
                "downstream_envelope": "Downstream-region",
                "hub_slab": "Hub-height slab",
                "near_turbine": "Near-turbine hub-slab",
                "volume": "Full-volume",
                "background": "Background-region",
            }
            return f"{role_labels.get(role, role.replace('_', ' ').title())} velocity loss"
        if name in member_routing_native_terms:
            member_routing_labels = {
                "flow/u": "Flow u loss",
                "flow/v": "Flow v loss",
                "flow/p": "Pressure loss",
                "flow/omega": "Vorticity loss",
                "temperature/fluid": "Fluid temperature loss",
                "temperature/surface": "Surface temperature loss",
                "temperature/material": "Material temperature loss",
                "q_proxy": "Heat-flux proxy loss",
            }
            if name in member_routing_labels:
                return member_routing_labels[name]
        return name.replace("_", " ")

    wind_role_regions = {
        "volume": "All sampled native-volume cells; D is the reference rotor diameter.",
        "hub_slab": "Native cells within 0.5D vertically of hub height: |z - z_hub| <= 0.5D; D is the reference rotor diameter.",
        "downstream_envelope": (
            "Geometry-defined sampling region from each active hub: 0 < dx <= 10D and "
            "sqrt(dy^2 + dz^2) <= 1.5D; D is the reference rotor diameter. This is not a physical wake label."
        ),
        "near_turbine": (
            "Native cells within 1.5D horizontal x-y distance of an active hub and within the hub-height slab; "
            "D is the reference rotor diameter."
        ),
        "background": "Complement of the downstream region and hub-height slab; D is the reference rotor diameter.",
    }

    def term_definition(name: str) -> dict[str, str]:
        if loss_metadata and name in loss_metadata:
            return dict(loss_metadata[name])
        if name in member_routing_native_terms:
            return {
                "panel": "native_prediction",
                "label": term_label(name),
                "unit": "dimensionless weighted native prediction loss contribution",
                "formula": "Native field prediction objective for this output, using the run's TRAIN-fitted normalizer and the native task reduction.",
                "weight": "Native task configuration; TRAIN history records the weighted contribution.",
            }
        if name == "reconstruction":
            return {
                "panel": "native_prediction",
                "label": term_label(name),
                "unit": "dimensionless weighted scaled squared-error contribution",
                "formula": "Per case: mean of the scaled fluid, surface, and material mean-square errors, plus 0.05 times scaled q-proxy mean-square error. Adaptive TRAIN may blend 75% main-path loss and 25% already-computed fine-path loss; hard VALIDATION uses the main path only.",
                "weight": "Overall provider weight 1.0; q-proxy coefficient 0.05.",
            }
        if name == "response":
            return {
                "panel": "physics",
                "label": term_label(name),
                "unit": "dimensionless weighted scaled squared-error contribution",
                "formula": "Mean-square response prediction error on eligible TRAIN response targets; no response target is available in exposed VALIDATION.",
                "weight": "Recipe response_coefficient.",
            }
        if name == "operator_residual":
            return {
                "panel": "physics",
                "label": term_label(name),
                "unit": "dimensionless weighted normalized squared-residual contribution",
                "formula": "Mean-square discrete heat-balance residual normalized by the fixed TRAIN temperature scale; stored residual supervision is TRAIN-only.",
                "weight": "Recipe operator_coefficient.",
            }
        if name == "base_loss":
            return {
                "panel": "routing",
                "label": term_label(name),
                "unit": "dimensionless weighted prediction squared-error contribution",
                "formula": "Mean-square error between coarse-path and fine-path predictions, normalized by the fixed TRAIN scale; omitted on hard VALIDATION because no extra fine reference is computed.",
                "weight": "Configured approximation coefficient 0.1 divided by the squared fixed TRAIN scale.",
            }
        if name == "router_importance_loss":
            return {
                "panel": "routing",
                "label": term_label(name),
                "unit": "dimensionless weighted probability squared-error contribution",
                "formula": "Mean-square router probability error against detached residual-importance targets; omitted on hard VALIDATION because target construction requires fine-detail values.",
                "weight": "0.01.",
            }
        if name == "expected_work":
            return {
                "panel": "routing",
                "label": term_label(name),
                "unit": "dimensionless weighted expected selected-read fraction",
                "formula": "Expected selected fine reads divided by active receiver-source pairs, multiplied by the calibrated TRAIN penalty weight.",
                "weight": "TRAIN-calibrated coefficient, capped by the provider configuration.",
            }
        if name == "budget_work_penalty":
            return {
                "panel": "routing",
                "label": term_label(name),
                "unit": "dimensionless equal-case macro constraint penalty",
                "formula": "lambda*[mean_case(C_i - target_i)]+ + zeta/2*[mean_case(C_i - target_i)]+^2; the hinge is applied after equal-case normalization across the complete optimizer update, including any scheduled response request.",
                "weight": "Serialized Round8 dual state; logged as a reporting value and differentiated through the exact macro residual chain rule.",
            }
        if name.startswith("native_role/"):
            role = name.split("/", 1)[1]
            role_region = wind_role_regions.get(role, "fixed native role sample; see task recipe")
            return {
                "panel": "native_prediction",
                "label": term_label(name),
                "unit": "dimensionless weighted normalized velocity squared-error contribution",
                "formula": "Mean-square xyz velocity error divided by the squared fixed TRAIN scale s_role^2 (s_role is in m/s); hard VALIDATION uses the deployed main path without fine-path replay. "
                          "Adaptive TRAIN blends 75% main and 25% fine-path losses outside warmup.",
                "weight": "0.2 per native role.",
                "role_region": role_region,
            }
        return {
            "panel": "routing",
            "label": term_label(name),
            "unit": "provider-defined weighted loss contribution",
            "formula": "Provider objective term; see run configuration for its specific prediction, residual, or routing definition.",
            "weight": "Provider-defined; validation weights by epoch are listed separately.",
        }

    def value_at(row: Mapping[str, Any], name: str, source: str) -> float | None:
        if source == "train":
            value = row.get("train_losses", {}).get(name)
        else:
            value = objective_at(row).get("terms", {}).get(name)
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def plot_series(
        axis: Any, epochs: Sequence[Any], values: Sequence[Any], *, label: str,
        color: Any = None, linestyle: str = "-", marker: str = ".",
    ) -> int:
        numeric = np.asarray(values, dtype=np.float64)
        invalid = ~np.isfinite(numeric) | (numeric <= 0.0)
        masked_count = int(invalid.sum())
        axis.set_yscale("log")
        if masked_count < len(values):
            axis.plot(epochs, np.ma.masked_where(invalid, numeric), linestyle=linestyle,
                      marker=(marker if len(values) <= 100 else None), label=label, color=color)
        return masked_count

    names: set[str] = set()
    for row in history:
        names.update(str(name) for name in row.get("train_losses", {}))
        names.update(str(name) for name in objective_at(row).get("terms", {}))
    all_names = sorted(names)
    figure = Figure(figsize=(15.5, 8.2), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3, squeeze=False).ravel()
    colors = {name: f"C{index % 10}" for index, name in enumerate(all_names)}
    masked_count_total = 0

    def set_panel_title(axis: Any, heading: str, explanation: str, *, fontsize: float = 9.5) -> None:
        axis.set_title(f"{heading}\n{explanation}", fontsize=fontsize, linespacing=1.1, pad=5)

    def plot_term_group(axis: Any, group_index: int, selected_names: Sequence[str] | None = None) -> None:
        nonlocal masked_count_total
        group_names = ([name for name in all_names if term_group(name) == group_index]
                       if selected_names is None else list(selected_names))
        for name in group_names:
            color = colors[name]
            for source, series_label in (("train", "TRAIN"), ("validation", "HELD-OUT VALIDATION")):
                response_weights = provider_identity.get("response_objective_weights", {}) if response_run else {}
                if (source == "train" and name.startswith("response/")
                        and response_weights.get(name.removeprefix("response/")) == 0):
                    continue
                points = [(int(row["epoch"]), value_at(row, name, source)) for row in history
                          if type(row.get("epoch")) is int and value_at(row, name, source) is not None]
                segments = ([([point for point in points if interval_contains(interval, point[0])],
                              interval_style(index, interval))
                             for index, interval in enumerate(history_intervals)]
                            if history_branch is not None and source == "train" else
                            [(points, "-" if source == "train" else "--")])
                for segment, style in segments:
                    if not segment:
                        continue
                    masked_count_total += plot_series(
                        axis, [item[0] for item in segment], [item[1] for item in segment],
                        label=f"{series_label}: {term_label(name)}", color=color,
                        linestyle=style,
                        marker="." if source == "train" else "o",
                    )
        axis.set_xlabel("Completed epoch")
        axis.grid(alpha=0.25, which="both")
        if axis.lines:
            if member_routing_run and group_index == 0:
                handles, labels = axis.get_legend_handles_labels()
                training_lines = [(handle, label) for handle, label in zip(handles, labels)
                                  if label.startswith("TRAIN:")]
                axis.legend([item[0] for item in training_lines],
                            [item[1] for item in training_lines], ncol=2,
                            fontsize=6.0, loc="best", frameon=False,
                            title="TRAIN lines; same-color validation markers", title_fontsize=6.0)
            else:
                axis.legend(fontsize=7.0, loc="best", frameon=False)
        else:
            axis.set_yscale("log")
            axis.set_ylim(1.0, 10.0)
            empty_message = {
                0: "No prediction losses saved",
                1: "No physics or response losses saved",
                2: "No approximation or routing losses saved",
            }.get(group_index, "No losses saved for this group")
            if member_routing_run and group_index == 1:
                empty_message = "No separately fitted residual or response objective"
            elif member_routing_run and group_index == 2:
                empty_message = "No separately fitted routing loss"
            axis.text(0.5, 0.5, empty_message, ha="center", va="center",
                      transform=axis.transAxes)

    # Each row records that epoch's weighted contributions; term inventories
    # can legitimately change between phases.
    total_axis = axes[0]
    validation_total_axis = figure.add_subplot(1, 1, 1) if separate_totals else total_axis

    def recorded_sum(values: Any) -> float:
        if not isinstance(values, Mapping) or not values:
            return float("nan")
        try:
            numbers = [float(value) for value in values.values()]
        except (TypeError, ValueError):
            return float("nan")
        return sum(numbers) if all(math.isfinite(value) for value in numbers) else float("nan")

    train_rows = [row for row in history if type(row.get("epoch")) is int and row.get("train_losses")]
    validation_rows = [row for row in history if type(row.get("epoch")) is int
                       and (objective_at(row).get("terms") or "total" in objective_at(row))]
    if train_rows:
        if history_branch is None:
            train_segments = [(train_rows, "TRAIN: nominal weighted sum" if priority_run else
                               "TRAIN: sampled-reader objective estimate" if sampled_native_reader_run else
                               "TRAIN: optimized total" if response_run else "TRAIN: recorded weighted sum", "-")]
        elif legacy_history_branch:
            train_segments = [([row for row in train_rows if row["epoch"] <= boundary],
                               "TRAIN inherited: paired-reader objective" if history_intervals[0]["reader_policy"] == "dual"
                               else "TRAIN inherited: sampled-reader estimate", ":"),
                              ([row for row in train_rows if row["epoch"] > boundary],
                               "TRAIN child: paired-reader objective" if child_policy == "dual" else
                               "TRAIN child: sampled-reader estimate", "-")]
        else:
            train_segments = []
            for index, interval in enumerate(history_intervals):
                role = "child" if index == len(history_intervals) - 1 else "inherited"
                policy_label = (("native-only objective" if interval['objective_stage'] == 'native_only' else
                                 f"difference contribution multiplier {interval['difference_contribution_multiplier']:g}")
                                if field_response_branch else
                                "paired-reader objective" if interval["reader_policy"] == "dual"
                                else "sampled-reader estimate")
                train_segments.append(([row for row in train_rows if interval_contains(interval, row["epoch"])],
                                       f"TRAIN {role} {interval_span(interval)}: {policy_label}",
                                       interval_style(index, interval)))
        for segment, label, style in train_segments:
            if not segment:
                continue
            masked_count_total += plot_series(
                total_axis, [row["epoch"] for row in segment],
                [recorded_sum({"total": row["train_loss_total"]})
                 if history_branch is not None and "train_loss_total" in row
                 else recorded_sum(row["train_losses"]) for row in segment],
                label=label, color="C0", linestyle=style, marker=".")
    if validation_rows:
        masked_count_total += plot_series(
            validation_total_axis, [row["epoch"] for row in validation_rows],
            [recorded_sum({"total": objective_at(row)["total"]})
             if "total" in objective_at(row) else recorded_sum(objective_at(row).get("terms"))
             for row in validation_rows],
            label=("VALIDATION: dual-reader native subtotal" if observation_response_run and
                   provider_identity['observation_response'].get('mode') == 'coupled_native' and
                   auxiliary_validation_missing else
                   "VALIDATION: dual-reader objective" if observation_response_run and
                   provider_identity['observation_response'].get('mode') == 'coupled_native' else
                   "VALIDATION: native-only subtotal" if auxiliary_validation_missing else
                   "VALIDATION: native total" if response_run else "VALIDATION: recorded total"),
            color="C1", linestyle="--", marker="o")
    else:
        pending = not any(isinstance(row.get("validation"), Mapping) and row["validation"] for row in history)
        validation_total_axis.text(0.02, 0.10, "Validation: first review pending" if pending else
                        "Validation objective losses were not recorded.", transform=validation_total_axis.transAxes, fontsize=8)
    if auxiliary_validation_missing:
        validation_total_axis.text(0.02, 0.03, 'Signed changes assessed separately' if factual_response_run else
                                   'Response validation unavailable' if observation_response_run and
                                   provider_identity['observation_response'].get('mode') == 'coupled_native' else
                                   'Full validation objective unavailable',
                                   transform=validation_total_axis.transAxes, fontsize=8)

    # Keep a separate shared-name subtotal only when it differs in coverage.
    comparable_rows = []
    for row in history:
        objective = objective_at(row)
        matched = set(objective.get("matched_terms", ()))
        if (matched and type(row.get("epoch")) is int
                and (matched != set(row.get("train_losses", {})) or matched != set(objective.get("terms", {})))):
            comparable_rows.append((int(row["epoch"]), objective))
    if comparable_rows and not response_run and not separate_totals:
        for key, label, color, style, marker in (
            ("training_matched_total", "TRAIN: shared-term subtotal", "C0", ":", "."),
            ("validation_matched_total", "VALIDATION: shared-term subtotal", "C1", ":", "o"),
        ):
            points = [(epoch, objective.get(key)) for epoch, objective in comparable_rows
                      if objective.get(key) is not None]
            if points:
                masked_count_total += plot_series(
                    total_axis, [point[0] for point in points], [point[1] for point in points],
                    label=label, color=color, linestyle=style, marker=marker,
                )
    if not total_axis.lines:
        total_axis.set_yscale("log")
        total_axis.set_ylim(1.0, 10.0)
    if total_axis.lines:
        total_axis.legend(fontsize=8, loc="best", frameon=False)
    adaptive_run = any(str(row.get("arm", "")) == "adaptive_detail" for row in history)
    train_validation_path_note = (
        "TRAIN: one probability-weighted sampled reader per effective batch\n"
        "VALIDATION: average full and restricted readers; pooled valid-element mean"
        if sampled_native_reader_run else
        "TRAIN: mean of per-update means\nEach native loss = 0.5 full + 0.5 joint95 restricted\n"
        "VALIDATION: pooled valid-element mean; joint95 restricted inference"
        if paired_member_routing_run else
        "TRAIN: mean of per-update means\nVALIDATION: pooled valid-element mean\n"
        "All physical heads and shared blocks train jointly\nVALIDATION: same deployed joint path"
        if joint_run else
        "TRAIN: mean of per-update means\nVALIDATION: pooled valid-element mean\n"
        "Adaptive TRAIN: 25% fine-path loss replay\nVALIDATION: hard main path"
        if adaptive_run else
        "TRAIN: mean of per-update means\nVALIDATION: pooled valid-element mean\n"
        "TRAIN: phase-specific optimization path\nVALIDATION: hard main path"
    )
    set_panel_title(
        total_axis, "Shared-name loss summaries",
        f"{train_validation_path_note}",
        fontsize=8.2,
    )
    total_axis.set_xlabel("Completed epoch")
    total_axis.set_ylabel("Shared-name weighted loss sum (dimensionless)")
    total_axis.grid(alpha=0.25, which="both")

    native_axis, physics_axis, selector_axis, routing_axis, work_axis = axes[1:]
    masked_before_native = masked_count_total
    plot_term_group(native_axis, 0)
    native_masked_count = masked_count_total - masked_before_native
    wind_role_names = [name for name in all_names if name.startswith("native_role/")]
    if wind_role_names:
        set_panel_title(
            native_axis, "Wind velocity losses by sampled region",
            "Hub slab: |z-z_hub|<=0.5D; downstream: 0<dx<=10D\n"
            "Downstream yz radius<=1.5D; D = reference rotor diameter",
            fontsize=8.2,
        )
    else:
        set_panel_title(native_axis, "Prediction losses", "Prediction vs reference; scaled squared error")
    native_axis.set_ylabel("Weighted loss contribution (dimensionless)")
    plot_term_group(physics_axis, 1)
    if paired_member_routing_run:
        set_panel_title(physics_axis, "No separate residual / response objective",
                        "No fitted residual or response loss")
    elif member_routing_run:
        set_panel_title(physics_axis, "No separate residual / response objective",
                        "Native prediction only; no fitted residual or response loss")
    else:
        set_panel_title(physics_axis, "Physics and response losses",
                        "Discrete stored-flow residual; response prediction")
    physics_axis.set_ylabel("Weighted loss contribution (dimensionless)")
    plot_term_group(routing_axis, 2)
    if paired_member_routing_run:
        set_panel_title(routing_axis, "No separate routing penalty",
                        "Routing learns through the paired native field objective")
    elif member_routing_run:
        set_panel_title(routing_axis, "No separate routing penalty",
                        "Member routing is learned through the joint native field objective")
    else:
        set_panel_title(
            routing_axis, "Other provider objectives" if joint_run else "Approximation and routing losses",
            "Provider-defined objectives; no detail-gate curriculum" if joint_run else
            "Coarse/fine prediction mismatch; router probability error vs residual-importance target\n"
            "Penalty on expected selected fine reads",
            fontsize=8.9,
        )
    routing_axis.set_ylabel("Weighted loss contribution (dimensionless)")

    # FIT delta diagnostics are unweighted equal-family/action means. They
    # stay separate from the optimized terms, including when their coefficient
    # is zero, and use endpoint predictions already produced by the provider.
    diagnostic_names = sorted({name for row in history
                               for name in row.get("train_diagnostics", {})})
    if response_run and diagnostic_names:
        routing_axis.clear()
        diagnostic_labels = {"response/field_delta": "Field delta", "response/J_delta": "J delta",
                             "response/P_delta": "P delta"}
        for index, name in enumerate(diagnostic_names):
            points = [(int(row["epoch"]), row["train_diagnostics"][name]) for row in history
                      if type(row.get("epoch")) is int and name in row.get("train_diagnostics", {})]
            masked_count_total += plot_series(
                routing_axis, [point[0] for point in points], [point[1] for point in points],
                label=f"FIT diagnostic: {diagnostic_labels.get(name, term_label(name))}", color=f"C{index % 10}")
        routing_axis.set_xlabel("Completed epoch")
        routing_axis.grid(alpha=0.25, which="both")

    selector_points = []
    for row in history:
        validation = row.get("validation", {})
        value = validation.get(field_metric) if isinstance(validation, Mapping) else None
        try:
            selector_points.append((int(row["epoch"]), float(value)))
        except (KeyError, TypeError, ValueError):
            continue
    if selector_points:
        selector_label = (f"{joint_validation_label.upper()}: {field_metric}" if joint_run else
                          "HELD-OUT VALIDATION: Held-out field prediction error"
                          if field_metric == "field_score" else f"HELD-OUT VALIDATION: {field_metric}")
        masked_count_total += plot_series(
            selector_axis, [point[0] for point in selector_points], [point[1] for point in selector_points],
            label=selector_label, color="C0", linestyle="-", marker="o",
        )
        selector_axis.legend(fontsize=8, loc="best", frameon=False)
    else:
        selector_axis.set_yscale("log")
        selector_axis.set_ylim(1.0, 10.0)
        selector_axis.text(0.5, 0.5, "No saved validation selector metric", ha="center", va="center",
                           transform=selector_axis.transAxes)
    selector_explanation = ("Normalized field MSE for checkpoint selection; not a loss"
                            if field_metric == "field_score"
                            else "Checkpoint selector, shown separately from loss")
    set_panel_title(selector_axis, f"{joint_validation_label.capitalize()} checkpoint selector" if joint_run else
                    "Held-out field prediction error" if field_metric == "field_score"
                    else "Held-out checkpoint metric", selector_explanation)
    selector_axis.set_xlabel("Completed epoch")
    selector_axis.set_ylabel(
        "Normalized mean-square field error (dimensionless)" if field_metric == "field_score"
        else "Provider-defined metric units")
    selector_axis.grid(alpha=0.25, which="both")

    work_definitions = {
        "active_pairs": "Active receiver-source pairs processed",
        "fine_rows": "Fine detail-head rows executed",
        "selected_detail_rows": "Rows selected by the detail route",
        "cheap_rows": "Cheap-path rows evaluated",
        "gate_rows": "Router gate rows evaluated",
        "operator_rows": "Discrete thermal residual rows evaluated",
        "node_edge_rows": "Node-to-edge donor rows executed",
        "receiver_edge_rows": "Receiver-to-edge reads executed",
        "source_read_rows": "Physical source reads executed",
        "joint_executed_value_rows_M": "Original nonlinear M value rows executed",
        "joint_executed_value_rows_E": "Original nonlinear E value rows executed",
    }
    work_keys = sorted({key for row in history for key in row.get("work_counts", {})}
                       & set(work_definitions))
    member_routing_work_definitions = {
        f"core_decode_primary_query_{role}_{quantity}_rows": label
        for role, quantity, label in (
            ("M", "selected_value", "M selected value rows"),
            ("E", "selected_value", "E selected value rows"),
            ("M", "cheap_score", "M cheap-score rows"),
            ("E", "cheap_score", "E cheap-score rows"),
        )
    }
    joint_member_routing_work_definitions = {
        f"core_decode_joint_{path}_query_{role}_{quantity}_rows":
            f"{path} decode: {role} {quantity.replace('_', ' ')} rows"
        for path in ("full", "restricted")
        for role, quantity in (("M", "selected_value"), ("E", "selected_value"),
                               ("M", "cheap_score"), ("E", "cheap_score"))
    }
    shared_joint_address_score_key = "core_decode_shared_query_joint_address_score_rows"
    shared_joint_address_score_label = "Shared joint-address score rows (TRAIN)"
    if anchored_member_routing_run:
        anchored_work_series = {}
        for index, role in enumerate(("M", "E")):
            for quantity, label, style in (
                ("anchor_value_reduction_pairs", "full + restricted value-reduction pairs", "-"),
                ("unique_union_raw_score_pairs", "shared raw-score pairs", "--"),
            ):
                keys = ([f"core_decode_joint_{path}_query_{quantity}_{role}" for path in ("full", "restricted")]
                        if quantity == "anchor_value_reduction_pairs" else
                        [f"core_decode_joint_shared_query_{quantity}_{role}"])
                series_label = f"{role} {label} (TRAIN)"
                anchored_work_series[series_label] = {
                    "source_counters": keys,
                    "aggregation": ("sum actual full and restricted value-reduction pairs" if len(keys) == 2
                                    else "shared raw-score pairs counted once per paired decode"),
                }
                points = [(int(row["epoch"]), sum(float(row["work_counts"][key]) for key in keys))
                          for row in history if type(row.get("epoch")) is int
                          and isinstance(row.get("work_counts"), Mapping)
                          and all(key in row["work_counts"] for key in keys)]
                if points:
                    work_axis.plot([p[0] for p in points], [p[1] for p in points],
                                   label=series_label, color=f"C{index}", linestyle=style,
                                   marker="o" if style == "-" else ".", markersize=3.5)
        work_axis.set_yscale("symlog", linthresh=1)
        if work_axis.lines:
            work_axis.legend(fontsize=6.5, loc="best", frameon=False)
        else:
            work_axis.text(0.5, 0.5, "No anchored paired-reader counters saved", ha="center", va="center",
                           transform=work_axis.transAxes)
    elif joint_member_routing_run:
        paired_work_series = {}
        plotted_paired_work = False
        for index, (role, quantity, label) in enumerate((
                ("M", "selected_value", "M selected value"),
                ("E", "selected_value", "E selected value"),
                ("M", "cheap_score", "M cheap-score"),
                ("E", "cheap_score", "E cheap-score"))):
            full_key = f"core_decode_joint_full_query_{role}_{quantity}_rows"
            restricted_key = f"core_decode_joint_restricted_query_{role}_{quantity}_rows"
            series_label = f"{label} rows (full + joint95 restricted TRAIN)"
            paired_work_series[series_label] = {
                "source_counters": [full_key, restricted_key],
                "aggregation": "sum actual full + joint95 restricted decode work",
            }
            points = []
            for row in history:
                try:
                    values = row["work_counts"]
                    if full_key in values and restricted_key in values:
                        points.append((int(row["epoch"]),
                                       float(values[full_key]) + float(values[restricted_key])))
                except (KeyError, TypeError, ValueError):
                    continue
            if points:
                plotted_paired_work = True
                work_axis.plot(
                    [point[0] for point in points], [point[1] for point in points],
                    label=series_label, color=f"C{index % 2}",
                    linestyle="-" if quantity == "selected_value" else "--",
                    marker="o" if quantity == "selected_value" else ".",
                    markersize=3.5,
                )
        shared_address_points = []
        for row in history:
            try:
                values = row["work_counts"]
                if shared_joint_address_score_key in values:
                    shared_address_points.append(
                        (int(row["epoch"]), float(values[shared_joint_address_score_key]))
                    )
            except (KeyError, TypeError, ValueError):
                continue
        paired_work_series[shared_joint_address_score_label] = {
            "source_counters": [shared_joint_address_score_key],
            "aggregation": "use the shared address-score counter once per paired decode; do not sum it across full and restricted branches",
        }
        if shared_address_points:
            plotted_paired_work = True
            work_axis.plot(
                [point[0] for point in shared_address_points],
                [point[1] for point in shared_address_points],
                label=shared_joint_address_score_label, color="C4", linestyle=":",
                marker="s", markersize=3.5,
            )
        work_axis.set_yscale("symlog", linthresh=1)
        work_axis.axhline(0.0, color="black", linewidth=0.7, alpha=0.55)
        if plotted_paired_work:
            work_axis.legend(fontsize=6.5, loc="best", frameon=False)
        else:
            work_axis.text(0.5, 0.5, "No paired joint-reader query counters saved", ha="center", va="center",
                           transform=work_axis.transAxes)
    elif member_routing_run:
        for index, (key, label) in enumerate(member_routing_work_definitions.items()):
            points = []
            for row in history:
                try:
                    values = row["work_counts"]
                    if key in values:
                        points.append((int(row["epoch"]), float(values[key])))
                    elif str(row.get("arm", "")) == "R13-4-Guide":
                        suffix = key.removeprefix("core_decode_primary_")
                        paired = [f"core_decode_guide_{path}_{suffix}" for path in ("full", "restricted")]
                        if all(name in values for name in paired):
                            points.append((int(row["epoch"]), sum(float(values[name]) for name in paired)))
                except (KeyError, TypeError, ValueError):
                    continue
            if points:
                work_axis.plot(
                    [point[0] for point in points], [point[1] for point in points],
                    label=f"{label} (TRAIN)", color=f"C{index % 2}",
                    linestyle="-" if "selected_value" in key else "--",
                    marker="o" if "selected_value" in key else ".",
                    markersize=3.5,
                )
        work_axis.set_yscale("symlog", linthresh=1)
        work_axis.axhline(0.0, color="black", linewidth=0.7, alpha=0.55)
        if work_axis.lines:
            work_axis.legend(fontsize=7.0, loc="best", frameon=False)
        else:
            work_axis.text(0.5, 0.5, "No member-routing query counters saved", ha="center", va="center",
                           transform=work_axis.transAxes)
    else:
        for index, key in enumerate(work_keys):
            points = []
            for row in history:
                try:
                    points.append((int(row["epoch"]), float(row["work_counts"][key])))
                except (KeyError, TypeError, ValueError):
                    continue
            if points:
                masked_count_total += plot_series(
                    work_axis, [point[0] for point in points], [point[1] for point in points],
                    label=f"{work_definitions[key]} (TRAIN)", color=f"C{index % 10}",
                )
        if work_keys and work_axis.lines:
            work_axis.legend(fontsize=7.0, loc="best", frameon=False)
        else:
            work_axis.set_yscale("log")
            work_axis.set_ylim(1.0, 10.0)
            work_axis.text(0.5, 0.5, "No recorded work counters", ha="center", va="center",
                           transform=work_axis.transAxes)
    typed_work_series = False
    if any("joint_native_routing_state" in row for row in history):
        for kind, color in (("M", "C0"), ("E", "C1")):
            for quantity, style in (("deterministic", "-"), ("relaxed", "--")):
                points=[]
                for row in history:
                    values=row.get("work_counts", {})
                    denominator=values.get("joint_"+kind+"_case_requests", 0)
                    numerator=values.get("joint_"+kind+"_"+quantity+"_case_sum")
                    if denominator and numerator is not None:
                        points.append((int(row["epoch"]), float(numerator)/float(denominator)))
                if points:
                    if not typed_work_series:
                        work_axis.clear()
                        typed_work_series=True
                    work_axis.plot([x for x,y in points],[y for x,y in points],color=color,linestyle=style,
                        label=kind+" "+quantity+" retained fraction")
        if typed_work_series:
            work_axis.set_ylim(0.,1.02)
            work_axis.legend(fontsize=7.,frameon=False)
    if anchored_member_routing_run:
        set_panel_title(work_axis, "Anchored paired reader work",
                        "Full + restricted reduction pairs; shared scores counted once\n"
                        "Counts are not measured runtime or savings", fontsize=8.5)
    elif joint_member_routing_run:
        shared_work_note = (
            "Shared address score once; 0.5 loss weights"
            if shared_address_points else "Work counts are separate from 0.5 loss weights"
        )
        set_panel_title(work_axis, "R13-5 paired reader work",
                        f"Sum full + joint95 restricted TRAIN counts\n{shared_work_note}",
                        fontsize=8.9)
    elif member_routing_run:
        set_panel_title(work_axis, "Member-routing query work",
                        "Exact core counters; zero selected value rows remain visible",
                        fontsize=8.9)
    else:
        set_panel_title(work_axis, "Typed native retained work" if typed_work_series else "Recorded TRAIN work counters",
                        "Equal-case full-catalogue fractions; timings separate" if typed_work_series else
                        "Counter sums; not measured executor time or savings")
    work_axis.set_xlabel("Completed epoch")
    work_axis.set_ylabel(
        "Retained fraction" if typed_work_series else
        "Core counter sum (rows or pairs / epoch)" if anchored_member_routing_run else
        "Core counter sum (rows / epoch)" if member_routing_run else
        "Provider counter sum (rows or pairs / epoch)"
    )
    work_axis.grid(alpha=0.25, which="both")
    arms = sorted({str(row["arm"]) for row in history if row.get("arm")})
    case_counts = sorted({int(row["case_visits"]) for row in history if row.get("case_visits") is not None})
    scope = ""
    if len(case_counts) == 1:
        scope = f"{case_counts[0]} TRAIN cases/epoch"
    elif case_counts:
        scope = f"{case_counts[0]}–{case_counts[-1]} TRAIN cases/epoch"
    guided_rows = [row for row in history if isinstance(row.get("reader_epoch_context"), Mapping)]
    if guided_rows:
        origin = int(guided_rows[-1]["reader_epoch_context"]["source_parent_completed_epoch"])
        if origin:
            for axis in axes:
                axis.axvline(origin, color="grey", linewidth=0.9, linestyle=":", alpha=0.8)
    run_name = output.parents[1].name if output.name == "training" and output.parent.name == "plots" else ", ".join(arms) or "Training"
    epochs_present = [int(row["epoch"]) for row in history if type(row.get("epoch")) is int]
    heading = [run_name]
    if epochs_present:
        heading.append(f"epoch {max(epochs_present)}")
    if scope:
        heading.append(scope)
    title = " | ".join(heading)
    if history_branch is not None:
        if legacy_history_branch:
            child_label = "paired readers" if child_policy == "dual" else "sampled reader"
            parent_label = "paired readers" if history_intervals[0]["reader_policy"] == "dual" else "sampled reader"
            title += f"\nTRAIN through epoch {boundary}: {parent_label}; from epoch {boundary + 1}: {child_label}"
        else:
            import textwrap
            parts = [f"{interval_span(interval)}: " +
                     (("native-only objective" if interval['objective_stage'] == 'native_only' else
                       f"difference contribution multiplier {interval['difference_contribution_multiplier']:g}")
                      if field_response_branch else
                      ('paired readers' if interval['reader_policy'] == 'dual' else 'sampled reader'))
                     for interval in history_intervals]
            title += "\n" + "\n".join(textwrap.wrap("TRAIN " + "; ".join(parts), width=108))
    figure.suptitle(title, fontsize=12)
    epochs = sorted({int(row["epoch"]) for row in history if type(row.get("epoch")) is int})
    if epochs:
        margin = 0.5 if len(epochs) == 1 else max(0.5, (epochs[-1] - epochs[0]) * 0.015)
        limits = (epochs[0] - margin, epochs[-1] + margin)
        for axis in axes:
            axis.set_xlim(*limits)

    # Retain only measured panels and split the crowded native flow/thermal
    # family into readable groups. Historical histories use the same renderer.
    visible_axes = ([total_axis, validation_total_axis] if separate_totals else [total_axis]) + [selector_axis, native_axis, physics_axis, routing_axis]
    native_names = [name for name in all_names if term_group(name) == 0]
    flow_names = [name for name in native_names if name.startswith("flow/")]
    thermal_names = [name for name in native_names if name.startswith("temperature/") or name == "q_proxy"]
    if flow_names and thermal_names and len(native_names) > 5:
        other_names = [name for name in native_names if name not in flow_names + thermal_names]
        native_axis.clear()
        masked_count_total -= native_masked_count
        plot_term_group(native_axis, 0, flow_names)
        set_panel_title(native_axis, "Flow prediction losses", "Sampled TRAIN and held-out validation")
        native_axis.set_ylabel("Weighted loss contribution (dimensionless)")
        thermal_axis = figure.add_subplot(1, 1, 1)
        plot_term_group(thermal_axis, 0, thermal_names + other_names)
        set_panel_title(thermal_axis, "Thermal prediction losses", "Sampled TRAIN and held-out validation")
        thermal_axis.set_ylabel("Weighted loss contribution (dimensionless)")
        visible_axes.insert(3, thermal_axis)
    data_present = {axis: axis is total_axis or (separate_totals and axis is validation_total_axis)
                    or any(not line.get_label().startswith("_") for line in axis.lines)
                    for axis in visible_axes}
    # Concise labels keep definitions in the metadata sidecar. Work counters
    # remain in history/metadata rather than the default loss figure.
    total_axis.set_title("Optimized TRAIN and native validation totals" if response_run else
                         "Weighted loss totals (different reductions)")
    total_axis.set_ylabel("Weighted loss")
    if separate_totals:
        total_axis.set_title("Nominal TRAIN loss sum" if priority_run else "Total TRAIN loss")
        validation_total_axis.set_title("Dual-reader native validation subtotal" if auxiliary_validation_missing and
                                        observation_response_run and
                                        provider_identity['observation_response'].get('mode') == 'coupled_native' else
                                        "Native-only validation subtotal" if auxiliary_validation_missing else
                                        "Total measurable validation loss")
        validation_total_axis.set_xlabel("Completed epoch")
        validation_total_axis.set_ylabel("Weighted loss")
        validation_total_axis.grid(alpha=0.25, which="both")
        if validation_total_axis.lines:
            validation_total_axis.legend(fontsize=8, frameon=False)
    selector_axis.set_ylabel("Normalized MSE" if field_metric == "field_score" else "Selector metric")
    native_axis.set_title("Flow losses" if flow_names and thermal_names and len(native_names) > 5 else "Prediction losses")
    if flow_names and thermal_names and len(native_names) > 5:
        thermal_axis.set_title("Thermal losses")
    selector_axis.set_title((f"{joint_validation_label.capitalize()} field error" if joint_run else "Exposed validation field error") if field_metric == "field_score" else "Exposed validation selector")
    physics_axis.set_title("Physics and response losses")
    routing_axis.set_title("FIT response diagnostics (unweighted)" if response_run and diagnostic_names else
                           "Other objective losses")
    for axis in [native_axis, physics_axis, routing_axis] + ([thermal_axis] if flow_names and thermal_names and len(native_names) > 5 else []):
        axis.set_ylabel("Weighted loss")
        handles, labels = axis.get_legend_handles_labels()
        by_name = {}
        for handle, label in zip(handles, labels):
            name = label.removeprefix("TRAIN: ").removeprefix("HELD-OUT VALIDATION: ")
            by_name.setdefault(name, handle)
        if by_name:
            axis.legend(list(by_name.values()), list(by_name),
                        ncol=(1 if axis is routing_axis and response_run and diagnostic_names else 2),
                        fontsize=8, frameon=False,
                        title=("Unweighted FIT diagnostics" if axis is routing_axis and response_run
                               and diagnostic_names else
                               "Inherited TRAIN: dotted\nChild TRAIN: solid   VALIDATION: dashed"
                               if legacy_history_branch else
                               "Inherited TRAIN: dotted\nChild TRAIN: solid   VALIDATION: dashed"
                               if field_response_branch else
                               "Inherited TRAIN: sampled dotted, paired dash-dot\nChild TRAIN: solid   VALIDATION: dashed"
                               if history_branch is not None else "TRAIN: solid   VALIDATION: dashed"), title_fontsize=8)
    if response_run and diagnostic_names:
        routing_axis.set_ylabel("Unweighted scaled squared error")
    visible_axes = [axis for axis in visible_axes if data_present.get(axis, True)]
    for axis in list(figure.axes):
        if axis not in visible_axes:
            figure.delaxes(axis)
    if visible_axes:
        if masked_count_total:
            visible_axes[0].text(
                0.02, 0.02,
                "Nonpositive/nonfinite values masked on log axes; history unchanged.",
                ha="left", va="bottom", fontsize=8, transform=visible_axes[0].transAxes,
            )
        rows = math.ceil(len(visible_axes) / 2)
        height = max(4.6, 3.7 * rows)
        figure.set_size_inches(14, height)
        # These axes were created on several provisional grids. Give their
        # final shared grid fixed physical margins and row spacing rather than
        # asking constrained layout to resolve the reassigned axes on save.
        figure.set_layout_engine(None)
        top_margin = max(1.25, 0.9 + 0.2 * title.count("\n")) if history_branch is not None else 0.68
        grid = figure.add_gridspec(rows, 2, left=0.065, right=0.985,
                                   bottom=0.62 / height, top=1.0 - top_margin / height,
                                   wspace=0.22, hspace=0.4)
        for index, axis in enumerate(visible_axes):
            axis.set_subplotspec(grid[index // 2, index % 2])
            if epochs:
                axis.set_xlim(*limits)
            if history_branch is not None:
                for interval in history_intervals[:-1]:
                    axis.axvline(interval["end_epoch"] + 0.5, color="grey", linewidth=0.9,
                                 linestyle=":", alpha=0.8)
        # Legacy response histories use an empty cell for their dense legend;
        # scratch screening keeps unused grid cells blank.
        if (response_run and not scratch_family_run
                and len(visible_axes) % 2 and native_axis in visible_axes):
            legend = native_axis.get_legend()
            handles, labels = native_axis.get_legend_handles_labels()
            by_name = {}
            for handle, label in zip(handles, labels):
                name = label.removeprefix("TRAIN: ").removeprefix("HELD-OUT VALIDATION: ")
                by_name.setdefault(name, handle)
            if legend is not None and by_name:
                legend.remove()
                key_axis = figure.add_subplot(grid[rows - 1, 1])
                key_axis.set_axis_off()
                key_axis.legend(list(by_name.values()), list(by_name), loc="center left",
                                fontsize=8, frameon=False,
                                title="Prediction: TRAIN solid, VALIDATION dashed", title_fontsize=8)
    elif not history:
        figure.suptitle("No recorded training or validation metrics")

    validation_weights: dict[str, dict[str, float]] = {}
    for row in history:
        objective = objective_at(row)
        try:
            epoch = int(row["epoch"])
        except (KeyError, TypeError, ValueError):
            continue
        for name, weight in objective.get("term_weights", {}).items():
            validation_weights.setdefault(str(name), {})[str(epoch)] = float(weight)
    metadata = {
        "figure": "loss_curves",
        "layout": "data-dependent loss panels; absent groups and work counts omitted",
        "missing_validation_losses": "Validation objectives cannot be recovered when absent from saved history.",
        "panel_definitions": {
        "weighted_loss_totals": "Sum each epoch's recorded already-weighted TRAIN contributions. At review epochs use an explicit validation total if recorded, otherwise sum that review's recorded already-weighted validation objective terms. Nonfinite sums are masked. These are recorded sums; no scalar optimization objective is inferred for a non-scalar method. TRAIN and validation reductions and paths can differ.",
        "shared_name_loss_summary": "Sum same-named weighted loss terms recorded in both TRAIN and hard VALIDATION; this summary is not directly comparable because TRAIN uses a mean of macro-update means and validation pools valid elements. Adaptive TRAIN may include 25% fine-path loss replay; validation uses hard main-path loss only.",
            "native_prediction": "Visible note: prediction versus reference, scaled squared error. Validation uses the deployed hard-route main prediction and omits full-detail replay.",
            "physics": "Visible note: discrete heat-balance residual and response prediction losses. Thermal response and residual targets are TRAIN-only when absent from the exposed validation batch.",
            "field_selector": f"Visible note: normalized mean-square field error for {field_metric}; held-out selector used for checkpoint selection, shown separately from loss.",
            "routing": "Visible note: coarse-versus-fine prediction error, router probability error against residual-importance targets, and penalty on expected selected fine reads. Fine references and importance targets are unavailable on hard validation.",
            "train_work": "Visible note: TRAIN counter sums only, not measured executor time or savings. These counts do not establish sparse executor savings. Training includes full-detail replay where configured; validation work is not recorded.",
        },
        "term_definitions": {name: term_definition(name) for name in all_names},
        "validation_objective_weights_by_epoch": validation_weights,
        "recorded_value_convention": "TRAIN curves show weighted macro-update mean loss contributions. Validation curves apply the recorded provider weight after summing numerators and valid-element denominators over exposed validation batches.",
        "selector_metric_unit": "dimensionless normalized mean-square field error for field_score; otherwise provider-defined units",
        "training_loss_weight_note": "Each term definition lists its formula and fixed or calibrated provider weight. Validation objective weights by epoch are listed separately. TRAIN histories record already-weighted contributions.",
        "training_reduction": "Arithmetic mean of weighted macro-update means; each optimizer update has equal weight, including a partial final update.",
        "validation_reduction": "Pooled numerator divided by pooled valid-element denominator, then multiplied by provider term weight.",
        "prediction_path_comparison": "TRAIN follows the phase-specific optimization path and may include 25% fine-path loss replay; held-out loss uses deployed hard inference on the main prediction only.",
        "directly_comparable": False,
        "work_counter_definitions": {key: work_definitions[key] for key in work_keys},
        "validation_scope": "exposed held-out validation with hard inference; not an independent TEST result",
    }
    if joint_run:
        validation_label = ("checkpoint selector panel" if observation_response_run else
                            explicit_validation_label if explicit_validation_label else
                            "exposed canonical VAL89" if canonical_val89_joint else "fixed exposed DEV")
        metadata["validation_scope"] = f"{validation_label} joint inference; not an independent TEST result"
        metadata["prediction_path_comparison"] = (
            f"TRAIN and {validation_label} execute the same joint model. TRAIN averages macro-update means across updates; "
            f"{validation_label} pools valid elements at fixed review weights."
        )
        metadata["panel_definitions"].update({
            "shared_name_loss_summary": f"Same-named provider physical objectives on TRAIN and {validation_label}. Their reductions differ; this is not a directly comparable objective.",
            "native_prediction": "Provider-defined joint physical field losses against stored references, in TRAIN-fitted scales.",
            "field_selector": f"{validation_label.title()} {field_metric} used for checkpoint selection; not independent TEST evidence.",
            "routing": "Other provider-defined objectives; this joint family has no B/F gate or routing curriculum.",
            "train_work": "Executed primitive counter sums; counts alone do not establish sparse executor savings.",
        })
    if budgeted_native_run:
        metadata["panel_definitions"]["routing"] = (
            "Round8 learned native routing: binary dispatch and the serialized equal-case macro work-constraint penalty. "
            "The penalty is differentiated from the mean case residual over the complete optimizer update."
        )
        metadata["panel_definitions"]["train_work"] = (
            "Executed primitive counter sums and native dispatch work; counts are not a runtime or speed claim."
        )
    if typed_work_series:
        metadata["panel_definitions"]["train_work"] = (
            "Round9 per-type deterministic hard and relaxed full-catalogue retained fractions; "
            "all requests within each case are aggregated before equal-case means. "
            "Executed native rows remain separate saved counters; no memory or latency claim is inferred."
        )
    if paired_member_routing_run and not sampled_native_reader_run:
        for name in member_routing_native_terms & set(all_names):
            metadata["term_definitions"][name]["formula"] = (
                "TRAIN is 0.5 * matching all-eligible full-reader native field loss + 0.5 * matching joint95 "
                "restricted-reader native field loss. Validation uses the joint95 restricted path and the maintained native reduction. "
                "Both use the run's TRAIN-fitted normalizer."
            )
        metadata["panel_definitions"].update({
            "shared_name_loss_summary": (
                "TRAIN native terms average 0.5 all-eligible full-reader loss and 0.5 joint95 restricted-reader loss. "
                "Validation uses the joint95 restricted reader; TRAIN macro-update means and pooled validation reductions differ."
            ),
            "native_prediction": (
                ("R13-8 anchored" if anchored_member_routing_run else "R13-5")
                + " native flow, temperature, and q-proxy losses in TRAIN-fitted scales; TRAIN pairs full and joint95 "
                "restricted paths at equal weight, while validation uses joint95 restricted inference."
            ),
            "physics": "No separately fitted residual or response objective is present for this workflow.",
            "routing": "Member routing is learned through the paired native field objective; no separate routing penalty is fitted.",
            "train_work": (
                "Exact R13-5 M/E selected-value and cheap-score counters summed across full and joint95 restricted TRAIN decodes. "
                "Shared joint-address score counters are counted once per paired decode. These are actual work counts, "
                "not loss weights, latency, or executor savings."
            ),
        })
        metadata["training_objective_pairing"] = {
            "training_loss": "0.5 * full native field loss + 0.5 * joint95 restricted native field loss",
            "validation_loss": "joint95 restricted native field path",
            "full_loss_weight": 0.5,
            "restricted_loss_weight": 0.5,
        }
        if anchored_member_routing_run:
            metadata["panel_definitions"]["train_work"] = (
                "Actual anchored M/E full plus restricted value-reduction pairs and shared union raw-score pairs "
                "counted once. These counts are not latency or executor savings."
            )
            metadata["paired_work_series"] = anchored_work_series
            for series in anchored_work_series.values():
                for key in series["source_counters"]:
                    metadata["work_counter_definitions"][key] = series["aggregation"]
        else:
            metadata["paired_work_series"] = paired_work_series
            metadata["work_counter_definitions"].update(joint_member_routing_work_definitions)
            metadata["work_counter_definitions"][shared_joint_address_score_key] = (
                "Shared address-score rows computed once for the full/restricted paired decode"
            )
        metadata["prediction_path_comparison"] = (
            "TRAIN pairs all-eligible full-reader and joint95 restricted-reader native losses at 0.5 each, then averages "
            "macro-update means. Validation uses the joint95 restricted reader and pools valid elements at fixed review weights."
        )
    elif member_routing_run:
        metadata["panel_definitions"].update({
            "native_prediction": "Round13-3 native flow, temperature, and q-proxy prediction losses in TRAIN-fitted scales.",
            "physics": "No separately fitted residual or response objective is present for this workflow.",
            "routing": "The routing mechanism is trained through the joint field objective; no separate routing penalty is fitted.",
            "train_work": "Exact core_decode_primary_query M/E selected-value and cheap-score row counters. Symlog display preserves zero selected-row evidence; row counts are not measured latency or executor savings.",
        })
        metadata["work_counter_definitions"].update(member_routing_work_definitions)
    response_terms = [name for name in all_names if name.startswith("response/") and
                      loss_metadata and name in loss_metadata]
    if factual_response_run:
        metadata["panel_definitions"]["weighted_loss_totals"] = (
            "TRAIN sums the native losses and actual weighted factual changes. Scheduled validation "
            "covers native reconstruction. Response assessment uses a separate physical reader.")
        metadata["panel_definitions"]["physics"] = (
            "Signed field change on common physical support, with the detached per-update coefficient.")
    if local_response_run:
        metadata['panel_definitions']['weighted_loss_totals'] = (
            'TRAIN sums the recorded native and local-response contributions. VALIDATION is a native-only '
            'subtotal on the configured panel; local-response observations are not evaluated there. '
            'Prediction paths and reductions differ.')
        metadata['panel_definitions']['physics'] = (
            'Recorded weighted local-neighborhood absolute and response contributions, when active; '
            'local-response observations are not evaluated in native validation.')
    if observation_response_run:
        metadata['panel_definitions']['weighted_loss_totals'] = (
            'TRAIN sums the recorded native and shared observation contributions in saved accumulation order. '
            + ('VALIDATION is a native-only subtotal; the full auxiliary validation objective is unavailable. '
               if auxiliary_validation_missing else
               'VALIDATION includes native fields and all configured shared observation terms on its fixed panel. ')
            +
            'Prediction paths and reductions differ.')
        metadata['panel_definitions']['physics'] = (
            'Shared extra absolute, observed-scene response and spatial-response contributions on configured '
            'observation blocks. '
            + ('Native validation does not measure these auxiliary terms.' if auxiliary_validation_missing else
               'Auxiliary validation uses the declared paired full/restricted views at fixed observation draws.'))
        if provider_identity['observation_response'].get('mode') == 'coupled_native':
            metadata['panel_definitions']['weighted_loss_totals'] = (
                'TRAIN records native terms and, when enabled, the response loss calculated from the same native '
                'predictions. A sampled-reader TRAIN value is a probability-weighted estimate. '
                + ('VALIDATION is a dual-reader native subtotal; the response validation measurement is unavailable. '
                   if auxiliary_validation_missing else
                   'VALIDATION averages both readers on the fixed exposed panel; its native and response reductions are distinct.'))
            if priority_run:
                metadata['panel_definitions']['weighted_loss_totals'] += (
                    ' The TRAIN sum is nominal monitoring only: the response gradient is projected and '
                    'capped before the optimizer update, so that update is not the gradient of this sum.')
            metadata['panel_definitions']['physics'] = (
                'The response contribution uses matched physical observations and their existing native '
                'prediction and extraction dependencies. Validation uses both readers and declared physical masks.'
                if provider_identity['observation_response'].get('response_update_scope',
                    'disabled' if provider_identity['observation_response'].get('variant') == 'native_control'
                    else 'enabled') != 'disabled' else
                'The coupled native control has no fitted response contribution.')
        if sampled_native_reader_run:
            train_path = (
                'TRAIN executes one full or restricted reader per effective batch, with probability weighting '
                'for the 0.5 full + 0.5 restricted native objective.')
            validation_path = 'Validation executes both readers and averages their native losses at equal weight.'
            metadata['prediction_path_comparison'] = (
                f'{train_path} {validation_path} TRAIN averages macro-update means; validation pools valid '
                'elements at fixed review weights.')
            metadata['panel_definitions'].update({
                'shared_name_loss_summary': (
                    f'{train_path} {validation_path} Their reductions differ.'),
                'native_prediction': (
                    'Native physical-field losses against stored references in TRAIN-fitted scales. '
                    f'{train_path} {validation_path}'),
                'routing': (
                    'Member routing learns through the configured native objective and any enabled response '
                    'contribution; no separate routing penalty is fitted.'),
                'train_work': (
                    'Actual executed counters for the sampled TRAIN reader; unexecuted full/restricted '
                    'counterparts are not added. Counts are not latency or executor savings.'),
            })
            metadata['training_objective_pairing'] = {
                'training_loss': train_path,
                'validation_loss': validation_path,
                'full_loss_weight': 0.5,
                'restricted_loss_weight': 0.5,
            }
    if response_terms:
        metadata["panel_definitions"]["physics"] = (
            "TRAIN records weighted paired endpoint and finite-response loss contributions, including "
            "zero for disabled response weights; exposed native validation has no response labels."
        )
        metadata["panel_definitions"]["routing"] = (
            "Unweighted FIT response diagnostics use the same endpoint predictions and do not enter the "
            "optimized total; no separately fitted routing penalty is present."
            if diagnostic_names else
            "The reader and contextual organization receive gradients through native and response losses; "
            "no separately fitted routing penalty is present."
        )
    if legacy_response_run and not scratch_family_run:
        spec = provider_identity["thermal_state_response"]
        balanced_spec = provider_identity.get("r16_6_balanced", {})
        coefficient = float(balanced_spec.get("coefficient", spec.get("finite_response_coefficient", 0.1)))
        default_weights = ({"endpoint": 0.25, "field_delta": 0.08, "J_delta": 0.01, "P_delta": 0.01}
                           if coefficient == 0.1 else
                           {"endpoint": 0.25, "field_delta": 0.8 * coefficient,
                            "J_delta": 0.1 * coefficient, "P_delta": 0.1 * coefficient})
        weights = dict(provider_identity.get("response_objective_weights", default_weights))
        metadata["response_objective"] = {
            "finite_response_coefficient": coefficient,
            "component_weights": weights,
            "training_total": "sum of recorded weighted native, endpoint and finite-response contributions",
            "validation_total": "native validation terms only; excludes FIT endpoints and response labels",
            "diagnostics": "unweighted equal-family/action FIT means, separate from optimized loss",
        }
        metadata["panel_definitions"]["weighted_loss_totals"] = (
            "TRAIN is this arm's recorded optimized objective; VALIDATION is the common native objective "
            "on the exposed panel. Their prediction paths and reductions differ; TRAIN totals from "
            "different objective weights are not a shared model-quality metric."
        )
    if scratch_family_run:
        family = provider_identity.get("r16_10_family", {})
        metadata["response_objective"] = {
            "arm": provider_identity["recipe"]["r16_10_family"]["arm"],
            "component_coefficients": dict(family.get("coefficients", {})),
            "active_components": [name.removeprefix("family/") for name in all_names
                                  if name.startswith("family/")],
            "ramp": ("min(local post-training epoch / 40, 1)"
                     if provider_identity.get("r16_10_posttrain") else
                     "zero through epoch 10, (epoch-10)/40 through 50, then one"),
            "training_total": "sum of recorded weighted native and active family contributions",
            "validation_total": "native objective on fixed sampled VAL9/89; excludes family objectives",
            "family_reduction": "equal family means; five equal endpoints and paired full/P95 views",
        }
        metadata["validation_scope"] = "fixed input-stratified sampled VAL9/89; exposed development evidence"
        metadata["panel_definitions"]["physics"] = (
            "Recorded weighted endpoint, finite-response and decision family objectives, when active; "
            "no family labels enter native validation."
        )
    if state_response_run:
        config = provider_identity.get("state_response", {})
        calibration = provider_identity.get("state_response_calibration")
        metadata["response_objective"] = {
            "component_coefficients": dict(calibration.get("coefficients", {})) if calibration else {},
            "calibration": calibration if calibration else "pending",
            "ramp": {"warmup_epochs": int(config.get("warmup_epochs", 10)),
                     "ramp_epochs": int(config.get("ramp_epochs", 40))},
            "training_total": "sum of recorded weighted native and active family contributions",
            "validation_total": "native objective on the configured validation panel; excludes family objectives",
            "family_reduction": "equal family and action means with paired full and restricted views",
        }
        metadata["validation_scope"] = str(provider_identity.get("validation_scope", "configured validation panel"))
        metadata["panel_definitions"]["physics"] = (
            "Recorded weighted endpoint and finite-response family objectives; "
            "no family labels enter native validation."
        )
        metadata["panel_definitions"]["weighted_loss_totals"] = (
            "TRAIN is the sum of recorded weighted native and family objectives; VALIDATION is the native "
            "objective on the configured panel. Prediction paths and reductions differ."
        )
    if (provider_identity and provider_identity.get("thermal_state_response") and
            provider_identity.get("restricted_evaluation_execution") == "all_native"):
        for name in member_routing_native_terms & set(all_names):
            metadata["term_definitions"][name]["formula"] = (
                "TRAIN and validation use the all-native reader and the run's TRAIN-fitted normalizer; "
                "TRAIN macro-update means and pooled validation reductions differ."
            )
        metadata["panel_definitions"].update({
            "shared_name_loss_summary": "TRAIN and validation use the all-native reader; their reductions differ.",
            "native_prediction": "Native flow, temperature, and q-proxy losses use one all-native read in TRAIN and validation.",
            "train_work": "Recorded all-native work counters are execution counts, not latency or executor savings.",
        })
        metadata["training_objective_pairing"] = {
            "training_loss": "one all-native native field read",
            "validation_loss": "one all-native native field read",
        }
        metadata["prediction_path_comparison"] = (
            "TRAIN and validation use the all-native reader; TRAIN averages macro-update means and validation pools valid elements."
        )
        metadata.pop("paired_work_series", None)
    if field_response_branch:
        def response_description(interval: Mapping[str, Any]) -> str:
            if interval['objective_stage'] == 'native_only':
                return "Original native-only objective; auxiliary response losses were not measured."
            return ("Both readers and absolute anchors are retained; difference contribution multiplier "
                    f"{interval['difference_contribution_multiplier']:g}.")
        training_description = " ".join(f"{interval_span(interval).capitalize()}: {response_description(interval)}"
                                        for interval in history_intervals)
        validation_path = ("Recorded validation objective uses its saved native and auxiliary scope; "
                           "TRAIN and validation reductions differ.")
        metadata["field_response_history_branch"] = dict(history_branch)
        metadata["inherited_term_definitions"] = copy.deepcopy(dict(inherited_terms))
        metadata["recording_definition_intervals"] = [
            {**{key: interval[key] for key in ("start_epoch", "end_epoch", "objective_stage", "difference_contribution_multiplier", "recording_definitions")},
             "training_loss": response_description(interval),
             "term_definitions": copy.deepcopy(dict(interval["definitions"]["terms"])),
             **{key: copy.deepcopy(interval["definitions"][key])
                for key in ("training_loss_order", "training_total_order") if key in interval["definitions"]}}
            for interval in history_intervals]
        metadata["training_objective_pairing"] = {"training_loss": training_description,
                                                  "validation_loss": validation_path}
        metadata["prediction_path_comparison"] = f"{training_description} {validation_path}"
        cases = provider_identity.get("validation_case_ids", ()) if provider_identity else ()
        metadata["validation_scope"] = (f"Routine input-selected validation panel ({len(cases)} cases); "
                                        "not an independent TEST result." if cases else
                                        "Routine configured validation panel; not an independent TEST result.")
        metadata["recorded_value_convention"] = (
            "TRAIN components and recorded validation objective terms are already weighted. "
            "Sum those recorded terms once; never apply their displayed weights again.")
        metadata["panel_definitions"].update({
            "weighted_loss_totals": "TRAIN uses the recorded total at each epoch with its objective interval. "
                "VALIDATION sums the already-weighted saved objective terms once; native and auxiliary validation retain their recorded scopes.",
            "field_selector": f"{joint_validation_label.capitalize()} {field_metric} used for checkpoint selection.",
            "shared_name_loss_summary": "Native and auxiliary terms are saved weighted contributions; TRAIN and validation reductions differ.",
            "physics": "Absolute-field and field-difference losses at common physical positions; their contribution follows each saved objective interval.",
        })
    elif history_branch is not None:
        child_train = reader_description(child_policy)
        inherited_train = (reader_description(history_intervals[0]["reader_policy"]) if legacy_history_branch else
                           " ".join(f"{interval_span(interval).capitalize()}: "
                                    f"{reader_description(interval['reader_policy'])}"
                                    for interval in history_intervals[:-1]))
        validation_path = "Validation executes both readers and averages their native losses at equal weight."
        if legacy_history_branch:
            training_description = f"Through epoch {boundary}: {inherited_train} From epoch {boundary + 1}: {child_train}"
        else:
            training_description = " ".join(f"{interval_span(interval).capitalize()}: "
                                             f"{reader_description(interval['reader_policy'])}"
                                             for interval in history_intervals)
        metadata["native_reader_history_branch"] = {
            **dict(history_branch),
            "inherited_epochs": f"1..{boundary}",
            "child_epochs": f"{boundary + 1} onward",
            "inherited_training_loss": inherited_train,
            "child_training_loss": child_train,
            "validation_loss": validation_path,
        }
        metadata["inherited_term_definitions"] = copy.deepcopy(dict(inherited_terms))
        if not legacy_history_branch:
            metadata["recording_definition_intervals"] = [
                {**{key: interval[key] for key in ("start_epoch", "end_epoch", "reader_policy", "recording_definitions")},
                 "training_loss": reader_description(interval["reader_policy"]),
                 "term_definitions": copy.deepcopy(dict(interval["definitions"]["terms"])),
                 **{key: copy.deepcopy(interval["definitions"][key])
                    for key in ("training_loss_order", "training_total_order") if key in interval["definitions"]}}
                for interval in history_intervals
            ]
        metadata["term_definitions"] = {name: term_definition(name) for name in all_names}
        metadata["training_objective_pairing"] = {
            "training_loss": training_description,
            "validation_loss": validation_path,
            "full_loss_weight": 0.5,
            "restricted_loss_weight": 0.5,
        }
        metadata["prediction_path_comparison"] = (
            f"{training_description} {validation_path} TRAIN averages macro-update means; validation pools valid elements.")
        metadata["panel_definitions"].update({
            "weighted_loss_totals": "TRAIN uses the recorded total at each epoch; reader policies are labeled at each definition boundary. "
                                    "VALIDATION is the recorded dual-reader objective; TRAIN and validation reductions differ.",
            "shared_name_loss_summary": metadata["prediction_path_comparison"],
            "native_prediction": "Native physical-field losses against stored references in TRAIN-fitted scales. "
                                 + metadata["prediction_path_comparison"],
            "routing": "Member routing learns through the native objective; no separate routing penalty is fitted.",
            "train_work": "Recorded forward-work counters reflect the reader or readers used in each forward pass; "
                          "backward and recomputation work is not counted, and counts alone do not establish runtime or savings.",
        })
        metadata.pop("paired_work_series", None)
    output.mkdir(parents=True, exist_ok=True)
    metadata_output.mkdir(parents=True, exist_ok=True)
    _atomic_json(metadata_output / "loss_curves_metadata.json", metadata)
    if auxiliary_validation_missing and metadata_output != output:
        _atomic_json(output / "loss_curves_metadata.json", metadata)
    initial_history = (len(history) == 1 or (history_branch is not None and epochs_present
                                             and max(epochs_present) == boundary))
    for suffix in ("pdf", "png"):
        destination = output / f"loss_curves.{suffix}"
        temporary = output / f".loss_curves.{os.getpid()}.tmp.{suffix}"
        figure.savefig(temporary, format=suffix, dpi=140)
        os.replace(temporary, destination)
        if initial_history:
            initial = output / f"loss_curves_initial.{suffix}"
            if not initial.exists():
                initial_temporary = output / f".loss_curves_initial.{os.getpid()}.tmp.{suffix}"
                initial_temporary.write_bytes(destination.read_bytes())
                os.replace(initial_temporary, initial)
    if initial_history and not (metadata_output / "loss_curves_initial_metadata.json").exists():
        _atomic_json(metadata_output / "loss_curves_initial_metadata.json", metadata)
    figure.clear()
