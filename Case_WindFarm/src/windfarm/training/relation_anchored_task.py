"""Native five-role Wind training bridge for the relation-anchored adapter."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import json

import numpy as np
import torch

from honf_forward_core.content_hypergraph import ContentHypergraphCoreV2
from honf_forward_core.models import relation_anchored_config
from honf_runtime.paths import PROJECT_ROOT
from honf_runtime.unified_training import OptimizerGroupSpec, SamplingKey, ScheduleSpec

from ..relation_anchored import WindRelationAnchoredAdapter
from .content_hypergraph_task import (
    WindContentHypergraphTaskV2, WindContentPredictions, _build_wind_content_task,
)
from .joint_task import (
    _fit_or_load_role_scales, _read_role_scale_cache, _role_scale_cache_key, _sha256,
    _fit_or_load_formal_transforms, _read_transform_cache, _wind_dataset_fingerprint,
    fit_velocity_statistics,
)
from .unified_task import _fit_train_role_scales, _role_counts_for_query_count


def _saved_wind_path(value):
    """Resolve historical paths anchored at the directory containing HONF_Proj."""
    path = Path(value).expanduser()
    if path.parts[:1] == ('HONF_Proj',):
        return PROJECT_ROOT.joinpath(*path.parts[1:])
    return path


def _load_replayed_full_train_transforms(*, existing_cache, **kwargs):
    """Reuse a moved TRAIN420 cache after replaying every TRAIN fit draw."""
    try:
        return _fit_or_load_formal_transforms(**kwargs)
    except FileNotFoundError:
        pass
    path = _saved_wind_path(existing_cache).absolute()
    payload = json.loads(path.read_text(encoding="utf-8"))
    key = payload["cache_key"]
    saved = _read_transform_cache(path, key)
    expected = {
        "dataset_profile": kwargs["profile_id"],
        "subset_manifest_sha256": str(kwargs["manifest"]["manifest_sha256"]),
        "training_fingerprint": str(kwargs["training_fingerprint"]),
        "train_row_indices": np.asarray(kwargs["train_rows"], dtype=np.int64).tolist(),
        "train_layout_indices": list(kwargs["train_layouts"]),
        "samples_per_row": 8192, "profile_bins": 32, "seed": int(kwargs["seed"]),
    }
    if saved is None or any(key.get(name) != value for name, value in expected.items()):
        raise ValueError("Saved Wind transforms differ from the original full TRAIN recipe.")
    normalizer, profile = saved
    actual_normalizer, actual_profile = fit_velocity_statistics(
        kwargs["view"].volume, kwargs["train_rows"], samples_per_row=8192,
        seed=int(kwargs["seed"]), profile_bins=32)
    if (actual_normalizer.to_dict() != normalizer.to_dict()
            or actual_profile.to_dict() != profile.to_dict()):
        raise ValueError("Saved Wind transforms do not reproduce on all TRAIN420 fit draws.")
    return normalizer, profile, {
        "mode": "explicit_saved_transform_exact_full_train_replay",
        "cache_file": str(path), "cache_file_sha256": _sha256(path),
        "saved_dataset_fingerprint": key["dataset_fingerprint"],
        "dataset_fingerprint": _wind_dataset_fingerprint(kwargs["view"]),
        "training_rows_sha256": key["train_row_indices_sha256"],
        "source_rows": len(kwargs["train_rows"]), "samples_per_row": 8192,
        "wind_test_target_values_read": False, "solver_attempts": 0,
        "scope": "Exact sampled transform fit on every TRAIN row; not whole-dataset identity.",
    }


def _load_panel_verified_role_scales(*, existing_cache, **kwargs):
    """Reuse an explicit saved calibration only after replaying its TRAIN panel.

    Dataset filesystem identity remains the current identity; equal sampled
    panel evidence does not assert identity of the full underlying dataset.
    """
    try:
        return _fit_or_load_role_scales(**kwargs)
    except FileNotFoundError:
        pass
    path = _saved_wind_path(existing_cache).absolute()
    payload = json.loads(path.read_text(encoding="utf-8"))
    old_key = payload["cache_key"]
    saved = _read_role_scale_cache(path, old_key)
    current_key = _role_scale_cache_key(
        view=kwargs["view"], manifest=kwargs["manifest"], train_rows=kwargs["train_rows"],
        train_layouts=kwargs["train_layouts"], profile_id=str(kwargs["manifest"]["subset_id"]),
        training_fingerprint=kwargs["training_fingerprint"], normalizer=kwargs["normalizer"],
        profile=kwargs["profile"], native_sampling_protocol=kwargs.get("native_sampling_protocol"))
    old_other = {k: v for k, v in old_key.items() if k != "dataset_fingerprint"}
    current_other = {k: v for k, v in current_key.items() if k != "dataset_fingerprint"}
    if saved is None or old_other != current_other:
        raise ValueError("Saved Wind calibration differs from the current TRAIN recipe or bindings.")
    actual = _fit_train_role_scales(
        kwargs["view"], kwargs["train_rows"], kwargs["train_layouts"], kwargs["profile"], kwargs["normalizer"],
        training_fingerprint=kwargs["training_fingerprint"], catalogue_cache=kwargs["catalogue_cache"])
    volatile = {"catalogue_build_or_lookup_seconds", "native_target_sampling_seconds", "catalogue_cache_after_calibration"}
    actual = {name: value for name, value in actual.items() if name not in volatile}
    if actual != saved:
        raise ValueError("Saved Wind calibration does not reproduce on its current TRAIN panel.")
    return saved, {
        "mode": "explicit_saved_calibration_exact_train_panel_replay",
        "cache_file": str(path), "cache_file_sha256": _sha256(path),
        "saved_dataset_fingerprint": old_key["dataset_fingerprint"],
        "dataset_fingerprint": current_key["dataset_fingerprint"],
        "all_other_cache_key_fields_equal": True, "all_nonvolatile_calibration_fields_equal": True,
        "scope": "deterministic TRAIN calibration panel only; not whole-dataset identity",
    }


class WindRelationAnchoredTask(WindContentHypergraphTaskV2):
    """Reuse native sampling and five-role losses with masked ragged batches."""

    def identity_payload(self):
        result = dict(self._native_identity)
        result.update(schema="wind_relation_anchored_provider_v1", family="relation_anchored", model_family="relation_anchored",
                      architecture="relation_anchored", model_config=self.model.core.get_config(),
                      adapter_state=self.model.state_payload(), recipe=self.recipe)
        result["environment_representation"] = dict(result["environment_representation"],
            token_shape=list(self.model.environment_shape), record_count=int(np.prod(self.model.environment_shape)),
            characteristic_length="support.extent_D / environment_shape, per axis")
        result["coordinate_frame"] = dict(result["coordinate_frame"],
            environment_characteristic_length="support.extent_D / environment_shape, per axis")
        result["training"] = dict(result["training"], total_epochs=self.total_epochs,
            microbatch_size=self.max_microbatch_cases, optimizer_schedule=vars(self._schedule()),
            primary_queries_per_case=self.primary_queries,
            sampling_dataset_id=self.sampling_dataset_id, scene_execution="batched with masked module padding")
        if "initialization_seed" in self.recipe:
            result["training"].update(initialization_seed=int(self.recipe["initialization_seed"]),
                                      sampling_seed=int(self.seed))
        if hasattr(self, "evaluation_validation_rows"):
            result["evaluation_panels"] = {"train_rows": list(self.evaluation_train_rows),
                                           "validation_rows": list(self.evaluation_validation_rows)}
        if self.recipe["schema"] in ("wind_relation_anchored_r15_2_v2", "wind_relation_anchored_v1"):
            result["training"].update(physical_batch_size=self.max_microbatch_cases,
                                      gradient_accumulation=self.recipe.get("gradient_accumulation", False))
            result["validation"] = {
                "queries_per_case": self.validation_query_count,
                "microbatch_size": self.validation_microbatch_cases,
                "role_query_counts": _role_counts_for_query_count(self.validation_query_count),
                "sampling_epoch": 0, "partition": ("original fixed VALID90" if self.recipe["protocol"] == "full_train1000" else "fixed DEV24"),
            }
            if hasattr(self, "evaluation_validation_rows"):
                result["validation"]["partition"] = (
                    "complete declared validation membership" if self.recipe.get("validation_membership") == "full"
                    else "explicit input-selected validation panel")
        result["uncovered_train_module_count_strata"] = list(
            self.manifest.get("train_layout_selection", {}).get("uncovered_turbine_count_strata_by_limited_selection", ()))
        return result

    def serialization_payload(self):
        return {"schema": "wind_relation_anchored_inference_v1", "adapter_state": self.model.state_payload(),
                "data_binding": self.identity_payload()["normalizer_and_background_source"],
                "objective": self.identity_payload()["objective"]}

    def _schedule(self):
        return ScheduleSpec(peak_lr=3e-4, warmup_start_lr=3e-4, warmup_epochs=0,
                            hold_through_epoch=self.total_epochs - 1,
                            total_epochs=self.total_epochs, final_lr=3e-4)

    def optimizer_groups(self, model, arm, stage):
        if model is not self.model or arm != "relation_anchored" or stage != "joint":
            raise ValueError("Wind relation-anchored optimizer requires its own joint model.")
        names = tuple(name for name, parameter in model.named_parameters() if parameter.requires_grad)
        excluded = tuple(name for name in names if name.endswith(".bias") or "norm" in name.lower())
        decay = tuple(name for name in names if name not in set(excluded))
        return tuple(OptimizerGroupSpec(label, group, self._schedule(), weight_decay=weight_decay,
                                       betas=(0.9, 0.999), eps=1e-8)
                     for label, group, weight_decay in (("wind_decay", decay, 1e-5),
                                                        ("wind_no_decay", excluded, 0.0)) if group)

    def make_scene(self, scene_inputs):
        return scene_inputs

    def preparation_summary(self):
        result = dict(super().preparation_summary())
        result["environment_token_shape"] = list(self.model.environment_shape)
        return result

    def predict_native(self, model, scene, receivers, execution_mode="relation_anchored", phase="joint",
                       epoch=0, temperature=None):
        del epoch, temperature
        if model is not self.model or execution_mode != "relation_anchored" or phase not in ("joint", "development", "validation"):
            raise ValueError("Invalid Wind relation-anchored model or execution mode.")
        cases = [SimpleNamespace(index=item.row_index, case=item.case_name, layout_index=item.layout_index,
                wind_direction_deg=item.wind_direction_deg, module_centers=item.module_centers_D,
                module_features=item.module_features, module_present=item.module_present,
                global_context=item.operating_features,
                support=SimpleNamespace(lower_D=item.support_lower_D, extent_D=item.support_extent_D)) for item in scene]
        native = model.make_scene_batch(cases, module_ids=[item.module_ids for item in scene])
        coords = torch.as_tensor(np.array(receivers.coordinates_D, copy=True), device=self.device,
                                 dtype=next(model.parameters()).dtype)
        ids = torch.as_tensor(np.array(receivers.flat_indices, copy=True), device=self.device)
        query = model.make_query(native, coords, query_ids=ids)
        organization = model.core.prepare(native)
        output = model.core.decode(organization, query)
        work = {f"{prefix}_{name}": int(count)
                for prefix, counts in (("core_prepare", organization.work_counts),
                                       ("core_decode", output.work_counts))
                for name, count in (counts or {}).items()}
        velocity, baseline, delta = model.transforms.physical_velocity(output.joint_fields, query.coordinates)
        predictions = WindContentPredictions(velocity, output.joint_fields, delta, baseline,
            torch.as_tensor(np.array(receivers.role_ids, copy=True), device=self.device))
        return predictions, {"work": work}

    def work_counts(self, batch, predictions, auxiliary_state):
        del predictions
        return {**auxiliary_state["work"], "native_receivers": int(np.prod(batch.receivers.coordinates_D.shape[:2])),
                "active_physical_sources": sum(int(np.count_nonzero(item.module_present)) for item in batch.scene_inputs),
                "module_padding_slots": len(batch.scene_inputs) * max(len(item.module_present) for item in batch.scene_inputs)
                    - sum(len(item.module_present) for item in batch.scene_inputs),
                "environment_records": len(batch.scene_inputs) * int(np.prod(self.model.environment_shape)),
                "complete_native_prediction": 1}

    def training_state_dict(self):
        return {"training_samples": self.training_samples, "validation_samples": self.validation_samples}

    def load_training_state_dict(self, state):
        self.training_samples = int(state.get("training_samples", 0))
        self.validation_samples = int(state.get("validation_samples", 0))

    def training_history_columns(self):
        """Record the actual joint Wind losses in their executed order."""
        from .unified_task import ROLE_NAMES
        losses = tuple(f"train_losses.native_role/{role}" for role in ROLE_NAMES)
        auxiliary = tuple(f"train_losses.{name}" for name in getattr(self, "auxiliary_loss_names", ()))
        work = ("native_receivers", "active_physical_sources", "module_padding_slots",
                "environment_records", "complete_native_prediction", "gradient_norm")
        return (*losses, *auxiliary, *(f"work_counts.{name}" for name in work))

    def training_column_definitions(self):
        names = ("native_receivers", "active_physical_sources", "module_padding_slots",
                 "environment_records", "complete_native_prediction")
        return {f"work_counts.{name}": {"dtype": "float", "unit": "count",
                    "meaning": "Epoch sum of " + name.replace("_", " ")} for name in names}

    def validation_batches(self):
        if not hasattr(self, "evaluation_validation_rows"):
            return super().validation_batches()
        def batches():
            for batch in self.native_evaluation_batches("validation", self.evaluation_validation_rows,
                                                         microbatch_size=self.validation_microbatch_cases):
                self.validation_samples += len(batch.case_keys)
                yield batch
        return batches()

    def reduce_native_metrics(self, records, *, expected_rows=None):
        if expected_rows is None and hasattr(self, "evaluation_validation_rows"):
            expected_rows = self.evaluation_validation_rows
        return super().reduce_native_metrics(records, expected_rows=expected_rows)

    def native_evaluation_rows(self, split, case_keys=None):
        if hasattr(self, "evaluation_validation_rows"):
            admitted = self.evaluation_validation_rows if split == "validation" else (
                self.evaluation_train_rows if split == "train" else None)
            if admitted is None:
                raise ValueError("Wind evaluation split must be validation or train.")
            rows = tuple(admitted if case_keys is None else map(int, case_keys))
            if not rows or len(set(rows)) != len(rows) or not set(rows) <= set(admitted):
                raise ValueError("Wind evaluation rows must belong to the explicit admitted panel.")
            return rows
        return super().native_evaluation_rows(split, case_keys)

    def native_evaluation_batches(self, split="validation", case_keys=None, *, microbatch_size=None):
        if not hasattr(self, "evaluation_validation_rows"):
            return super().native_evaluation_batches(split, case_keys, microbatch_size=microbatch_size)
        rows = self.native_evaluation_rows(split, case_keys)
        chunk = self.validation_microbatch_cases if microbatch_size is None else int(microbatch_size)
        if not 1 <= chunk <= self.validation_microbatch_cases:
            raise ValueError("Wind panel microbatch must fit the declared evaluation batch size.")
        def batches():
            for batch_index, start in enumerate(range(0, len(rows), chunk)):
                key = SamplingKey(self.seed, 0, 0, batch_index, "native_endpoint", "shared",
                                  sampling_version=self.sampling_version, dataset_id=self.sampling_dataset_id)
                yield self._make_batch(rows[start:start + chunk], key, validation=split == "validation",
                    query_count=self.validation_query_count, stream_validation=True, track_samples=False)
        return batches()

    def reduce_native_evaluation_metrics(self, records, *, split, case_keys=None):
        result = dict(super().reduce_native_evaluation_metrics(records, split=split, case_keys=case_keys))
        if hasattr(self, "evaluation_validation_rows"):
            result["query_count_per_row"] = self.validation_query_count
            result["endpoint_selection"] = "explicit input-selected evaluation panel"
        return result


def build_wind_relation_anchored_task(recipe, device):
    """Load the existing subset or original full split and build a fresh model."""
    value = dict(recipe)
    full = value.get("protocol") == "full_train1000"
    if value.get("schema") == "wind_relation_anchored_v1":
        _validate_generic_recipe(value)
        return _build_wind_relation_anchored_from_validated(value, device, full=full, tuned=True)
    tuned = value.get("schema") == "wind_relation_anchored_r15_2_v2"
    required = {"schema": "wind_relation_anchored_r15_2_v2" if tuned else "wind_relation_anchored_r15_2_v1",
                "dataset": "wind", "architecture": "relation_anchored",
                "protocol": "full_train1000" if full else "development", "seed": 42,
                "primary_queries": 8192 if tuned else 4096, "effective_batch_size": 24,
                "total_epochs": 1000 if full else 200, "precision": "fp32", "optimizer_bias_norm_exclusion": True}
    if tuned:
        required.update(protocol="full_train1000", microbatch_size=24, query_tile_size=1024,
                        validation_queries=4096, validation_microbatch_size=4, gradient_accumulation=False)
    if any(value.get(k) != v for k, v in required.items()):
        raise ValueError("Wind R15-2 recipe differs from its declared subset/full workload.")
    if value.get("catalogue_cache_ram_bytes") != (128 if full else 32) * 1024**3:
        raise ValueError("Wind requires its declared subset/full catalogue RAM bound.")
    shape = tuple(value["environment_shape"])
    if tuned and shape != (8, 4, 4):
        raise ValueError("Wind Q8192/batch24 uses the declared W2 8x4x4 environment grid.")
    if shape not in ((4, 4, 4), (8, 4, 2), (8, 8, 2), (8, 4, 4), (8, 8, 4)):
        raise ValueError("Unsupported Wind environment shape.")
    return _build_wind_relation_anchored_from_validated(value, device, full=full, tuned=tuned)



def _validate_generic_recipe(value):
    """Validate a configurable execution around the existing native data contract."""
    fixed = {"dataset": "wind", "architecture": "relation_anchored", "seed": 42,
             "effective_batch_size": 24, "precision": "fp32",
             "optimizer_bias_norm_exclusion": True}
    if any(value.get(key) != expected for key, expected in fixed.items()):
        raise ValueError("Wind generic recipe does not match the native training contract.")
    if value.get("protocol") not in ("development", "full_train1000"):
        raise ValueError("Wind protocol must select development or full_train1000 membership.")
    for key in ("total_epochs", "primary_queries", "validation_queries", "query_tile_size"):
        if type(value.get(key)) is not int or value[key] < 1:
            raise ValueError(f"{key} must be a positive integer.")
    for key in ("primary_queries", "validation_queries"):
        _role_counts_for_query_count(value[key])
    for key in ("microbatch_size", "validation_microbatch_size"):
        if type(value.get(key)) is not int or not 1 <= value[key] <= 24:
            raise ValueError(f"{key} must be an integer in [1, 24].")
    if type(value.get("gradient_accumulation")) is not bool or value["gradient_accumulation"] != (value["microbatch_size"] < 24):
        raise ValueError("gradient_accumulation must reflect whether the physical batch is smaller than 24.")
    shape = value.get("environment_shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("environment_shape must contain three positive integers.")
    expected_cache = (128 if value["protocol"] == "full_train1000" else 32) * 1024**3
    if value.get("catalogue_cache_ram_bytes") != expected_cache:
        raise ValueError("Wind generic recipe requires the native membership cache bound.")
    if not value.get("existing_role_scale_cache") or (value["protocol"] == "full_train1000" and not value.get("existing_transform_cache")):
        raise ValueError("Wind generic recipe requires existing train-fitted calibration bindings.")
    if "initialization_seed" in value and (type(value["initialization_seed"]) is not int or value["initialization_seed"] < 0):
        raise ValueError("Wind initialization_seed must be a nonnegative integer.")
    if value.get("message_reuse", "coefficient_only") not in ("coefficient_only", "receiver_specific"):
        raise ValueError("Wind message_reuse must be coefficient_only or receiver_specific.")

def _configure_evaluation_panels(provider, value):
    """Bind explicit TRAIN diagnostics and either sampled or full validation."""
    membership = value.get("validation_membership")
    if membership not in (None, "full"):
        raise ValueError("validation_membership must be 'full' when specified.")
    if membership == "full" and "evaluation_validation_rows" in value:
        raise ValueError("Full validation derives its rows from the declared split; omit evaluation_validation_rows.")
    if membership == "full" or "evaluation_validation_rows" in value or "evaluation_train_rows" in value:
        for field, available in (("evaluation_train_rows", provider.train_rows),
                                 ("evaluation_validation_rows", provider.validation_rows)):
            raw = list(map(int, available)) if field == "evaluation_validation_rows" and membership == "full" else value.get(field)
            limit = 9 if field == "evaluation_train_rows" and len(available) == 72 else int(np.ceil(.1 * len(available)))
            if field == "evaluation_validation_rows" and membership == "full":
                limit = len(available)
            if (not isinstance(raw, list) or not raw or any(type(row) is not int for row in raw)
                    or len(raw) != len(set(raw)) or not set(raw) <= set(map(int, available))
                    or len(raw) > limit):
                raise ValueError(f"{field} must declare unique input-selected rows within its allowed split coverage.")
            setattr(provider, field, tuple(raw))
        provider.training_output_policy = "csv_v3"
        if membership == "full":
            provider.wind_validation_csv_components = True


def _build_wind_relation_anchored_from_validated(value, device, *, full, tuned):
    """Build from a case-specific validated workload without changing legacy validation."""
    shape = tuple(value["environment_shape"])
    old = dict(value, schema="content_hypergraph_recipe_v2", architecture="A2-H6" if full else "A2-D",
               total_epochs=5000 if full else 2500, primary_queries=4096,
               edge_access="full",
               model={"context_dim": 128, "num_heads": 4, "context_depth": 2, "num_hyperedges": 6,
                      "thermal_response_rank": 0, "local_hidden_dim": 128, "dropout": 0.0})
    if full:
        old["approved_stop_after"] = 1000
    # Only the native loader receives resolved locations. Keep the recorded
    # scientific recipe intact for state restoration and identity comparisons.
    for key in ("pilot_root", "role_scale_cache_dir", "manifest_path",
                "normalization_path", "normalization_binding_path"):
        if key in old:
            old[key] = str(_saved_wind_path(old[key]))
    existing_cache = value["existing_role_scale_cache"]
    _, provider = _build_wind_content_task(old, "cpu", schema_version=2,
        require_prebuilt_catalogue=True,
        role_scale_loader=lambda **kwargs: _load_panel_verified_role_scales(existing_cache=existing_cache, **kwargs),
        transform_loader=(lambda **kwargs: _load_replayed_full_train_transforms(
            existing_cache=value["existing_transform_cache"], **kwargs)) if full else None)
    # The historical loader supplies data/transforms; live workload and identity
    # use the requested training queries and the unchanged fixed validation panel.
    provider.primary_queries = int(value["primary_queries"])
    provider.role_query_counts = _role_counts_for_query_count(provider.primary_queries)
    if tuned:
        provider.validation_query_count = int(value["validation_queries"])
        provider.validation_microbatch_cases = int(value["validation_microbatch_size"])
    native_identity = provider.identity_payload()
    initialization_seed = int(value.get("initialization_seed", 42))
    base = ContentHypergraphCoreV2(module_input_dim=2, environment_input_dim=7, coordinate_dim=3,
        query_input_dim=7, operating_input_dim=11, output_dim=3, architecture="A2-D", context_dim=128,
        num_heads=4, context_depth=2, local_hidden_dim=128, dropout=0.0, init_seed=initialization_seed).get_config()
    config = relation_anchored_config("relation_anchored", base, input_dataset="wind",
                                      query_tile_size=int(value["query_tile_size"]),
                                      message_reuse=value.get("message_reuse", "coefficient_only"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(initialization_seed)
        model = WindRelationAnchoredAdapter(provider.adapter.normalizer, provider.adapter.background_profile,
                                            core_config=config, environment_shape=shape).to(device)
    provider.__class__ = WindRelationAnchoredTask
    provider._native_identity = native_identity
    provider.model, provider.recipe, provider.total_epochs, provider.device = model, value, int(value["total_epochs"]), torch.device(device)
    _configure_evaluation_panels(provider, value)
    return model, provider
