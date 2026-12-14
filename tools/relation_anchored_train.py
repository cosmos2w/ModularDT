#!/usr/bin/env python3
"""Train, resume and evaluate native relation-anchored case adapters."""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
for directory in (PROJECT / "src", PROJECT / "Case_ThermalChannel/src", PROJECT / "Case_WindFarm/src"):
    sys.path.insert(0, str(directory))

import numpy as np
import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.run_layout import resolve_checkpoint
from honf_runtime.unified_training import (
    EngineConfig, SamplingKey, SelectionPolicy, TrainingEngine, _extend_observation_checkpoints,
)


def provider_identity_matches_for_inference(recipe, saved, current):
    """Compare provider identity without changing training or resume checks."""
    if saved == current:
        return True
    if wind_replayed_cache_identity_matches_for_inference(recipe, saved, current):
        return True
    if recipe.get('training_profile') == 'native_pair':
        from channelthermal.training.thermal_native_pair_task import native_pair_inference_identity_matches
        return native_pair_inference_identity_matches(recipe, saved, current)
    return False


def wind_replayed_cache_identity_matches_for_inference(recipe, saved, current):
    """Accept only the filesystem fingerprint drift of replay-verified full Wind caches.

    The builders have independently replayed the full TRAIN transform sample
    and the TRAIN role-calibration panel against the same saved cache files.
    This does not establish identity of unobserved values in the dataset.
    """
    if (recipe.get('dataset') != 'wind' or recipe.get('protocol') != 'full_train1000'
            or recipe.get('schema') not in ('wind_relation_anchored_r15_2_v2', 'wind_relation_anchored_v1')):
        return False
    def digest(value):
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

    before, after = copy.deepcopy(saved), copy.deepcopy(current)
    try:
        for identity in (before, after):
            transform = identity['normalizer_and_background_source']['transform_cache_binding']
            objective = identity['objective']
            scales = objective['scale_cache_identity']
            calibration = objective['scale_calibration']
            train_rows, validation_rows = identity['train_rows'], identity['validation_rows']
            train_hash = identity['train_row_indices_sha256']
            fingerprints = (transform['dataset_fingerprint'], scales['dataset_fingerprint'],
                            transform['saved_dataset_fingerprint'], scales['saved_dataset_fingerprint'])
            if (identity['dataset'] != 'WindFarm' or len(train_rows) != 420 or len(set(train_rows)) != 420
                    or len(validation_rows) != 90 or len(set(validation_rows)) != 90
                    or set(train_rows) & set(validation_rows)
                    or transform['mode'] != 'explicit_saved_transform_exact_full_train_replay'
                    or scales['mode'] != 'explicit_saved_calibration_exact_train_panel_replay'
                    or scales['all_other_cache_key_fields_equal'] is not True
                    or scales['all_nonvolatile_calibration_fields_equal'] is not True
                    or transform['source_rows'] != len(train_rows) or transform['samples_per_row'] != 8192
                    or transform['training_rows_sha256'] != train_hash
                    or calibration['training_rows_sha256'] != train_hash
                    or calibration['training_fingerprint'] != identity['subset_manifest_sha256']
                    or not calibration['calibration_row_indices']
                    or not set(calibration['calibration_row_indices']) <= set(train_rows)
                    or not identity['normalizer_and_background_source']['normalizer']
                    or not identity['normalizer_and_background_source']['background_profile']
                    or not objective['component_scales_mps']
                    or fingerprints[0] != fingerprints[1] or fingerprints[2] != fingerprints[3]
                    or not all(digest(value) for value in fingerprints)
                    or not digest(transform['cache_file_sha256']) or not digest(scales['cache_file_sha256'])):
                return False
        old_transform = before['normalizer_and_background_source']['transform_cache_binding']
        new_transform = after['normalizer_and_background_source']['transform_cache_binding']
        old_scales = before['objective']['scale_cache_identity']
        new_scales = after['objective']['scale_cache_identity']
        if old_transform['dataset_fingerprint'] == new_transform['dataset_fingerprint']:
            return False
        old_transform['dataset_fingerprint'] = new_transform['dataset_fingerprint']
        old_scales['dataset_fingerprint'] = new_scales['dataset_fingerprint']
        return before == after
    except (KeyError, TypeError):
        return False


def configure_r16_5_execution(recipe, *, device):
    """Select the declared replay-safe policy before any CUDA initialization."""
    if recipe.get("r16_5_warm_fork") is None:
        return
    from channelthermal.training.r16_5_warm_fork import configure_r16_5_execution as configure

    configure(recipe, device=device)


def configure_native_retention(provider, fraction):
    """Scope runtime retention to native prediction, leaving auxiliary calls checkpointed."""
    from honf_forward_core.interaction_reused_member_routing.anchored import anchored_decoder_execution

    with anchored_decoder_execution(fraction):
        pass  # validate even if no training call follows
    if fraction == 0:
        return
    predict = provider.predict_native

    def predict_native(*args, **kwargs):
        with anchored_decoder_execution(fraction):
            return predict(*args, **kwargs)

    provider.predict_native = predict_native


def configure_observation_native_retention(model, provider, fraction):
    """Record and apply an explicit native-tile policy for observation runs."""
    from honf_forward_core.interaction_reused_member_routing.anchored import (
        AnchoredMemberRoutingCore, anchored_decoder_execution,
    )

    with anchored_decoder_execution(fraction):
        pass
    if fraction == 0:
        return
    if not isinstance(getattr(model, "core", model), AnchoredMemberRoutingCore):
        raise ValueError("Native retention requires an anchored observation-response core.")
    identity = provider.identity_payload
    execution = {"schema": "anchored_native_tile_retention_v1",
                 "fraction": float(fraction), "scope": "native_prediction"}

    def identity_payload():
        return {**identity(), "native_retention_execution": dict(execution)}

    configure_native_retention(provider, fraction)
    provider.identity_payload = identity_payload


def configure_wind_field_native_retention(provider, recipe, resume_payload):
    """Apply new Wind retention without changing legacy unapplied resumes."""
    from honf_forward_core.interaction_reused_member_routing.anchored import anchored_decoder_execution

    fraction = recipe.get("execution_config", {}).get("native_retention_fraction", 0.0)
    with anchored_decoder_execution(fraction):
        pass
    saved_identity = None if resume_payload is None else resume_payload["experiment_identity"]
    if saved_identity is not None:
        saved_fraction = saved_identity["recipe"].get("execution_config", {}).get("native_retention_fraction", 0.0)
        if fraction != saved_fraction:
            raise ValueError("Wind native retention cannot change on an ordinary resume.")
    if fraction == 0:
        if saved_identity is not None and "native_retention_execution" in saved_identity["provider_identity"]:
            raise ValueError("Saved Wind retention execution differs from the requested policy.")
        return
    execution = {"schema": "anchored_native_tile_retention_v1", "fraction": float(fraction),
                 "scope": "native_prediction"}
    if saved_identity is not None:
        saved_execution = saved_identity["provider_identity"].get("native_retention_execution")
        if saved_execution is None:
            # Historical Wind dispatch returned before wrapping predict_native.
            return
        if saved_execution != execution:
            raise ValueError("Saved Wind retention execution differs from the requested policy.")
    identity = provider.identity_payload
    configure_native_retention(provider, fraction)
    provider.identity_payload = lambda: {**identity(), "native_retention_execution": dict(execution)}


def configure_observation_execution(recipe):
    """Apply an explicitly saved numerical runtime policy for new profiles."""
    if recipe.get('training_profile') != 'observation_response':
        return
    deterministic = recipe.get('execution_config', {}).get('deterministic_algorithms', False)
    if type(deterministic) is not bool:
        raise ValueError('execution_config.deterministic_algorithms must be boolean.')
    if deterministic:
        # Set before any allocator limit or model construction initializes CUDA.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True)


def build(recipe, *, device, response_scales=None, saved_adapter_state=None, saved_normalization_source=None,
          resume_payload=None, factual_readers=None):
    """Dispatch supported adapters while preserving their saved recipe schemas."""
    if recipe.get("factual_response") is not None and recipe.get("supported_response") is not None:
        raise ValueError("Select one factual supervision policy.")
    if recipe.get('supported_response') is not None:
        from honf_runtime.supported_response_task import attach_supported_response

        native_recipe = copy.deepcopy(recipe)
        native_recipe.pop('supported_response')
        model, provider = build(native_recipe, device=device, response_scales=response_scales,
            saved_adapter_state=saved_adapter_state, saved_normalization_source=saved_normalization_source,
            resume_payload=resume_payload)
        return attach_supported_response(model, provider, recipe)
    configure_r16_5_execution(recipe, device=device)
    configure_observation_execution(recipe)
    thermal = isinstance(recipe.get("dataset"), dict) and recipe["dataset"].get("name") == "thermal"
    unsupported = ("thermal_finite_response", "thermal_feedback", "local_expert", "local_ports")
    if any(recipe.get(name, {}).get("enabled", False) for name in unsupported):
        raise ValueError("This entry supports native fields and one-pass ports; use the research branch for this recipe.")
    profile = recipe.get("training_profile")
    if recipe.get("factual_response") is not None and profile != "field_response":
        raise ValueError("Factual supervision requires the field_response profile.")
    if profile == "observation_response":
        initialization = recipe.get("initialization", {})
        seed = int(initialization["seed"] if "seed" in initialization else recipe["seed"])
    else:
        seed = int(recipe["initialization"]["seed"] if thermal else recipe.get("initialization_seed", recipe["seed"]))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if profile is not None and profile not in ("state_response", "native_pair", "field_response", "local_multisecant_response", "observation_response"):
        raise ValueError(f"Unknown training profile {profile!r}.")
    if profile == "observation_response":
        from honf_runtime.observation_response_task import build_observation_response_task

        model, provider = build_observation_response_task(recipe, device=device, resume_payload=resume_payload)
        configure_observation_native_retention(
            model, provider, recipe.get("execution_config", {}).get("native_retention_fraction", 0.0))
        return model, provider
    if profile == "local_multisecant_response":
        if not thermal:
            raise ValueError("Local multisecant fitting currently requires the Thermal adapter.")
        from channelthermal.training.thermal_local_response import build_thermal_local_response_task
        return build_thermal_local_response_task(recipe, device=device, resume_payload=resume_payload)
    if profile == "field_response":
        if recipe.get("factual_response") is not None:
            from honf_runtime.factual_response import attach_factual_response

            if thermal:
                from channelthermal.training.thermal_field_response import build_thermal_factual_task as factory
            elif recipe.get("dataset") == "wind":
                from windfarm.training.field_response import build_wind_factual_task as factory
            elif isinstance(recipe.get("dataset"), str) and recipe["dataset"] in (factual_readers or {}):
                factory = factual_readers[recipe["dataset"]]
            else:
                raise ValueError("Provide a native task with a factual observation binding.")
            model, provider = factory(recipe, device=device, resume_payload=resume_payload)
            configure_native_retention(provider, recipe.get("execution_config", {}).get("native_retention_fraction", 0.0))
            settings = recipe["factual_response"]
            if "reconstruction_epochs" in settings:
                return attach_factual_response(model, provider, settings, engine_config=engine_for(recipe, device=device).config)
            return attach_factual_response(model, provider, settings)
        if recipe.get("dataset") == "wind":
            from windfarm.training.field_response import build_wind_field_response_task
            model, provider = build_wind_field_response_task(recipe, device=device, resume_payload=resume_payload)
            configure_wind_field_native_retention(provider, recipe, resume_payload)
            return model, provider
        if not thermal:
            raise ValueError("Field-response fitting requires the Thermal or Wind adapter.")
        from channelthermal.training.thermal_field_response import build_thermal_field_response_task

        model, provider = build_thermal_field_response_task(recipe, device=device, resume_payload=resume_payload)
        configure_native_retention(provider, recipe.get("execution_config", {}).get("native_retention_fraction", 0.0))
        return model, provider
    if profile == "native_pair":
        if not thermal:
            raise ValueError("Native-pair fitting currently requires the Thermal adapter.")
        from channelthermal.training.thermal_native_pair_task import build_thermal_native_pair_task

        return build_thermal_native_pair_task(recipe, device=device, resume_payload=resume_payload)
    if profile == "state_response":
        from honf_runtime.state_response import ResponseObjectiveConfig

        constraints = ResponseObjectiveConfig.from_mapping(recipe.get("state_response", {}))
        if thermal:
            from channelthermal.training.thermal_joint_response_task import build_thermal_joint_response_task

            return build_thermal_joint_response_task(recipe, device=device, resume_payload=resume_payload)
        if constraints.enabled:
            raise ValueError("This case has no state-response training adapter; provide aligned physical FIT labels "
                             "and its case-owned adapter, or explicitly set state_response.enabled=false.")
    if recipe["dataset"] == "wind":
        from windfarm.training.relation_anchored_task import build_wind_relation_anchored_task

        return build_wind_relation_anchored_task(recipe, device=device)
    if thermal:
        arm = recipe["member_routing"]["arm"]
        if recipe.get("r16_10_posttrain") is not None:
            from channelthermal.training.r16_10_posttrain import build_posttrain_task

            source = (None if resume_payload is not None else load_trusted_checkpoint(
                recipe['initialization']['source_checkpoint'], map_location='cpu'))
            return build_posttrain_task(recipe, device=device, source=source, resume_payload=resume_payload)
        if recipe.get("r16_10_family") is not None:
            from channelthermal.training.r16_10_family_task import build_thermal_r16_10_task

            model, provider = build_thermal_r16_10_task(
                recipe, arm=arm, device=device, resume_payload=resume_payload)
            # Historical model/optimizer identities are retained. Campaign-only
            # counterfactual update telemetry stays on the R16 research branch.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return model, provider
        if recipe.get("r16_8_content") is not None:
            from channelthermal.training.r16_8_content_task import build_thermal_r16_8_task
            model, provider = build_thermal_r16_8_task(recipe, arm=arm, device=device,
                resume_payload=resume_payload, response_scales=response_scales)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return model, provider
        if recipe.get("r16_7_prescribed") is not None:
            from channelthermal.training.r16_7_prescribed_task import build_thermal_r16_7_task
            model, provider = build_thermal_r16_7_task(recipe, arm=arm, device=device,
                resume_payload=resume_payload, response_scales=response_scales)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return model, provider
        if recipe.get("r16_6_balanced") is not None:
            from channelthermal.training.r16_6_balanced_task import build_thermal_r16_6_task
            model, provider = build_thermal_r16_6_task(recipe, arm=arm, device=device,
                resume_payload=resume_payload, response_scales=response_scales)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return model, provider
        if recipe.get("r16_5_warm_fork") is not None:
            from channelthermal.training.r16_5_warm_fork import build_thermal_r16_5_warm_fork_task

            model, provider = build_thermal_r16_5_warm_fork_task(
                recipe, arm=arm, device=device, resume_payload=resume_payload, response_scales=response_scales)
            # A fresh fork owns its own RNG; a resume restores its saved RNG in fit.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return model, provider
        if recipe.get("r16_4_warm_fork") is not None:
            from channelthermal.training.r16_4_warm_fork import build_thermal_r16_4_warm_fork_task

            model, provider = build_thermal_r16_4_warm_fork_task(recipe, arm=arm, device=device)
            if response_scales is not None and provider.response_scales != response_scales:
                raise ValueError("Saved run response scales differ from the literal source FIT scales.")
            # Each independent arm starts the same non-sampler streams. Exact
            # resumes subsequently restore that lineage's own saved RNG state.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            return model, provider
        if recipe.get("thermal_state_response", {}).get("enabled", False):
            from channelthermal.training.thermal_state_response_task import build_thermal_state_response_task

            options = {"arm": arm, "device": device}
            if response_scales is not None:
                options["response_scales"] = response_scales
            if saved_adapter_state is not None:
                options["saved_adapter_state"] = saved_adapter_state
                options["saved_normalization_source"] = saved_normalization_source
            return build_thermal_state_response_task(recipe, **options)
        if recipe.get("thermal_port_response", {}).get("enabled", False):
            from channelthermal.training.thermal_port_response_task import build_thermal_port_response_task

            return build_thermal_port_response_task(recipe, arm=arm, device=device)
        from channelthermal.training.r13_8_anchored_task import build_thermal_r13_8_anchored_member_routing_task

        return build_thermal_r13_8_anchored_member_routing_task(recipe, arm=arm, device=device)
    raise ValueError(f"Unsupported dataset {recipe['dataset']!r}.")



def bind_training_budget(provider, recipe, output):
    """Bind an explicitly configured cumulative budget on fresh and resumed fits."""
    import math
    from numbers import Real

    policy = recipe.get("training", recipe.get("execution", {}))
    budget = policy.get("wall_clock_budget_seconds")
    if budget is None:
        return
    reserve = policy.get("clean_save_reserve_seconds", 600)
    if (isinstance(budget, bool) or not isinstance(budget, Real) or not math.isfinite(budget)
            or budget <= 0 or isinstance(reserve, bool) or not isinstance(reserve, Real)
            or not math.isfinite(reserve) or not 0 <= reserve < budget):
        raise ValueError("Training budget must be positive with a finite clean-save reserve below it.")
    bind = getattr(provider, "bind_wall_clock_budget", None)
    if not callable(bind):
        raise ValueError("This provider cannot enforce the configured training wall-clock budget.")
    bind(output_dir=output, budget_seconds=float(budget), saver_reserve_seconds=float(reserve))



def prepare_profile_fit(recipe, output, model, engine, *, source_payload, stop_after):
    """Apply existing storage rules and retain the new profile's resolved recipe."""
    from honf_runtime.state_response_storage import prepare_state_response_storage
    from honf_runtime.run_layout import RunLayout
    from honf_runtime.unified_training import _atomic_json

    if type(stop_after) is not int or not 1 <= stop_after <= engine.config.total_epochs:
        raise ValueError("The requested stop must be within the configured epoch horizon.")
    completed = 0 if source_payload is None else int(source_payload["epoch"])
    snapshot = prepare_state_response_storage(recipe, output, model, completed_epoch=completed,
        stop_after=stop_after, checkpoint_epochs=engine.config.checkpoint_epochs)
    target = Path(snapshot["run_output"])
    alias = None
    if recipe["storage"].get("formal_forward_run_alias", False):
        if (not isinstance(recipe.get("dataset"), dict) or recipe["dataset"].get("name") != "thermal"
                or recipe["training"]["membership"] != "full_train600"):
            raise ValueError("The Thermal formal alias applies only to full_train600 runs.")
        from honf_runtime.contextual_frontier_training import _formal_forward_alias

        alias = PROJECT / "Trained_Results/ThermalChannel/HONF_Forward_Runs" / target.name
        if source_payload is not None and (alias.exists() or alias.is_symlink()):
            if not alias.is_symlink() or alias.resolve(strict=True) != target:
                raise ValueError("The formal alias differs from the saved run output.")
        else:
            alias = _formal_forward_alias(target, Path(recipe["storage"]["output_root"]).expanduser().resolve(),
                                          project=PROJECT)
    target.mkdir(parents=True, exist_ok=True)
    layout = RunLayout(target)
    layout.ensure()
    if alias is not None:
        if not alias.is_symlink():
            alias.symlink_to(target, target_is_directory=True)
        snapshot["formal_forward_alias"] = str(alias)
    record = "storage_preparation_resume.json" if source_payload is not None else "storage_preparation.json"
    _atomic_json(layout.write_path(record, category="logs"), snapshot)
    if source_payload is None:
        _atomic_json(layout.write_path("resolved_config.json"), recipe)
    return snapshot


def engine_for(recipe, *, device, execution_horizon=None):
    """Keep the scientific horizon separate from a requested execution stop."""
    thermal = isinstance(recipe.get("dataset"), dict) and recipe["dataset"].get("name") == "thermal"
    structured_training = thermal or (recipe.get("training_profile") == "observation_response"
                                     and "local_horizon" in recipe.get("training", {}))
    policy = recipe["training"] if structured_training else recipe.get("execution", {})
    horizon = int(policy["local_horizon"] if structured_training else recipe["total_epochs"])
    checkpoints = policy.get("checkpoint_epochs", range(100, horizon + 1, 100))
    if execution_horizon is not None:
        wind_extension = (recipe.get("dataset") == "wind" and recipe.get("schema") in
                          ("wind_relation_anchored_r15_2_v2", "wind_relation_anchored_v1"))
        port = recipe.get("thermal_port_response", {})
        r16_5_arm = recipe.get("r16_5_decision", {}).get("arm")
        thermal_extension = (thermal and port.get("schema") == "thermal_port_response_v1"
                             and port.get("arm") == "P64" and policy.get("membership") == "full_train600"
                             and horizon == 100 and execution_horizon == 500
                             and (recipe.get("r16_6_balanced", {}).get("arm") == "M"
                                  or (recipe.get("r16_6_balanced") is None and
                                      (recipe.get("r16_5_warm_fork") is None or r16_5_arm == "PDeltaD"))))
        family = recipe.get("r16_10_family", {})
        r16_10_extension = (thermal and family.get("schema") == "thermal_r16_10_family_v1"
                            and family.get("population") == 600 and family.get("arm") in ("B0", "R")
                            and policy.get("membership") == "full_train600" and horizon == 2000
                            and execution_horizon == 3000
                            and recipe.get("member_routing", {}).get("model", {}).get("access_measure") == "inventory_unit_total")
        native_pair_extension = (thermal and recipe.get("training_profile") == "native_pair"
                                 and recipe.get("thermal_native_pair", {}).get("variant") in
                                 ("field_only", "state_anchors", "functional_contrast")
                                 and policy.get("membership") == "full_train600"
                                 and horizon == 100 and policy.get("optimizer_schedule_horizon") == 2000
                                 and tuple(checkpoints) == (100,))
        field_response_extension = (thermal and recipe.get("training_profile") == "field_response"
                                    and recipe.get("thermal_field_response", {}).get("variant") in
                                    ("field_anchors", "field_response")
                                    and policy.get("membership") == "full_train600"
                                    and horizon in (100, 2000) and policy.get("optimizer_schedule_horizon") == 2000
                                    and (horizon != 100 or tuple(checkpoints) == (100,)))
        local_response_extension = (thermal and recipe.get("training_profile") == "local_multisecant_response"
                                    and recipe.get("thermal_local_response", {}).get("variant") in
                                    ("state_anchors", "uniform_response", "multisecant_response", "soft_inverse_response",
                                     "trace_matched_uniform_response")
                                    and policy.get("membership") == "full_train600"
                                    and horizon == 100 and policy.get("optimizer_schedule_horizon") == 2000
                                    and tuple(checkpoints) == (100,))
        observation_extension = recipe.get("training_profile") == "observation_response"
        if (not (wind_extension or thermal_extension or r16_10_extension or native_pair_extension or field_response_extension or local_response_extension or observation_extension)
                or type(execution_horizon) is not int or execution_horizon <= horizon
                or (not (native_pair_extension or field_response_extension or local_response_extension or observation_extension) and execution_horizon % 100)):
            raise ValueError("Unsupported explicit same-lineage horizon extension.")
        if (observation_extension or (field_response_extension and horizon == 2000)
                or (wind_extension and recipe.get("training_profile") == "field_response")):
            checkpoints = _extend_observation_checkpoints(tuple(checkpoints), horizon, execution_horizon)
        else:
            checkpoints = range(100, execution_horizon + 1, 100)
        horizon = execution_horizon
    config = EngineConfig(
        seed=int(policy["seed"] if structured_training else recipe.get("sampling_seed", recipe["seed"])),
        microbatch_cases=int(policy["microbatch_cases"] if structured_training else recipe["microbatch_size"]),
        effective_cases=int(policy["effective_batch_size"] if structured_training else recipe["effective_batch_size"]),
        total_epochs=horizon, monitor_every=int(policy.get("monitor_every", 100)),
        monitor_epochs=tuple(policy.get("monitor_epochs", ())),
        checkpoint_epochs=tuple(checkpoints), latest_every=int(policy.get("latest_every", 1)),
        curve_every=int(policy.get("curve_every", 10)), progress_enabled=bool(policy.get("progress_enabled", True)),
        gradient_clip=float(recipe.get("optimizer", {}).get("gradient_clip", recipe.get("gradient_clip", 1.0))), sampling_version=SamplingKey.CASE_EPOCH_VERSION,
        training_mode="joint", write_initial_artifacts=bool(policy.get("write_initial_artifacts", True)),
        parameter_averaging=recipe.get("training", {}).get("parameter_averaging"),
    )
    engine_type = TrainingEngine
    if thermal and recipe.get("r16_10_posttrain") is not None:
        from channelthermal.training.r16_10_posttrain import PosttrainEngine

        engine_type = PosttrainEngine
    elif thermal and recipe.get("r16_5_warm_fork") is not None:
        from channelthermal.training.r16_5_warm_fork import ThermalR165WarmForkEngine

        engine_type = ThermalR165WarmForkEngine
    elif thermal and recipe.get("r16_4_warm_fork") is not None:
        from channelthermal.training.r16_4_warm_fork import ThermalR164WarmForkEngine

        engine_type = ThermalR164WarmForkEngine
    return engine_type(config, device=device, selection=SelectionPolicy(
        field_metric=policy.get("field_metric", "field_score")))


def main(argv=None, *, factual_readers=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "fit", "evaluate"))
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--field-runtime", type=Path,
                        help="Runtime JSON for protected field training, independent of the checkpoint recipe")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", help="Same-run checkpoint selector, typically latest")
    parser.add_argument("--extend-horizon", action="store_true",
                        help="Explicit same-run extension; retain the saved recipe and optimizer schedule")
    parser.add_argument("--checkpoint", default="latest")
    parser.add_argument("--weights", choices=("raw", "averaged"), default="raw",
                        help="Evaluate raw or saved averaged model parameters")
    parser.add_argument("--compact-history", action=argparse.BooleanOptionalAction, default=None,
                        help="Optional output-only history format; retain every recorded epoch")
    parser.add_argument("--cuda-memory-fraction", type=float,
                        help="Optional process-local CUDA allocator limit; does not change training populations")
    parser.add_argument("--native-retention-fraction", type=float,
                        help="Native decoder tile fraction to retain for field-response or observation-response fits")
    parser.add_argument("--native-pair-calibration-input", type=Path,
                        help="Read the matched native-TRAIN calibration published by the anchor run")
    parser.add_argument("--native-pair-calibration-output", type=Path,
                        help="Atomically publish this anchor run's native-TRAIN calibration")
    args = parser.parse_args(argv)
    if args.extend_horizon and (args.command != "fit" or not args.resume or args.stop_after is None):
        parser.error("--extend-horizon requires fit, --resume and --stop-after")
    if args.command == "fit" and (args.output is None or args.stop_after is None):
        parser.error("fit requires --output and --stop-after")
    if args.command == "evaluate" and args.output is None:
        parser.error("evaluate requires --output")
    if (args.cuda_memory_fraction is not None
            and (not 0 < args.cuda_memory_fraction <= 1 or torch.device(args.device).type != "cuda")):
        parser.error("--cuda-memory-fraction requires a CUDA device and a fraction in (0, 1]")
    recipe = json.loads(args.recipe.read_text())
    protected = (recipe.get("training_profile") == "field_response"
                 and "reconstruction_epochs" in (recipe.get("factual_response") or {}))
    if args.field_runtime is not None and (args.command != "fit" or not protected):
        parser.error("--field-runtime requires a protected field-response fit")
    # Runtime hints in a launch template must never enter the scientific identity.
    runtime_settings = recipe.pop("field_runtime", None) if protected else None
    if args.resume:
        runtime_settings = None  # Restore the last segment even when the original template was passed.
    if args.field_runtime is not None:
        runtime_settings = json.loads(args.field_runtime.read_text())
        if not isinstance(runtime_settings, dict):
            parser.error("--field-runtime requires a JSON object")
    if (args.command == 'fit' and recipe.get('training_profile') == 'local_multisecant_response'
            and not args.resume):
        parser.error('Local-response fitting requires a previously initialized native-prefix child and --resume.')
    if args.native_retention_fraction is not None:
        if args.command != 'fit' or recipe.get('training_profile') not in ('field_response', 'observation_response'):
            parser.error('--native-retention-fraction requires a field-response or observation-response fit')
        from honf_forward_core.interaction_reused_member_routing.anchored import anchored_decoder_execution
        with anchored_decoder_execution(args.native_retention_fraction):
            pass
        recipe.setdefault('execution_config', {})['native_retention_fraction'] = args.native_retention_fraction
    if args.native_pair_calibration_input or args.native_pair_calibration_output:
        variant = recipe.get('thermal_native_pair', {}).get('variant')
        if (args.command != 'fit' or recipe.get('training_profile') != 'native_pair'
                or bool(args.native_pair_calibration_input) == bool(args.native_pair_calibration_output)
                or (args.native_pair_calibration_input and variant not in ('state_anchors', 'functional_contrast'))
                or (args.native_pair_calibration_output and variant != 'state_anchors')):
            parser.error('Native pair calibration input requires an anchor or contrast fit; output requires an anchor fit; choose only one.')
    if (args.command == 'fit' and not args.resume and recipe.get('training_profile') == 'native_pair'
            and recipe.get('training', {}).get('membership') == 'full_train600'):
        variant = recipe.get('thermal_native_pair', {}).get('variant')
        if ((variant == 'state_anchors' and not (args.native_pair_calibration_output or args.native_pair_calibration_input))
                or (variant == 'functional_contrast' and not args.native_pair_calibration_input)):
            parser.error('Fresh formal native pairs require a shared calibration input or an anchor calibration output path.')
    if args.command == 'fit' and recipe.get('r16_10_posttrain') is not None:
        parser.error('Use tools/thermal_r16_10_posttrain.py for the state-preserving post-training fit.')
    configure_r16_5_execution(recipe, device=args.device)
    configure_observation_execution(recipe)
    if args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device=args.device)
    source_payload = None
    if ((recipe.get("thermal_state_response", {}).get("enabled")
         or recipe.get("r16_10_family") is not None
         or recipe.get("training_profile") in ("state_response", "native_pair", "field_response", "local_multisecant_response", "observation_response"))
            and (args.command == "evaluate" or (args.command == "fit" and args.resume))):
        selector = args.checkpoint if args.command == "evaluate" else args.resume
        source_checkpoint = resolve_checkpoint(args.output, selector)
        if (args.extend_horizon and recipe.get("training_profile") in ("native_pair", "field_response", "local_multisecant_response", "observation_response")
                and source_checkpoint != resolve_checkpoint(args.output, "latest")):
            raise ValueError("Explicit horizon extension requires this run's latest checkpoint.")
        source_payload = load_trusted_checkpoint(source_checkpoint, map_location="cpu")
        if source_payload["experiment_identity"]["recipe"] != recipe:
            raise ValueError("The recipe differs from the saved run.")
        if args.command == "fit" and recipe.get("training_profile") in ("native_pair", "field_response", "local_multisecant_response", "observation_response"):
            # Resolved JSON sorts mapping keys. Retain the checkpoint's loss
            # reduction and CSV column order after checking the same recipe.
            recipe = copy.deepcopy(source_payload["experiment_identity"]["recipe"])
        if (args.extend_horizon and recipe.get("r16_10_family") is not None
                and source_payload["experiment_identity"]["engine_config"]["total_epochs"] == 2000
                and int(source_payload["epoch"]) != 2000):
            raise ValueError("R16-10 extension requires a completed epoch 2000 state.")
        if args.extend_horizon and recipe.get("training_profile") in ("native_pair", "field_response", "local_multisecant_response"):
            training = recipe.get("training", {})
            completed = int(source_payload["epoch"])
            saved_horizon = source_payload["experiment_identity"]["engine_config"]["total_epochs"]
            allowed_recipe_horizons = ((100, 2000) if recipe.get("training_profile") == "field_response" else (100,))
            thermal_formal = (isinstance(recipe.get("dataset"), dict)
                and recipe["dataset"].get("name") == "thermal"
                and training.get("membership") == "full_train600"
                and training.get("local_horizon") in allowed_recipe_horizons
                and training.get("optimizer_schedule_horizon") == 2000)
            wind_formal = (recipe.get("dataset") == "wind" and recipe.get("training_profile") == "field_response"
                and recipe.get("protocol") == "full_train1000" and recipe.get("total_epochs") == 2000)
            if (not (thermal_formal or wind_formal)
                    or type(saved_horizon) is not int or not 100 <= completed <= saved_horizon
                    or not completed < args.stop_after):
                raise ValueError("Formal extension requires at least a completed formal epoch 100 and a later stop.")
        saved_field_response_child = (recipe.get("training_profile") == "field_response"
            and ((source_payload.get("branch_parent") or {}).get("kind") in ("field_response_child", "scientific_child")
                 or (isinstance(recipe.get("dataset"), dict) and recipe["dataset"].get("name") == "thermal"
                     and source_payload["experiment_identity"]["engine_config"]["total_epochs"]
                     > recipe.get("training", {}).get("local_horizon", 0))))
        if args.command == "fit" and (recipe.get("training_profile") == "observation_response"
                                       or saved_field_response_child):
            completed = int(source_payload["epoch"])
            saved_horizon = source_payload["experiment_identity"]["engine_config"]["total_epochs"]
            if (type(saved_horizon) is not int or not 1 <= completed <= saved_horizon
                    or not completed < args.stop_after):
                raise ValueError("Saved-horizon resume requires a completed same-run state and a later stop.")
            if not args.extend_horizon and args.stop_after > saved_horizon:
                raise ValueError("A stop beyond the saved execution horizon requires --extend-horizon.")
    options = {}
    if source_payload is not None and (recipe.get("r16_10_family") is not None
                                       or recipe.get("training_profile") in ("state_response", "native_pair", "field_response", "local_multisecant_response", "observation_response")):
        options["resume_payload"] = source_payload
    if (source_payload is not None and recipe.get("training_profile") != "native_pair"
            and recipe.get("thermal_state_response", {}).get("enabled")):
        # Objective denominators are saved scientific state. Recomputing their
        # last bits on another device must not change the restored objective.
        options["response_scales"] = source_payload["experiment_identity"]["provider_identity"]["response_scales"]
        if recipe.get("r16_5_warm_fork") is not None:
            options["resume_payload"] = source_payload
        elif recipe.get("r16_4_warm_fork") is None:
            native_identity = source_payload["experiment_identity"]["provider_identity"]
            options["saved_adapter_state"] = native_identity["adapter_state"]
            options["saved_normalization_source"] = native_identity["source_binding"]["normalization_source"]
    if factual_readers:
        options["factual_readers"] = factual_readers
    model, provider = build(recipe, device=args.device, **options)
    if args.native_pair_calibration_input:
        provider.native_pair_calibration_input = str(args.native_pair_calibration_input.expanduser().resolve())
    if args.native_pair_calibration_output:
        provider.native_pair_calibration_output = str(args.native_pair_calibration_output.expanduser().resolve())
        provider.native_pair_calibration_source_run = str(args.output.expanduser().resolve())
        provider.native_pair_calibration_source_checkpoint = str(
            source_checkpoint if source_payload is not None else args.output.expanduser().resolve() / 'checkpoints/latest_model.pt')
    requested_horizon = args.stop_after
    if args.extend_horizon and recipe.get("training_profile") in ("native_pair", "field_response", "local_multisecant_response", "observation_response"):
        requested_horizon = max(args.stop_after, saved_horizon)
    engine = engine_for(recipe, device=args.device)
    observation_resume = (args.command == "fit" and source_payload is not None
                          and recipe.get("training_profile") == "observation_response")
    saved_horizon_resume = observation_resume or (args.command == "fit" and source_payload is not None
                                                    and saved_field_response_child)
    if args.extend_horizon or (saved_horizon_resume and saved_horizon > engine.config.total_epochs):
        if saved_horizon_resume and not args.extend_horizon:
            requested_horizon = saved_horizon
        engine = engine_for(recipe, device=args.device, execution_horizon=requested_horizon)
    if (args.extend_horizon or saved_horizon_resume) and (recipe.get("training_profile") in ("native_pair", "field_response", "local_multisecant_response")
            or (recipe.get("training_profile") == "observation_response"
                and isinstance(recipe.get("dataset"), dict) and recipe["dataset"].get("name") == "thermal")):
        # This existing provider runtime limit governs sample generation only;
        # the scientific recipe, seed and optimizer schedule stay unchanged.
        provider._round6_sampling_epoch_limit = engine.config.total_epochs
    if recipe.get("training_profile") == "observation_response":
        arm = model.architecture
    else:
        arm = recipe["member_routing"]["arm"] if isinstance(recipe.get("dataset"), dict) else recipe["architecture"]
    identity = {"workflow": "relation_anchored_case_training_v1", "recipe": recipe}
    if args.command == "inspect":
        cases, dataset_id = engine.epoch_case_order(provider, 1)
        result = {"provider": dict(provider.identity_payload()), "sampling_dataset_id": dataset_id,
                  "train_cases": len(cases), "parameters": sum(p.numel() for p in model.parameters()),
                  "optimizer_groups": [spec.name for spec in provider.optimizer_groups(model, arm, "joint")]}
        if hasattr(provider, 'coupled_native_cache_usage'):
            result['coupled_native_metadata_cache'] = copy.deepcopy(provider.coupled_native_cache_usage)
    elif args.command == "fit":
        fit_options = {}
        if protected:
            from honf_runtime.field_execution import FieldExecution

            execution = FieldExecution.for_fit(runtime_settings, args.output, resume=bool(args.resume))
            if (execution is not None and execution.retention
                    and recipe.get("execution_config", {}).get("native_retention_fraction")):
                parser.error("Select either field-runtime retention or native-only retention.")
            fit_options["field_runtime"] = execution
        if (source_payload is None and recipe.get('training_profile') == 'observation_response'
                and (recipe.get('observation_response', {}).get('mode') == 'coupled_native'
                     or 'finite_observations' in recipe)
                and recipe.get('observation_response', {}).get('enabled', True) is True):
            from honf_runtime.coupled_initialization import apply_epoch_zero

            initial_path = (recipe.get('finite_observations', {}).get('epoch_zero_checkpoint')
                            or recipe['observation_response'].get('epoch_zero_checkpoint'))
            if not initial_path:
                raise ValueError('Fresh coupled training requires the shared epoch_zero_checkpoint.')
            initial = load_trusted_checkpoint(Path(initial_path).expanduser(), map_location='cpu')
            fit_options['optimizer_seed'] = apply_epoch_zero(model, provider, engine, initial)
        bind_training_budget(provider, recipe, args.output)
        if recipe.get("training_profile") in ("state_response", "native_pair", "field_response", "local_multisecant_response", "observation_response"):
            prepare_profile_fit(recipe, args.output, model, engine,
                                source_payload=source_payload, stop_after=args.stop_after)
        write_observations = getattr(provider, 'write_finite_observation_definitions', None)
        if callable(write_observations):
            if source_payload is not None:
                # Definitions are checked before fit restores its checkpoint.
                # Use the saved coefficients/provider state for that check.
                provider.load_training_state_dict(source_payload['provider_training_state'])
            branch = source_payload.get('branch_parent', {}) if source_payload is not None else {}
            if (branch.get('kind') in ('native_only_epoch_1000_reader_schedule_child',
                                       'native_only_reader_schedule_child')
                    and recipe.get('finite_observations', {}).get('variant') == 'disabled'):
                from honf_runtime.native_schedule_child import validate_inherited_finite_pointer

                validate_inherited_finite_pointer(args.output, source_payload, provider)
            else:
                write_observations(args.output)
        if recipe["dataset"] == "wind":
            print(json.dumps({"event": "wind_preparation_complete", "preparation": provider.preparation_summary()},
                             sort_keys=True, default=str, allow_nan=False), flush=True)
        compact = args.compact_history
        if compact is None:
            compact = recipe.get("training", {}).get("compact_history")
        if compact is not None:
            if type(compact) is not bool:
                raise ValueError("compact_history must be boolean.")
            fit_options["compact_history"] = compact
        result = engine.fit(model, provider, args.output, identity=identity, arm=arm,
                            stop_after=args.stop_after, resume_checkpoint=args.resume,
                            allow_horizon_extension=args.extend_horizon, **fit_options)
    else:
        saved = (source_payload if source_payload is not None else
                 load_trusted_checkpoint(resolve_checkpoint(args.output, args.checkpoint), map_location="cpu"))
        saved_identity = saved["experiment_identity"]
        if (saved_identity["recipe"] != recipe or not provider_identity_matches_for_inference(
                recipe, saved_identity["provider_identity"], dict(provider.identity_payload()))):
            raise ValueError("The recipe or native provider differs from the saved run.")
        from honf_runtime.parameter_averaging import load_inference_weights
        load_inference_weights(model, saved, weights=args.weights)
        model.to(args.device)
        restore = getattr(provider, "load_training_state_dict", None)
        if callable(restore):
            restore(saved.get("provider_training_state", {}))
        result = engine._evaluate(model, provider, arm, "joint", int(saved["epoch"]))
    if args.command == "fit":
        marker = Path(args.output) / "artifact_layout.json"
        if marker.is_file() and json.loads(marker.read_text()).get("training_output_policy") in ("categorized_v2", "csv_v3"):
            result = {key: value for key, value in result.items() if key != "identity"}
    print(json.dumps(result, sort_keys=True, default=str, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
