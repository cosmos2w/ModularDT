"""Teacher-forced diagnostics kept apart from public design generation."""

from __future__ import annotations

import numpy as np
import torch

from honf_inverse_core.assembly.local_objective import interpolate_local

from .local_assembly import BaseSamplingError
from .local_assembly_assessment import EVALUATION_SEED


def _cpu(tensor):
    return tensor.detach().cpu().numpy()


def _mean(values):
    return float(np.mean(values)) if len(values) else None


@torch.inference_mode()
def held_teacher_diagnostics(model, provider, rows, metadata, dense_output, *, device="cpu"):
    """Compare applied rows on the declared held factual paths at flow time 0.9."""
    saved, arrays = [], {}
    dev_index = {case_id: index for index, case_id in enumerate(provider.dev_ids)}
    for row in rows:
        request_id = row["request_id"]
        meta = metadata[request_id]
        if meta["family"] != "contrast" or not meta["small_panel"]:
            continue
        request = provider.compiler.parse(row["request"])
        case_id = meta["source_id"]
        seed = np.random.SeedSequence([*row["seed_entropy"], 0])
        try:
            initial, _ = provider.compiler.draw_initial([request], [np.random.default_rng(seed)])
        except BaseSamplingError:
            saved.append({"case_id": case_id, "request_id": request_id, "status": "base_exhausted"})
            continue
        batch = provider.batch(
            [dev_index[case_id]],
            [12 + meta["stencil"]],
            np.random.default_rng(EVALUATION_SEED),
            fixed_time=0.9,
            split="dev",
            initial=initial,
        ).to(device)
        integrated, _ = interpolate_local(batch)
        dimensions = model.spec.context_dims
        predicted = model(
            batch.public,
            integrated.members,
            integrated.fields,
            batch.time,
            project_context=bool(dimensions),
            capture=True,
        )
        strengths = _cpu(predicted.strength[0])
        reference_strengths = _cpu(batch.teacher_strength[0])
        applied = _cpu(predicted.assignment[0, :, : request.count])
        actual = _cpu(batch.teacher_incidence[0, :, : request.count])
        fluid = _cpu(batch.teacher_valid[0])
        mass = reference_strengths[:, 0]
        choices = fluid & (mass > 0) & (applied.sum(axis=1) > 0)
        teacher_support = actual[choices].astype(np.float64)
        predicted_support = applied[choices].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            divergence = np.where(
                teacher_support > 0,
                teacher_support
                * (np.log(teacher_support) - np.log(np.maximum(predicted_support, np.finfo(np.float64).tiny))),
                0,
            ).sum(axis=1)
        reference_root, applied_root = np.sqrt(teacher_support), np.sqrt(predicted_support)
        reference_overlap = reference_root @ reference_root.T
        applied_overlap = applied_root @ applied_root.T
        off_diagonal = np.triu_indices(int(choices.sum()), 1)
        context_errors = []
        offset = 0
        for width in dimensions:
            end = offset + width
            context_eligible = _cpu(batch.context_variable[offset:end])
            error = _cpu(predicted.context[0, :, offset:end]) - _cpu(batch.teacher_context[0, :, offset:end])
            selected = error[np.ix_(fluid, context_eligible)]
            context_errors.append(_mean(np.square(selected.ravel())))
            offset = end
        role_errors = np.sqrt(np.mean(np.square(strengths[fluid] - reference_strengths[fluid]), axis=0)).tolist()
        saved.append(
            {
                "case_id": case_id,
                "request_id": request_id,
                "status": "measured",
                "time": 0.9,
                "eligible_fluid_locations": int(fluid.sum()),
                "eligible_positive_member_rows": int(choices.sum()),
                "context_standardized_block_mse": context_errors,
                "role_strength_rmse": role_errors,
                "aligned_conditional_kl_weighted_by_teacher_mass": float(np.average(divergence, weights=mass[choices]))
                if choices.any()
                else None,
                "overlap_absolute_error": _mean(np.abs(applied_overlap - reference_overlap)[off_diagonal]),
                "applied_concentration_mean_max_share": _mean(predicted_support.max(axis=1)),
                "teacher_concentration_mean_max_share": _mean(teacher_support.max(axis=1)),
                "applied_member_mass": strengths[fluid, 0].tolist(),
                "teacher_member_mass": mass[fluid].tolist(),
            }
        )

        original_ids = _cpu(batch.original_member_ids[0, : request.count])
        arrays.update(
            {
                f"{case_id}_member_ids": original_ids,
                f"{case_id}_eligible_locations": fluid,
                f"{case_id}_non_null_locations": np.flatnonzero(choices),
                f"{case_id}_teacher_assignment": actual,
                f"{case_id}_applied_assignment": applied,
                f"{case_id}_teacher_strength": reference_strengths,
                f"{case_id}_applied_strength": strengths,
                f"{case_id}_service_mass": _cpu(predicted.blocks[-1].service_mass[0, : request.count]),
                f"{case_id}_teacher_overlap": reference_overlap,
                f"{case_id}_applied_overlap": applied_overlap,
            }
        )
    np.savez_compressed(dense_output, **arrays)
    return saved
