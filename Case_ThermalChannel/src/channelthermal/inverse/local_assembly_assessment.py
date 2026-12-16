"""Public Round-2 draw records and scoring on the realized Thermal design."""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import cached_property
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from honf_inverse_core.assembly.local_sampling import sample_local

from ..native_design import build_native_design, score_native_design
from .assembly_bank import FIELD_CHANNELS, MEMBER_HIGH, MEMBER_LOW, MIN_CENTER_DISTANCE
from .assembly_evaluation import _PUBLIC_FIELDS, Evaluator
from .local_assembly import SUPPORT_REDUCTIONS, BaseSamplingError, thermal_geometry

EVALUATION_SEED = 20261220
FIELD_UNITS = ("dataset velocity", "dataset velocity", "dataset pressure", "dataset vorticity", "dataset temperature")


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_records(path: Path, rows) -> None:
    with path.with_suffix(path.suffix + ".tmp").open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    path.with_suffix(path.suffix + ".tmp").replace(path)


def _numbers(array) -> list:
    """Keep the slot of every value while representing nonfinite failures in JSON."""
    array = np.asarray(array)
    if np.isfinite(array).all():
        return array.tolist()
    return np.where(np.isfinite(array), array, None).tolist()


def _cpu(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _physical_state(compiler, members, fields, request) -> dict:
    values = _cpu(compiler.scales.decode_fields(fields)).astype(np.float64)
    observed = np.zeros(values.shape, dtype=bool)
    for term in request.terms:
        if term.value is not None:
            location = compiler.query_ids.index(term.supports[0].name)
            channel = FIELD_CHANNELS.index(term.channel)
            observed[location, channel] = True
            values[location, channel] = term.value
    return {
        "members": _numbers(_cpu(compiler.scales.decode_members(members[: request.count]))),
        "field_hypothesis": _numbers(values),
        "free_field_hypothesis": _numbers(np.where(observed, np.nan, values)),
        "observed_values": _numbers(np.where(observed, values, np.nan)),
    }


def _exchange_frame(frame, count, *, full_vectors: bool = False) -> dict:
    result = {
        "time": float(frame.time[0]),
        "member_velocity": _numbers(_cpu(frame.prediction.member_velocity[0, :count])),
    }
    result["blocks"] = []
    for block in frame.prediction.blocks:
        contribution = _cpu(block.signed_contribution[0, :, :count])
        record = {
            "assignment": _numbers(_cpu(block.assignment[0, :, :count])),
            "strength": _numbers(_cpu(block.strength[0])),
            "service_mass": _numbers(_cpu(block.service_mass[0, :count])),
            "signed_contribution_norm": _numbers(np.linalg.norm(contribution, axis=-1)),
            "member_signed_sum_norm": _numbers(np.linalg.norm(contribution.sum(axis=0), axis=-1)),
            "member_velocity": _numbers(_cpu(block.member_velocity[0, :count])),
        }
        if full_vectors:
            record["signed_contribution"] = _numbers(contribution)
        result["blocks"].append(record)
    return result


@torch.inference_mode()
def record_public_draw(
    compiler, request, model, seed, *, device="cpu", intervene=False, capture_trajectory=False, capture_mechanism=False
):
    """Sample one parsed public request without a provider, reference or evaluator."""
    device = torch.device(device)
    public = compiler.compile([request])
    generator = np.random.default_rng(seed)
    base_seconds = perf_counter()
    result = {"request": request.to_record(), "generation_seconds": 0.0}
    try:
        initial, (trials,) = compiler.draw_initial([request], [generator], public=public)
    except BaseSamplingError as exc:
        return {
            **result,
            "status": "base_exhausted",
            "base_trials": asdict(exc.trials),
            "base_seconds": perf_counter() - base_seconds,
        }
    base_seconds = perf_counter() - base_seconds
    base = _physical_state(compiler, initial.members[0], initial.fields[0], request)
    rounded = {
        "base_members_encoded": _numbers(_cpu(initial.members[0, : request.count])),
        "base_fields_encoded": _numbers(_cpu(initial.fields[0])),
    }
    result.update(
        **rounded,
        status="recorded",
        base=base,
        base_trials=asdict(trials),
        base_seconds=base_seconds,
        observed=_cpu(public.observed[0]).tolist(),
    )
    if model is None:
        return {**result, **base}

    started = perf_counter()
    sample = sample_local(
        model,
        public.to(device),
        initial.to(device),
        intervene=intervene,
        capture=capture_trajectory or capture_mechanism,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result["generation_seconds"] = perf_counter() - started
    result.update(_physical_state(compiler, sample.members[0], sample.fields[0], request))
    if capture_trajectory:
        middle = sample.frames[len(sample.frames) // 2]
        result["middle"] = {
            "time": float(middle.time[0]),
            **_physical_state(compiler, middle.members[0], middle.fields[0], request),
        }
        result["first_exchange"] = _exchange_frame(sample.frames[0], request.count, full_vectors=True)
    if capture_mechanism:
        intervention = sample.frames[-2]
        result["intervention_exchange"] = _exchange_frame(intervention, request.count)
        result["pre_intervention_members"] = _numbers(_cpu(intervention.members[0, : request.count]))
        result["pre_intervention_fields"] = _numbers(_cpu(intervention.fields[0]))
    return result


def generate_public_draws(source: Path, compiler, model, *, device="cpu"):
    """Read only public request JSONL and return unscreened, unranked draws."""
    for prompt in read_records(source):
        request = compiler.parse(prompt["request"])
        seed = np.random.SeedSequence(prompt["seed_entropy"])
        recorded = record_public_draw(
            compiler,
            request,
            model,
            seed,
            device=device,
            intervene=prompt["variant"] == "mixed_assignment",
            capture_trajectory=prompt["capture_trajectory"],
            capture_mechanism=prompt["capture_mechanism"],
        )
        yield {**prompt, **recorded}


def design_distance(left, right) -> dict | None:
    """Match in physical x/y, then report componentwise range-scaled RMS."""
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if left.ndim != 2 or left.shape != right.shape or left.shape[1] != 3 or not len(left):
        return None
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    dx = left[:, None, :2] - right[None, :, :2]
    rows, cols = linear_sum_assignment(np.square(dx).sum(axis=2))
    aligned_left, aligned_right = left[rows], right[cols]
    delta = (aligned_left - aligned_right) / (np.asarray(MEMBER_HIGH) - MEMBER_LOW)
    return {
        "position_rms": float(np.sqrt(np.square(delta[:, :2]).mean())),
        "attribute_rms": float(np.sqrt(np.square(delta[:, 2]).mean())),
        "state_exact": bool(np.array_equal(aligned_left, aligned_right)),
        "position_exact": bool(np.array_equal(aligned_left[:, :2], aligned_right[:, :2])),
        "equal_at_fp32": bool(np.array_equal(aligned_left.astype(np.float32), aligned_right.astype(np.float32))),
    }


def nearest_factual(request, members, fit_states) -> dict:
    compatible = [state for state in fit_states if state.re == request.re and len(state.members) == request.count]
    comparisons = [
        dict(case_id=state.case_id, **distance)
        for state in compatible
        if (distance := design_distance(members, state.members)) is not None
    ]
    nearest_position = min(comparisons, key=lambda row: row["position_rms"], default=None)
    nearest_joint = min(comparisons, key=lambda row: np.hypot(row["position_rms"], row["attribute_rms"]), default=None)
    return {
        "compatible_factual_states": len(compatible),
        "nearest_position": nearest_position,
        "nearest_joint": nearest_joint,
        "exact_layout_case_ids": [row["case_id"] for row in comparisons if row["position_exact"]],
        "exact_state_case_ids": [row["case_id"] for row in comparisons if row["state_exact"]],
        "fp32_state_case_ids": [row["case_id"] for row in comparisons if row["equal_at_fp32"]],
        "near_1pct_case_ids": [
            row["case_id"] for row in comparisons if max(row["position_rms"], row["attribute_rms"]) <= 0.01
        ],
        "near_5pct_case_ids": [
            row["case_id"] for row in comparisons if max(row["position_rms"], row["attribute_rms"]) <= 0.05
        ],
    }


def _errors(prediction, truth, valid, names=FIELD_CHANNELS) -> dict:
    result = {}
    for index, name in enumerate(names):
        usable = valid[..., index] & np.isfinite(prediction[..., index]) & np.isfinite(truth[..., index])
        observed, target = prediction[..., index][usable], truth[..., index][usable]
        squared_error = float(np.square(observed.astype(np.float64) - target).sum())
        squared_truth = float(np.square(target.astype(np.float64)).sum())
        result[name] = {
            "valid": int(usable.sum()),
            "sum_squared_error": squared_error,
            "sum_squared_reference": squared_truth,
            "rmse": float(np.sqrt(squared_error / usable.sum())) if usable.any() else None,
            "relative_l2": float(np.sqrt(squared_error / squared_truth)) if squared_truth else None,
        }
    return result


def _term_scores(provider, request, fields, valid, reductions) -> list[dict]:
    compiler = provider.compiler
    scores = compiler.score_terms(
        request,
        np.asarray(fields, dtype=np.float64),
        np.asarray(valid, dtype=bool),
        reductions,
        iqrs=[provider.term_iqr(term) for term in request.terms],
    )
    for term, score in zip(request.terms, scores, strict=True):
        score["channel"] = term.channel
        score["reducer"] = term.reducer
        score["supports"] = [support.name for support in term.supports]
    return scores


def _geometry_support(native, compiler) -> tuple[dict, dict]:
    xy, fluid = native.fluid_xy_source, native.fluid_valid
    meta = compiler.metadata
    rectangle_masks, coverage = {}, {}
    x, y = xy.T
    for name, (xmin, xmax, ymin, ymax) in meta["rectangles"].items():
        cells = (xmin <= x) & (x < xmax) & (ymin <= y) & (y < ymax)
        mask = cells & fluid
        valid, total = int(mask.sum()), int(cells.sum())
        coverage[name] = {"valid": valid, "total": total, "fraction": valid / total if total else 0.0}
        rectangle_masks[name] = mask
    material = "all_present_disk_samples"
    coverage[material] = {"valid": int(native.material_valid.sum()), "total": int(native.material_valid.size)}
    for name, cell in zip(compiler.query_ids, compiler.cell_indices, strict=True):
        coverage[name] = {"valid": int(fluid[cell]), "total": 1}
    return rectangle_masks, coverage


def _reduction_values(coverage, minimum, masks, fluid_fields, material_values, material_mask):
    results = {}
    for key, (reducer, channel, supports) in SUPPORT_REDUCTIONS.items():
        if any(
            support.kind == "fluid_rectangle" and coverage[support.name]["fraction"] < minimum for support in supports
        ):
            results[key] = None
            continue
        if any(support.kind == "material" for support in supports):
            values = [material_values[material_mask]]
        else:
            field = fluid_fields[:, FIELD_CHANNELS.index(channel)]
            values = [field[masks[support.name]] for support in supports]
        if any(not vec.size or not np.isfinite(vec).all() for vec in values):
            results[key] = None
        elif reducer == "maximum":
            results[key] = float(values[0].max())
        else:
            means = [float(array.mean(dtype=np.float64)) for array in values]
            results[key] = means[0] - means[1] if len(means) == 2 else means[0]
    return results


class LocalNativeAssessment:
    """Evaluate each legal layout through the original frozen full-field reader."""

    def __init__(self, round1_root: Path, provider):
        self.original = Evaluator(round1_root)
        self.provider = provider

    @cached_property
    def source_h5(self) -> Path:
        source_audit = self.original.root / "dataset/split_and_support_audit.json"
        return Path(json.loads(source_audit.read_text(encoding="utf-8"))["data_path"])

    def replay(self, members, re, *, requests=(), reference=None, case_key="generated_local_assembly"):
        """Precheck required physical support before loading or running the teacher."""
        started = perf_counter()
        with torch.inference_mode():
            design = build_native_design(self.original._native_config(members, re), case_key, device="cpu")
        compiler = self.original.compiler
        rectangle_masks, coverage = _geometry_support(design, compiler)
        cells = compiler.cell_indices
        eligible = np.broadcast_to(design.fluid_valid[cells, None], (len(cells), len(FIELD_CHANNELS)))
        minimum = compiler.metadata["minimum_requested_rectangle_fluid_fraction"]
        missing = sorted(
            {
                support.name
                for request in requests
                for term in request.terms
                for support in term.supports
                if not coverage[support.name]["valid"]
                or (support.kind == "fluid_rectangle" and coverage[support.name]["fraction"] < minimum)
            }
        )
        times = {
            "native_build_and_support": perf_counter() - started,
            "native_replay": 0.0,
            "measurements": 0.0,
            "restore": 0.0,
        }
        if missing:
            return {"coverage": coverage, "missing_support": missing, "timing_seconds": times, "work": {}}, None

        phase = perf_counter()
        model = self.original._model
        times["restore"] = perf_counter() - phase
        phase = perf_counter()
        with torch.inference_mode():
            replay = score_native_design(model, design, tau=2.0, mode="full")
        times["native_replay"] = perf_counter() - phase
        phase = perf_counter()
        fields = replay["fields"]
        fluid_values = np.column_stack([_cpu(fields[key]["prediction"]).ravel() for key in _PUBLIC_FIELDS.values()])
        replay_valid = _cpu(fields["flow/u"]["mask"]).ravel()
        material = fields["temperature/material"]
        material_values, material_mask = _cpu(material["prediction"]), _cpu(material["mask"])
        rectangles = {name: mask & replay_valid for name, mask in rectangle_masks.items()}
        for name, mask in rectangles.items():
            valid, total = int(mask.sum()), coverage[name]["total"]
            coverage[name] = {"valid": valid, "total": total, "fraction": valid / total if total else 0.0}
        coverage["all_present_disk_samples"]["valid"] = int(material_mask.sum())
        reductions = _reduction_values(coverage, minimum, rectangles, fluid_values, material_values, material_mask)
        public_fields = fluid_values[cells]
        public_valid = eligible & replay_valid[cells, None] & np.isfinite(public_fields)
        arrays = {
            "fields": fluid_values.reshape(design.ny, design.nx, -1),
            "mask": replay_valid.reshape(design.ny, design.nx),
            "locations": compiler.positions,
        }
        receipt = {
            "coverage": coverage,
            "missing_support": [],
            "fields": _numbers(public_fields),
            "valid": public_valid.tolist(),
            "reductions": reductions,
            "work": replay["work"],
            "timing_seconds": times,
        }
        if reference is not None:
            receipt["physical_error"] = self._compare_reference(arrays, reference, material_values, material_mask)
        times["measurements"] = perf_counter() - phase
        return receipt, arrays

    def _compare_reference(self, arrays, reference, material_values, material_mask):
        import h5py

        with h5py.File(self.source_h5, "r") as source:
            held = source[reference.source_group]
            truth = held["steady_field"][:]
            solved_mask = held["module_mask"][:] == 0
            disk = held["module_internal_mask"][:].astype(bool)
            present = held["module_present"][:].astype(bool)
            material_truth = held["module_internal_temperature"][:][present][:, disk]
        arrays["truth"] = truth
        arrays["truth_mask"] = solved_mask
        agreement = np.broadcast_to((arrays["mask"] & solved_mask)[..., None], truth.shape)
        errors = _errors(arrays["fields"], truth, agreement)
        errors.update(
            _errors(
                material_values[0, ..., None],
                material_truth[..., None],
                material_mask[0, ..., None],
                names=("material_temperature",),
            )
        )
        return errors

    def score_draw(self, record: dict):
        """Return the recorded proposal's tiered score and optional dense replay."""
        request = self.provider.compiler.parse(record["request"])
        if record["status"] == "base_exhausted":
            return {
                "success": False,
                "measurable": False,
                "valid_geometry": False,
                "first_failure": "base_exhausted",
                "failures": ["base_exhausted"],
                "work": {},
            }, None
        members = np.asarray(record["members"], dtype=np.float64)
        margins, geometry_failures = thermal_geometry(members, request.count)
        denominators = np.asarray(MEMBER_HIGH) - MEMBER_LOW
        scales = (*denominators, *denominators, request.count / 2, request.count / 2, MIN_CENTER_DISTANCE)
        scaled_margins = [
            value / scale for value, scale in zip(margins.values(), scales, strict=True) if value is not None
        ]
        initial = record["base"]["members"]
        result = {
            "success": False,
            "measurable": False,
            "valid_geometry": not geometry_failures,
            "geometry_margins": margins,
            "minimum_clearance_margin": margins.get("pair_clearance"),
            "minimum_scaled_structure_margin": min(scaled_margins) if scaled_margins else None,
            "from_base": design_distance(members, initial),
            "fit_proximity": nearest_factual(request, members, self.provider.fit_states),
        }
        if geometry_failures:
            return {**result, "first_failure": "structure", "failures": geometry_failures, "work": {}}, None
        receipt, dense = self.replay(members, request.re, requests=(request,))
        result.update(receipt)
        if receipt["missing_support"]:
            return {**result, "first_failure": "support", "failures": receipt["missing_support"]}, None
        terms = _term_scores(self.provider, request, receipt["fields"], receipt["valid"], receipt["reductions"])
        result.update(score_terms(terms))
        hypothesis = np.asarray(record["field_hypothesis"], dtype=np.float64)
        free_valid = np.asarray(receipt["valid"]) & ~np.asarray(record["observed"], dtype=bool)
        result["free_hypothesis_agreement"] = _errors(hypothesis, np.asarray(receipt["fields"]), free_valid)
        return result, dense


def score_terms(terms: list[dict]) -> dict:
    measurable = all(term["value"] is not None for term in terms)
    success = measurable and all(term["met"] for term in terms)
    failure = None if success else "native_requirement" if measurable else "native_support"
    return {
        "terms": terms,
        "success": success,
        "measurable": measurable,
        "first_failure": failure,
        "failures": [
            f"term_{index}_{'missing' if term['value'] is None else 'outside'}"
            for index, term in enumerate(terms)
            if not term["met"]
        ],
    }


def score_reference(provider, request, fields, valid, reductions) -> dict:
    return score_terms(_term_scores(provider, request, fields, valid, reductions))


def field_difference_on_common_fluid(left: dict, right: dict) -> dict:
    valid = np.broadcast_to((left["mask"] & right["mask"])[..., None], left["fields"].shape)
    return _errors(left["fields"], right["fields"], valid)


def save_dense_field(output: Path, name: str, dense: dict) -> str:
    artifact = output / f"{name}.npz"
    np.savez_compressed(artifact, **dense)
    return artifact.name
