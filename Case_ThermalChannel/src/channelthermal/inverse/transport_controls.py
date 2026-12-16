"""Bounded search and constraint-matched direct controls for Thermal transport."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.constrained_network import ConstrainedNetwork
from honf_inverse_core.assembly.constrained_sampling import integrate
from honf_inverse_core.assembly.constrained_types import RevisionSource
from honf_inverse_core.assembly.local_training import CONSTRAINED_CONFIGURATIONS
from honf_inverse_core.assembly.local_types import LocalSpec
from honf_runtime.compat import load_trusted_checkpoint

from .constrained_requests import compile_demand
from .local_assembly import ThermalLocalCompiler
from .local_assembly_assessment import _numbers
from .transport_geometry import MEMBER_RANGE, StartResult, TransportGeometry

_DIRECT_CONFIGURATIONS = ("Balanced_Field_Assembly", "Residual_Field_Assembly")
_SEARCH_RADII = (0.10, 0.05)


def _check_start(geometry, start):
    if start.member_ids != geometry.member_ids:
        raise ValueError("The supplied source and geometry must have the same member IDs and order")
    if start.members is not None and geometry.check(start.members)[1]:
        raise ValueError("The supplied common source lacks protected geometry")


def _score_key(score, displacement):
    if score["success"]:
        return 0, 0.0, displacement
    if score["measurable"]:
        worst = score.get("worst_normalized_miss")
        if worst is None:
            misses = [term["normalized_violation"] for term in score.get("terms", ()) if not term["met"]]
            worst = max(misses) if misses and all(value is not None for value in misses) else float("inf")
        return 1, float(worst), displacement
    return 2, 0.0, displacement


def bounded_search(geometry: TransportGeometry, start: StartResult, rng, score):
    """Return the best observed design after at most two symmetric pairs and the source read.

    The injected dense scorer binds one request and carries exact passes,
    measured misses and actual reader work in each score record.
    """
    started = perf_counter()
    _check_start(geometry, start)
    scheduled_slots = 1 + 2 * len(_SEARCH_RADII)
    result = {
        "start": start.to_record(),
        "member_ids": list(geometry.member_ids),
        "scheduled_slots": scheduled_slots,
        "score_calls": 0,
        "selected_slot": None,
        "first_passing_slot": None,
        "status": "source_failed",
        "members": None,
        "score": None,
        "trials": [],
    }
    if start.members is None:
        return dict(result, failure=start.failure, seconds=perf_counter() - started)

    def evaluate(members, move=None, *, radius=None, direction=None, center_slot=None):
        slot = len(result["trials"])
        began = perf_counter()
        measurement = score(members) if members is not None else None
        score_seconds = perf_counter() - began if measurement is not None else 0.0
        displacement = None
        if measurement is not None:
            result["score_calls"] += 1
            delta = ((members - start.members) / MEMBER_RANGE)[geometry.free]
            displacement = float(np.sqrt(np.mean(delta**2))) if delta.size else 0.0
            if measurement["success"] and result["first_passing_slot"] is None:
                result["first_passing_slot"] = slot
        trial = {
            "slot": slot,
            "center_slot": center_slot,
            "raw_radius": radius,
            "direction": direction,
            "members": _numbers(members) if members is not None else None,
            "displacement_from_start_rms": displacement,
            "status": "scored" if measurement is not None else "move_failed",
            "failure": move.failure if move is not None else None,
            "score": measurement,
            "score_seconds": score_seconds,
            "move": move.to_record() if move is not None else None,
        }
        result["trials"].append(trial)
        return trial

    incumbent = start.members
    best = evaluate(incumbent)
    for radius in _SEARCH_RADII:
        direction = np.zeros_like(incumbent)
        free_draw = rng.standard_normal(int(geometry.free.sum()))
        if np.any(free_draw):
            direction[geometry.free] = free_draw / np.sqrt(np.mean(free_draw**2))
        center, center_slot = incumbent, best["slot"]
        for sign in (1, -1):
            proposal = center + sign * radius * direction * MEMBER_RANGE
            move = geometry.move(center, proposal)
            trial = evaluate(move.members, move, radius=radius, direction=sign, center_slot=center_slot)
            if trial["score"] is not None and _score_key(
                trial["score"], trial["displacement_from_start_rms"]
            ) < _score_key(best["score"], best["displacement_from_start_rms"]):
                best, incumbent = trial, move.members

    return dict(
        result, status="recorded", failure=None, selected_slot=best["slot"], members=best["members"],
        score=best["score"], seconds=perf_counter() - started,
    )


@dataclass(frozen=True)
class DirectControl:
    checkpoint: Path
    configuration: str
    compiler: ThermalLocalCompiler
    model: ConstrainedNetwork
    normalization: dict
    device: str

    def draw(self, request, geometry, start, rng, *, capture=False):
        record = draw_matched_direct(
            self.compiler, request, self.model, self.normalization, geometry, start, rng,
            configuration=self.configuration, device=self.device, capture=capture,
        )
        return dict(record, checkpoint=str(self.checkpoint), epoch=1000, weights="raw")


def load_direct_control(round1_root, checkpoint, *, device="cpu"):
    """Restore one of the two raw epoch-1000 direct generators and its own input scales."""
    checkpoint = Path(checkpoint)
    state = load_trusted_checkpoint(checkpoint)
    configuration = state.get("configuration")
    if state.get("epoch") != 1000 or configuration not in _DIRECT_CONFIGURATIONS:
        raise ValueError("A matched direct control requires the Balanced or Residual raw epoch-1000 checkpoint")
    model = ConstrainedNetwork(LocalSpec(**state["spec"]), residual=CONSTRAINED_CONFIGURATIONS[configuration])
    model.load_state_dict(state["model"])
    normalization = state["public_normalization"]
    compiler = ThermalLocalCompiler(round1_root, normalization["physical"])
    return DirectControl(checkpoint, configuration, compiler, model.to(device).eval(), normalization, device)


def draw_matched_direct(
    compiler, request, model, normalization, geometry: TransportGeometry, start: StartResult, rng, *,
    configuration=None, device="cpu", capture=False,
):
    """Inject the same protected FP64 source and the original FP32 field-noise law.

    The old network continues to use its original encoded state. The physical
    decoder anchors each record to its supplied source so quantization does
    not create a different starting layout.
    """
    started = perf_counter()
    if geometry.request != request:
        raise ValueError("The matched direct control requires geometry for the supplied request")
    _check_start(geometry, start)
    result = {
        "request": request.to_record(),
        "configuration": configuration,
        "sampler": "common_sensor_protected_source",
        "field_noise": "independent standard normal in the original FP32 field encoding",
        "physical_decoder": "original FP32 decoded changes anchored at the common FP64 source",
        "start": start.to_record(),
        "member_ids": list(geometry.member_ids),
        "base": {"members": _numbers(start.members) if start.members is not None else None},
        "members": None,
        "steps": [],
        "model_evaluations": 0,
        "generation_seconds": 0.0,
    }
    if start.members is None:
        return dict(result, status="source_failed", failure=start.failure)

    public = compiler.compile([request])
    demand = compile_demand(compiler, [request], normalization)
    padded = np.zeros(tuple(public.fixed.shape), dtype=np.float64)
    padded[0, : request.count] = start.members
    field_noise = rng.standard_normal(public.values.shape, dtype=np.float32)
    initial = compiler.encode_initial(public, padded, field_noise)
    free = public.free.clone()
    free[0, : request.count] = torch.from_numpy(geometry.free)
    public = replace(public, fixed=initial.members, free=free)
    observed = public.observed[0].tolist()
    initial_encoded = initial.members[0, : request.count]
    base_fp32 = compiler.scales.decode_members(initial_encoded).double().numpy()

    def decode(encoded):
        native = compiler.scales.decode_members(encoded.detach().cpu()).double().numpy()
        return start.members + (native - base_fp32)

    def protect(public, current, proposed, step):
        active = public.active[0]
        previous, raw = decode(current[0, active]), decode(proposed[0, active])
        encoded_candidate = proposed[0, active]

        def roundtrip(candidate):
            nonlocal encoded_candidate
            # Keep the original proposal encoding on axes that already match.
            shifted = base_fp32 + (candidate - start.members)
            encoded = torch.as_tensor(
                compiler.scales.encode_members(shifted), dtype=current.dtype, device=current.device,
            )
            keep_proposed = torch.as_tensor(candidate == raw, device=current.device)
            encoded_candidate = torch.where(keep_proposed, proposed[0, active], encoded)
            return decode(encoded_candidate)

        move = geometry.move(previous, raw, roundtrip=roundtrip)
        step.update(move.to_record())
        if move.members is None:
            raise ArithmeticError(move.failure)
        accepted = current.clone()
        accepted[0, active] = encoded_candidate
        return accepted

    if not np.array_equal(decode(initial_encoded), start.members):
        raise ArithmeticError("Injected direct source does not reproduce the common physical records")
    result.update(
        base_members_encoded=initial_encoded.tolist(),
        base_fields_encoded=initial.fields[0].tolist(),
        observed=observed,
        base_seconds=perf_counter() - started,
    )
    generation = perf_counter()
    sample = integrate(
        model, public.to(device), initial.to(device), demand=demand.to(device),
        source=RevisionSource.direct(public).to(device), protect=protect, capture=capture,
    )
    members = decode(sample.members[0, : request.count])
    _, failures = geometry.check(members)
    if failures:
        raise ArithmeticError("The returned direct state does not preserve its verified geometry")
    result.update(
        status="recorded" if sample.failure is None else "integration_failed",
        failure=sample.failure,
        members=_numbers(members) if sample.failure is None else None,
        last_accepted_members=_numbers(members),
        members_encoded=sample.members[0, : request.count].tolist(),
        field_hypothesis=_numbers(compiler.scales.decode_fields(sample.fields[0]).cpu()),
        steps=sample.steps,
        model_evaluations=len(sample.steps),
        generation_seconds=perf_counter() - generation,
    )
    if capture:
        result["path"] = [_numbers(decode(frame.members[0, : request.count])) for frame in sample.frames]
        result["path"].append(result["last_accepted_members"])
    return result
