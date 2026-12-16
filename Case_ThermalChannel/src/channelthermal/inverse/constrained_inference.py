"""Public Thermal joint-flow inference. No witness lookup or forward model is required."""

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.constrained_sampling import integrate
from honf_inverse_core.assembly.constrained_types import RevisionSource
from honf_inverse_core.assembly.local_types import LocalInitial

from .constrained_geometry import DiskProtection
from .constrained_requests import compile_demand
from .local_assembly import BaseSamplingError, thermal_geometry
from .local_assembly_assessment import _physical_state


def _revision(compiler, request, public, record, *, use_prior):
    """Read a source in physical units, applying the source ID permutation just once."""
    source = RevisionSource.direct(public)
    n = request.count
    members = np.asarray(record["members"], dtype=float)
    ids = record["member_ids"]
    if len(set(ids)) != n or len(ids) != n or thermal_geometry(members, n)[1]:
        raise ValueError("A revision requires one legal record per unique original member ID")
    encoded = compiler.scales.encode_members(members).astype(np.float32)
    if "members_encoded" in record:
        # Keep the actual FP32 trajectory start when its physical replay was supplied.
        encoded = np.asarray(record["members_encoded"], dtype=np.float32)
        decoded = compiler.scales.decode_members(torch.from_numpy(encoded)).numpy()
        if not np.array_equal(decoded, members):
            raise ValueError("Encoded source records disagree with the replayed layout")
    source.members[0, :n] = torch.from_numpy(encoded)
    valid = np.asarray(record["valid"], dtype=bool)
    fields = np.asarray(record["fields"], dtype=float)
    if (
        valid.shape != tuple(public.values.shape[1:])
        or fields.shape != valid.shape
        or not np.isfinite(fields[valid]).all()
    ):
        raise ValueError("Source values must have the declared field support and units")
    for term in request.terms:
        if compiler.term_value(term, fields, valid, record.get("reductions", {})) is None:
            raise ValueError("Starting design lacks the requested support")
    source.fields[0] = torch.tensor(np.where(valid, compiler.scales.encode_fields(fields), 0), dtype=torch.float32)
    source.valid[0] = torch.from_numpy(valid)
    source.revision.fill_(True)
    source.replay.fill_(record["provenance"] == "native_replay")
    if use_prior:
        read = record["read"]
        columns = read["member_ids"]
        if len(columns) != n or set(columns) != set(ids):
            raise ValueError("Read columns must describe the supplied original members")
        mass = np.asarray(read["strength"], dtype=float)
        shares = np.asarray(read["shares"], dtype=float)
        if mass.shape != (len(valid),) or shares.shape != (len(valid), n):
            raise ValueError("Read must supply one mass and one share vector per query")
        if not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError("Invalid member mass")
        available = (mass > 0) & valid.any(1)
        if (shares[available] < 0).any() or not np.allclose(shares[available].sum(1), 1, atol=1e-5):
            raise ValueError("Nonempty read rows require normalized nonnegative shares")
        source.strength[0] = torch.from_numpy(np.where(available, mass, 0))
        aligned = shares[:, [columns.index(key) for key in ids]]
        source.shares[0, :, :n] = torch.from_numpy(np.where(available[:, None], aligned, 0))
        source.prior.fill_(True)
    return source


def _trace(sample, count):
    frame = sample.frames[0]
    pred = frame.prediction
    return {
        "member_velocity": pred.member_velocity[0, :count].tolist(),
        "blocks": [
            {
                "assignment": block.assignment[0, :, :count].tolist(),
                "strength": block.strength[0].tolist(),
                "service": block.service_mass[0, :count].tolist(),
                "gate": block.source_gate[0].tolist(),
                "conflict": block.message_variance[0, :count].mean(-1).tolist(),
                "signed_sum": block.signed_contribution[0, :, :count].sum(0).tolist(),
            }
            for block in pred.blocks
        ],
    }


def draw_constrained(
    compiler,
    request,
    model,
    normalization,
    seed,
    *,
    device="cpu",
    protected=True,
    current=None,
    use_prior=False,
    capture=False,
):
    """Draw once. The caller supplies only a public request and optional current evidence."""
    start = perf_counter()
    if use_prior and current is None:
        raise ValueError("Member reads require a current design")
    public = compiler.compile([request])
    demand = compile_demand(compiler, [request], normalization)
    result = {
        "request": request.to_record(),
        "protected": protected,
        "revision": current is not None,
        "prior": use_prior,
        "generation_seconds": 0.0,
    }
    rng = np.random.default_rng(seed)
    if current is None:
        try:
            initial, (trials,) = compiler.draw_initial([request], [rng], public=public)
        except BaseSamplingError as error:
            return dict(
                result, status="base_exhausted", base_trials=asdict(error.trials), base_seconds=perf_counter() - start
            )
        result["base_trials"] = asdict(trials)
        source = RevisionSource.direct(public)
    else:
        source = _revision(compiler, request, public, current, use_prior=use_prior)
        noise = current.get("field_noise")
        if noise is None:
            noise = rng.standard_normal(public.values.shape[1:], dtype=np.float32)
        initial = LocalInitial(source.members.clone(), torch.as_tensor(noise, dtype=torch.float32)[None])
        result["source_ids"] = current["member_ids"]
    result.update(
        base={"members": _physical_state(compiler, initial.members[0], initial.fields[0], request)["members"]},
        base_members_encoded=initial.members[0, : request.count].tolist(),
        base_fields_encoded=initial.fields[0].tolist(),
        observed=public.observed[0].tolist(),
        base_seconds=perf_counter() - start,
    )
    start = perf_counter()
    sample = integrate(
        model,
        public.to(device),
        initial.to(device),
        demand=demand.to(device),
        source=source.to(device),
        protect=DiskProtection(request) if protected else None,
        capture=capture,
    )
    result.update(
        generation_seconds=perf_counter() - start,
        status="recorded" if sample.failure is None else "integration_failed",
        failure=sample.failure,
        steps=sample.steps,
        **_physical_state(compiler, sample.members[0], sample.fields[0], request),
    )
    if capture:
        result["exchange"] = _trace(sample, request.count)
        result["path"] = [
            compiler.scales.decode_members(frame.members[0, : request.count]).tolist() for frame in sample.frames
        ] + [result["members"]]
    return result
