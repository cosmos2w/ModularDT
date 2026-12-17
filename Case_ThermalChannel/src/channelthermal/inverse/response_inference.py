"""Public verified response draws and a single paid repair of an observed miss."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .response_motion import auxiliary_outcome, compile_response_terms, persistent_mode, response_step
from .response_motion_terms import response_outcome
from .transport_geometry import TransportGeometry


@dataclass
class Sensed:
    observation: object
    measurement: object
    record: dict


def observe(reader, observations, geometry, members, capture):
    request = geometry.request
    obs, receipt, _ = reader.read_dense(
        members, request.re, requests=(request,), member_ids=geometry.member_ids, organization=capture
    )
    score = observations.measure(request, obs) if obs is not None else None
    work = receipt["work"]
    record = {
        "members": np.asarray(members).tolist(),
        "measurement": score.to_record() if score else None,
        "fields": receipt.get("fields"),
        "valid": receipt.get("valid"),
        "missing": receipt["missing_support"],
        "read_seconds": receipt["timing_seconds"],
        "calls": work["native_field_calls"],
        "capture_tiles": work.get("native_tiles_observed", 0),
    }
    if obs is not None and capture:
        record.update(
            module_mass=obs.module_mass.tolist(),
            environment_mass=obs.environment_mass.tolist(),
            available=obs.organization_available.tolist(),
            shares=obs.shares.tolist(),
        )
    return Sensed(obs, score, record)


def start_response(model, reader, geometry, source_seed, raw=None):
    start = geometry.start(np.random.default_rng(source_seed), raw_members=raw)
    sensed = (
        None if start.members is None else observe(reader, model.observations, geometry, start.members, model.capture)
    )
    return start, sensed


def _summarize(states, actions, failure, elapsed, **metadata):
    last = states[-1] if states else None
    score = last and last["measurement"]
    return dict(
        states=states,
        actions=actions,
        failure=failure,
        seconds=elapsed,
        terminal_members=last["members"] if last and not failure else None,
        measurement=score,
        success=bool(score and score["success"] and not failure),
        initial_pass=bool(states and states[0]["measurement"] and states[0]["measurement"]["success"]),
        calls=sum(state["calls"] for state in states),
        **metadata,
    )


def response_draw(
    model,
    reader,
    geometry,
    seeds,
    *,
    raw=None,
    decisions=4,
    zero_mode=False,
    variant="Required_Queries",
    covariance=None,
    root=None,
    initial_seconds=0.0,
    proposal_model=None,
):
    """A shared observation may start independent paths. Elapsed prefixes include the shared cost."""
    if model.network.quadratic and proposal_model is None:
        raise ValueError("Supply the shared field-only linear proposal model for finite-motion scoring")
    if proposal_model is not None and (proposal_model.network.quadratic or proposal_model.capture or decisions != 1):
        raise ValueError("Finite scoring uses one decision and a field-only linear proposal")
    began = perf_counter()
    request = geometry.request
    start, current = root if root is not None else start_response(model, reader, geometry, seeds[0], raw)
    states, actions = [], []
    mode = None if zero_mode else persistent_mode(geometry.member_ids, geometry.free, seeds[1])
    failure = start.failure
    radius = 0.03
    if current is not None:
        states.append(dict(current.record, seconds=initial_seconds + perf_counter() - began))
    for index in range(decisions):
        if current is None or current.measurement is None or not current.measurement.measurable:
            failure = failure or "unavailable_measurement"
            break
        if current.measurement.success:
            break
        obs = current.observation
        before = perf_counter()
        coeff = model.predict(obs, request.re, geometry.free)
        proposal = (
            coeff
            if proposal_model is None or proposal_model is model
            else proposal_model.predict(obs, request.re, geometry.free)
        )
        inference = perf_counter() - before
        step = response_step(
            geometry,
            obs.members,
            model.observations,
            obs.fields,
            obs.valid,
            proposal[0],
            step_fraction=radius,
            mode=mode,
            variant=variant,
            covariance=covariance,
        )
        if proposal_model is not None and step.status == "move":
            from .response_finite import finite_choice

            step = finite_choice(step, geometry, obs, radius, coeff)
        action = {
            "status": step.status,
            "audit": step.audit,
            "radius": radius,
            "inference_seconds": inference,
            "decision_seconds": perf_counter() - before,
        }
        actions.append(action)
        if step.status == "failed":
            failure = step.audit["failure"]
            break
        if step.status != "move":
            break
        current = observe(reader, model.observations, geometry, step.members, model.capture)
        states.append(dict(current.record, seconds=initial_seconds + perf_counter() - began))
        if current.measurement is None:
            failure = "unavailable_measurement"
            break
        child = current.observation
        after = compile_response_terms(model.observations, request, child.fields, child.valid)
        outcome = response_outcome(step.terms, after, step.predicted_change, radius)
        action["outcome"] = outcome
        if variant != "Required_Queries":
            action["auxiliary"] = auxiliary_outcome(step, obs.fields, obs.valid, child.fields, child.valid)
        if not current.measurement.measurable:
            failure = "unavailable_measurement"
            break
        radius = outcome["next_step_fraction"]
        states[-1]["seconds"] = initial_seconds + perf_counter() - began
    return _summarize(
        states,
        actions,
        failure,
        initial_seconds + perf_counter() - began,
        start=start.to_record(),
        mode=None if mode is None else mode.tolist(),
        variant=variant,
        member_ids=list(geometry.member_ids),
        decisions=decisions,
    )


def direct_attempt(control, reader, observations, public, draw, *, capture=False):
    """Pay for the protected source, all original inverse evaluations and one native read."""
    began = perf_counter()
    seeds = public.stream_seeds(draw)
    geometry = TransportGeometry.from_request(observations.compiler, public.request)
    start = geometry.start(np.random.default_rng(seeds[0]))
    direct = control.draw(public.request, geometry, start, np.random.default_rng((seeds[3], 29)))
    candidate = direct["members"]
    sensed = None if candidate is None else observe(reader, observations, geometry, candidate, capture)
    record = _summarize(
        [sensed.record] if sensed else [],
        [],
        direct["failure"],
        perf_counter() - began,
        draw=draw,
        start=start.to_record(),
        member_ids=list(geometry.member_ids),
        generator_seconds=direct["generation_seconds"],
        model_evaluations=direct["model_evaluations"],
        integration=direct["steps"],
    )
    return geometry, sensed, record


def repair_service(control, model, reader, public):
    """Independent service execution including capture on the four original paid attempts."""
    began = perf_counter()
    prefix, best, first_pass = [], None, None
    for draw in range(4):
        geometry, sensed, record = direct_attempt(
            control, reader, model.observations, public, draw, capture=model.capture
        )
        prefix.append(record)
        if sensed is None or sensed.measurement is None or not sensed.measurement.measurable:
            continue
        if sensed.measurement.success and first_pass is None:
            first_pass = draw
        distance = sensed.measurement.worst_normalized_miss
        if best is None or distance < best[0]:
            best = distance, draw, geometry, sensed
    selected = first_pass
    repair = None
    if first_pass is None and best is not None:
        _, selected, geometry, sensed = best
        # Use the observation from its original paid verification. No source read is repeated.
        from types import SimpleNamespace

        supplied = SimpleNamespace(failure=None, to_record=lambda: {"draw": selected})
        repair = response_draw(
            model, reader, geometry, public.stream_seeds(selected), decisions=1, zero_mode=True, root=(supplied, sensed)
        )
        repair["calls"] -= sensed.record["calls"]
        repair["states"] = repair["states"][1:]
    hit = first_pass is not None or bool(repair and repair["success"])
    result = repair if repair is not None else prefix[selected] if selected is not None else None
    elapsed = perf_counter() - began
    return {
        "prefix": prefix,
        "selected": selected,
        "repair": repair,
        "success": hit,
        "initial_pass": first_pass is not None,
        "terminal_members": result and result["terminal_members"],
        "measurement": result and result["measurement"],
        "calls": sum(item["calls"] for item in prefix) + (repair["calls"] if repair else 0),
        "fifth_verification_spent": bool(repair and repair["calls"]),
        "seconds": elapsed,
        "first_pass_seconds": sum(item["seconds"] for item in prefix[: first_pass + 1])
        if first_pass is not None
        else elapsed,
        "failure": result["failure"] if result is not None else "no_eligible_miss",
    }
