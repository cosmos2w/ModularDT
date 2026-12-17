"""Run an exact Thermal inverse-design rollout with separately chosen proposer and scorer."""

from time import perf_counter

import numpy as np

from .response_inference import _summarize, observe
from .response_motion import persistent_mode
from .response_motion_terms import compile_response_terms, response_outcome
from .rollout_service_pool import expanded_pool, forecast_records, operation_changes, proposed_pool
from .transport_geometry import MEMBER_RANGE, TransportGeometry


def _predicted_pass(values, terms):
    passed = np.isfinite(values).all(axis=1)
    for value, term in zip(values.T, terms, strict=True):
        if term.value is not None:
            passed &= np.abs(value - term.value) <= term.tolerance
        if term.lower is not None:
            passed &= value >= term.lower if term.lower_closed else value > term.lower
        if term.upper is not None:
            passed &= value <= term.upper if term.upper_closed else value < term.upper
    return passed


def _rank(terms, request, motions, parent_changes, changes, learned_scores=None):
    values = terms.values + changes
    predicted_pass = _predicted_pass(values, request.terms)
    displacement = np.square(motions).sum(axis=(1, 2))
    indices = np.arange(len(motions))
    if learned_scores is None:
        loss = np.linalg.norm(terms.exact.violation(values), axis=1)
        order = np.lexsort((indices, displacement, loss, ~predicted_pass))
        scores = -loss
    else:
        scores = np.asarray(learned_scores, dtype=float)
        if scores.shape != (len(motions),):
            raise ValueError("The rollout action scorer must return one value per eligible candidate")
        order = np.lexsort((indices, displacement, -scores))
    eligible = np.isfinite(scores) & np.isfinite(parent_changes).all(axis=1)
    return [int(index) for index in order if eligible[index]], scores, eligible, predicted_pass


def _decision(parent, response, scorer, proposer, geometry, obs, mode, radius, seed, depth):
    began = perf_counter()
    request = geometry.request
    parent_coeff = parent.predict(obs, request.re, geometry.free)
    inference_seconds = perf_counter() - began
    before = perf_counter()
    terms, pool, solves = expanded_pool(geometry, obs, parent.observations, parent_coeff, radius, mode)
    pool_seconds = perf_counter() - before
    proposal_seconds = 0.0
    if proposer is not None:
        before = perf_counter()
        encoded = proposer.encode(obs, geometry)
        inference_seconds += perf_counter() - before
        before = perf_counter()
        pool = proposed_pool(geometry, obs.members, pool, proposer, encoded, seed, depth)
        proposal_seconds = perf_counter() - before
    active = [index for index, candidate in enumerate(pool) if candidate.eligible]
    motions = np.stack([pool[index].move.accepted_increment for index in active]) / MEMBER_RANGE
    parent_changes = operation_changes(terms, parent_coeff, motions, geometry.free)
    changes = parent_changes
    if response is not None and response is not parent:
        before = perf_counter()
        coeff = response.predict(obs, request.re, geometry.free)
        changes = operation_changes(terms, coeff, motions, geometry.free)
        inference_seconds += perf_counter() - before

    learned_scores = None
    if scorer is not None:
        before = perf_counter()
        learned_scores = scorer.score(scorer.encode(obs, geometry), motions)
        inference_seconds += perf_counter() - before
    order, scores, eligible, predicted_pass = _rank(terms, request, motions, parent_changes, changes, learned_scores)
    chosen = order[0] if order else None
    candidates = [candidate.to_record() for candidate in pool]
    parent_forecasts = forecast_records(terms, parent_changes)
    forecasts = parent_forecasts if changes is parent_changes else forecast_records(terms, changes)
    for index, slot_index in enumerate(active):
        candidates[slot_index].update(
            parent_forecast=parent_forecasts[index],
            response_forecast=forecasts[index] if changes is not parent_changes else None,
            predicted_pass=bool(predicted_pass[index]),
            score=float(scores[index]) if eligible[index] else None,
        )

    selected = None if chosen is None else pool[active[chosen]]
    audit = {
        "before": terms.to_record(),
        "candidates": candidates,
        "parent_solver": solves,
        "selected": None if selected is None else selected.slot,
        "geometry": None if selected is None else selected.move.to_record(),
        "failure": "nonfinite_candidate_scores" if selected is None else None,
        "accepted_prediction": None if chosen is None else forecasts[chosen],
        "scorer": (
            "Learned_Action_Score"
            if scorer is not None
            else "Finite_Response"
            if response is not None and response.network.quadratic
            else "Linear_Response"
        ),
    }
    action = {
        "status": "failed" if selected is None else "hold" if selected.slot == "hold" else "move",
        "audit": audit,
        "radius": radius,
        "inference_seconds": inference_seconds,
        "deterministic_pool_seconds": pool_seconds,
        "learned_proposal_seconds": proposal_seconds,
        "decision_seconds": perf_counter() - began,
    }
    selected_changes = None if chosen is None else (changes[chosen], parent_changes[chosen])
    return action, selected, terms, selected_changes


def rescore_recorded_pool(parent, rollout, action_index, *, response=None, scorer=None):
    """Score the exact saved menu with any one checkpoint and no native reads."""
    from .response_assessment import _saved_root

    if response is not None and scorer is not None:
        raise ValueError("Select one response or action scorer for a recorded pool")
    request = parent.observations.compiler.parse(rollout["request"])
    geometry = TransportGeometry.from_request(
        parent.observations.compiler, request, member_ids=rollout["member_ids"], free=rollout["free"]
    )
    state = rollout["states"][action_index]
    _, sensed = _saved_root(parent, geometry, dict(rollout, states=[state]))
    observation = sensed.observation
    terms = compile_response_terms(parent.observations, request, observation.fields, observation.valid)
    audit = rollout["actions"][action_index]["audit"]
    pool = [row for row in audit["candidates"] if row["eligible"]]
    motions = np.array([row["geometry"]["accepted_increment"] for row in pool]) / MEMBER_RANGE
    parent_coeff = parent.predict(observation, request.re, geometry.free)
    parent_changes = operation_changes(terms, parent_coeff, motions, geometry.free)
    changes = parent_changes
    if response is not None and response is not parent:
        coefficients = response.predict(observation, request.re, geometry.free)
        changes = operation_changes(terms, coefficients, motions, geometry.free)
    learned_scores = None if scorer is None else scorer.score(scorer.encode(observation, geometry), motions)
    order, scores, eligible, predicted_pass = _rank(terms, request, motions, parent_changes, changes, learned_scores)
    forecasts = forecast_records(terms, changes)
    return {
        "recorded_selection": audit["selected"],
        "ranked_slots": [pool[index]["slot"] for index in order],
        "scores": [
            {
                "slot": row["slot"],
                "score": float(scores[index]) if eligible[index] else None,
                "predicted_pass": bool(predicted_pass[index]),
                "forecast": forecasts[index],
            }
            for index, row in enumerate(pool)
        ],
    }


def prefix_at_reads(row, allowance):
    """Return the outcome and spent work of a service capped at this many reads."""
    if allowance < 1 or allowance > row["requested_reads"]:
        raise ValueError("The prefix must fall within the recorded read allowance")
    states = row["states"][:allowance]
    cutoff = allowance < row["requested_reads"] and len(states) == allowance
    last = states[-1] if states else None
    measurement = last and last["measurement"]
    failure = "unavailable_measurement" if cutoff and not (measurement and measurement["measurable"]) else None
    if not cutoff:
        failure = row["failure"]
    success = bool(measurement and measurement["success"] and failure is None)
    return {
        "allowance": allowance,
        "calls": sum(state["calls"] for state in states),
        "attempted_reads": len(states),
        "seconds": last["seconds"] if cutoff else row["seconds"],
        "success": success,
        "initial_pass": row["initial_pass"],
        "rescued": success and not row["initial_pass"],
        "failure": failure,
        "terminal_members": last["members"] if last and failure is None else None,
        "measurement": measurement,
        "first_pass_calls": sum(state["calls"] for state in states) if success else None,
        "first_pass_seconds": last["seconds"] if success else None,
    }


def rollout_draw(
    parent,
    reader,
    geometry,
    seeds,
    *,
    raw=None,
    response=None,
    scorer=None,
    proposer=None,
    read_limit=9,
    initial_seconds=0.0,
    expected_start=None,
):
    """Decide from each current paid observation and return the first exact native pass."""
    if not 1 <= read_limit <= 9:
        raise ValueError("A Thermal rollout requires one to nine native read slots")
    if parent.network.quadratic or parent.capture or (response is not None and response.capture):
        raise ValueError("The matched Thermal rollout requires a linear field-only parent and field-only responses")
    if response is not None and scorer is not None:
        raise ValueError("Select one response or action scorer for a rollout")

    began = perf_counter()

    def elapsed():
        return initial_seconds + (perf_counter() - began)

    start = geometry.start(np.random.default_rng(seeds[0]), raw_members=raw)
    if expected_start is not None and not np.array_equal(start.members, expected_start):
        raise ValueError("The public start differs from its saved protected layout")
    states, actions = [], []
    failure = start.failure
    termination = "start_failed" if failure else "read_limit"
    mode = persistent_mode(geometry.member_ids, geometry.free, seeds[1])
    observations = parent.observations
    radius = 0.03

    def sense(members):
        if geometry.check(members)[1]:
            raise ValueError("A native rollout read requires exact legal Thermal records")
        sensed = observe(reader, observations, geometry, members, False)
        if sensed.record["calls"] not in (0, 1):
            raise ValueError("One rollout slot can use at most one native field call")
        measurement = sensed.record["measurement"]
        if measurement is not None:
            measurement["terms"] = [
                {name: value.item() if isinstance(value, np.generic) else value for name, value in term.items()}
                for term in measurement["terms"]
            ]
        states.append(dict(sensed.record, seconds=elapsed()))
        return sensed

    current = None if start.members is None else sense(start.members)
    for depth in range(read_limit):
        if current is None:
            break
        if current.measurement is None or not current.measurement.measurable:
            failure = termination = "unavailable_measurement"
            break
        if current.measurement.success:
            termination = "verified_pass"
            break
        if len(states) == read_limit:
            break
        action, selected, terms, changes = _decision(
            parent, response, scorer, proposer, geometry, current.observation, mode, radius, seeds[2], depth
        )
        actions.append(action)
        if action["status"] != "move":
            failure = action["audit"]["failure"]
            termination = failure or "hold"
            break

        current = sense(selected.members)
        action["read"] = len(states)
        if current.measurement is not None:
            after = compile_response_terms(
                observations, geometry.request, current.observation.fields, current.observation.valid
            )
            prediction, parent_prediction = changes
            outcome = response_outcome(terms, after, prediction, radius)
            parent_outcome = (
                outcome
                if response is None or response is parent
                else response_outcome(terms, after, parent_prediction, radius)
            )
            action["outcome"] = outcome
            action["radius_update"] = {
                "source": "Frozen_Parent_Response",
                "next_step_fraction": parent_outcome["next_step_fraction"],
                "reason": parent_outcome["radius_reduction_reason"],
            }
            radius = parent_outcome["next_step_fraction"]
        states[-1]["seconds"] = elapsed()

    result = _summarize(
        states,
        actions,
        failure,
        elapsed(),
        start=start.to_record(),
        mode=mode.tolist(),
        variant="Expanded_Rollout",
        member_ids=list(geometry.member_ids),
        free=geometry.free.tolist(),
        request=geometry.request.to_record(),
        decisions=read_limit - 1,
        requested_reads=read_limit,
        attempted_reads=len(states),
        termination=termination,
    )
    result["prefixes"] = {str(budget): prefix_at_reads(result, budget) for budget in (5, 9) if budget <= read_limit}
    terminal = prefix_at_reads(result, read_limit)
    result["first_pass_calls"] = terminal["first_pass_calls"]
    result["first_pass_seconds"] = terminal["first_pass_seconds"]
    return result
