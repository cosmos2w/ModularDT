"""Batched one-child Thermal trajectories, with explicit paid reads and cached recovery."""

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .multiregion_forecast import prepare
from .multiregion_inputs import encode_observation, tensor_batch
from .multiregion_menu import gap_pool, independent_draw
from .multiregion_operations import XY, evaluate
from .multiregion_policy import (
    RUNGS, Demand, command_menu, consider_preparation, feedback, lookup_key, rank,
)
from .multiregion_requests import keyed
from .redesign_bank_plan import input_key
from .redesign_metrics import layout_distances
from .transport_geometry import MEMBER_RANGE


def farthest_sites(request):
    """R6 geometry-only rule on the public bank, seeded by the complete required geometry."""
    selected = request.required.any(-1)
    positions = XY / (12, 6)
    distances = ((positions[:32, None] - positions[None, selected]) ** 2).sum(-1).min(-1)
    ids = []
    distances[selected[:32]] = -np.inf
    for _ in range(8):
        site = int(distances.argmax())
        ids.append(site)
        distances = np.minimum(distances, ((positions[:32] - positions[site]) ** 2).sum(-1))
        distances[site] = -np.inf
    return np.asarray(ids)


def state_rank(state):
    """Earlier observations win exact ties. Only actual eligible hits can be issued."""
    return state["hit"], -state["violation"], state["margin"]


def return_rule(states, threshold, *, raw=False, first=False):
    """Apply the return rule only to the actually paid prefix."""
    tag = "raw_" if raw else ""
    index = None
    for i, state in enumerate(states):
        if state[tag + "hit"]:
            if index is None or state[tag + "margin"] > states[index][tag + "margin"]:
                index = i
            if first or state[tag + "margin"] >= threshold:
                return index
    return index


def _retained_fields(observation):
    return dict(
        fields=observation.fields, valid=observation.valid, mass=observation.module_mass,
        environment_mass=observation.environment_mass, shares=observation.shares,
    )


class Trajectory:
    def __init__(self, request, policy, norm, seed, cap, threshold, ticket, restart, first_mode, detail):
        self.request, self.policy = request, policy
        self.demand = Demand(request, norm)
        self.seed, self.restart = seed, restart
        self.threshold, self.ticket, self.cap = threshold, ticket, cap
        self.first_mode, self.detail = first_mode, detail
        self.cache, self.reads, self.steps = [], [], []
        self.cursor = self.best = self.wide_count = 0
        self.rejected = []
        self.radius, self.rung = .03, 1
        self.attempted = self.completing = self.excursion = False
        self.initial_intent, self.stopped = None, None
        self.cost = {}
        self.observation_seconds = []
        self.alternatives = []
        self.neutral = farthest_sites(request) if policy.farthest else request.neutral

    @property
    def initial_move(self):
        return not self.steps

    @property
    def paid(self):
        return len(self.cache)

    @property
    def remaining(self):
        return self.cap - self.paid

    @property
    def current(self):
        return self.reads[self.cursor]

    def append(self, obs, corrected, history, step=None, completion=None):
        if self.request.member_ids and tuple(obs.member_ids) != self.request.member_ids:
            raise ValueError("Member order or identity changed in the service")
        if not self.paid and not np.array_equal(obs.members, self.request.start):
            raise ValueError("Source mismatch")
        distance = layout_distances(np.asarray(self.request.start), obs.members[None])[0]
        raw = evaluate(obs.fields, obs.valid)
        observed = self.demand.measure(raw, distance[0])
        scores = self.demand.measure(corrected, distance[0])
        if not np.isfinite(scores["merit"]):
            raise ValueError("A paid read lost mandatory support")
        state = dict(
            members=obs.members, raw=raw, corrected=corrected, distance=distance, history=history,
            raw_hit=observed["hit"], raw_margin=observed["margin"], raw_merit=observed["merit"],
            key=input_key(self.request.re, obs.members), read=self.paid + 1,
            parent=None if step is None else step["parent"], **scores,
        )
        if self.detail:
            state.update(_retained_fields(obs))
        elif step is not None and step.get("preparing", False):
            # Preserve the paid parent and incumbent for the offline matched local continuation.
            for index in {step["parent"], self.best}:
                self.cache[index].update(_retained_fields(self.reads[index]))
        self.cache.append(state)
        self.reads.append(obs)
        self.excursion |= distance[0] >= .03
        if state_rank(state) > state_rank(self.cache[self.best]):
            self.best = self.paid - 1
        if step is not None:
            self.wide_count += int(step["wide"])
            self.cursor = self.paid - 1 if self.policy.independent else feedback(self, step, state, completion)
            self.steps.append(step)
        if state["hit"] and state["margin"] >= self.threshold and (self.paid > 1 or self.first_mode is None):
            self.stopped = "interior"
        elif not self.remaining:
            self.stopped = "cap"

    def finish(self):
        index = return_rule(self.cache, self.threshold)
        if index is not None:
            issued = self.cache[index]
            if not self.request.verify(issued["members"], issued["corrected"], self.demand.norm):
                raise ValueError("Declaration failed geometry, resource or exact public interval checks")
        return dict(
            request_id=self.request.request_id, base_id=self.request.base_id, ticket=self.ticket,
            seed=self.seed, restart=self.restart, cap=self.cap, policy=asdict(self.policy), stop=self.stopped,
            states=self.cache, steps=self.steps, best=self.best, issued=index,
            confidence="abstention" if index is None else "interior" if self.cache[index]["margin"] >= self.threshold
            else "narrow", first=return_rule(self.cache, self.threshold, first=True),
            raw=return_rule(self.cache, self.threshold, raw=True), paid=self.paid,
            elapsed=sum(self.cost.values()), seconds=self.cost, last_menu=self.alternatives,
        )


def _record_menu(menu, ranked, prediction):
    """Keep each slot, including masked and rejected commands, with the signed predicted gain."""
    slots = menu["slots"]
    return dict(
        names=tuple(s.name for s in slots), modes=tuple(s.mode for s in slots),
        proposed=np.stack([s.move.proposed_motion for s in slots]), motion=menu["motion"],
        solves=np.asarray([s.solves for s in slots], np.int8),
        repairs=np.asarray([s.move.repairs for s in slots], np.int8),
        failure=tuple(s.move.failure for s in slots), duplicate=np.array([s.duplicate for s in slots]),
        geometry=tuple(s.geometry for s in slots), segment=np.array([s.move.segment_clear for s in slots]),
        tangent=np.array([s.move.tangent_clear for s in slots]), wide=menu["wide"],
        legal=menu["valid"], eligible=menu["eligible"], repeat=menu["repeat"], blocked=menu["blocked"],
        qualified=ranked["eligible"], cost=ranked["cost"], margin=ranked["margin"], hit=ranked["hit"],
        scale_advantage=prediction["scale_advantage"], preference=prediction["preference"],
        scale_menu=prediction["scale_menu"], scale_wide=prediction["scale_wide"], scale_valid=prediction["scale_valid"],
        advantage=ranked["advantage"], risk=prediction["risk"], missing=ranked["missing"],
        error=ranked["uncertainty"], local=ranked["local"], greedy=ranked["greedy"],
    )


def _execute(path, menu, forecast, ranked, plan):
    index = ranked["choice"]
    record = _record_menu(menu, ranked, forecast)
    if index is None:
        if path.completing and path.cursor != path.best:
            # A preparation which cannot be completed restores the paid incumbent and stops.
            record["rollback"] = path.best
            path.cursor = path.best
        path.alternatives.append(record)
        path.stopped = "no_credible_completion" if path.completing else (
            "no_predicted_improvement" if ranked["eligible"].any() else "exhausted"
        )
        return None
    slot = menu["slots"][index]
    move = slot.move
    maximum = np.array([slot.position_cap, slot.position_cap, slot.power_cap])
    near_limit = bool(((maximum > 0) & (np.abs(move.motion) >= .9 * maximum)).any())
    distance = menu["distance"][index]
    step = dict(
        parent=path.cursor, chosen=index, name=slot.name, mode=slot.mode, menu=record,
        geometry=slot.geometry, segment=move.segment_clear, tangent=move.tangent_clear,
        motion=move.motion, wide=slot.wide, near_limit=near_limit,
        radius=path.radius, wide_radius=RUNGS[path.rung], preparing=ranked["preparing"],
        completing=path.completing, predicted=forecast["values"][index], teacher=forecast["teacher_values"][index],
        predicted_merit=ranked["cost"][index] - ranked["missing"][index],
        teacher_merit=path.demand.measure(forecast["teacher_values"][index], distance)["merit"],
        predicted_damage=ranked["damage"][index], teacher_rows=forecast["teacher_rows"][index],
        physical_rows=forecast["physical_rows"][index], row_valid=forecast["row_valid"][index],
        neutral_ids=path.neutral, no_opportunity=plan["no_opportunity"], probabilities=plan["probabilities"],
        intent=plan["intent"], directions=plan["directions"], row_weight=plan["row_weight"],
        target=plan["target"], unallocated=plan["unallocated"], horizon_cost=plan["horizon_cost"],
        key=lookup_key(path.request, path.seed, path.restart, path.paid),
    )
    if path.detail:
        step.update(votes=plan["votes"], rhs=plan["rhs"], jacobian=plan["jacobian"], corrected=plan["corrected"])
    if ranked["preparing"]:
        step.update(preparation_gain=ranked["preparation_gain"], preparation_error=ranked["preparation_error"],
                    local_layout=menu["slots"][ranked["local"]].move.members)
    return move.members, step


def _histories(paths):
    histories = [p.cache[p.cursor]["history"] for p in paths]
    mode = paths[0].policy.history
    if mode in ("fresh", "stale"):
        return [None] * len(paths)
    if mode == "shuffled":
        # Shuffle only within a matched depth and last-action scale. Singletons
        # retain their history and are recorded as unchanged.
        groups = {}
        for i, path in enumerate(paths):
            if histories[i] is None:
                continue
            group = (path.cursor, path.steps[path.cursor - 1]["wide"])
            groups.setdefault(group, []).append(i)
        source = histories.copy()
        for group, indices in groups.items():
            order = sorted(indices, key=lambda i: keyed("history", paths[i].seed, paths[i].request.request_id, group))
            for i, j in zip(order, order[1:] + order[:1]):
                histories[i] = source[j]
                paths[i].cache[paths[i].cursor]["history_donor"] = paths[j].request.request_id
    return histories


def _key(path, obs):
    return input_key(path.request.re, obs.members)


@torch.inference_mode()
def corrected_levels(model, paths, observations):
    """Evaluate the current reading independently of the future target or remaining allowance."""
    encoded = [
        encode_observation(obs, path.request, model.normalization, model.seed, _key(path, obs))
        for path, obs in zip(paths, observations, strict=True)
    ]
    state = model.encode_state(tensor_batch(encoded, model.support.positions.device), paths[0].policy.intervention)
    if state.reduced_offset is not None:
        reduced = model.current(state).physical_operations
        return np.where(reduced.valid.cpu().numpy(),
                        reduced.values.cpu().numpy() * model.normalization["level"], np.nan)
    offset = state.offset.cpu().numpy() * model.normalization["field"]
    return [evaluate(obs.fields.astype(float) - error, obs.valid) for obs, error in zip(observations, offset)]


def _charge(paths, start, category):
    elapsed = perf_counter() - start
    for path in paths:
        path.cost[category] = path.cost.get(category, 0.) + elapsed / len(paths)
        if category in ("source_score", "observe_and_recover"):
            path.observation_seconds.append(sum(path.cost.values()))
    return perf_counter()


def _read(reader, paths, members):
    keys = [f"{p.ticket}.read{p.paid + 1}" for p in paths]
    observations = reader.read(keys, members, [p.request.re for p in paths],
                               [p.request.member_ids or None for p in paths])
    for obs, original in zip(observations, members, strict=True):
        if not np.array_equal(obs.members, original):
            raise ValueError("A scored layout changed before its paid observation")
    return observations


def _predict(model, paths, statistics):
    opts = paths[0].policy
    started = perf_counter()
    data = prepare(
        model, [p.current for p in paths], [p.request for p in paths], _histories(paths),
        [p.remaining for p in paths], [_key(p, p.current) for p in paths], intervention=opts.intervention,
        proposer_intervention=opts.proposer_intervention, allocation=opts.allocation, neutral=opts.neutral,
        bins=opts.bins, covariance=statistics.get("covariance"), neutral_ids=[p.neutral for p in paths],
        include_votes=paths[0].detail,
    )
    if opts.history == "stale":
        for p, plan in zip(paths, data.plans):
            if p.initial_intent is None:
                p.initial_intent = plan["intent"]
            else:
                plan["intent"] = p.initial_intent
                # Stale intended change, fresh response Jacobian and eligible row weights.
        intentions = torch.as_tensor(np.stack([p.initial_intent for p in paths]), device=data.device)
        weight = data.proposal.row_weight[..., None, None]
        votes = torch.einsum("bkhc,bhcnp->bkhnp", intentions, data.group_jacobian * weight).cpu().numpy()
        for p, plan, vote in zip(paths, data.plans, votes):
            vote = vote[:, :, :len(p.current.members)]
            plan["rhs"] = vote.sum(1).reshape(len(vote), -1)
            if p.detail:
                plan["votes"] = vote
    started = _charge(paths, started, "proposal")
    gaps = [None] * len(paths)
    if opts.widening == "relocation" and model.scale is not None:
        pools = [
            gap_pool(p.request, p.current.members, key=lookup_key(p.request, p.seed, p.restart, p.paid),
                     wide_radius=RUNGS[p.rung], segment_only=opts.segment_only) for p in paths
        ]
        gaps = data.rank_gaps(pools)
    menus = [command_menu(path, plan, gap) for path, plan, gap in zip(paths, data.plans, gaps, strict=True)]
    started = _charge(paths, started, "geometry_and_gap_selection")
    scores = data.score(
        *[[m[k] for m in menus] for k in ("motion", "valid", "wide", "distance")],
        scale_eligible=[m["eligible"] for m in menus],
    )
    ranks = [
        rank(p, plan, menu, score, statistics["occlusion_cost"])
        for p, plan, menu, score in zip(paths, data.plans, menus, scores, strict=True)
    ]
    if opts.preparation:
        prospective = data.preparation([r["local"] for r in ranks])
        for args in zip(paths, menus, ranks, prospective, strict=True):
            consider_preparation(*args)
    decisions = [_execute(*args) for args in zip(paths, menus, scores, ranks, data.plans, strict=True)]
    _charge(paths, started, "finite_score_and_choice")
    return data, decisions


def _independent(paths):
    start = perf_counter()
    commands = []
    for path in paths:
        key = lookup_key(path.request, path.seed, path.restart, path.paid)
        layout = independent_draw(path.request, key=key)
        if layout is None:
            path.stopped = "exhausted"
            commands.append(None)
        else:
            commands.append((layout, dict(
                parent=0, wide=True, key=key, motion=(layout - np.asarray(path.request.start)) / MEMBER_RANGE,
                name="independent_legal", geometry="relocation", rollback=None,
            )))
    _charge(paths, start, "independent_sample")
    return None, commands


@torch.inference_mode()
def run_batch(model, reader, requests, policy, statistics, *, cap, threshold, tickets,
              restart=0, first_mode=None, detail=False, branches=False):
    """Execute synchronous batches, observing only the one selected child of each active path."""
    started = perf_counter()
    if not requests or len(requests) != len(tickets) or cap < 1 or branches and cap != 9:
        raise ValueError("Provide one ticket per request and a legal paid observation budget")
    if branches and (first_mode is not None or policy.independent):
        raise ValueError("Branches preassign their own two distinct initial modes")
    paths = [
        Trajectory(req, policy, model.normalization, model.seed, 5 if branches else cap, threshold,
                   tag, restart, 0 if branches else first_mode, detail)
        for req, tag in zip(requests, tickets, strict=True)
    ]
    started = _charge(paths, started, "preprocess")
    observations = _read(reader, paths, [np.asarray(req.start) for req in requests])
    started = _charge(paths, started, "source_read")
    levels = corrected_levels(model, paths, observations)
    alternatives = []
    for path, obs, level in zip(paths, observations, levels, strict=True):
        path.append(obs, level, None)
        if branches:
            other = Trajectory(path.request, policy, model.normalization, model.seed, 5, threshold,
                               path.ticket + ".branch", restart + 1, 1, detail)
            other.append(obs, level, None)
            alternatives.append(other)
    _charge(paths, started, "source_score")
    paths.extend(alternatives)
    active = [p for p in paths if not p.stopped]
    while active:
        data, decisions = _independent(active) if policy.independent else _predict(model, active, statistics)
        lanes = [i for i, command in enumerate(decisions) if command is not None]
        if not lanes:
            break
        paid = [active[i] for i in lanes]
        started = perf_counter()
        observations = _read(reader, paid, [decisions[i][0] for i in lanes])
        started = _charge(paid, started, "child_read")
        levels = corrected_levels(model, paid, observations)
        indices, observed = [None] * len(active), [None] * len(active)
        for i, obs in zip(lanes, observations):
            indices[i] = decisions[i][1].get("chosen")
            observed[i] = obs
        histories, completions = [None] * len(active), [None] * len(active)
        if data is not None:
            histories = data.history_after(indices, observed)
            if policy.completion:
                completions = data.completion(indices, observed)
        for i, obs, level in zip(lanes, observations, levels):
            active[i].append(obs, level, histories[i], decisions[i][1], completions[i])
        _charge(paid, started, "observe_and_recover")
        active = [p for p in paid if not p.stopped]
    started = perf_counter()
    results = [p.finish() for p in paths]
    if model.support.positions.is_cuda:
        torch.cuda.synchronize(model.support.positions.device)
    _charge(paths, started, "return")
    for p, result in zip(paths, results):
        result["elapsed"] = sum(p.cost.values())
        if not branches:
            # Cumulative active-phase work through each observation, before issuance.
            result["observation_seconds"] = p.observation_seconds
    if branches:
        return [_combine(left, right, threshold) for left, right in zip(results[:len(requests)], results[len(requests):])]
    return results


def _combine(left, right, threshold):
    """One source, two preassigned branches and one archive. The second branch has no extra source charge."""
    offset = left["paid"] - 1
    for state, step in zip(right["states"][1:], right["steps"], strict=True):
        state["read"] += offset
        for item, key in ((state, "parent"), (step, "parent"), (step, "rollback")):
            if item.get(key):
                item[key] += offset
    states = left["states"] + right["states"][1:]
    # Both independent branches have already paid for all retained observations.
    chosen = return_rule(states, np.inf)
    seconds = {key: left["seconds"].get(key, 0) + right["seconds"].get(key, 0)
               for key in left["seconds"].keys() | right["seconds"].keys()}
    return dict(left, cap=9, paid=len(states), states=states, steps=left["steps"] + right["steps"],
                stop=(left["stop"], right["stop"]), issued=chosen, second_branch=offset + 1,
                first=return_rule(states, threshold, first=True), raw=return_rule(states, threshold, raw=True),
                best=max(range(len(states)), key=lambda i: state_rank(states[i])),
                confidence="abstention" if chosen is None else "interior" if states[chosen]["margin"] >= threshold
                else "narrow", elapsed=sum(seconds.values()), seconds=seconds)
