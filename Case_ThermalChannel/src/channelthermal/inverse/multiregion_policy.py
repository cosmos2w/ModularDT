"""Finite local and relocation policies using only paid observations and forecast actions."""

from dataclasses import dataclass

import numpy as np

from .multiregion_inputs import encode_request
from .multiregion_menu import build_menu
from .multiregion_requests import keyed
from .redesign_metrics import layout_distances

NOISE = 1e-6
RUNGS = (.12, .16, .20)


@dataclass(frozen=True)
class Policy:
    widening: str = "local"
    gate: bool = False
    contract: bool = True
    completion: bool = False
    preparation: bool = False
    segment_only: bool = False
    independent: bool = False
    allocation: str = "learned"
    neutral: str = "normal"
    history: str = "normal"
    bins: int = 8
    intervention: str = "normal"
    proposer_intervention: str | None = None
    farthest: bool = False


def operating_policy(configuration):
    if configuration == "Safe_Relocation_Mass":
        return Policy(widening="relocation", gate=True, completion=True, preparation=True)
    if configuration == "Scale_Select_Mass":
        return Policy(widening="relocation", gate=True)
    if configuration == "Finite_Relocation_Mass":
        return Policy(widening="relocation")
    return Policy()


class Demand:
    def __init__(self, request, norm):
        self.request = request
        self.terms = [b.index for b in request.terms]
        self.norm = np.asarray(norm["level"])
        self.scale = self.norm[self.terms]
        self.change = np.asarray(norm["fixed_change" if request.fixed_total else "change"])[self.terms]
        self.guard = np.array([b.guard for b in request.terms])
        self.lower = np.array([b.lo for b in request.terms])
        self.upper = np.array([b.hi for b in request.terms])
        self.inset = encode_request(request, norm)["inset"][self.terms]

    def measure(self, values, distance):
        valid, margin = self.request.score(values, self.norm, distance)
        active = values[..., self.terms]
        inward = np.minimum(active - self.lower, self.upper - active) / self.scale
        damage = np.maximum(-inward, 0)
        planning = np.maximum(0, (self.inset - inward).max(-1))
        shortfall = np.maximum(0, -margin)
        if self.request.floor:
            separation = np.maximum(0, 1 - np.asarray(distance) / self.request.floor)
            planning = np.maximum(planning, separation)
            shortfall = np.maximum(shortfall, separation)
        return dict(hit=valid, margin=margin, violation=shortfall, damage=damage, merit=planning)


def lookup_key(request, seed, restart, read):
    return keyed("menu", request.base_id, request.request_id, seed, restart, read)


def command_menu(path, plan, gaps):
    """Create identical slot budgets and evaluate exact post-repair displacement."""
    request = path.demand.request
    base, policy = path.current.members, path.policy
    key = lookup_key(request, path.seed, path.restart, path.paid)
    current = path.cache[path.cursor]
    slots = build_menu(
        request, base, plan["jacobian"], plan["target"], key=key, radius=path.radius,
        wide_radius=RUNGS[path.rung], widening=policy.widening, directions=plan["directions"],
        curvature=plan["curvature"], rhs=plan["rhs"], gaps=gaps, segment_only=policy.segment_only,
        preferred_mode=path.first_mode if path.initial_move else None,
    )
    if len(slots) != 24 or not slots[0].eligible:
        raise ValueError("Invalid service menu or missing hold")
    valid = np.array([s.eligible for s in slots])
    motions = np.stack([s.move.motion if ok else np.zeros_like(base) for s, ok in zip(slots, valid)])
    wide = np.array([s.wide for s in slots])
    layouts = np.stack([s.move.members if ok else base for s, ok in zip(slots, valid)])
    displacement = layout_distances(np.asarray(request.start), layouts)
    # A recent rejection blocks only commands with the same orientation.
    blocked = np.zeros(len(slots), bool)
    for until, direction in path.rejected:
        if path.paid <= until:
            along = np.einsum("knc,nc->k", motions, direction)
            blocked |= along > .95 * np.linalg.norm(motions, axis=(1, 2)) * np.linalg.norm(direction)
    repeat = np.zeros(len(slots), bool)
    for i, state in enumerate(path.cache):
        if i == path.cursor:
            continue
        # Always exclude an exact repeat, including a previously rejected sibling.
        repeat |= np.equal(layouts, state["members"]).all((1, 2))
        if path.excursion and not path.completing:
            repeat |= layout_distances(state["members"], layouts)[:, 2] <= .01
    allowed = valid & ~blocked & ~repeat
    allowed[0] = False
    if (policy.gate or policy.completion) and path.wide_count >= (2 if path.paid < 5 else 3):
        allowed &= ~wide
    if path.initial_move and path.first_mode is not None:
        # The two branches are assigned before the first child is observed.
        allowed &= np.array([s.mode == path.first_mode for s in slots])
    return dict(slots=slots, motion=motions, valid=valid, wide=wide, distance=displacement[:, 0],
                eligible=allowed, blocked=blocked, repeat=repeat, current=current)


def _best(allowed, value, hit, margin):
    ids = np.flatnonzero(allowed & np.isfinite(value))
    if not ids.size:
        return None
    winner = np.lexsort((ids, -margin[ids], ~hit[ids], value[ids]))[0]
    return int(ids[winner])


def rank(path, plan, menu, prediction, occlusion):
    """Rank predicted repaired actions. Hold is the reference for absolute progress."""
    demand, current, policy = path.demand, menu["current"], path.policy
    measured = demand.measure(prediction["values"], menu["distance"])
    missing = np.zeros(len(menu["valid"]))
    weights = plan["row_weight"]
    if weights is not None:
        sites = path.neutral
        mask = ~prediction["row_valid"][:, sites]
        missing = (mask * weights[sites] * occlusion[sites]).sum((1, 2))
    cost = measured["merit"] + missing
    good, wide = menu["eligible"].copy(), menu["wide"]
    eligible = np.isfinite(cost) & good
    uncertainty = prediction["error"][:, demand.terms].max(-1)
    guard = np.maximum(0, measured["damage"] - current["damage"])[:, demand.guard]
    penalty = guard.max(-1, initial=0.) + prediction["risk"] * .1
    winner = lambda choices: _best(eligible & choices, cost, measured["hit"], measured["margin"])
    local = winner(~wide)
    local_cost = min(cost[local], current["merit"]) if local is not None else current["merit"]
    advantage = local_cost - cost - uncertainty - penalty
    scale = prediction["scale_valid"] and prediction["scale_advantage"] > NOISE and (
        np.argmax(prediction["preference"]) == 2
    )
    if policy.gate:
        eligible &= ~wide | (scale & (advantage > NOISE))
    if path.completing:
        incumbent = path.cache[path.best]
        incumbent_margin = incumbent["margin"] if incumbent["hit"] else -np.inf
        improves = cost < incumbent["merit"] - NOISE
        improves_margin = measured["hit"] & (measured["margin"] > incumbent_margin + NOISE)
        eligible &= improves | improves_margin
    greedy = winner(np.ones_like(eligible))
    choice = greedy
    if choice is not None and not path.completing:
        if not (cost[choice] < current["merit"] - NOISE
                or measured["hit"][choice] and measured["margin"][choice] > current["margin"] + NOISE
                or path.initial_move and path.first_mode is not None):
            choice = None
    return dict(
        choice=choice, greedy=greedy, local=local, preparing=False, eligible=eligible,
        cost=cost, damage=measured["damage"], hit=measured["hit"], margin=measured["margin"],
        uncertainty=uncertainty, penalty=penalty, missing=missing, advantage=advantage,
    )


def consider_preparation(path, menu, ranked, prospective):
    if not (path.policy.preparation and prospective["available"] and not path.attempted
            and path.remaining >= 2 and not menu["current"]["hit"]):
        return
    damage = ranked["damage"] - menu["current"]["damage"]
    allowed = (damage * path.demand.scale <= .5 * path.demand.change).all(-1)
    gain = prospective["gain"] - prospective["error"] - ranked["penalty"]
    allowed &= menu["eligible"] & np.isfinite(gain) & (gain > NOISE)
    local = ranked["local"]
    if local is None:
        return
    allowed[local] = False
    greedy = ranked["choice"]
    reference = max(0., gain[greedy]) if greedy is not None else 0.
    allowed &= (gain > reference + NOISE) & (ranked["cost"] >= menu["current"]["merit"] - NOISE)
    if allowed.any():
        choice = int(np.where(allowed, gain, -np.inf).argmax())
        ranked.update(choice=choice, preparing=True, preparation_gain=prospective["gain"][choice],
                      preparation_error=prospective["error"][choice])


def feedback(path, step, state, completion):
    """Update trust and return the next cached read index after a charged observation."""
    current = path.cache[step["parent"]]
    before = current["merit"]
    observed = before - state["merit"]
    predicted = before - step["predicted_merit"]
    raw = current["raw_merit"] - state["raw_merit"]
    raw_predicted = current["raw_merit"] - step["teacher_merit"]
    preparing = step["preparing"]
    rho = observed / predicted if predicted > NOISE and not preparing else None
    teacher_ratio = raw / raw_predicted if raw_predicted > NOISE and not preparing else None
    damage = state["damage"] - current["damage"]
    loss = (state["damage"] > 0) & (current["damage"] == 0) & path.demand.guard
    poor = observed < -NOISE or loss.any() or (rho is not None and rho < .25)
    step.update(observed_gain=observed, rho=rho, prediction_residual=observed - predicted,
                teacher_ratio=teacher_ratio, teacher_residual=raw - raw_predicted, damage=damage,
                guard_loss=bool(loss.any()), completion=completion, rollback=None)
    action = int(np.argmax(completion)) if completion is not None and path.policy.completion else 0
    if preparing:
        path.attempted = True
    path.completing = preparing and action != 2 and not state["hit"]
    contract = poor and not preparing or action == 1
    if path.policy.contract:
        if contract:
            if step["wide"]:
                path.rung = max(0, path.rung - 1)
            else:
                path.radius = max(.015, path.radius / 2)
            path.rejected.append((path.paid + 1, step["motion"]))
        elif rho is not None and rho > .75 and observed > NOISE and step["near_limit"]:
            if step["wide"]:
                path.rung = min(2, path.rung + 1)
            else:
                path.radius = min(.06, 2 * path.radius)
    if not state["hit"] and not path.completing and (
        poor and path.policy.contract or action == 2
        or step["completing"] and state["merit"] > path.cache[path.best]["merit"] + NOISE
    ):
        if path.best != path.paid - 1:
            step["rollback"] = path.best
            return path.best
    return path.paid - 1
