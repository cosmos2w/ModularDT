"""Construct and score bounded, legal Thermal redesign menus at a fresh read."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.response_solver import OperationBands, primary_motion

from .redesign_service_returns import inward_margin, layout_distance
from .response_bank import OPERATION_MATRIX
from .response_model import predict_change
from .response_motion import _region, persistent_mode
from .response_motion_terms import compile_response_terms, number_records
from .rollout_service import _predicted_pass
from .rollout_service_pool import Candidate, _duplicate, expanded_pool
from .transport_geometry import MEMBER_RANGE

MAX_MENU = 24


def _array(tensor):
    return tensor.detach().cpu().numpy()


def _operations(rows, fields):
    finite = np.isfinite(fields)
    values = np.einsum("oqf,...qf->...o", rows, np.where(finite, fields, 0.0))
    available = ~np.any((rows != 0) & ~finite[..., None, :, :], axis=(-2, -1))
    return np.where(available, values, np.nan)


def _scalar(value):
    return float(value) if np.isfinite(value) else None


@dataclass
class StateForecast:
    geometry: object
    observation: object
    terms: object
    sites: np.ndarray
    model: object = None
    features: object = None
    field_scales: np.ndarray | None = None
    offset_field: np.ndarray | None = None
    parent_coefficients: np.ndarray | None = None
    inference_seconds: float = 0.0

    @property
    def members(self):
        return self.observation.members

    @property
    def corrected_values(self):
        return self.terms.values - _operations(self.terms.rows, self.offset_field)

    def linear(self, corrected):
        if self.model is None:
            return self.parent_coefficients[0]
        coefficients = self.features.linear
        if corrected:
            coefficients = coefficients - self.features.change_linear
        return _array(coefficients[0]) * self.field_scales[None, :, None, None]

    def motion_tensor(self, motions):
        slots = self.features.linear.shape[-2]
        padded = np.zeros((1, len(motions), slots, 3), np.float32)
        padded[0, :, : len(self.members)] = motions
        return torch.as_tensor(padded, device=self.features.linear.device)

    @torch.inference_mode()
    def changes(self, motions):
        started = perf_counter()
        if self.model is None:
            raw = predict_change(self.parent_coefficients, motions)
            discrepancy = np.zeros_like(raw)
        else:
            outputs = self.model.predict(self.features, self.motion_tensor(motions))
            raw = _array(outputs["field_change"][0]) * self.field_scales
            discrepancy = _array(outputs["change_bias"][0]) * self.field_scales
        self.inference_seconds += perf_counter() - started
        return raw, discrepancy


@torch.inference_mode()
def prepare_forecast(model, parent, geometry, observation, *, site_mode="plus_eight", intervention="aligned"):
    """Encode only the current observation, selecting sites without target values."""
    from .redesign_bank import proposal_site_mask

    started = perf_counter()
    terms = compile_response_terms(parent.observations, geometry.request, observation.fields, observation.valid)
    required = np.flatnonzero(terms.rows.any(axis=(0, 2)))
    sites = proposal_site_mask(required, observation.positions, mode=site_mode)
    state = StateForecast(
        geometry, observation, terms, sites, model, offset_field=np.zeros_like(observation.fields, dtype=float),
    )
    if model is not None:
        from .redesign_train_inputs import encode_redesign_observation
        from .response_inputs import stack_batch

        encoded = encode_redesign_observation(
            observation, geometry.request.re, geometry.free, model.normalization, context=sites, capacity=12,
        )
        device = next(model.parameters()).device
        state.features = model.encode_state(stack_batch([encoded], device), intervention=intervention)
        scales = model.field_scales
        state.field_scales = _array(scales) if isinstance(scales, torch.Tensor) else np.asarray(scales)
        state.offset_field = _array(state.features.level_bias[0]) * state.field_scales
    state.inference_seconds = perf_counter() - started
    return state


def _distances(layouts, source):
    return np.asarray([layout_distance(layout, source)["position_rms"] for layout in layouts])


def _worst(values, bands):
    return np.max(bands.violation(values), axis=-1)


def _corrected_enabled(state, forecast):
    return forecast == "corrected" or (forecast == "model" and state.model is not None and state.model.has_offset)


def _goal_cost(values, distances, bands, floor):
    cost = _worst(values, bands)
    if floor:
        cost = np.maximum(cost, np.maximum(0.0, floor - distances) / floor)
    return cost


@torch.inference_mode()
def _successor_cost(state, motions, raw_field, bias_field, distances, remaining, corrected):
    model = state.model
    if model is None or not model.has_successor:
        raise ValueError("Successor scoring requires a trained successor head")
    operation_scales = model.operation_scales
    scales = _array(operation_scales) if isinstance(operation_scales, torch.Tensor) else np.asarray(operation_scales)
    fields = state.observation.fields - state.offset_field if corrected else state.observation.fields
    operation_now = _operations(OPERATION_MATRIX, fields) / scales
    changes = _operations(OPERATION_MATRIX, raw_field - bias_field if corrected else raw_field) / scales
    operation_end = operation_now + changes
    bounds = np.broadcast_to(np.array([-np.inf, np.inf]), (1, 1, len(scales), 2)).copy()
    valid = np.zeros(len(scales), bool)
    for index, required in enumerate(state.terms.rows):
        direct = np.flatnonzero((OPERATION_MATRIX == required).all(axis=(1, 2)))
        reverse = np.flatnonzero((OPERATION_MATRIX == -required).all(axis=(1, 2)))
        if len(direct) + len(reverse) != 1:
            raise ValueError("This request is outside the trained successor operation catalogue")
        key = int(np.r_[direct, reverse][0])
        lo, hi = state.terms.exact.lower[index], state.terms.exact.upper[index]
        lo, hi = (lo, hi) if len(direct) else (-hi, -lo)
        bounds[0, 0, key] = np.maximum(bounds[0, 0, key, 0], lo / scales[key]), np.minimum(
            bounds[0, 0, key, 1], hi / scales[key]
        )
        valid[key] = True
    eligibility = np.broadcast_to(valid, (1, len(motions), 1, len(scales))).copy()
    device = state.features.linear.device
    as_float = lambda values: torch.as_tensor(values, dtype=torch.float32, device=device)
    power = state.members[:, 2].mean()
    result = model.successor_cost(
        state.features, as_float(np.where(valid, operation_now, 0.0)[None]),
        as_float(np.where(valid, operation_end, 0.0)[None]), as_float(bounds),
        torch.as_tensor(eligibility, device=device), state.motion_tensor(motions), as_float(distances[None]),
        as_float([[power - 1.0, 1.5 - power]]), as_float([remaining]),
    )
    return _array(result[0, :, 0])


def _prediction_arrays(state, motions, parent, raw_field, bias_field):
    raw_change = _operations(state.terms.rows, raw_field)
    bias_change = _operations(state.terms.rows, bias_field)
    corrected_change = raw_change - bias_change
    return {
        "teacher_change": raw_change,
        "change_bias": bias_change,
        "corrected_change": corrected_change,
        "teacher_values": state.terms.values + raw_change,
        "corrected_values": state.corrected_values + corrected_change,
        "parent_values": state.terms.values + _operations(state.terms.rows, predict_change(parent, motions)),
    }


def _forecast_rows(state, arrays, distances):
    terms = state.terms
    request_terms = state.geometry.request.terms
    passes = {key: _predicted_pass(arrays[key], request_terms) for key in ("teacher_values", "corrected_values", "parent_values")}
    margins = {key: inward_margin(arrays[key], terms.exact) for key in passes}
    return [
        {
            **{key: number_records(values[index]) for key, values in arrays.items()},
            "raw_honf_pass": bool(passes["teacher_values"][index]),
            "corrected_honf_pass": bool(passes["corrected_values"][index]),
            "parent_honf_pass": bool(passes["parent_values"][index]),
            "raw_margin": _scalar(margins["teacher_values"][index]),
            "corrected_margin": _scalar(margins["corrected_values"][index]),
            "position_rms_from_source": float(distance),
        }
        for index, distance in enumerate(distances)
    ]


def _parent(state, parent):
    if state.parent_coefficients is None:
        started = perf_counter()
        state.parent_coefficients = parent.predict(state.observation, state.geometry.request.re, state.geometry.free)
        state.inference_seconds += perf_counter() - started
    return state.parent_coefficients


def score_menu(
    model, parent, geometry, observation, motions, *, site_mode="plus_eight", intervention="aligned",
    forecast="model", scorer="response", distance_floor=0.0, source=None, remaining_reads=1, seed=0, include_fields=False,
):
    """Score a fixed legal menu without a teacher read or any post-action inputs."""
    state = prepare_forecast(model, parent, geometry, observation, site_mode=site_mode, intervention=intervention)
    motions = np.asarray(motions, dtype=float)
    if motions.ndim != 3 or motions.shape[1:] != geometry.free.shape or not np.isfinite(motions).all():
        raise ValueError("Provide a finite accepted motion for each member record")
    if np.any(motions[:, ~geometry.free]):
        raise ValueError("A recorded accepted motion changed a fixed coordinate")
    layouts = state.members + motions * MEMBER_RANGE
    if any(geometry.check(layout)[1] for layout in layouts):
        raise ValueError("The fixed comparison menu contains an illegal geometry")
    parent_coefficients = _parent(state, parent)
    field_outputs = state.changes(motions)
    result = _rank(
        state, parent_coefficients, motions, source=state.members if source is None else source,
        scorer=scorer, forecast=forecast, distance_floor=distance_floor, remaining_reads=remaining_reads, seed=seed,
        field_outputs=field_outputs,
    )
    if include_fields:
        raw, discrepancy = field_outputs
        result.update(
            teacher_field_change=number_records(raw), change_bias_field=number_records(discrepancy),
            corrected_field_change=number_records(raw - discrepancy), level_bias_field=number_records(state.offset_field),
            valid=state.observation.valid.tolist(),
        )
    return result


def _rank(
    state, parent, motions, *, source, scorer, forecast, distance_floor, remaining_reads, seed,
    planning_margin=0.0, field_outputs=None,
):
    if not len(motions):
        return {"ranked_indices": [], "candidates": []}
    raw_field, bias_field = state.changes(motions) if field_outputs is None else field_outputs
    arrays = _prediction_arrays(state, motions, parent, raw_field, bias_field)
    distances = _distances(state.members + motions * MEMBER_RANGE, source)
    rows = _forecast_rows(state, arrays, distances)
    corrected = _corrected_enabled(state, forecast)
    key = "parent_values" if scorer == "parent" else "corrected_values" if corrected else "teacher_values"
    values = arrays[key]
    effort = np.sum(np.square(motions), axis=(1, 2))
    passes = _predicted_pass(values, state.geometry.request.terms)
    if distance_floor:
        passes &= distances > distance_floor
    cost = _goal_cost(values, distances, state.terms.exact, distance_floor)
    if scorer == "parent":
        cost = np.linalg.norm(state.terms.exact.violation(values), axis=-1)
        if distance_floor:
            cost = np.maximum(cost, np.maximum(0.0, distance_floor - distances) / distance_floor)
    margin = inward_margin(values, state.terms.exact)
    if planning_margin:
        cost = np.maximum(cost, np.maximum(0.0, planning_margin - margin))
    eligibility = np.isfinite(cost)
    if scorer == "successor":
        started = perf_counter()
        cost = _successor_cost(state, motions, raw_field, bias_field, distances, remaining_reads, corrected)
        state.inference_seconds += perf_counter() - started
        eligibility &= np.isfinite(cost)
    elif scorer == "random":
        cost = np.random.default_rng(seed).random(len(motions))
        passes = np.zeros(len(motions), bool)
    elif scorer == "largest":
        cost = -effort
        passes = np.zeros(len(motions), bool)
    if planning_margin:
        order = np.lexsort((np.arange(len(motions)), effort, -margin, cost, ~passes))
    else:
        order = np.lexsort((np.arange(len(motions)), effort, cost, ~passes))
    for index, row in enumerate(rows):
        row.update(score=_scalar(-cost[index]), distance_eligible=not distance_floor or distances[index] > distance_floor,
                   selected_scorer_pass=bool(passes[index]), scored=bool(eligibility[index]))
    return {"ranked_indices": [int(index) for index in order if eligibility[index]], "candidates": rows}


def _limited(vector, radius):
    size = np.max(np.abs(vector), initial=0.0)
    return vector * min(1.0, radius / size) if size else vector


def _unit(vector):
    size = np.max(np.abs(vector), initial=0.0)
    return vector / size if size else vector


def _projected_direction(direction, linear, geometry, members, scales):
    matrix = linear[:, geometry.free] / scales[:, None]
    power = members[:, 2].sum()
    if min(power - geometry.request.budget[0], geometry.request.budget[1] - power) <= 1e-9:
        power_row = np.broadcast_to((0.0, 0.0, 1.0), geometry.free.shape)[geometry.free]
        matrix = np.vstack((matrix, power_row))
    values = direction[geometry.free]
    projected = np.zeros_like(direction)
    if len(values):
        projected[geometry.free] = values - np.linalg.pinv(matrix, rcond=1e-8) @ (matrix @ values)
    return projected


def _planning_bands(terms, values, margin):
    lower = terms.planning.lower.copy()
    upper = terms.planning.upper.copy()
    if margin:
        inset = np.minimum(0.5 * (upper - lower), margin * terms.exact.scales)
        lower += inset
        upper -= inset
    return OperationBands(values, lower, upper, terms.exact.scales)


class _Menu:
    def __init__(self, state):
        self.state = state
        self.candidates = []
        self.counts = {"slots": 0, "proposed": 0, "repaired": 0, "duplicate": 0,
                       "infeasible": 0, "scored": 0, "repair_solves": 0}
        self.solves = []
        self.shortfalls = []
        self.field_outputs = None

    def move(self, motion, radius):
        self.counts["proposed"] += 1
        state = self.state
        change = np.where(state.geometry.free, _limited(motion, radius), 0.0)
        move = state.geometry.move(state.members, state.members + change * MEMBER_RANGE, step_fraction=radius)
        self.counts["repair_solves"] += move.solves
        self.counts["repaired"] += int(bool(move.correction_rms and move.correction_rms > 1e-10))
        self.counts["infeasible"] += int(move.members is None)
        return move

    def add(self, slot, radius, vectors, *, source="deterministic"):
        self.counts["slots"] += 1
        reasons = []
        for vector in vectors:
            move = self.move(vector, radius)
            duplicate = _duplicate(move.members, self.candidates)
            if move.members is not None and duplicate is None:
                self.candidates.append(Candidate(slot, radius, move, source))
                return
            self.counts["duplicate"] += int(duplicate is not None)
            reasons.append(move.failure if duplicate is None else "duplicate_of_" + duplicate)
        self.shortfalls.append({"slot": slot, "attempts": reasons})

    def add_diversity(self, slot, radius, projected, isotropic, variant):
        self.counts["slots"] += 1
        moves = [self.move(radius * _unit(vector), radius) for vector in (projected, isotropic)]
        sizes = [0.0 if move.members is None else np.sqrt(np.mean((move.accepted_increment / MEMBER_RANGE)**2))
                 for move in moves]
        matched_size = min(sizes)
        index = 0 if variant == "projected" else 1
        if not matched_size:
            self.shortfalls.append({"slot": slot, "attempts": ["no_nonzero_matched_comparison"]})
            return
        vector = moves[index].accepted_increment / MEMBER_RANGE
        move = self.move(vector * (matched_size / sizes[index]), radius)
        duplicate = _duplicate(move.members, self.candidates)
        if move.members is None or duplicate is not None:
            self.counts["duplicate"] += int(duplicate is not None)
            self.shortfalls.append({"slot": slot, "attempts": [move.failure or "duplicate_of_" + duplicate]})
            return
        self.candidates.append(Candidate(slot, radius, move, variant))


def _coordinated(geometry, members, mode, linear, residual, radius):
    by_id = sorted(range(len(members)), key=lambda index: str(geometry.member_ids[index]))
    gradient = np.sum(linear * residual[:, None, None], axis=0)
    order = sorted(by_id, key=lambda index: gradient[index, 2])
    movable = [index for index in order if geometry.free[index, 2]]
    exchange = np.zeros_like(members)
    if len(movable) > 1:
        exchange[movable[0], 2] = -radius
        exchange[movable[-1], 2] = radius
    translation = np.zeros_like(members)
    translation[:, :2] = radius * _unit(mode[:, :2].mean(axis=0))
    return exchange, -0.65 * exchange, translation, -translation


def _large_moves(members, radius):
    spans = (members[:, :2] - np.median(members[:, :2], axis=0)) / MEMBER_RANGE[:2]
    group_x, group_y = np.sign(spans.T)
    spread = np.zeros_like(members)
    spread[:, :2] = spans
    groups = []
    for group, axis in ((group_x, 1), (group_y, 0)):
        motion = np.zeros_like(members)
        motion[:, axis] = group
        groups.append(motion)
    return [radius * _unit(vector) for vector in (spread, -spread, *groups)]


def build_menu(state, parent, *, source, radius, mode_seed, depth, supplier="response", forecast="model",
               planning_margin=0.0, distance_floor=0.0, diversity="projected"):
    """Produce at most 24 unique motions with held geometry and fixed construction limits."""
    geometry, members, terms = state.geometry, state.members, state.terms
    menu = _Menu(state)
    mode = persistent_mode(geometry.member_ids, geometry.free, mode_seed)
    parent_coeff = _parent(state, parent)
    if supplier == "parent_historical":
        _, candidates, solves = expanded_pool(geometry, state.observation, parent.observations, parent_coeff, radius, mode)
        menu.candidates.extend(candidate for candidate in candidates if candidate.eligible)
        menu.counts.update(
            slots=len(candidates), proposed=sum(candidate.move is not None for candidate in candidates),
            repaired=sum(bool(candidate.move and candidate.move.correction_rms) for candidate in candidates),
            duplicate=sum(candidate.duplicate_of is not None for candidate in candidates),
            infeasible=sum(candidate.members is None for candidate in candidates),
            repair_solves=sum(candidate.move.solves for candidate in candidates if candidate.move),
        )
        menu.solves.extend(solves.values())
        menu.shortfalls.extend(candidate.to_record() for candidate in candidates if not candidate.eligible)
        return menu
    corrected = _corrected_enabled(state, forecast) and supplier == "response"
    use_response = supplier == "response" and state.model is not None
    linear_field = state.linear(corrected) if use_response else parent_coeff[0]
    linear = terms.response_rows(linear_field[..., :len(members), :], geometry.free)
    values = state.corrected_values if corrected else terms.values
    bands = _planning_bands(terms, values, planning_margin)
    region = _region(geometry, members, radius)
    goal_fit = primary_motion(region, linear, bands)
    menu.solves.append(goal_fit.audit)
    goal = np.zeros_like(members) if goal_fit.motion is None else goal_fit.motion
    wide = min(0.12 if distance_floor else 0.09, max(0.045, 2 * radius))
    residual = (np.clip(values, bands.lower, bands.upper) - values) / np.square(bands.scales)
    large_moves = _large_moves(members, wide)
    menu.add("hold", 0.0, (np.zeros_like(members),))
    for index, factor in enumerate((0.35, 0.55, 0.75, 1.0, 1.3, 1.65, 2.0)):
        cap = min(wide, radius * max(1.0, factor))
        jitter = 0.05 * radius * persistent_mode(geometry.member_ids, geometry.free, mode_seed + index + 1)
        preferred = factor * goal
        menu.add(f"goal_{index+1}", cap, (preferred, preferred + jitter, preferred - jitter, -preferred))
    for index, vector in enumerate(_coordinated(geometry, members, mode, linear, residual, radius)):
        menu.add(f"coordinated_{index+1}", radius, (vector, vector + 0.35 * goal, -vector, 0.55 * vector))
    for index, vector in enumerate(large_moves):
        menu.add(f"large_{index+1}", wide, (vector, vector + goal, 0.75 * vector, vector - goal))
    for index, factor in enumerate((0.65, -0.65, 1.0, -1.0)):
        vector = mode if index < 2 else mode + 0.3 * persistent_mode(
            geometry.member_ids, geometry.free, mode_seed + depth + 17
        )
        projected = _projected_direction(vector, linear, geometry, members, bands.scales)
        menu.add_diversity(f"diversity_{index+1}", wide * abs(factor), np.sign(factor) * projected,
                           np.sign(factor) * vector, diversity)

    first_count = len(menu.candidates)
    first_motion = np.stack([candidate.move.accepted_increment for candidate in menu.candidates]) / MEMBER_RANGE
    finite_fields = state.changes(first_motion) if use_response else None
    wide_region = _region(geometry, members, wide)
    shifted = bands
    if use_response:
        field_change, discrepancy = finite_fields
        field_change = field_change - discrepancy if corrected else field_change
        predicted_change = _operations(terms.rows, field_change)
        layouts = np.stack([candidate.members for candidate in menu.candidates])
        distances = _distances(layouts, source) if distance_floor else 0.0
        best = int(np.argmin(_goal_cost(values + predicted_change, distances, bands, distance_floor)))
        curvature = predicted_change[best] - np.einsum("oma,ma->o", linear, first_motion[best])
        shifted = OperationBands(values + curvature, bands.lower, bands.upper, bands.scales)
    wide_fit = primary_motion(wide_region, linear, shifted)
    menu.solves.append(wide_fit.audit)
    refined = wide_fit.motion if wide_fit.motion is not None else goal
    for index, factor in enumerate((1.0, 1.25, 0.85, 1.6)):
        alternative = factor * refined
        vector = large_moves[index]
        menu.add(f"refined_{index+1}", wide, (alternative, alternative + 0.35 * vector, 0.67 * vector, vector),
                 source="finite_response" if use_response else "parent_scaled")
    if len(menu.candidates) > MAX_MENU:
        raise AssertionError("The Thermal redesign menu exceeded the matched legal slots")
    if finite_fields is not None:
        rest = menu.candidates[first_count:]
        if rest:
            increments = np.stack([candidate.move.accepted_increment for candidate in rest]) / MEMBER_RANGE
            extra_fields = state.changes(increments)
            menu.field_outputs = tuple(np.concatenate((left, right), axis=0)
                                       for left, right in zip(finite_fields, extra_fields, strict=True))
        else:
            menu.field_outputs = finite_fields
    return menu


def decide(state, parent, config, *, source, radius, mode_seed, depth, remaining_reads, continue_from_hold=False):
    started = perf_counter()
    before_inference = state.inference_seconds
    menu = build_menu(
        state, parent, source=source, radius=radius, mode_seed=mode_seed, depth=depth,
        supplier=config.supplier, forecast=config.forecast, planning_margin=config.planning_margin,
        distance_floor=config.distance_floor, diversity=config.diversity,
    )
    motions = np.stack([item.move.accepted_increment for item in menu.candidates]) / MEMBER_RANGE
    scored = _rank(
        state, _parent(state, parent), motions, source=source, scorer=config.scorer, forecast=config.forecast,
        distance_floor=config.distance_floor, remaining_reads=remaining_reads, seed=[mode_seed, depth],
        planning_margin=config.planning_margin, field_outputs=menu.field_outputs,
    )
    order = scored["ranked_indices"]
    index = order[0] if order else None
    held_best = index is not None and menu.candidates[index].move.zero
    if held_best and continue_from_hold:
        index = next((other for other in order if not menu.candidates[other].move.zero), index)
    forecasts = scored["candidates"]
    chosen = None if index is None else menu.candidates[index]
    menu.counts["scored"] = len(order)
    records = [dict(candidate.to_record(), **prediction) for candidate, prediction in zip(menu.candidates, forecasts, strict=True)]
    return chosen, {
        "status": "failed" if chosen is None else "hold" if chosen.move.zero else "move",
        "retained_hold_before_continuation": bool(held_best and chosen is not None and not chosen.move.zero),
        "radius": radius, "supplier": config.supplier, "scorer": config.scorer, "forecast": config.forecast,
        "selected": chosen.slot if chosen else None,
        "accepted_prediction": forecasts[index] if chosen else None,
        "geometry": chosen.move.to_record() if chosen else None,
        "candidates": records, "counts": menu.counts, "shortfalls": menu.shortfalls, "linear_solves": menu.solves,
        "decision_seconds": perf_counter() - started,
        "inference_seconds": state.inference_seconds - before_inference,
    }
