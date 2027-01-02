"""Matched owner visits and objectives for the calibrated field editor."""

from pathlib import Path
import json

import numpy as np
import torch
from torch.nn import functional as F

from .competitive_motion import (competitive_imitation, competitive_targets, field_gain, motion_error,
                                 weighted_imitation)
from .field_examples import BAND
from .relocation_context import group_index

TERMS = (("group", 1.), ("motion", 1.5), ("response", .7))
REQUEST_KEYS = ("signed", "guard", "benefit", "nominal")
ACHIEVED_KEYS = ("row_mask", "request_allowed", "band_target", "band_readings", "transformed")
REQUEST_MODES = ("original", "achieved", "field-matched")
PROTECTED_LATER_TARGETS = {"depths": [1, 2, 3], "margin": .10, "tolerance": 1.e-10}


def visit_schedule(owners, epochs, collected):
    """Each owner occurs once per epoch, alternating coverage with four visited states."""
    epoch = np.arange(epochs)[:, None]
    index = np.arange(owners)[None, :]
    phase = epoch + index
    states = np.broadcast_to(index, phase.shape).copy()
    if collected:
        if owners % 2:
            raise ValueError("Balanced coverage and collected visits require an even number of owners")
        states = np.where(phase % 2, owners + 4 * index + (phase // 2) % 4, states)
    library = np.random.default_rng(608).integers(64, size=states.shape)
    return states, library


class FieldMenus:
    """Precompute only the fields of the selected routing control for each visit."""

    def __init__(self, coverage, *, collection=None, route="applied", zero_prior=False, teaching=False,
                 requests="original", receiver_transport=False, protected_later_targets=False, device):
        bank = torch.load(coverage, map_location="cpu", weights_only=True)
        self.normalization = bank["normalization"]
        owners = bank["owners"]
        if len(set(owners)) != len(owners):
            raise ValueError("Duplicate FIT owner")
        self.teaching = teaching
        if requests not in REQUEST_MODES:
            raise ValueError("Unknown field request training mode")
        self.request_mode = requests
        self.protected_later_targets = protected_later_targets
        if protected_later_targets and (requests != "field-matched" or not collection or not zero_prior
                                        or teaching or receiver_transport):
            raise ValueError("Protected later targets require direct zero-prior Field-matched Attention")
        groups = group_index(bank["members"])
        self.groups = torch.as_tensor(groups, device=device)
        self.provider = dict(coverage=str(Path(coverage).resolve()), route=route, zero_prior=zero_prior,
                             teaching=teaching, owners=owners, checkpoint=bank["checkpoint"],
                             diagnostics=bank["diagnostics"], monitor=bank["monitor"], request_seed=608,
                             visits="One visit per owner. Alternate coverage and rotating collection depths.")
        if "forward" in bank:
            self.provider["forward"] = bank["forward"]
        if requests != "original" or receiver_transport:
            self.provider.update(requests=requests, receiver_transport=receiver_transport)
        rows = list(bank["rows"])
        for index, uid in enumerate(owners):
            if rows[index] != [uid, "fit", -1]:
                raise ValueError("Coverage owner or ordering mismatch")
        monitoring, diagnostic = [], []
        for i, (uid, split, depth) in enumerate(rows):
            if split == "development" and uid in bank["monitor"]:
                monitoring.append(i)
            elif split == "fit" and uid in bank["diagnostics"]:
                diagnostic.append(i)
        if len(monitoring) != 2 * len(bank["monitor"]) or len(diagnostic) != 2 * len(bank["diagnostics"]):
            raise ValueError("Each diagnostic owner needs both root and later state")
        self.selection = dict(monitoring=torch.tensor(monitoring, device=device),
                              training_diagnostic=torch.tensor(diagnostic, device=device))
        train = list(range(len(owners)))
        chunks = [bank["pack"]]
        if collection:
            extra = torch.load(collection, map_location="cpu", weights_only=True)
            expected = [[uid, "fit", depth] for uid in owners for depth in range(4)]
            if (extra["rows"] != expected or extra["checkpoint"] != bank["checkpoint"]
                    or extra["coverage"] != self.provider["coverage"] or extra["members"] != bank["members"]
                    or extra.get("forward") != bank.get("forward")):
                raise ValueError("Collection differs from the requested owners, states or field provider")
            if protected_later_targets and extra["allocation"] != "uniform":
                raise ValueError("Protected later targets require uniform collection")
            train.extend(range(len(rows), len(rows) + len(expected)))
            rows.extend(expected)
            self.provider.update(collection=str(Path(collection).resolve()), allocation=extra["allocation"])
            chunks.append(extra["pack"])
        schedule, requests = visit_schedule(len(owners), 1000, bool(collection))
        self.states = torch.as_tensor(np.asarray(train)[schedule], device=device)
        self.requests = torch.as_tensor(requests, device=device)
        self.provider["rows"] = rows
        if protected_later_targets:
            self.provider["protected_later_targets"] = PROTECTED_LATER_TARGETS
            self.depths = torch.tensor([depth for _, _, depth in rows], device=device)
        self.inputs = {}
        required = ("changed_benefit", "changed_signed", "changed_guard", *ACHIEVED_KEYS)
        if self.request_mode != "original" and any(key not in bank["pack"] for key in required):
            raise ValueError("Achieved request training requires a Round 22 prepared bank")
        if receiver_transport and ("receiver_paths_" + route) not in bank["pack"]:
            raise ValueError("Routed direction training requires the selected receiver tensor")
        for key in chunks[0]:
            name = key
            if key.startswith(("slope_", "edges_", "overlap_", "receiver_paths_")):
                if not key.endswith("_" + route):
                    continue
                name = key.rsplit("_", 1)[0]
                if name == "receiver_paths" and not receiver_transport:
                    continue
            if key in ("benefit", "signed", "guard") and self.request_mode != "original":
                continue
            if key in required:
                if self.request_mode == "original":
                    continue
                name = key.removeprefix("changed_")
            value = torch.cat([chunk[key] for chunk in chunks]).to(device)
            self.inputs[name] = torch.zeros_like(value) if name == "slope" and zero_prior else value

    def size(self, split):
        return self.states.size(1) if split == "training" else len(self.selection[split])

    def batch(self, split, indices, *, epoch, device, fixed_request=0):
        ids = indices.to(device)
        if split == "training":
            selected = self.states[epoch - 1, ids]
            request = self.requests[epoch - 1, ids]
        else:
            selected, request = self.selection[split][ids], torch.full_like(ids, fixed_request)
        return self.selected_batch(selected, request)

    def selected_batch(self, selected, request):
        inputs = {key: value[selected, request] if key in (*REQUEST_KEYS, *ACHIEVED_KEYS) else value[selected]
                  for key, value in self.inputs.items()}
        if self.request_mode != "original":
            inputs["field_match"] = self.request_mode == "field-matched"
        if self.protected_later_targets:
            inputs["protected_later_depth"] = self.depths[selected]
        return inputs, self.groups, self.teaching

    def state_dict(self):
        return self.provider.get("protected_later_targets")

    def load_state_dict(self, state):
        if state != self.state_dict():
            raise ValueError("Checkpoint target weighting differs from the requested recipe")

    def teaching_exposure(self, completed):
        """Summarize realized visits up to the checkpoint from the fixed owner schedule."""
        states = self.states[:completed].cpu()
        request = self.requests[:completed].cpu()
        count = torch.bincount(states.flatten(), minlength=len(self.provider["rows"]))
        matching = self.inputs["nominal"].cpu()[states, request]
        nominal = torch.bincount(states[matching], minlength=len(count))
        teaching = self.inputs["teaching"].cpu()
        targets = self.inputs["targets"].cpu()
        visits = []
        for index, (owner, split, depth) in enumerate(self.provider["rows"]):
            if split != "fit" or depth < 0:
                continue
            pairs = [dict(request=priority, action=slot, movers=int((targets[index, slot].norm(dim=-1) > 0).sum()),
                          weight=float(teaching[index, priority, slot])) for priority, slot in
                     torch.nonzero(teaching[index]).tolist()]
            visits.append(dict(owner=owner, depth=depth, visits=int(count[index]), nominal=int(nominal[index]),
                               active_visits=int(nominal[index]) if self.teaching and pairs else 0, pairs=pairs))
        summary = dict(completed=completed, enabled=self.teaching, states=visits)
        if self.request_mode != "original":
            slots = self.inputs["transformed"].cpu()[states, request]
            summary.update(replacement_requests=int(slots.sum()), request_presentations=slots.numel(),
                           replacement_fraction=float(slots.float().mean()) if slots.numel() else 0.)
        if self.protected_later_targets:
            summary["visits_by_depth"] = {str(depth): sum(int(count[index]) for index, row in
                                                          enumerate(self.provider["rows"]) if row[2] == depth)
                                           for depth in (-1, 0, 1, 2, 3)}
        return summary


def predict(model, inputs, groups):
    return model(inputs["edges"], inputs["slope"], inputs["overlap"], inputs["benefit"], inputs["signed"],
                 inputs["guard"], inputs["xy"], groups, inputs.get("request_allowed", inputs["allowed"]),
                 present=inputs["present"], row_mask=inputs.get("row_mask"),
                 receiver_paths=inputs.get("receiver_paths"))


def utilities(inputs):
    relief = torch.einsum("bap,bqkp->bqak", inputs["observations"], inputs["benefit"])
    deficit, guard = inputs["signed"], inputs["guard"]
    if "row_mask" in inputs:
        mask = inputs["row_mask"]
        relief = relief.masked_fill(~mask.unsqueeze(2), 0.)
        deficit = deficit.masked_fill(~mask, 0.)
        guard = guard & mask
    return field_gain(deficit, guard, relief)


def request_action_support(inputs):
    """An action keeps its original movers and may be invalid for just one request."""
    movers = inputs["design"].ne(0).any(-1)
    incompatible = (movers[:, None] & ~inputs["request_allowed"].unsqueeze(2)).any(-1)
    return inputs["valid"][:, None] & ~incompatible


def action_residuals(inputs):
    relief = torch.einsum("bap,bqkp->bqak", inputs["observations"], inputs["benefit"])
    return inputs["signed"].unsqueeze(2) - relief


def field_match_support(inputs, utility, valid, *, after=None):
    readings, target = inputs["band_readings"], inputs["band_target"]
    count = readings.sum(-1, keepdim=True).clamp_min(1)
    error = (inputs["observations"][:, None] - target.unsqueeze(2)).abs().sub(BAND).relu().square()
    band_error = (error * readings.unsqueeze(2)).sum(-1) / count
    hold_error = (target.abs().sub(BAND).relu().square() * readings).sum(-1, keepdim=True) / count
    signed = inputs["signed"].unsqueeze(2)
    mask = (inputs["guard"] & inputs["row_mask"]).unsqueeze(2)
    if after is None:
        after = action_residuals(inputs)
    damage = ((after.relu() - signed.relu()).relu() * mask).norm(dim=-1)
    newly_violated = ((signed <= 1.e-10) & (after > 1.e-10) & mask).any(-1)
    helpful = valid & (band_error < hold_error) & (utility > 0) & ~newly_violated
    return band_error, hold_error, damage, newly_violated, helpful


def medoid_weights(weights, ids, targets, groups):
    """Place group mass on the observed movement closest to its weighted mean."""
    targets = targets.flatten(-2)[:, None].expand(*weights.shape, -1)
    indices = ids.unsqueeze(-1).expand_as(targets)
    shape = (*weights.shape[:2], groups)
    group_mass = weights.new_zeros(shape).scatter_add_(2, ids, weights)
    weighted = weights.new_zeros((*shape, targets.size(-1)))
    weighted.scatter_add_(2, indices, weights.unsqueeze(-1) * targets)
    center = weighted / group_mass.clamp_min(torch.finfo(weights.dtype).tiny).unsqueeze(-1)
    distance = (targets - center.gather(2, indices)).square().sum(-1)
    distance = distance.masked_fill(weights <= 0, torch.inf)
    closest = weights.new_full(shape, torch.inf).scatter_reduce_(2, ids, distance, reduce="amin")
    index = torch.arange(weights.size(-1), device=weights.device).expand_as(ids)
    sentinel = weights.size(-1)
    tied = (distance == closest.gather(2, ids)) & (weights > 0)
    selected = ids.new_full(shape, sentinel).scatter_reduce_(2, ids, index.masked_fill(~tied, sentinel),
                                                            reduce="amin")
    return group_mass.gather(2, ids) * (index == selected.gather(2, ids))


def protected_later_weights(inputs, original, valid, after):
    """Reweight finite actions near a satisfied guard, keeping fallbacks exact."""
    margin = PROTECTED_LATER_TARGETS["margin"]
    tolerance = PROTECTED_LATER_TARGETS["tolerance"]
    depth = inputs["protected_later_depth"]
    signed = inputs["signed"]
    active = signed.masked_fill(~inputs["row_mask"], 0.).relu().norm(dim=-1) > tolerance
    active &= ((depth >= 1) & (depth <= 3)).unsqueeze(1)
    protected = (inputs["guard"] & inputs["row_mask"] & (signed <= tolerance)).unsqueeze(2)
    crossing = ((after > tolerance) & protected).any(-1)
    before = signed.unsqueeze(2)
    erosion = ((after + margin).relu() - (before + margin).relu()).relu()
    risk = erosion.masked_fill(~protected, 0.).amax(-1) / margin

    positive = original > 0.
    eligible = positive & valid & ~crossing
    has_eligible = eligible.any(-1)
    removes_mass = (positive & ~eligible).any(-1)
    unequal_risk = risk.masked_fill(~eligible, -torch.inf).amax(-1) > risk.masked_fill(~eligible, torch.inf).amin(-1)
    changed = active & has_eligible & (removes_mass | unequal_risk)
    scores = (original.log() - risk).masked_fill(~eligible, torch.finfo(original.dtype).min)
    revised = scores.softmax(-1) * eligible
    weights = torch.where(changed.unsqueeze(-1), revised, original)
    return weights, dict(active=active, changed=changed, eligible=eligible, crossing=crossing,
                         all_unsafe=active & positive.any(-1) & ~has_eligible,
                         empty=active & ~positive.any(-1))


def request_targets(inputs, groups, *, audit=False):
    """Use original competition everywhere except field-matched replacement slots."""
    utility = utilities(inputs)
    valid = request_action_support(inputs)
    ids = inputs["group_ids"][:, None].expand_as(utility)
    weights, support, helpful = competitive_targets(utility, valid, inputs["group_ids"], groups)
    if not inputs["field_match"]:
        return weights, support, helpful, weights
    count = weights.new_zeros((*weights.shape[:2], groups)).scatter_add_(2, ids, valid.to(weights))
    frequency = count.gather(2, ids).clamp_min(1.)
    after = action_residuals(inputs)
    error, _, harm, _, useful = field_match_support(inputs, utility, valid, after=after)
    log_weight = -(error + .5 * harm) / .25 - frequency.log()
    alternatives = log_weight.masked_fill(~useful, torch.finfo(log_weight.dtype).min).softmax(-1) * useful
    medoids = medoid_weights(alternatives, ids, inputs["targets"], groups)
    replace = inputs["transformed"].unsqueeze(-1)
    original = torch.where(replace, alternatives, weights)
    helpful = torch.where(inputs["transformed"], useful.any(-1), helpful)
    motion = torch.where(replace, medoids, weights)
    if "protected_later_depth" not in inputs:
        return original, support, helpful, motion

    weights, protection = protected_later_weights(inputs, original, valid, after)
    changed = protection["changed"].unsqueeze(-1)
    new_medoids = medoid_weights(weights, ids, inputs["targets"], groups)
    motion = torch.where(changed, torch.where(replace, new_medoids, weights), motion)
    if audit:
        return weights, support, helpful, motion, dict(protection, original=original)
    return weights, support, helpful, motion


def correction_loss(moves, inputs):
    """The shared recorder averages over scheduled bases. Recover the exact weighted batch ratio."""
    weights = inputs["teaching"] * inputs["nominal"][:, None, None]
    ids = inputs["group_ids"][:, None].expand_as(weights)
    errors = motion_error(moves, ids, inputs["targets"])
    numerator = (weights * errors).sum((1, 2))
    return len(weights) * numerator / weights.sum().clamp_min(1.e-12), weights.sum((1, 2)) > 0


def objective(model, batch):
    inputs, groups, teaching = batch
    logits, moves, response = predict(model, inputs, groups)
    if "transformed" in inputs:
        weights, support, helpful, representatives = request_targets(inputs, logits.size(-1))
        group, motion = weighted_imitation(logits, moves, inputs["group_ids"], inputs["targets"], weights, support,
                                           representatives)
    else:
        group, motion, helpful = competitive_imitation(
            logits, moves, utilities(inputs), inputs["valid"], inputs["group_ids"], inputs["targets"])
    prediction = inputs["design"].flatten(2) @ response.transpose(2, 3).flatten(1, 2)
    error = F.smooth_l1_loss(prediction.asinh(), inputs["observations"].asinh(), reduction="none").mean(-1)
    valid = inputs["valid"]
    observed = (error * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    terms = {"group": (group.mean(1), helpful.any(1)), "motion": (motion.mean(1), helpful.any(1)),
             "response": (observed, valid.any(-1))}
    if teaching:
        terms["teaching"] = correction_loss(moves, inputs)
    return terms


def protection_target_metrics(inputs, groups, *, trace=False):
    """Summarize the finite labels used on one explicit slice of row/request draws."""
    weights, _, _, motion, audit = request_targets(inputs, len(groups), audit=True)
    original = audit["original"]
    active, changed, eligible = (audit[key] for key in ("active", "changed", "eligible"))
    supported = original.sum(-1) > 0.
    pairs = (inputs["design"].ne(0).any(-1).sum(-1) == 2).unsqueeze(1)
    ids = inputs["group_ids"][:, None].expand_as(weights)
    eligible_groups = weights.new_zeros((*weights.shape[:2], len(groups)))
    eligible_groups.scatter_add_(2, ids, eligible.to(weights))
    distance = inputs["design"].norm(dim=-1)
    travel = (distance.square().sum(-1) / (distance > 0).sum(-1).clamp_min(1)).sqrt().unsqueeze(1)
    mass_delta = (weights - original).abs()
    changed_pairs = (mass_delta * pairs).sum(-1) > 0.
    changed_singles = (mass_delta * ~pairs).sum(-1) > 0.
    sample = {
        "requests": weights.shape[0] * weights.shape[1], "active_later_requests": int(active.sum()),
        "changed_requests": int(changed.sum()), "supported_requests": int(supported.sum()),
        "changed_single_mass_requests": int((changed & changed_singles).sum()),
        "changed_joint_mass_requests": int((changed & changed_pairs).sum()),
        "eligible_joint_requests": int((active & (pairs & eligible).any(-1)).sum()),
        "fallback_all_unsafe": int(audit["all_unsafe"].sum()), "fallback_empty": int(audit["empty"].sum()),
        "crossing_mass": float((original * audit["crossing"] * active.unsqueeze(-1)).sum()),
        "removed_crossing_mass": float((original * audit["crossing"] * changed.unsqueeze(-1)).sum()),
        "eligible_group_count": int(((eligible_groups > 0).sum(-1) * active).sum()),
        "no_teaching_move_requests": int((~supported).sum()),
    }
    for name, mass in (("original", original), ("protected", weights)):
        entropy = -torch.special.xlogy(mass, mass).sum(-1)
        sample[f"{name}_entropy_sum"] = float(entropy.sum())
        sample[f"{name}_effective_actions_sum"] = float((entropy.exp() * supported).sum())
        sample[f"{name}_joint_action_mass"] = float((mass * pairs).sum())
        sample[f"{name}_travel_sum"] = float((mass * travel).sum())

    if trace:
        mixed = changed & (eligible & pairs).any(-1) & (eligible & ~pairs).any(-1)
        examples = torch.nonzero(mixed)
        if len(examples):
            row, request = examples[0].tolist()
            selected = original[row, request] > 0.
            sample["example"] = dict(
                batch_row=row, request=request, actions=torch.where(selected)[0].tolist(),
                groups=groups[inputs["group_ids"][row, selected]].tolist(),
                movements=inputs["design"][row, selected].tolist(),
                observed_change=inputs["observations"][row, selected].tolist(),
                crossing=audit["crossing"][row, request, selected].tolist(),
                original=original[row, request, selected].tolist(),
                protected=weights[row, request, selected].tolist(),
                motion=motion[row, request, selected].tolist(),
            )
    return sample


@torch.no_grad()
def audit_protected_targets(data):
    """Audit all saved request draws at depths 1–3 for the ten fixed FIT owners."""
    owners = data.provider["diagnostics"]
    if len(owners) != 10 or len(set(owners)) != 10:
        raise ValueError("Expected the ten distinct registered TRAIN diagnostic owners")
    lookup = {tuple(row): index for index, row in enumerate(data.provider["rows"])}
    request = torch.arange(64, device=data.groups.device)
    rows = []
    example = None
    for owner in owners:
        for depth in PROTECTED_LATER_TARGETS["depths"]:
            index = lookup[owner, "fit", depth]
            inputs, groups, _ = data.selected_batch(torch.full_like(request, index), request)
            metrics = protection_target_metrics(inputs, groups, trace=example is None)
            trace = metrics.pop("example", None)
            if trace is not None:
                trace["request_set"] = int(request[trace.pop("batch_row")])
                example = dict(owner=owner, depth=depth, **trace)
            rows.append(dict(owner=owner, depth=depth, **metrics))
    changed = [owner for owner in owners if any(row["owner"] == owner and row["changed_requests"] for row in rows)]
    joint = [owner for owner in owners if any(row["owner"] == owner and row["eligible_joint_requests"] for row in rows)]
    return dict(recipe=PROTECTED_LATER_TARGETS, checkpoint=data.provider["checkpoint"],
                forward=data.provider.get("forward"), owner_count=len(owners), request_sets=request.numel(),
                changed_owners=changed, eligible_joint_owners=joint, supported=len(changed) >= 5 and len(joint) >= 5,
                rows=rows, mixed_target_example=example)


def protected_schedule_diagnostics(model, data, epoch):
    """Review the actual scheduled requests with the current checkpoint frozen."""
    schedule_epoch = max(epoch, 1)
    selected = data.states[schedule_epoch - 1]
    requests = data.requests[schedule_epoch - 1]
    rows = []
    for depth in (-1, 0, 1, 2, 3):
        match = data.depths[selected] == depth
        if not match.any():
            continue
        inputs, groups, _ = data.selected_batch(selected[match], requests[match])
        row = protection_target_metrics(inputs, groups)
        logits, moves, response = predict(model, inputs, groups)
        prediction = inputs["design"].flatten(2) @ response.transpose(2, 3).flatten(1, 2)
        valid = inputs["valid"]
        observed = valid.sum()
        error = (prediction - inputs["observations"]).abs().mean(-1)
        first = logits.argmax(-1)
        chosen = moves.gather(2, first[..., None, None, None].expand(-1, -1, 1, 2, 2)).squeeze(2)
        first_groups = groups[first]
        eligible = inputs["request_allowed"].gather(2, first_groups).all(-1)
        no_op = ~eligible | (chosen.abs().amax(dim=(-2, -1)) <= PROTECTED_LATER_TARGETS["tolerance"])
        row.update(depth=depth, owner_visits=int(match.sum()), response_observations=int(observed),
                   response_mean_abs_error=float((error * valid).sum() / observed) if observed else None,
                   offered_no_motion_requests=int(no_op.sum()),
                   offered_no_motion_rate=float(no_op.float().mean()))
        rows.append(row)
    return dict(schedule_epoch=schedule_epoch, target_statistics_by_depth=rows)


@torch.no_grad()
def diagnostics(model, data, epoch):
    """Record matched fixed-shape comparisons on both priorities, roots and later states."""
    model.eval()
    panels = {}
    for split in ("monitoring", "training_diagnostic"):
        device = data.groups.device
        indices = torch.arange(data.size(split), device=device)
        inputs, groups, _ = data.batch(split, indices, epoch=epoch, device=device)
        scores, moves, response = predict(model, inputs, groups)
        weights, support, helpful = competitive_targets(utilities(inputs), inputs["valid"],
                                                       inputs["group_ids"], scores.size(-1))
        target = torch.zeros_like(scores).scatter_add_(2, inputs["group_ids"][:, None].expand_as(weights), weights)
        choices = scores.topk(min(4, scores.size(-1)), dim=-1).indices
        first = choices[..., :1]
        best = moves.gather(2, first[..., None, None].expand(-1, -1, -1, 2, 2)).squeeze(2)
        panels[split] = dict(rows=data.selection[split].tolist(), groups=groups[choices].tolist(),
                             first_motion=best.tolist(), useful_request=helpful.tolist(),
                             valid_actions=inputs["valid"].sum(1).tolist(), observed_groups=support.sum(1).tolist(),
                             top_four_mass=target.gather(2, choices).sum(-1).tolist())
        if data.request_mode != "original":
            prediction = inputs["design"].flatten(2) @ response.transpose(2, 3).flatten(1, 2)
            panels[split]["mean_response_abs_error"] = (
                ((prediction - inputs["observations"]).abs() * inputs["valid"].unsqueeze(-1)).sum(1)
                / inputs["valid"].sum(1, keepdim=True).clamp_min(1)).tolist()
            panels[split]["replacement_requests"] = replacement_diagnostics(model, data, groups, split, indices,
                                                                            epoch, device)
    report = {"fixed_requests": panels}
    if data.protected_later_targets:
        report["protected_training_requests"] = protected_schedule_diagnostics(model, data, epoch)
    return report


def replacement_diagnostics(model, data, groups, split, indices, epoch, device):
    """Audit each transformed recipe once per fixed owner and state at each review."""
    results = []
    for slot in range(4, 8):
        inputs, _, _ = data.batch(split, indices, epoch=epoch, device=device, fixed_request=slot)
        scores, moves, _ = predict(model, inputs, groups)
        weights, _, helpful, representatives = request_targets(inputs, len(groups))
        utility, valid = utilities(inputs), request_action_support(inputs)
        error, hold, harm, breached, matched = field_match_support(inputs, utility, valid)
        target_holds = ((inputs["signed"] <= 1.e-10) | ~inputs["row_mask"]).all(-1)
        ids = inputs["group_ids"]
        selected = weights[:, 2:] > 0.
        vectors = F.normalize(inputs["targets"], dim=-1)
        opposition = (torch.einsum("basd,bhsd->bahs", vectors, vectors) < 0.).any(-1)
        shared = (ids.unsqueeze(1) == ids.unsqueeze(2)) & opposition
        conflict = selected & (selected.unsqueeze(2) & shared.unsqueeze(1)).any(-1)
        within_group = weights.new_zeros((*selected.shape[:2], len(groups)))
        within_group.scatter_add_(2, ids[:, None].expand_as(selected), conflict.to(weights))
        first = scores[:, 2:].argmax(-1, keepdim=True)
        offered = moves[:, 2:].gather(2, first[..., None, None].expand(-1, -1, -1, 2, 2)).squeeze(2)
        results.append(dict(
            request_set=slot, allowed_actions=valid[:, 2:].sum(-1).tolist(),
            exact_band_actions=(valid & (error == 0))[:, 2:].sum(-1).tolist(),
            matched_actions=matched[:, 2:].sum(-1).tolist(), useful_requests=helpful[:, 2:].tolist(),
            passing_hold=target_holds[:, 2:].tolist(), hold_band_error=hold[:, 2:, 0].tolist(),
            guard_conflicts=(valid & (error < hold) & breached)[:, 2:].sum(-1).tolist(),
            mean_extra_guard_harm=((harm * weights).sum(-1)[:, 2:]).tolist(),
            weighted_actions=selected.sum(-1).tolist(), represented_mass=representatives[:, 2:].sum(-1).tolist(),
            represented_actions=(representatives[:, 2:] > 0.).sum(-1).tolist(),
            discarded_actions=(selected.sum(-1) - (representatives[:, 2:] > 0.).sum(-1)).tolist(),
            groups_with_opposing_headings=(within_group > 0).sum(-1).tolist(),
            first_group=groups[first.squeeze(-1)].tolist(), first_motion=offered.tolist(),
        ))
    return results


def verify_recovery(left, right):
    """Compare two independently produced runs without re-executing a training step."""
    from honf_runtime.compat import load_trusted_checkpoint
    from .local_training import _equal_tree
    for name in ("metrics/history.csv", "metrics/validation.csv"):
        if (left / name).read_bytes() != (right / name).read_bytes():
            raise ValueError(f"Recorded loss columns or values differ in {name}")
    for name in ("configs/resolved_config.json", "configs/provider.json", "configs/metric_definitions.json"):
        if json.loads((left / name).read_text()) != json.loads((right / name).read_text()):
            raise ValueError(f"Recording semantics differ in {name}")
    states = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (left, right)]
    if not _equal_tree(*states):
        raise ValueError(f"Recovery mismatch in {[k for k in states[0] if not _equal_tree(states[0][k], states[1][k])]}")
    for run in (left, right):
        for suffix in ("", "_initial", "_paused"):
            for extension, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
                path = run / f"plots/training/loss_curves{suffix}.{extension}"
                with path.open("rb") as handle:
                    if handle.read(len(magic)) != magic:
                        raise ValueError(f"Invalid curve {path}")
    return dict(epoch=states[0]["epoch"], all_state_equal=True, tables_equal=True,
                curves_checked=True, counters=states[0]["counters"])
