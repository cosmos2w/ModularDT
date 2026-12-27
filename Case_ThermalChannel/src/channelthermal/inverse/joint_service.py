"""Thermal joint proposals, interval correction, and physical realization."""

from collections import OrderedDict
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_pattern import pattern_step
from honf_inverse_core.assembly.response_solver import interval_step

from .inventory_encoding import CENTER, RANGE, SLOTS, resource_masks
from .inventory_geometry import POWER_ATOL, realize, static_failures
from .inventory_service import _plain, mechanism
from .inventory_solver import physical_identity
from .joint_chart import chart, project
from .joint_controls import LINEAR, REPLAY, SHORTENED, linear_motion, prior_records, shortened_activity, shortened_motion
from .joint_encoding import JointEncoder
from .spatial_guidance import ResponseGenerator, SpatialGuidance, _repulsion
from .spatial_service import SpatialGenerator, _Packet

DAMPING = .025
TRUST_RADIUS = .55
CORRECTION_STEPS = 8
FLOW_EVALUATIONS = 8
CONTROL_ENCODER = "Routed_Ordered_Flow"


def _member_keys(source, slot):
    return [*source["member_ids"], *([None] * (SLOTS - 1 - len(source["member_ids"]))), _birth_id(source, slot)]


def _birth_id(source, slot):
    identifier = f"joint_birth_{slot}"
    while identifier in source["member_ids"]:
        identifier += "_next"
    return identifier


def matched_inputs(source, seed, count, slot_offset, device):
    """Keep random coordinates paired when a request, member order or call size changes."""
    keys = [int(value) for value in np.atleast_1d(seed)]
    uniform = np.zeros((count, 6), dtype=np.float64)
    position = np.zeros((count, SLOTS + 1), dtype=np.float64)
    survivors = np.zeros((count, SLOTS), dtype=np.float64)
    noise = np.zeros((count, SLOTS, 3), dtype=np.float32)
    for index in range(count):
        slot = slot_offset + index
        prefix = [*keys, slot]
        uniform[index] = np.random.default_rng([*prefix, 0]).random(6)
        position[index, 0] = uniform[index, -1]
        for i, identifier in enumerate(_member_keys(source, slot)):
            if identifier is not None:
                digest = sha256(str(identifier).encode()).digest()
                identity = np.frombuffer(digest[:16], dtype="<u4").tolist()
                rng = np.random.default_rng([*prefix, 1, *identity])
                survivors[index, i], position[index, i + 1] = rng.random(2)
                noise[index, i] = rng.standard_normal(3, dtype=np.float32)
    names = ("hold", "inventory", "survivors", "occupancy", "power_activity")
    uniforms = {name: torch.as_tensor(uniform[:, i], device=device) for i, name in enumerate(names)}
    uniforms["position_activity"] = torch.as_tensor(position, device=device)
    uniforms["survivors_members"] = torch.as_tensor(survivors, device=device)
    return uniforms, torch.as_tensor(noise, device=device)


def _pack_result(choice, terms, probabilities, count):
    final, active = (choice[key].detach().cpu().numpy() for key in ("final", "active"))
    factors = {k: (-value).exp().detach().cpu().numpy() for k, (value, _) in terms.items()}
    probabilities = {k: value.detach().cpu().numpy() for k, value in probabilities.items()}
    logp = -sum(value for value, _ in terms.values()).detach().cpu().numpy()
    if not np.isfinite(logp).all():
        raise ValueError("Sampled an inventory event with zero probability")
    metadata = [dict(log_probability=float(logp[i]), probabilities={k: v[i] for k, v in probabilities.items()},
                     selected_probabilities={k: float(v[i]) for k, v in factors.items()}) for i in range(count)]
    return final, active, metadata


def _stage(source, final, values, required, ids):
    """Read ordered physical coordinates and check the actual simulator permissions."""
    members = values[final].copy()
    fixed = source["power_mode"] == "fixed"
    low, high = source["power_bounds"]
    total = members[:, 2].sum()
    failures = static_failures(members, allowed_counts=source["allowed_counts"],
                               fixed_total=low if fixed else None, required_xy=required)
    if not low - POWER_ATOL <= total <= high + POWER_ATOL:
        failures = (*failures, "power_bounds")
    return dict(legal=not failures, members=members, member_ids=ids,
                failures=failures, reason=failures[0] if failures else None, power_total=float(total),
                physical_id=None if failures else physical_identity(members, source["reynolds"]))


def _realize(source, final, active, values, required, slot):
    n = len(source["members"])
    used = np.r_[np.arange(n), SLOTS - 1] if final[-1] else np.arange(n)
    fixed = source["power_mode"] == "fixed"
    return realize(source["members"], source["member_ids"], final[:n], active[used], values[used],
                   fixed_total=source["power_bounds"][0] if fixed else None, power_bounds=source["power_bounds"],
                   required_xy=required, locked=source["locked_axes"], must_keep=source["locked_survival"],
                   allowed_counts=source["allowed_counts"], birth_id=_birth_id(source, slot) if final[-1] else None)


def _evaluate(response, values, final):
    device = response.low.device
    rows, jacobian = response.evaluate(torch.as_tensor(values, dtype=torch.float32, device=device),
                                       torch.as_tensor(final, device=device))
    return rows.detach().cpu().numpy().astype(float), jacobian.detach().cpu().numpy().astype(float)


def _move_out_of_contact(values, final, active, required):
    """Apply one case-owned contact correction with no extra field evaluations."""
    tensor = torch.as_tensor(values, dtype=torch.float64)[None]
    shift = _repulsion(tensor, torch.as_tensor(final)[None], torch.as_tensor(required)).numpy()[0]
    corrected = values.copy()
    corrected[:, :2] += shift * active[:, :2] * final[:, None]
    return corrected


def _correct(source, response, final, active, values, projectors, initial, required, scales, trace, *, guard_count=None):
    lower, upper = (value.detach().cpu().numpy().astype(float) for value in (response.low, response.high))
    basis = []
    for matrix in projectors:
        eigenvalues, directions = np.linalg.eigh(matrix)
        basis.append(directions[:, eigenvalues > .5])
    status = ["iteration_limit" if item.shape[1] else "no_free_axes" for item in basis]
    history = [[] for _ in basis]
    evaluations = np.zeros(len(basis), dtype=int)
    live = [i for i, value in enumerate(basis) if value.shape[1] and initial[i] is not None]
    predicted = [None] * len(basis)
    for _ in range(CORRECTION_STEPS):
        if not live:
            break
        rows, jacobians = _evaluate(response, values[live], final[live])
        next_live = []
        for i, h, jac in zip(live, rows, jacobians, strict=True):
            evaluations[i] += 1
            if not np.isfinite(h).all() or not np.isfinite(jac).all():
                status[i] = "nonfinite_response"
                continue
            jac = (jac * scales).reshape(len(h), -1)
            before = values[i].copy()
            predicted[i] = h.tolist()
            if guard_count is None:
                fit = interval_step(h, jac, lower, upper, basis[i], damping=DAMPING, radius=TRUST_RADIUS)
            else:
                fit = pattern_step(h, jac, lower, upper, basis[i], guard_count,
                                   damping=DAMPING, radius=TRUST_RADIUS)
            if fit.motion is None:
                status[i] = fit.audit["failure"]
                if trace:
                    history[i].append(dict(values=before, response=h, solve=fit.audit))
                continue
            if not fit.motion.any() and np.all(h >= lower) and np.all(h <= upper):
                if _stage(source, final[i], before, required, initial[i]["member_ids"])["legal"]:
                    status[i] = "satisfied"
                    if trace:
                        history[i].append(dict(values=before, response=h, solve=fit.audit))
                    continue
            trial = before + scales * fit.motion.reshape(before.shape)
            contact = _move_out_of_contact(trial, final[i], active[i], required)
            try:
                values[i] = project(source, final[i], active[i], contact)
            except ValueError as exc:
                status[i] = f"projection_failed: {exc}"
                continue
            step = (values[i] - before) / scales
            predicted[i] = (h + jac @ step.ravel()).tolist()
            if trace:
                history[i].append(dict(values=before, response=h, solve=fit.audit,
                                       trust_step=fit.motion.reshape(before.shape),
                                       contact_step=contact - trial, projected_step=step))
            if np.array_equal(values[i], before):
                status[i] = "stationary"
            else:
                next_live.append(i)
        live = next_live
    return values, status, history, evaluations, predicted


class JointGenerator:
    """One autonomous sampler with stage records and a shared physical corrector."""

    def __init__(self, model, normalization, configuration, seed, epoch, guidance, *, prior=None):
        if guidance.model is None or guidance.seed != seed:
            raise ValueError("A matching frozen paired-response checkpoint is required")
        if configuration == SHORTENED and (prior is None or prior.seed != seed or prior.epoch != 1000
                                            or prior.configuration != "Spatial_Routed_Flow"):
            raise ValueError("The shortened control requires the matched raw epoch-1000 Round 9 prior")
        if configuration not in (LINEAR, SHORTENED) and model is None:
            raise ValueError("A joint proposal model is required")
        self.model = None if model is None else model.eval()
        self.normalization, self.configuration = normalization, configuration
        self.seed, self.epoch, self.guidance, self.prior = seed, epoch, guidance, prior
        self.device = next(model.parameters()).device if model is not None else torch.device(guidance.device)
        self._encoders = OrderedDict()

    @classmethod
    def load(cls, checkpoint, response, device="cpu", *, configuration=None):
        if configuration == REPLAY:
            return ResponseGenerator.load(checkpoint, response, device=device)
        guidance = SpatialGuidance(response, device)
        if configuration in (LINEAR, SHORTENED):
            prior = SpatialGenerator.load(checkpoint, device=device)
            return cls(None, prior.normalization, configuration, prior.seed, prior.epoch, guidance, prior=prior)
        from honf_inverse_core.assembly.joint_fit import restore_model
        from honf_runtime.compat import load_trusted_checkpoint

        state = load_trusted_checkpoint(checkpoint, map_location="cpu")
        model, normalization = restore_model(checkpoint, device)
        if configuration is not None and configuration != state["configuration"]:
            raise ValueError("Checkpoint configuration differs from the requested joint generator")
        return cls(model, normalization, state["configuration"], state["seed"], state["epoch"], guidance)

    def clear_cache(self):
        """Discard the state encoders and any derivatives retained by them."""
        self._encoders.clear()

    def encoder(self, snapshot):
        key = id(snapshot)
        if key not in self._encoders:
            if len(self._encoders) == 6:
                self._encoders.popitem(last=False)
            kind = CONTROL_ENCODER if self.configuration in (LINEAR, SHORTENED) else self.configuration
            self._encoders[key] = JointEncoder(snapshot, self.normalization, kind, self.guidance, cache_bytes=2**21)
        self._encoders.move_to_end(key)
        return self._encoders[key]

    def draw(self, snapshot, condition, *, seed, count=8, trace=False, keep_inventory=False, slot_offset=0,
             supplied=None, correct=True):
        """Issue a batch without independent fields. Supplied masks are diagnostic only."""
        if count < 1 or slot_offset < 0:
            raise ValueError("Expected positive draw count and a nonnegative slot offset")
        if self.configuration == SHORTENED and supplied is not None:
            raise ValueError("The shortened prior uses its autonomous inventory and activity law")
        started = perf_counter()
        source = snapshot.source
        if source["power_mode"] not in ("fixed", "bounded"):
            raise ValueError("Joint motion expects a fixed or bounded resource law")
        packet = _Packet(condition)
        required = packet.required_xy
        encoder = self.encoder(snapshot)
        response = encoder.response(condition)
        if not bool(response.supported.all()):
            raise ValueError("The frozen response does not provide every required physical row")
        interventions = encoder.prepared.routes.statistics if encoder.prepared.routes is not None else None
        uniforms, noise = matched_inputs(source, seed, count, slot_offset, self.device)
        scales = np.broadcast_to(self.normalization["coordinate_scales"], (SLOTS, 3))
        context, metadata = None, [dict(log_probability=None, probabilities={}) for _ in range(count)]
        source_derivative_sites = 0
        source_response_evaluations = 1  # auxiliary prediction at the observed layout
        if self.configuration == SHORTENED:
            context, choice, terms, probabilities, interventions = prior_records(
                self.prior, snapshot, condition, uniforms, count, keep_inventory)
            final, active, metadata = _pack_result(choice, terms, probabilities, count)
        elif self.configuration == LINEAR:
            final = np.broadcast_to(np.arange(SLOTS) < len(source["members"]), (count, SLOTS)).copy()
            active = np.zeros((count, SLOTS, 3), bool)
            active[:, :len(source["members"])] = ~np.asarray(source["locked_axes"], bool)
        else:
            from honf_inverse_core.assembly.joint_network_decisions import decisions
            from honf_inverse_core.assembly.joint_network_inputs import stack_joint_conditions

            already_differentiated = int(encoder.available.sum())
            packed = encoder.pack(condition)
            source_derivative_sites = int(encoder.available.sum()) - already_differentiated
            batch = stack_joint_conditions([packed], device=self.device)
            with torch.no_grad():
                context = self.model.encode(batch, torch.tensor(scales, dtype=torch.float32, device=self.device))
                context = type(context)(*(value.expand(count, *value.shape[1:]) for value in context))
                if supplied is None:
                    permissions = {key: batch[key].expand(count, *batch[key].shape[1:])
                                   for key in ("present", "allowed", "free")}
                    choice, terms, probabilities = decisions(self.model, context, permissions, uniforms=uniforms,
                                                             keep_inventory=keep_inventory)
                    final, active, metadata = _pack_result(choice, terms, probabilities, count)
        if supplied is not None:
            final = np.broadcast_to(np.asarray(supplied["final"], bool), (count, SLOTS)).copy()
            active = np.broadcast_to(np.asarray(supplied["active"], bool), (count, SLOTS, 3)).copy()
            if keep_inventory and not np.all(final == (np.arange(SLOTS) < len(source["members"]))):
                raise ValueError("A supplied event violates keep_inventory")
        selected = perf_counter()
        references = np.zeros((count, SLOTS, 3))
        projectors = np.zeros((count, SLOTS * 3, SLOTS * 3))
        failures = {}
        for i, (event, axes) in enumerate(zip(final, active, strict=True)):
            try:
                references[i], projectors[i] = chart(source, event, axes, scales)
            except ValueError as exc:
                failures[i] = str(exc)
        z = np.zeros_like(references)
        paths, velocities = {}, {}
        rank = np.rint(np.trace(projectors, axis1=1, axis2=2)).astype(int)
        live = np.flatnonzero(rank)

        def to_tensor(value, dtype=None):
            return torch.as_tensor(value, device=self.device, dtype=dtype)

        if len(live):
            indices = to_tensor(live)
            args = to_tensor(final[live]), to_tensor(active[live])
            if self.configuration == LINEAR:
                h, jac = _evaluate(response, references[live], final[live])
                source_response_evaluations += len(live)
                gap = np.clip(h, response.low.cpu().numpy(), response.high.cpu().numpy()) - h
                directions = (jac * scales).reshape(len(live), len(response.low), -1)
                for i, direction, need in zip(live, directions, gap, strict=True):
                    z[i] = linear_motion(direction, need, projectors[i], noise[i].cpu().numpy().ravel(),
                                         DAMPING).reshape(SLOTS, 3)
            elif self.configuration == SHORTENED:
                prior_context = type(context)(*(value[indices] for value in context))
                z[live], path = shortened_motion(self.prior, prior_context, *args, references[live],
                                                  projectors[live], noise[indices], trace)
                if trace:
                    paths = dict(zip(live, path, strict=True))
            else:
                from honf_inverse_core.assembly.joint_network import integrate

                joint_context = type(context)(*(value[indices] for value in context))
                with torch.no_grad():
                    result = integrate(self.model, joint_context, *args,
                                       to_tensor((references[live] - CENTER) / RANGE, torch.float32),
                                       to_tensor(projectors[live], torch.float32), noise[indices], return_trace=trace)
                if trace:
                    result, states, steps = result
                    paths = dict(zip(live, states.cpu().numpy(), strict=True))
                    velocities = dict(zip(live, steps.cpu().numpy(), strict=True))
                z[live] = result.cpu().numpy()
        # Eliminate roundoff before applying physical resource and box inequalities.
        z = (projectors @ z.reshape(count, -1, 1)).reshape(references.shape)
        decoded = references + z * scales
        prior_details = [{} for _ in range(count)]
        if self.configuration == SHORTENED and len(live):
            h, jac = _evaluate(response, references[live], final[live])
            source_response_evaluations += len(live)
            gap = np.clip(h, response.low.cpu().numpy(), response.high.cpu().numpy()) - h
            allowed = shortened_activity(jac, gap, active[live], uniforms["position_activity"][live, 1:])
            shortened = np.array([.26, .22, .24]) * np.tanh((decoded[live] - references[live]) / [1.2, .75, .55])
            for index, i in enumerate(live):
                prior_details[i] = dict(prior=dict(**metadata[i], active=active[i].copy(), rank=int(rank[i]),
                                                    encoded_path=paths.get(i), normalized_proposal=z[i].copy()))
                active[i] = allowed[index]
                try:
                    references[i], projectors[i] = chart(source, final[i], active[i], scales)
                except ValueError as exc:
                    failures[i] = str(exc)
                    continue
                z[i] = (projectors[i] @ (shortened[index] / scales).ravel()).reshape(SLOTS, 3)
                decoded[i] = references[i] + scales * z[i]
        integrated = perf_counter()
        initial, values = [], np.zeros_like(decoded)
        for i in range(count):
            if i not in failures:
                try:
                    values[i] = project(source, final[i], active[i], decoded[i])
                except ValueError as exc:
                    failures[i] = str(exc)
            keys = _member_keys(source, slot_offset + i)
            ids = [key for key, keep in zip(keys, final[i], strict=True) if keep]
            initial.append(None if i in failures else _stage(source, final[i], values[i], required, ids))
        projection = values - decoded
        checked = perf_counter()
        if correct:
            values, statuses, history, evaluations, predicted = _correct(
                source, response, final, active, values, projectors, initial, required, scales, trace)
        else:
            statuses = ["diagnostic_initial_only"] * count
            history, evaluations, predicted = [[]] * count, [0] * count, [None] * count
        corrected_at = perf_counter()
        draws = []
        for i, first in enumerate(initial):
            index = slot_offset + i
            common = dict(index=index, seed=seed, final=final[i], active=active[i],
                          rank=int(round(np.trace(projectors[i]))),
                          nfe=FLOW_EVALUATIONS if rank[i] and self.configuration != LINEAR else 0,
                          diagnostic_record=supplied is not None, **metadata[i], **prior_details[i])
            if first is None:
                failed = dict(legal=False, members=None, member_ids=[], physical_id=None, reason=failures[i])
                draws.append(dict(**common, **failed, kind="rejected", initial=failed, corrected=failed,
                                  realized=failed, response_evaluations=0, correction_status="invalid_proposal"))
                continue
            corrected = _stage(source, final[i], values[i], required, first["member_ids"])
            if correct:
                realized = _realize(source, final[i], active[i], values[i], required, index)
            else:
                realized = dict(**corrected, raw_members=corrected["members"], raw_legal=corrected["legal"],
                                raw_failures=corrected["failures"], iterations=0, repair_steps=0)
            if corrected["legal"] and not np.array_equal(corrected["members"], realized["members"]):
                raise RuntimeError("The common decoder changed an already legal corrected layout")
            realized["physical_id"] = (physical_identity(realized["members"], source["reynolds"])
                                      if realized["legal"] else None)
            survivors = [identifier for identifier in first["member_ids"] if identifier in source["member_ids"]]
            deleted = [identifier for identifier in source["member_ids"] if identifier not in survivors]
            births = [identifier for identifier in first["member_ids"] if identifier not in survivors]
            first.update(unprojected_members=decoded[i, final[i]], projection=projection[i, final[i]],
                         projection_size=float(np.max(np.abs(projection[i] / scales), initial=0.)),
                         power_projection=float(np.linalg.norm(projection[i, :, 2])))
            result = dict(**common, **realized, kind=mechanism(source, realized), survivors=survivors, deleted=deleted,
                          births=births, initial=first, corrected=corrected, realized=realized,
                          correction_status=statuses[i], response_evaluations=int(evaluations[i]),
                          correction_final_linearized_response=predicted[i])
            if trace:
                result.update(affine_reference=references[i], normalized_proposal=z[i],
                              encoded_path=None if prior_details[i] else paths.get(i), velocity_path=velocities.get(i),
                              correction_history=history[i])
            draws.append(result)
        finished = perf_counter()
        options = resource_masks(source)
        if keep_inventory or self.configuration == LINEAR:
            options[1:] = False
        return _plain(dict(source_id=source["source_id"], family_id=source["family_id"], rows=packet.rows,
                           configuration=self.configuration, model_seed=self.seed, epoch=self.epoch,
                           treatment=self.configuration, keep_inventory=keep_inventory, intervention=interventions,
                           inventory_options=options.any(axis=1), inventory_choices=int(options.sum()),
                           source_response_evaluations=source_response_evaluations,
                           source_derivative_sites=source_derivative_sites, draws=draws,
                           correction_settings=dict(damping=DAMPING, radius=TRUST_RADIUS, steps=CORRECTION_STEPS),
                           timing_seconds=dict(condition_and_inventory=selected - started,
                                               integration=integrated - selected, first_check=checked - integrated,
                                               correction=corrected_at - checked, realization=finished - corrected_at,
                                               total=finished - started)))
