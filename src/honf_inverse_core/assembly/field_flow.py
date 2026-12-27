"""Conditional flow in standardized, permitted continuous edit coordinates."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import silu

from .field_flow_batch import stack_field_conditions
from .inventory_network import Exchange, mlp
from .joint_network import FLOW_EVALUATIONS, _pool, project

__all__ = ["FieldFlow", "field_model_dimensions", "integrate_field_flow", "stack_field_conditions"]


def field_model_dimensions(batch, *, width=96, heads=4, response_width=32):
    extra = ({"receiver_value_dim": batch["projected_values"].shape[-1]}
             if "projected_values" in batch else {})
    if "effect_request" in batch:
        extra.update(response_width=response_width, response_fields=batch["effect_request"][0].standard.shape[-1])
    return dict(member_dim=batch["members"].shape[-1], context_dim=batch["context"].shape[-1],
                query_dim=batch["member_positions"].shape[-1], axes=batch["free"].shape[-1],
                row_dim=batch["rows"].shape[-1], atom_dim=batch["atoms"].shape[-1],
                contrast_dim=batch["edge_gamma"].shape[-1], width=width, heads=heads, **extra)


class FieldFlowContext(NamedTuple):
    members: torch.Tensor
    member_valid: torch.Tensor
    axis_state: torch.Tensor
    row_member: torch.Tensor
    row_attention: torch.Tensor
    to_receiver: torch.Tensor
    to_member: torch.Tensor
    own_weight: torch.Tensor
    geometry: torch.Tensor
    direction: torch.Tensor
    reference: torch.Tensor
    free: torch.Tensor
    projector: torch.Tensor
    signed_axes: torch.Tensor | None = None
    response_axes: torch.Tensor | None = None
    scale_features: torch.Tensor | None = None
    finite_axes: torch.Tensor | None = None

    probe_actions: torch.Tensor | None = None
    probe_valid: torch.Tensor | None = None
    probe_logits: torch.Tensor | None = None
    probe_embedding: torch.Tensor | None = None
    corrected_gain: torch.Tensor | None = None
    choice_uniforms: torch.Tensor | None = None
    chosen_axes: torch.Tensor | None = None

    def select_rows(self, indices):
        return FieldFlowContext(*(value.index_select(0, indices) if value is not None else None for value in self))


def _described(summed):
    mass = summed[..., :1]
    return torch.cat((summed[..., 1:] / mass.clamp_min(1e-12), mass.log1p(), mass > 0), -1)


def _normalized_mass(mass):
    return mass / mass.sum(-1, keepdim=True).clamp_min(1e-12)


class FieldFlow(nn.Module):
    """One network for all requests within a physical binding and control."""

    def __init__(self, member_dim, context_dim, query_dim, axes, row_dim, atom_dim,
                 contrast_dim, width=96, heads=4, receiver_value_dim=None, response_width=None,
                 response_fields=None, finite_width=0):
        super().__init__()
        path = self.path_width = width // 4
        self.query_dim = query_dim
        self.member = mlp(member_dim + query_dim + 2 * axes, width, width)
        self.scenario = mlp(context_dim, width, width)
        self.row = mlp(row_dim, path, path)
        self.site = nn.Linear(atom_dim, path)
        self.site_output = nn.Linear(path, path)
        self.receiver = nn.Linear(query_dim + 1, path)
        self.module_donor = nn.Linear(width, path)
        self.environment_donor = nn.Linear(query_dim, path)
        self.relative_path = nn.Linear(3 * query_dim, path)
        self.role = nn.Embedding(2, path)
        self.side = nn.Embedding(2, path)
        self.contrast = nn.Linear(contrast_dim, 1, bias=False)
        nn.init.zeros_(self.contrast.weight)
        self.receiver_summary = nn.Linear(4 * (path + 2), path)
        self.donor_return = nn.Linear(2 * path, path)
        self.donor_summary = nn.Linear(2 * (path + 2), path)
        self.ambient = nn.Linear(path, width)
        self.row_geometry = nn.Linear(query_dim, path)
        self.row_member = nn.Linear(width, path)
        self.row_priority = nn.Linear(path, 1)
        self.request = nn.Linear(path, width)
        self.source_exchange = Exchange(width, heads)
        self.axis_identity = nn.Parameter(torch.empty(axes, path))
        nn.init.normal_(self.axis_identity, std=0.15)
        self.derivative = nn.Linear(3, path, bias=False)
        self.axis_motion = mlp(path + 5, path, path)
        self.geometry_motion = nn.Linear(path, path)
        self.receiver_motion = nn.Linear(3 * path, path)
        self.motion_member = nn.Linear(3 * path, width)
        self.motion_exchange = Exchange(width, heads)
        self.motion_axis = nn.Linear(width, path)
        self.velocity_head = mlp(2 * path, path, 2)
        self.signed_receiver = None
        if receiver_value_dim is not None:
            from .field_signed_receiver import SignedReceiver
            self.signed_receiver = SignedReceiver(receiver_value_dim, contrast_dim, width, query_dim, axes, path,
                                                  response_width=response_width, finite_width=finite_width)
        self.response = None
        if response_width is not None:
            from .field_effects import FiniteEffectEncoder
            from .field_signed_receiver import ResponseMotion

            if response_fields is None:
                raise ValueError("Finite-effect flow requires the parent field chart")
            self.response = FiniteEffectEncoder(member_dim, context_dim, query_dim, axes, response_fields,
                                                contrast_dim, receiver_value_dim or 0, width=response_width,
                                                row_dim=row_dim)
            if self.signed_receiver is None:
                self.response_motion = ResponseMotion(response_width, path, finite_width=finite_width)

    @classmethod
    def from_conditions(cls, batch, *, width=96, heads=4, response_width=32):
        return cls(**field_model_dimensions(batch, width=width, heads=heads, response_width=response_width))

    def _route(self, batch, atoms, members):
        n, rows, _ = batch["rows"].shape
        owners, receivers = members.shape[1], batch["receiving"].shape[1]
        environment = batch["environment"]
        donors = owners + environment.shape[1]
        width = self.path_width
        if not len(batch["edge_index"]):
            return (members.new_zeros(n, rows, owners, width),
                    members.new_zeros(n, rows, receivers, owners), members.new_zeros(n, width))

        record, row, side, receiver, donor = batch["edge_index"].unbind(-1)
        role = (donor >= owners).long()
        all_positions = torch.cat((batch["member_positions"], environment), 1)
        senders = torch.cat((self.module_donor(members), self.environment_donor(environment)), 1)
        receiver_position = batch["receiving"][record, receiver, :self.query_dim]
        donor_position = all_positions[record, donor]
        mass = batch["edge_mass"][:, None]
        sites = torch.cat((atoms, batch["atoms"][:, :self.query_dim]), -1)
        # The fixed CSR order also defines the CUDA reduction order. The
        # cuSPARSE matrix product can accumulate the same paths in a different order.
        payloads = sites.index_select(0, batch["route_atoms"]) * batch["route_coefficients"][:, None]
        routed = torch.segment_reduce(payloads, "sum", lengths=batch["route_lengths"], unsafe=True)
        routed = routed / mass.clamp_min(1e-12)
        routed_sites, site_position = routed.split((width, self.query_dim), -1)
        geometry = self.relative_path(torch.cat((donor_position - receiver_position,
                                                 receiver_position - site_position,
                                                 donor_position - site_position), -1))
        gate = 1. + .5 * self.contrast(batch["edge_gamma"]).tanh() * batch["edge_live"][:, None]
        mass = mass * gate
        payload = silu(routed_sites + senders[record, donor] + geometry + self.side(side) + self.role(role))
        value = torch.cat((mass, mass * payload), -1)
        received = _pool(value, batch["receiver_order"], batch["receiver_lengths"])
        received = received.reshape(n, rows, receivers, 4, width + 1)
        live = received[..., 0].sum(-1) > 0
        receiver_states = silu(self.receiver_summary(_described(received).flatten(-2))
                               + self.receiver(batch["receiving"])[:, None]) * live[..., None]
        returned = silu(self.donor_return(torch.cat((payload, receiver_states[record, row, receiver]), -1)))
        summed = _pool(torch.cat((mass, mass * returned), -1), batch["donor_order"], batch["donor_lengths"])
        summed = summed.reshape(n, rows, donors, 2, width + 1)
        donor_live = summed[..., 0].sum(-1) > 0
        donor_states = silu(self.donor_summary(_described(summed).flatten(-2))) * donor_live[..., None]
        env_mean = donor_states[:, :, owners:].sum((1, 2)) / donor_live[:, :, owners:].sum((1, 2)).clamp_min(1)[:, None]
        recv_mean = receiver_states.sum((1, 2)) / live.sum((1, 2)).clamp_min(1)[:, None]
        incident = mass.new_zeros(n * rows * receivers * owners * 2)
        incident = incident.index_copy(0, batch["incident_key"], mass[batch["module_edges"], 0])
        incident = incident.reshape(n, rows, receivers, owners, 2).sum(-1)
        return donor_states[:, :, :owners], incident, env_mean + recv_mean

    def encode(self, batch):
        """Encode all valid sites, then aggregate along the available applied paths."""
        n, rows, _ = batch["rows"].shape
        free = batch["free"]
        members = self.member(torch.cat((batch["members"], batch["member_positions"],
                                         batch["axis_reference"], free), -1))
        row_context = self.row(batch["rows"].asinh()) * batch["row_valid"][..., None]
        context_at_site = row_context.flatten(0, 1)[batch["atom_rows"]]
        atoms = self.site_output(silu(self.site(batch["atoms"].asinh()) + context_at_site))
        atom_mass = batch["atom_mass"][:, None]
        pooled = torch.segment_reduce(torch.cat((atom_mass, atom_mass * atoms), -1), "sum",
                                      lengths=batch["atom_lengths"], unsafe=True)
        row_summary = (pooled[:, 1:] / pooled[:, :1].clamp_min(1e-12)).reshape(n, rows, self.path_width)
        local, incident, environment = self._route(batch, atoms, members)
        offset = batch["member_positions"][:, None] - batch["row_positions"][:, :, None]
        detail = silu(local + self.row_geometry(offset) + self.row_member(members)[:, None]
                      + (row_context + row_summary)[:, :, None])
        live = batch["row_valid"][:, :, None] & batch["member_valid"][:, None]
        scores = self.row_priority(detail).squeeze(-1).masked_fill(~live, -1.e4)
        weight = scores.softmax(1) * live
        residual = batch["rows"][..., 2, None, None]
        jacobian = batch["derivative"]
        signed = jacobian * residual
        supported = batch["derivative_available"][:, :, None, None].expand_as(jacobian)
        derivative = self.derivative(torch.stack((jacobian.asinh(), signed.asinh(), supported), -1))
        axis_state = (weight[..., None, None] * (detail[..., None, :] + derivative)).sum(1) + self.axis_identity
        direction = (signed * live[..., None]).sum(1).tanh()
        signal = self.request((weight[..., None] * detail).sum(1))
        members = self.source_exchange(
            members + signal + (self.scenario(batch["context"].asinh()) + self.ambient(environment))[:, None],
            batch["member_valid"],
        )
        to_receiver = _normalized_mass(incident)
        to_member = _normalized_mass(incident.transpose(-1, -2))
        own_weight = (to_receiver * to_member.transpose(-1, -2)).sum(-2)
        displacement = batch["member_positions"][:, :, None] - batch["member_positions"][:, None, :]
        distance = displacement.square().sum(-1)
        geometry = _normalized_mass(torch.exp(-distance) * batch["member_valid"][:, None])
        signed_axes = None
        if self.signed_receiver is not None:
            if "projected_values" not in batch:
                raise ValueError("Signed receiver requires projected values or an explicit unavailable chart")
            signed_axes = self.signed_receiver(batch, atoms, members)
        response_axes, finite_axes = self._response_condition(batch, weight)
        return FieldFlowContext(members, batch["member_valid"], axis_state, detail, weight,
                                to_receiver, to_member, own_weight, geometry, direction,
                                batch["axis_reference"], free, batch["projector"], signed_axes, response_axes,
                                finite_axes=finite_axes)

    def _response_condition(self, batch, attention):
        axes = None if self.response is None else self.response.for_request(batch["effect_request"], batch)
        return axes, None

    def velocity(self, context, state, time):
        """Share each noisy member's motion with the receivers it actually supports."""
        single = state.ndim == 3
        if single:
            state = state[:, None]
        if time.ndim == 1:
            time = time[:, None]
        tau = time[:, :, None, None].expand_as(state)
        free = context.free[:, None].expand_as(state)
        base = context.reference[:, None].expand_as(state)
        current = torch.stack((state, base, free, tau, (torch.pi * tau).sin()), -1)
        axes = context.axis_state[:, None]
        if context.chosen_axes is not None:
            axes = axes + context.chosen_axes
        if context.scale_features is not None:
            axes = axes + context.scale_features[:, :, None, None]
        axes = self.axis_motion(torch.cat((current, axes.expand(*state.shape, -1)), -1))
        axes = axes * free[..., None]
        member_motion = axes.sum(-2) / free.sum(-1, keepdim=True).clamp_min(1)
        outgoing = silu(member_motion[:, None] + context.row_member[:, :, None])
        # Multiply all draws and hidden channels against the same incident matrices.
        b, r, draws, owners, channels = outgoing.shape
        messages = outgoing.transpose(2, 3).reshape(b, r, owners, draws * channels)
        received = context.to_member @ (context.to_receiver @ messages)
        received = received.reshape(b, r, owners, draws, channels).transpose(2, 3)
        own = context.own_weight[:, :, None, :, None] * outgoing
        routed = silu(self.receiver_motion(torch.cat((received, own, received - own), -1)))
        routed = (routed * context.row_attention[:, :, None, :, None]).sum(1)
        nearby = self.geometry_motion(context.geometry[:, None] @ member_motion)
        change = self.motion_member(torch.cat((member_motion, routed, nearby), -1))
        tokens = context.members[:, None] + change
        token_mask = context.member_valid[:, None].expand(-1, draws, -1)
        exchanged = self.motion_exchange(tokens.flatten(0, 1), token_mask.flatten(0, 1)).reshape_as(tokens)
        linked = self.motion_axis(exchanged)[..., None, :].expand_as(axes)
        if self.signed_receiver is not None:
            linked = linked + self.signed_receiver.motion(context.signed_axes, state, tau, context.response_axes,
                                                          context.finite_axes)
        elif self.response is not None:
            linked = linked + self.response_motion(context.response_axes, state, tau, context.finite_axes)
        velocity, gate = self.velocity_head(torch.cat((axes, linked), -1)).unbind(-1)
        velocity = project(context.projector, (velocity + gate.sigmoid() * context.direction[:, None]) * free)
        return velocity[:, 0] if single else velocity


class ScaleConditionalFieldFlow(FieldFlow):
    """One optional request-dependent categorical scale and a shared continuous flow."""

    def __init__(self, *, scale_classes, **dimensions):
        super().__init__(**dimensions)
        self.scale_classes = tuple(scale_classes)
        if len(self.scale_classes) < 2 or len(set(self.scale_classes)) != len(self.scale_classes):
            raise ValueError("Expected distinct names for at least two edit scales")
        path = self.path_width
        # The common model and private decoder keep the original random
        # initialization sequence. At initialization all scales share a velocity.
        with torch.random.fork_rng(devices=[]):
            self.scale_gate = nn.Linear(dimensions.get("width", 96) + path, len(self.scale_classes))
            self.scale_embedding = nn.Embedding(len(self.scale_classes), path)
        nn.init.zeros_(self.scale_gate.weight)
        nn.init.zeros_(self.scale_gate.bias)
        nn.init.zeros_(self.scale_embedding.weight)

    def rollout_scale_logits(self, context):
        member_count = context.member_valid.sum(1, keepdim=True).clamp_min(1)
        members = (context.members * context.member_valid[..., None]).sum(1) / member_count
        free_count = context.free.sum((1, 2)).clamp_min(1)
        axes = (context.axis_state * context.free[..., None]).sum((1, 2)) / free_count[:, None]
        return self.scale_gate(torch.cat((members, axes), -1))

    @torch.no_grad()
    def rollout_scale_distribution(self, context, marginal=None):
        if marginal is None:
            return self.rollout_scale_logits(context).softmax(-1)
        prior = torch.as_tensor(marginal, device=context.members.device, dtype=context.members.dtype)
        if (prior.shape != (len(self.scale_classes),) or not torch.isfinite(prior).all()
                or (prior < 0).any() or prior.sum() <= 0):
            raise ValueError("The fixed marginal must give finite nonnegative mass to the configured scale classes")
        return (prior / prior.sum()).expand(len(context.members), -1)

    def sample_rollout_scale(self, context, uniform):
        from .field_scale import sample_scale

        return sample_scale(self.rollout_scale_distribution(context), uniform)

    def condition_rollout_scale(self, context, scale):
        if scale.ndim == 1:
            scale = scale[:, None]
        return context._replace(scale_features=self.scale_embedding(scale.detach()))

    def velocity(self, context, state, time):
        if context.scale_features is None:
            raise ValueError("Choose a sampled or supervised class before evaluating a scale-conditional velocity")
        return super().velocity(context, state, time)


def integrate_field_flow(model, batch, noise, *, steps=FLOW_EVALUATIONS, return_trace=False):
    """Use the identical differentiable projected integrator in fitting and inference."""
    if steps < 1:
        raise ValueError("Expected at least one integration step")
    context = batch if isinstance(batch, FieldFlowContext) else model.encode(batch)
    if context.choice_uniforms is not None and context.chosen_axes is None:
        context = model.condition(context, model.select(context, context.choice_uniforms))
    state = project(context.projector, noise)
    states, velocities = [state], []
    for step in range(steps):
        time = state.new_full((len(state),), step / steps)
        velocity = model.velocity(context, state, time)
        state = project(context.projector, state + velocity / steps)
        if return_trace:
            states.append(state)
            velocities.append(velocity)
    if return_trace:
        return state, torch.stack(states, dim=-3), torch.stack(velocities, dim=-3)
    return state
