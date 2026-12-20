"""Conditional joint proposals with explicit signed row, receiver, donor and axis messages."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import silu

from .inventory_network import Exchange, mean_set, mlp

FLOW_EVALUATIONS = 8


class JointContext(NamedTuple):
    tokens: torch.Tensor
    pooled: torch.Tensor
    valid: torch.Tensor
    rows: torch.Tensor
    row_valid: torch.Tensor
    row_donors: torch.Tensor
    jacobian: torch.Tensor
    residual: torch.Tensor
    supported: torch.Tensor
    margins: torch.Tensor
    geometry: torch.Tensor


class JointAction(NamedTuple):
    tokens: torch.Tensor
    axes: torch.Tensor
    direction: torch.Tensor
    final: torch.Tensor
    active: torch.Tensor
    reference: torch.Tensor
    projector: torch.Tensor


def _pool(values, order, lengths):
    return torch.segment_reduce(values.index_select(0, order), "sum", lengths=lengths, axis=0, unsafe=True)


def project(projector, values):
    """Apply the adapter's affine tangent projection along the member and axis coordinates."""
    shape = values.shape
    if values.ndim == 4:
        flattened = values.flatten(-2).transpose(1, 2)
        return (projector @ flattened).transpose(1, 2).reshape(shape)
    return (projector @ values.flatten(1).unsqueeze(-1)).reshape(shape)


def model_dimensions(arrays, *, width=96, heads=4):
    return dict(member_dim=arrays["members"].shape[-1], global_dim=arrays["context"].shape[-1],
                group_dim=arrays["groups"].shape[-1], term_dim=arrays["edge_terms"].shape[-1],
                environment_dim=arrays["environment_nodes"].shape[-1], neutral_dim=arrays["neutral"].shape[-1],
                environment_donor_dim=arrays.get("environment_donors", arrays["environment_nodes"]).shape[-1],
                query_dim=arrays["group_xy"].shape[-1], axes=arrays["free"].shape[-1], width=width, heads=heads)


class JointFlow(nn.Module):
    """One permutation-equivariant model for inventory and joint continuous actions."""

    def __init__(self, member_dim, global_dim, group_dim, term_dim, environment_dim, neutral_dim,
                 query_dim, axes, width=96, heads=4, environment_donor_dim=None):
        super().__init__()
        path = width // 4
        self.member = mlp(member_dim, width, width)
        self.scenario = mlp(global_dim, width, width)
        self.request = mlp(group_dim, width, width)
        self.neutral = mlp(neutral_dim, path, width)
        self.receiving = nn.Linear(environment_dim, path)
        self.module_sending = nn.Linear(member_dim, path)
        donor_dim = environment_dim if environment_donor_dim is None else environment_donor_dim
        self.environment_sending = nn.Linear(donor_dim, path)
        self.term = nn.Linear(term_dim, path, bias=False)
        self.route_row = nn.Linear(width, path)
        self.sign = nn.Embedding(2, path)
        self.role = nn.Embedding(2, path)
        self.edge = nn.Linear(path + 2, path)
        self.update_receiver = mlp(4 * (path + 2), path, path)
        self.receiver_context = nn.Linear(path, path)
        self.return_to_donor = nn.Linear(path * 3 + 2, path)
        self.donor_context = nn.Linear(2 * (path + 2), path)
        self.environment_context = nn.Linear(path, width)
        self.route_member = nn.Linear(path, width)
        self.distance = mlp(query_dim, path, path)
        self.source_exchange = Exchange(width, heads)
        self.source_norm = nn.LayerNorm(width)
        self.hold = nn.Linear(width, 1)
        self.inventory_head = mlp(width, width, 4)
        self.removal = nn.Linear(width, 2)
        self.axis_identity = nn.Parameter(torch.empty(axes, path))
        nn.init.normal_(self.axis_identity, std=0.15)
        self.source_axis = nn.Linear(path + 6, path)
        self.row_axis = nn.Linear(path * 3 + 6, path)
        self.row_priority = nn.Linear(path, 1)
        self.axis_motion = mlp(path + 5, path, path)
        self.motion_member = nn.Linear(path, width)
        self.motion_exchange = Exchange(width, heads)
        self.velocity_head = mlp(path * 2, path, 2)
        self.motion_axis = nn.Linear(width, path)

    def encode(self, source, scales):
        """Use the applied paths before pooling row-specific signals for an editable owner."""
        valid = source["valid"]
        row_valid = source["group_valid"]
        members = self.member(source["members"])
        rows = self.request(source["groups"]) * row_valid[..., None]
        environment = source["environment_nodes"]
        receiver = self.receiving(environment)
        donor = torch.cat((self.module_sending(source["members"]),
                           self.environment_sending(source.get("environment_donors", environment))), 1)
        count = members.shape[1]
        n_receivers = receiver.shape[1]
        n_rows = rows.shape[1]
        supported = source["supported"] & row_valid
        if scales.ndim == 3:
            scales = scales[:, None]
        jacobian = source["jacobian"] * scales
        incumbent = source["present"][..., None] & source["free"]
        source_jacobian = jacobian * incumbent[:, None]
        if "source_projector" in source:
            source_jacobian = project(source["source_projector"], source_jacobian)
        axis_features = self._physical_features(source_jacobian, source["residual"], source["margins"], supported)
        axis_ids = self.axis_identity.expand(*source_jacobian.shape, -1)
        axis_messages = silu(self.source_axis(torch.cat((axis_ids, axis_features), -1))) * incumbent[:, None, :, :, None]
        source_direction = axis_messages.sum(3) / incumbent.sum(2).clamp_min(1)[:, None, :, None]
        source_direction = source_direction * row_valid[..., None, None]
        all_directions = nn.functional.pad(source_direction, (0, 0, 0, donor.shape[1] - count))
        record, edge_row, sign, address, owner = source["edge_index"].unbind(-1)
        role = (owner >= count).long()
        mass = source["edge_mass"][..., None] * source["edge_valid"][..., None]
        mass_features = torch.cat((mass.log1p(), mass > 0), -1)
        terms = self.term(source["edge_terms"])
        receiver_gate = 1.0 + receiver[record, address].tanh()
        sender = donor[record, owner] + all_directions[record, edge_row, owner]
        payload = self.edge(torch.cat((silu(terms * receiver_gate + self.route_row(rows)[record, edge_row]
                                          + sender + self.sign(sign) + self.role(role)), mass_features), -1))
        value = torch.cat((mass, payload * mass), -1)
        width = payload.shape[-1]
        received = _pool(value, source["receiver_order"], source["receiver_lengths"])
        received = received.reshape(len(rows), n_rows, n_receivers, 4, width + 1)
        strength, features = received.split((1, width), -1)
        described = torch.cat((features / (strength + 1e-6), strength.log1p(), strength > 0), -1)
        per_row = self.update_receiver(described.flatten(-2))
        receiver_live = strength.sum(-2) > 0
        per_row = per_row * receiver_live
        cross_rows = per_row.sum(1) / receiver_live.sum(1).clamp_min(1)
        normalized = per_row + self.receiver_context(cross_rows)[:, None] + receiver[:, None]
        incoming = normalized[record, edge_row, address]
        returned = self.return_to_donor(torch.cat((incoming, payload, sender, mass_features), -1))
        returns = torch.cat((mass, silu(returned) * mass), -1)
        balances = _pool(returns, source["donor_order"], source["donor_lengths"])
        balances = balances.reshape(len(rows), n_rows, donor.shape[1], 2, width + 1)
        strength, features = balances.split((1, width), -1)
        sides = torch.cat((features / (strength + 1e-6), strength.log1p(), strength > 0), -1)
        row_donors = self.donor_context(sides.flatten(-2)) * (strength.sum(-2) > 0)

        local = row_donors[:, :, :count]
        row_count = row_valid.sum(1, keepdim=True).clamp_min(1)[..., None]
        receiver_mean = (per_row * receiver_live).sum((1, 2)) / receiver_live.sum((1, 2)).clamp_min(1)
        env_live = strength[:, :, count:].sum(-2) > 0
        env_mean = row_donors[:, :, count:].sum((1, 2)) / env_live.sum((1, 2)).clamp_min(1)
        neutral = mean_set(self.neutral(source["neutral"]), source["neutral_valid"])
        common = self.source_norm(self.scenario(source["context"]) + neutral
                                  + self.environment_context(receiver_mean + env_mean))
        relative = source["member_query_xy"][:, None] - source["group_xy"][:, :, None]
        geometry = self.distance(relative)
        member_signals = (local + source_direction).sum(1) / row_count
        tokens = self.source_exchange(members + common[:, None] + self.route_member(member_signals), valid)
        pooled = self.source_norm(mean_set(tokens, valid) + mean_set(rows, row_valid) + common)
        return JointContext(tokens, pooled, valid, self.route_row(rows), row_valid, local, jacobian,
                            source["residual"], supported, source["margins"], geometry)

    @staticmethod
    def _physical_features(jacobian, residual, margins, supported):
        jacobian = jacobian * supported[..., None, None]
        r = residual[..., None, None].expand_as(jacobian)
        signed = jacobian * r
        support = supported[..., None, None].expand_as(jacobian)
        margin = margins[..., None, None, :].expand(*jacobian.shape, 2)
        return torch.cat((torch.stack((jacobian.asinh(), signed.asinh(), r.asinh(), support), -1), margin.asinh()), -1)

    def prepare_action(self, context, final, active, reference, projector):
        """Build one action's row-specific physical derivatives in its actual free tangent."""
        b, r, m, a = context.jacobian.shape
        jacobian = project(projector, context.jacobian) * context.supported[..., None, None]
        signed = jacobian * context.residual[..., None, None]
        physical = self._physical_features(jacobian, context.residual, context.margins, context.supported)
        axis = self.axis_identity[None, None, None, :, :].expand(b, r, m, a, -1)
        local = (context.row_donors + context.geometry)[:, :, :, None, :].expand_as(axis)
        rows = context.rows[:, :, None, None].expand_as(axis)
        messages = silu(self.row_axis(torch.cat((local, rows, axis, physical), -1)))
        priority = self.row_priority(messages).squeeze(-1).masked_fill(~context.row_valid[..., None, None], -1e4)
        weight = priority.softmax(1) * context.row_valid[..., None, None]
        axes = (messages * weight[..., None]).sum(1) + self.axis_identity
        # The raw signed direction is still local to an axis; nonlinear row summaries cannot erase its sign.
        direction = (signed * context.row_valid[..., None, None]).sum(1).tanh()
        encoded = JointAction(context.tokens, axes, direction, final, active, reference, projector)
        return encoded

    def velocity(self, action, state, time):
        """Mix the current noisy state across survivors at every flow evaluation."""
        tau = time[:, None, None].expand_as(state)
        phase = torch.stack((tau, (torch.pi * tau).sin()), -1)
        features = torch.cat((torch.stack((state, action.reference, action.active), -1), phase, action.axes), -1)
        axes = self.axis_motion(features) * action.active[..., None]
        member = (axes.sum(2) / action.active.sum(2, keepdim=True).clamp_min(1))
        tokens = self.motion_exchange(action.tokens + self.motion_member(member), action.final)
        linked = self.motion_axis(tokens)[:, :, None].expand_as(axes)
        residual, gate = self.velocity_head(torch.cat((axes, linked), -1)).unbind(-1)
        velocity = (residual + gate.sigmoid() * action.direction) * action.active
        return project(action.projector, velocity)


def integrate(model, context, final, active, reference, projector, noise, *, return_trace=False):
    """Use the same differentiable eight evaluations in training and public generation."""
    action = model.prepare_action(context, final, active, reference, projector)
    state = project(projector, noise)
    states, velocities = [state], []
    for index in range(FLOW_EVALUATIONS):
        time = state.new_full((state.shape[0],), index / FLOW_EVALUATIONS)
        velocity = model.velocity(action, state, time)
        state = state + velocity / FLOW_EVALUATIONS
        if return_trace:
            states.append(state)
            velocities.append(velocity)
    if return_trace:
        return state, torch.stack(states, 1), torch.stack(velocities, 1)
    return state
