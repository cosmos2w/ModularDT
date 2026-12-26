"""Carry signed field requests and detached donor messages to motion coordinates."""

import torch
from torch import nn
from torch.nn.functional import silu

from .inventory_network import mlp
from .joint_network import _pool


class ResponseMotion(nn.Module):
    """Combine signed response summaries, axis probes, time and noisy motion."""

    def __init__(self, width, path, *, finite_width=0):
        super().__init__()
        self.output = mlp(5 * width + 2, width, path)
        self.finite = None
        if finite_width:
            with torch.random.fork_rng(devices=[]):
                self.finite = nn.Linear(finite_width, path, bias=False)
            nn.init.zeros_(self.finite.weight)

    def forward(self, features, state, time, finite=None):
        condition = features[:, None].expand(*state.shape, -1)
        output = self.output(torch.cat((condition, state[..., None], time[..., None]), -1))
        if self.finite is not None:
            output = output + self.finite(finite)[:, None]
        return output


class SignedReceiver(nn.Module):
    """The extra branch starts at zero, leaving the shared flow intact."""

    def __init__(self, value_dim, heads, member_dim, query_dim, axes, path, width=32, response_width=None,
                 finite_width=0):
        super().__init__()
        self.width = width
        self.value = nn.Linear(value_dim, width, bias=False)
        self.site = nn.Linear(path, width)
        self.offset = nn.Linear(2 * query_dim, width)
        self.member = nn.Linear(member_dim, width)
        self.relation = nn.Linear(heads + 3, width)
        self.axis = nn.Linear(axes, width, bias=False)
        self.receiver = nn.Linear(width, width)
        self.own = nn.Linear(width, width)
        self.sides = nn.Linear(2 * width, width)
        self.noisy = nn.Linear(2, width)
        self.output = nn.Linear(width, path, bias=False)
        nn.init.zeros_(self.output.weight)
        self.response_motion = (None if response_width is None else
                                ResponseMotion(response_width, path, finite_width=finite_width))

    def forward(self, batch, sites, members):
        n, owners, _ = members.shape
        axes = batch["free"].shape[-1]
        rows = batch["rows"].shape[1]
        receivers = batch["receiving"].shape[1]
        module = batch["module_edges"]
        if not len(module):
            return members.new_zeros(n, owners, axes, self.width)
        record, row, _, receiver, donor = batch["edge_index"][module].unbind(-1)
        position = batch["member_positions"][record, donor]
        center = batch["receiving"][record, receiver, :-1]
        mass = batch["edge_mass"][module, None]
        live = batch["edge_live"][module, None]
        gamma = batch["edge_gamma"][module] * live
        # Compute head projections once per member. Each edge sees one fixed
        # donor message, so contracting its demand-weighted sites first is exact.
        values = self.value(batch["projected_values"])[record, donor]
        if "projected_values_available" in batch:
            values = values * batch["projected_values_available"][record, donor, None, None]
        message = (values * gamma[..., None]).sum(1)
        atoms = batch["atoms"]
        # Public atom suffix: value, coefficient, measure, importance, desired,
        # positive part, negative part, preference flag, availability, product.
        residual = batch["rows"][..., 2].flatten()[batch["atom_rows"]]
        desired = torch.where(atoms[:, -3].bool(), atoms[:, -6], residual * atoms[:, -9].sign())
        payload = torch.cat((desired[:, None], sites, atoms[:, :center.shape[-1]]), -1)
        routed = payload.index_select(0, batch["route_atoms"]) * batch["route_coefficients"][:, None]
        summed = torch.segment_reduce(routed, "sum", lengths=batch["route_lengths"], unsafe=True)
        average = summed[module] / mass.clamp_min(1e-12)
        demand, local, query = average.split((1, sites.shape[-1], center.shape[-1]), dim=1)
        edge = (self.site(local) + self.member(members[record, donor])
                + self.offset(torch.cat((position - center, center - query), -1))
                + self.relation(torch.cat((gamma, live, mass.log1p(), demand), -1))
                + demand * message)
        basis = self.axis(torch.eye(axes, device=edge.device, dtype=edge.dtype))
        detailed = silu(edge[:, None] + basis)
        # Return the actual receiving group and each donor's own contribution
        # separately for either sign. No additional forward exchange is inferred.
        def reduce(values, label):
            data = torch.cat((mass, mass * values.flatten(1)), -1)
            pooled = _pool(data, batch[f"signed_{label}_order"], batch[f"signed_{label}_lengths"])
            return pooled[:, :1], (pooled[:, 1:] / pooled[:, :1].clamp_min(1e-12)).view(-1, axes, self.width)

        _, received = reduce(detailed, "receiver")
        side = batch["edge_index"][module, 2]
        group = ((record * rows + row) * receivers + receiver) * 2 + side
        returned = silu(self.own(detailed) + self.receiver(received[group]))
        weight, features = reduce(returned, "member")
        weight = weight.view(n, rows, owners, 2, 1, 1)
        features = features.view(n, rows, owners, 2, axes, self.width)
        pooled = (features * weight).sum(1) / weight.sum((1, 3))[:, :, None].clamp_min(1e-12)
        reduced = self.sides(pooled.transpose(2, 3).flatten(-2))
        return reduced * (weight.sum((1, 3)) > 0)

    def motion(self, features, state, time, response=None, finite=None):
        details = features[:, None] + self.noisy(torch.stack((state, time), -1))
        motion = self.output(silu(details))
        if self.response_motion is not None:
            motion = motion + self.response_motion(response, state, time, finite)
        return motion
