"""Joint source-address conditioning, discrete set scores and an equivariant velocity."""

from typing import NamedTuple

import torch
from torch import nn

CONFIGURATIONS = {
    "Geometry_Field_Flow": ("Geometry", "Straight"),
    "Mass_Field_Flow": ("Mass", "Straight"),
    "Member_Field_Flow": ("Member", "Straight"),
    "Routed_Field_Flow": ("Routed", "Straight"),
    "Reassigned_Field_Flow": ("Reassigned", "Straight"),
    "Routed_Path_Flow": ("Routed", "Routed"),
    "Isospectral_Path_Flow": ("Routed", "Isospectral"),
    "Geometry_Path_Flow": ("Routed", "Geometry"),
}


class Context(NamedTuple):
    tokens: torch.Tensor
    pooled: torch.Tensor
    mask: torch.Tensor


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, outputs))


class Exchange(nn.Module):
    """Shared attention on an unordered set with no sequence positions."""

    def __init__(self, width, heads):
        super().__init__()
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.update = mlp(width, width * 2, width)
        self.norm = nn.LayerNorm(width)
        self.post = nn.LayerNorm(width)

    def forward(self, x, mask):
        message, _ = self.attend(x, x, x, key_padding_mask=~mask, need_weights=False)
        x = self.norm(x + message)
        return self.post(x + self.update(x)) * mask[:, :, None]


def mean_set(features, valid):
    return (features * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class InventoryHeads(nn.Module):
    """Common decisions and velocity for separately encoded source conditions."""

    def _init_inventory_heads(self, max_members, width, heads):
        self.max_members = max_members
        self.hold = nn.Linear(width, 1)
        self.inventory = mlp(width, width, 4)
        self.subset = mlp(width * 2 + 3, width, 1)
        self.resources = mlp(width + 2, width, width)
        self.power_member = nn.Linear(width, 1)
        self.power_count = nn.Linear(width, max_members + 1)
        self.position = mlp(width + 2, width, 4)
        self.moving = mlp(15, width, width)
        self.moving_exchange = Exchange(width, heads)
        self.velocity_head = mlp(width, width, 3)
        masks = torch.arange(2**max_members)[:, None].bitwise_right_shift(torch.arange(max_members)) & 1
        self.register_buffer("subsets", masks.float(), persistent=False)
        self.register_buffer("subset_size", masks.sum(1), persistent=False)

    def set_score(self, context, occupied, patterns):
        """Score physical survivor/vacancy sets with one head for both hardware laws."""
        members, pooled, _ = context
        kept = patterns.float()
        chosen = kept @ members
        retained = (kept * occupied[:, None]).sum(-1)
        removed = occupied.sum(1, keepdim=True) - retained
        new = kept.sum(-1) - retained
        sizes = torch.stack((removed, new, retained / self.max_members), -1)
        selected = chosen / kept.sum(-1, keepdim=True).clamp_min(1)
        return self.subset(torch.cat((selected, pooled[:, None].expand_as(selected), sizes), -1)).squeeze(-1)

    def activity_features(self, context, final, occupied):
        flags = torch.stack((final, occupied), -1)
        members = self.resources(torch.cat((context.tokens, flags), -1))
        return members + mean_set(members, final)[:, None]

    def power_scores(self, features, final):
        logits = self.power_member(features[:, :-1]).squeeze(-1)
        count = self.power_count(mean_set(features, final))
        return logits @ self.subsets.T + count[:, self.subset_size]

    def position_scores(self, features, power):
        count = power.sum(1, keepdim=True).expand_as(power) / self.max_members
        return self.position(torch.cat((features, power[..., None], count[..., None]), -1))

    def velocity(self, context, final, active, reference, state, time):
        """Recompute interactions at the current noisy displacement on every call."""
        t = time[:, None, None].expand(-1, state.shape[1], 1)
        phase = torch.cat((t, (torch.pi * t).sin()), -1)
        inputs = torch.cat((state, reference, (reference + state).tanh(), active, final[..., None], phase), -1)
        tokens = context.tokens + self.moving(inputs)
        return self.velocity_head(self.moving_exchange(tokens, context.mask))


class InventoryFlow(InventoryHeads):
    """Source members include possible vacancy slots with no observed donor edge."""

    def __init__(self, member_dim, global_dim, group_dim, address_dim, max_members=12, width=96, heads=4):
        super().__init__()
        self.member = mlp(member_dim, width, width)
        self.scenario = mlp(global_dim, width, width)
        self.request = mlp(group_dim, width, width)
        self.address = mlp(address_dim + 2, width // 2, width)
        self.update_address = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.LayerNorm(width))
        self.route = nn.Linear(2 * width + 2, width)
        self.source_exchange = Exchange(width, heads)
        self.global_norm = nn.LayerNorm(width)
        self._init_inventory_heads(max_members, width, heads)

    def encode(self, source):
        """Send signed requests through the observed routes to individual members."""
        valid, group_mask = source["valid"], source["group_valid"]
        members = self.member(source["members"])
        scenario = self.scenario(source["context"])
        group = self.request(source["groups"]) * group_mask[..., None]
        # [batch, group, sign, receiver, member]. Keep both signs through the read.
        route = source["routes"]
        batch, groups, _, receivers, slots = route.shape
        weights = route.flatten(1, 3)
        mass = weights.sum(-1, keepdim=True)
        donor = torch.bmm(weights, members) / mass.clamp_min(1e-6)
        side = source["environment"].flatten(1, 3)
        local = self.address(torch.cat((side, mass, mass.sqrt()), -1))
        demands = group[:, :, None, None].expand(-1, -1, 2, receivers, -1).flatten(1, 3)
        message = self.update_address(local + donor + demands + scenario[:, None])
        # Weak absolute paths retain their scale. E-only receivers still send context.
        pair = weights.view(batch, groups, 2, receivers, slots).transpose(1, 2).flatten(2, 3)
        value = message.view(batch, groups, 2, receivers, -1).transpose(1, 2).flatten(2, 3)
        read = pair.transpose(-1, -2) @ value
        strength = pair.sum(2)
        read = torch.cat((read / (strength[..., None] + .01), strength[..., None]), -1)
        joint = self.route(read.transpose(1, 2).flatten(2))
        e_weight = side[:, :, 0:1]
        env = (message * e_weight).sum(1) / e_weight.sum(1).clamp_min(.01)
        common = self.global_norm(scenario + mean_set(group, group_mask) + env)
        tokens = self.source_exchange(members + joint + common[:, None], valid)
        pooled = self.global_norm(mean_set(tokens, valid) + common)
        return Context(tokens, pooled, valid)
