"""Round 7 state encoding and request-independent signed response forecasts."""

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .multiregion_decisions import DecisionMixin, ProposalHead, SafeHead, ScaleHead, motion_features
from .multiregion_support import (
    MultiregionSupport, SupportedValues, analytic_lift, fit_edit_covariance, update_history,
)
from .response_network import Exchange

__all__ = [
    "CONFIGURATIONS", "MultiregionModel", "MultiregionSupport", "analytic_lift", "fit_edit_covariance", "update_history",
]


@dataclass(frozen=True)
class Recipe:
    stage: str = "response"
    treatment: str = "Mass"
    bias: str = "native"
    pair: bool = False
    physical_data: str = "mixed"
    proposal: str | None = None
    modes: int = 0
    neutral: bool = False
    adaptive: bool = False
    horizon: bool = False
    parents: tuple[str, ...] = ()


CONFIGURATIONS = {
    "Teacher_Only_Mass": Recipe(bias="none"),
    "Reduced_Bias_Mass": Recipe(bias="reduced"),
    **{f"Direct_{treatment}": Recipe(treatment=treatment) for treatment in ("Fields", "Mass", "Aligned", "Shuffled")},
    "Pair_Response_Mass": Recipe(pair=True),
    "Local_Data_Mass": Recipe(physical_data="local"),
    "Direct_Action_Mass": Recipe(stage="proposal", proposal="action", modes=3, parents=("Direct_Mass",)),
    "Single_Field_Mass": Recipe(stage="proposal", proposal="field", modes=1, parents=("Direct_Mass",)),
    "Mixture_Field_Mass": Recipe(stage="proposal", proposal="field", modes=3, parents=("Direct_Mass",)),
    "Neutral_Field_Mass": Recipe(stage="proposal", proposal="field", modes=3, neutral=True, parents=("Direct_Mass",)),
    **{
        f"Adaptive_Field_{treatment}": Recipe(
            stage="proposal", treatment=treatment, proposal="field", modes=3, neutral=True, adaptive=True,
            parents=(f"Direct_{treatment}",),
        )
        for treatment in ("Mass", "Fields", "Aligned", "Shuffled")
    },
    "Horizon_Field_Mass": Recipe(
        stage="proposal", proposal="field", modes=3, neutral=True, adaptive=True, horizon=True, parents=("Direct_Mass",),
    ),
}
for _name, _stage, _parent in (
    ("Finite_Relocation_Mass", "finite", "Adaptive_Field_Mass"),
    ("Scale_Select_Mass", "scale", "Finite_Relocation_Mass"),
    ("Safe_Relocation_Mass", "safe", "Scale_Select_Mass"),
):
    CONFIGURATIONS[_name] = replace(CONFIGURATIONS[_parent], stage=_stage, parents=(_parent,))


def _encoder(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width))


@dataclass
class ResponseState:
    members: torch.Tensor
    active: torch.Tensor
    free: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    member_features: torch.Tensor
    groups: torch.Tensor
    summary: torch.Tensor
    linear: torch.Tensor
    diagonal: torch.Tensor
    bias_linear: torch.Tensor | None
    bias_diagonal: torch.Tensor | None
    offset: torch.Tensor
    unobserved_level: torch.Tensor
    pair_factors: torch.Tensor | None
    pair_weights: torch.Tensor | None
    reduced_offset: torch.Tensor | None
    reduced_coefficients: torch.Tensor | None


@dataclass(frozen=True)
class CurrentFields:
    field: torch.Tensor
    valid: torch.Tensor
    teacher_operations: SupportedValues
    physical_operations: SupportedValues


@dataclass(frozen=True)
class MotionForecast:
    teacher_change: torch.Tensor
    level_bias: torch.Tensor
    change_bias: torch.Tensor
    physical_change: torch.Tensor
    teacher_next: torch.Tensor
    physical_next: torch.Tensor
    next_valid: torch.Tensor
    change_error: torch.Tensor
    teacher_operations: SupportedValues
    physical_operations: SupportedValues
    teacher_base_operations: SupportedValues
    physical_base_operations: SupportedValues


def _contract(motion, linear, diagonal):
    terms = motion.flatten(-2)
    basis = torch.cat((linear.flatten(-2), diagonal.flatten(-2)), -1)
    value = torch.cat((terms, terms.square()), -1) @ basis.flatten(1, -2).transpose(-2, -1)
    return value.unflatten(-1, linear.shape[1:-2])


class CompactResponse(nn.Module):
    """Predict native field changes through group-local affine spatial basis functions."""

    def __init__(self, recipe, member_dim, spatial_dim, channels, axes, basis, operations, width, heads, exchanges):
        super().__init__()
        self.recipe = recipe
        self.channels = channels
        self.axes = axes
        self.basis = basis
        self.member = _encoder(member_dim + axes, width)
        self.query = _encoder(spatial_dim + 2 * channels + 3, width)
        self.edge = _encoder(2 * spatial_dim + 3, width)
        self.edge_attention = nn.Linear(width, heads)
        self.exchanges = nn.ModuleList(Exchange(width, heads) for _ in range(exchanges))
        self.from_member = nn.Linear(width, width)
        self.from_query = nn.Linear(width, width)
        self.combine = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        embedding = 8
        self.channel = nn.Parameter(torch.randn(channels, embedding) / embedding ** 0.5)
        self.properties = nn.Linear(width, 2 * basis * axes * embedding)
        self.unobserved = nn.Linear(width, basis * channels)
        self.error = nn.Sequential(nn.Linear(width + 2 * axes + 2, width), nn.SiLU(), nn.Linear(width, operations))
        nn.init.constant_(self.error[-1].bias, -4.0)
        if recipe.bias == "native":
            self.offset = nn.Linear(width, basis * channels)
            self.bias_properties = nn.Linear(width, 2 * basis * axes * embedding)
        if recipe.bias == "reduced":
            self.operation = nn.Parameter(torch.randn(operations, width) / width ** 0.5)
            self.reduced_offset = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
            self.reduced_change = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2 * axes))
        if recipe.pair:
            self.pair_rank = 4
            self.factors = nn.Linear(width, self.pair_rank * axes)
            self.weights = nn.Linear(width, self.pair_rank * basis * channels * 2)

    def coefficients(self, features, head, free):
        coeff = head(features).unflatten(-1, (2, self.basis, self.axes, self.channel.size(-1)))
        # [base, group, member, degree, basis, axis, channel]
        coeff = coeff @ self.channel.T
        coeff = coeff.permute(0, 3, 1, 4, 6, 2, 5)
        coeff = torch.where(free[:, None, None, None, None], coeff, 0.0)
        return coeff[:, 0], coeff[:, 1] / 0.03

    def _read_features(self, support, batch, intervention):
        seen = batch["valid"].any(-1)
        available = seen & (batch["mass"][..., -1] > 0)
        if self.recipe.treatment == "Fields":
            available = torch.zeros_like(available)
        mass = torch.where(available[..., None], batch["mass"], 0.0)
        pooled_mass, read_fraction = support.grouped(mass, available[..., None])
        if self.recipe.treatment not in ("Aligned", "Shuffled") or intervention == "masked":
            shape = (seen.size(0), support.groups, batch["members"].size(1))
            return pooled_mass, mass.new_zeros(shape), read_fraction
        shares = batch["shares"]
        shuffle = intervention == "shuffled" or (intervention == "normal" and self.recipe.treatment == "Shuffled")
        if shuffle:
            shares = shares.gather(-1, batch["shuffle_index"][:, None].expand_as(shares))
        active = batch["active"][:, None]
        shares = torch.where(active, shares, 0.0)
        contrast = shares * active.sum(-1, keepdim=True) - shares.sum(-1, keepdim=True)
        shares, _ = support.grouped(contrast, active & available[..., None])
        return pooled_mass, shares, read_fraction

    def encode(self, support, batch, intervention):
        members, active = batch["members"], batch["active"]
        free = batch["free"] & active[..., None]
        values, valid = batch["values"], batch["valid"]
        means, fraction = support.grouped(values, valid)
        present = fraction.gt(0).any(-1)
        mass, shares, available = self._read_features(support, batch, intervention)
        centers = support.centers.expand(members.size(0), -1, -1)
        member_input = torch.cat((torch.where(active[..., None], members, 0.0), free), -1)
        member_features = self.member(member_input)
        groups = self.query(torch.cat((centers, means, fraction, mass), -1))
        relative = centers[:, :, None] - members[:, None, :, :centers.size(-1)]
        relative = torch.where(active[:, None, :, None], relative, 0.0)
        square = relative.square()
        read_fraction = available[:, :, None].expand(*shares.shape, 1)
        geometry = torch.cat((relative, square, square.sum(-1, keepdim=True), shares[..., None], read_fraction), -1)
        edge = self.edge(geometry)
        attention = self.edge_attention(edge).permute(0, 3, 1, 2)
        for exchange in self.exchanges:
            member_features, groups = exchange(member_features, groups, active, present, attention)
        pair = self.combine(edge + self.from_query(groups)[:, :, None] + self.from_member(member_features)[:, None])
        linear, diagonal = self.coefficients(pair, self.properties, free)
        if self.recipe.bias == "native":
            bias_linear, bias_diagonal = self.coefficients(pair, self.bias_properties, free)
            offset = support.native(self.offset(groups).unflatten(-1, (self.basis, self.channels)))
        else:
            bias_linear = bias_diagonal = None
            offset = torch.zeros_like(values)

        unobserved = support.native(self.unobserved(groups).unflatten(-1, (self.basis, self.channels)))
        summary = torch.where(present[..., None], groups, 0.0).sum(1) / present.sum(1, keepdim=True).clamp_min(1)
        factors = weights = None
        if self.recipe.pair:
            factors = self.factors(pair).unflatten(-1, (self.pair_rank, self.axes)).transpose(-3, -2)
            factors = torch.where(free[:, None, None], factors, 0.0)
            weights = self.weights(groups).unflatten(-1, (self.basis, 2 * self.channels, self.pair_rank)) / 0.03
        reduced_offset = reduced_coefficients = None
        if self.recipe.bias == "reduced":
            context = support.operation_group @ groups + self.operation
            reduced_offset = self.reduced_offset(context).squeeze(-1)
            operation_pairs = torch.einsum("og,bgnw->bonw", support.operation_group, pair)
            reduced_coefficients = self.reduced_change(operation_pairs + self.operation[:, None])
            reduced_coefficients = reduced_coefficients.unflatten(-1, (2, self.axes)).transpose(-3, -2)
            reduced_coefficients = torch.where(free[:, None, None], reduced_coefficients, 0.0)

        return ResponseState(
            members, active, free, values, valid, member_features, groups, summary, linear, diagonal,
            bias_linear, bias_diagonal, offset, unobserved, factors, weights, reduced_offset, reduced_coefficients,
        )

    def interaction(self, state, motion):
        factors = state.pair_factors
        batch, groups, rank, members, axes = factors.shape
        projected = motion.transpose(1, 2) @ factors.permute(0, 3, 4, 1, 2).flatten(-2)
        by_member = projected.unflatten(-1, (groups, rank))
        by_member = by_member.reshape(batch, members, motion.size(1), groups, rank)
        cross = 0.5 * (by_member.sum(1).square() - by_member.square().sum(1))
        cross = (state.pair_weights[:, None] * cross[..., None, None, :]).sum(-1)
        multiple = motion.ne(0).any(-1).sum(-1) > 1
        return torch.where(multiple[..., None, None, None], cross, 0.0)

    def reduced_change_prediction(self, state, motion):
        linear = state.reduced_coefficients[:, :, 0]
        diagonal = state.reduced_coefficients[:, :, 1] / 0.03
        return _contract(motion, linear, diagonal)


class FiniteMotion(nn.Module):
    """A permutation-equivariant residual conditioned on the proposed geometry."""

    def __init__(self, member_dim, spatial_dim, channels, axes, basis, operations, width):
        super().__init__()
        self.spatial_dim = spatial_dim
        self.axes = axes
        self.channels = channels
        self.basis = basis
        self.moved = _encoder(member_dim + 2 * axes + 6, width)
        self.from_group = nn.Linear(width, width)
        self.output = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, basis * channels * 2))
        self.error = nn.Linear(width, operations)
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        nn.init.zeros_(self.error.weight)
        nn.init.zeros_(self.error.bias)

    @staticmethod
    def geometry_summary(position, active):
        d2 = (position.unsqueeze(-2) - position.unsqueeze(-3)).square().sum(-1)
        identity = torch.eye(position.size(-2), dtype=torch.bool, device=position.device)
        pair = active[:, None, :, None] & active[:, None, None, :] & ~identity
        nearest = torch.where(pair, d2, 4.0).amin(-1)
        total = torch.where(pair, d2, 0.0).sum(-1) / pair.sum(-1).clamp_min(1)
        nearby = torch.where(pair, torch.exp(-24.0 * d2), 0.0).sum(-1)
        return torch.stack((nearest, total, nearby), -1)

    def forward(self, support, state, motion):
        batch, actions, count, _ = motion.shape
        members = state.members[:, None].expand(-1, actions, -1, -1)
        before = members[..., :self.spatial_dim]
        after = before + motion[..., :self.spatial_dim]
        next_editable = members[..., :self.axes] + motion
        levels = torch.cat((next_editable, members[..., self.axes:]), -1)
        geometry = torch.cat((
            self.geometry_summary(before, state.active), self.geometry_summary(after, state.active),
        ), -1)
        features = self.moved(torch.cat((levels, members[..., :self.axes], motion, geometry), -1))
        features = features + state.member_features[:, None]
        features = torch.where(state.active[:, None, :, None], features, 0.0)
        distance = (support.centers[None, None, :, None] - after[..., None, :, :]).square().sum(-1)
        attention = (-24.0 * distance).masked_fill(~state.active[:, None, None], -1e9).softmax(-1)
        groups = attention.flatten(0, 1) @ features.reshape(batch * actions, count, -1)
        groups = groups.unflatten(0, (batch, actions)) + self.from_group(state.groups[:, None])
        residual = self.output(groups).unflatten(-1, (self.basis, 2 * self.channels))
        summary = features.sum(-2) / state.active.sum(-1).clamp_min(1)[:, None, None]
        scale_squared = motion.square().sum((-2, -1)) / state.free.sum((-1, -2)).clamp_min(1)[:, None]
        gate = scale_squared / (scale_squared + 0.05 ** 2)
        return residual * gate[..., None, None, None], self.error(summary) * gate[..., None]


class MultiregionModel(DecisionMixin, nn.Module):
    """A selected Round 7 recipe with its frozen ancestry and fresh trainable stage."""

    def __init__(
        self, configuration, *, member_dim, spatial_dim, channels, axes, support, seed=0, width=64, heads=4, exchanges=1,
    ):
        super().__init__()
        self.configuration = configuration
        self.recipe = CONFIGURATIONS[configuration]
        self.seed = seed
        self.support = support
        self.axes = axes
        self.spatial_dim = spatial_dim
        self.channels = channels
        self.has_physical_field = self.recipe.bias == "native"
        self.proposal = self.finite = self.scale = self.safe = None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.response = CompactResponse(
                self.recipe, member_dim, spatial_dim, channels, axes, support.basis_size, support.operations_count,
                width, heads, exchanges,
            )
            if self.recipe.proposal:
                torch.random.default_generator.manual_seed(seed + 1009)
                self.proposal = ProposalHead(
                    width, support.outputs, axes, self.recipe.modes, self.recipe.proposal, self.recipe.horizon,
                )
            if self.recipe.stage in ("finite", "scale", "safe"):
                torch.random.default_generator.manual_seed(seed + 2017)
                self.finite = FiniteMotion(
                    member_dim, spatial_dim, channels, axes, support.basis_size, support.operations_count, width,
                )
            if self.recipe.stage in ("scale", "safe"):
                torch.random.default_generator.manual_seed(seed + 3019)
                self.scale = ScaleHead(width, axes, member_dim, support.outputs)
            if self.recipe.stage == "safe":
                torch.random.default_generator.manual_seed(seed + 4021)
                self.safe = SafeHead(width, support.outputs)
        for name in ("response", "proposal", "finite", "scale", "safe"):
            module = getattr(self, name)
            if module is not None:
                module.requires_grad_(name == self.recipe.stage)
        self.train()

    def load_parents(self, parents):
        """Copy fitted ancestry, keeping the current stage's initialized tensors."""
        if set(parents) != set(self.recipe.parents):
            raise ValueError(f"{self.configuration} requires fitted parents {self.recipe.parents}")
        for name in self.recipe.parents:
            parent = parents[name]
            if parent.configuration != name or parent.seed != self.seed:
                raise ValueError(f"{self.configuration} requires {name} from the same seed")
            for component in ("response", "proposal", "finite", "scale"):
                predecessor = getattr(parent, component)
                if component != self.recipe.stage and predecessor is not None:
                    getattr(self, component).load_state_dict(predecessor.state_dict())
        return self

    def train(self, mode=True):
        super().train(mode)
        for name in ("response", "proposal", "finite", "scale", "safe"):
            module = getattr(self, name)
            if module is not None and name != self.recipe.stage:
                module.eval()
        return self

    def encode_state(self, batch, intervention="normal"):
        """Encode only current public fields, member geometry and optional routed read evidence."""
        if intervention not in ("normal", "aligned", "masked", "shuffled"):
            raise ValueError(f"Unknown member correspondence intervention {intervention!r}")
        return self.response.encode(self.support, batch, intervention)

    def current(self, state):
        """Apply the fixed bias model to the current reading or to its reduced primitives."""
        teacher = self.support.operations(state.values, state.valid)
        field = state.values - state.offset
        physical = self.support.operations(field, state.valid)
        if state.reduced_offset is not None:
            physical = SupportedValues(teacher.values - state.reduced_offset, teacher.valid)
        return CurrentFields(field, state.valid, teacher, physical)

    def native_jacobian(self, state, *, physical=True):
        """Decode the exact derivative at hold in standardized field units."""
        coefficient = state.linear
        if physical and state.bias_linear is not None:
            coefficient = coefficient - state.bias_linear
        return self.support.native(coefficient.flatten(-3)).unflatten(-1, coefficient.shape[-3:])

    def predict(self, state, motion, next_valid=None, *, interaction=True, use_finite=True):
        """Forecast from accepted commands, without future fields, actions or success labels."""
        motion = torch.where(state.free[:, None], motion, 0.0)
        coefficients = _contract(motion, state.linear, state.diagonal)
        if state.bias_linear is None:
            bias = torch.zeros_like(coefficients)
        else:
            bias = _contract(motion, state.bias_linear, state.bias_diagonal)
        packed = torch.cat((coefficients, bias), -1)
        if interaction and state.pair_factors is not None:
            packed = packed + self.response.interaction(state, motion)
        scale = motion_features(motion, state.free, self.spatial_dim)
        summary = state.summary[:, None].expand(-1, motion.size(1), -1)
        error = self.response.error(torch.cat((summary, scale), -1))
        if use_finite and self.finite is not None:
            residual, finite_error = self.finite(self.support, state, motion)
            packed = packed + residual
            error = error + finite_error
        teacher_change, change_bias = self.support.native(packed).split(self.channels, dim=-1)
        physical_change = teacher_change - change_bias
        if next_valid is None:
            next_valid = state.valid[:, None].expand_as(teacher_change)
        base = torch.where(state.valid, state.values, state.unobserved_level)
        teacher_next = base[:, None] + teacher_change
        physical_next = teacher_next - state.offset[:, None] - change_bias
        current = self.current(state)
        teacher_operations = self.support.operations(teacher_next, next_valid)
        physical_operations = self.support.operations(physical_next, next_valid)
        if state.reduced_offset is not None:
            correction = state.reduced_offset[:, None] + self.response.reduced_change_prediction(state, motion)
            physical_operations = SupportedValues(teacher_operations.values - correction, teacher_operations.valid)
        return MotionForecast(
            teacher_change, state.offset, change_bias, physical_change, teacher_next, physical_next, next_valid,
            F.softplus(error), teacher_operations, physical_operations, current.teacher_operations,
            current.physical_operations,
        )
