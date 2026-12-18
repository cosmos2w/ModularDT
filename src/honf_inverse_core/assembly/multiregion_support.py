"""Case-supplied spatial support, exact operation algebra, and field allocation."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SupportedValues:
    values: torch.Tensor
    valid: torch.Tensor


class MultiregionSupport(nn.Module):
    """Fixed maps over unique native locations in standardized physical channel units."""

    def __init__(
        self, *, positions, group_index, field_groups, field_weight, label_mask,
        reduction, proposal_block, product_channels, moment_rows,
        operation_linear, operation_product, operation_constant, operation_rows,
    ):
        super().__init__()
        sites, spatial_dim = positions.shape
        operations, _, channels = operation_linear.shape
        rows = reduction.size(0)
        products = product_channels.size(0)
        if group_index.shape != (sites,) or field_groups.shape != (sites,) or field_weight.shape != (sites,):
            raise ValueError("Each native site needs a response group, a loss group and a quadrature weight")
        if label_mask.shape != (sites, channels) or reduction.shape != (rows, sites):
            raise ValueError("Native masks and row quadrature must share the same location order")
        if (
            operation_linear.shape != (operations, sites, channels)
            or operation_product.shape != (operations, sites, products)
            or operation_constant.shape != (operations,)
            or operation_rows.shape != (operations, rows, channels + products)
        ):
            raise ValueError("Operations and proposal rows must share native channel and product definitions")
        if proposal_block.shape != (rows,) or moment_rows.shape != (rows, products):
            raise ValueError("Supply one support block and product mask for each proposal row")
        for name, value in (
            ("positions", positions), ("group_index", group_index), ("label_mask", label_mask),
            ("reduction", reduction), ("product_channels", product_channels), ("moment_rows", moment_rows),
            ("operation_linear", operation_linear), ("operation_product", operation_product),
            ("operation_constant", operation_constant), ("operation_rows", operation_rows),
        ):
            self.register_buffer(name, value, persistent=False)

        group_membership = F.one_hot(group_index).T.to(positions.dtype)
        pool = group_membership * field_weight
        pool = pool / pool.sum(-1, keepdim=True).clamp_min(torch.finfo(pool.dtype).tiny)
        centers = pool @ positions
        relative = positions - centers[group_index]
        deviation = (pool @ relative.square()).sqrt()
        scaled_relative = relative / deviation.clamp_min(1e-6)[group_index]
        local_basis = torch.cat((torch.ones_like(positions[:, :1]), scaled_relative), -1)
        basis = (group_membership.T[..., None] * local_basis[:, None]).flatten(1)
        field_reduction = F.one_hot(field_groups).T.to(positions.dtype) * field_weight
        proposal_group = reduction @ group_membership.T
        blocks = F.one_hot(proposal_block).T.to(positions.dtype)
        operation_site_weight = operation_linear.abs().sum(-1) + operation_product.abs().sum(-1)
        operation_group = operation_site_weight @ group_membership.T
        operation_group = operation_group / operation_group.sum(-1, keepdim=True).clamp_min(1e-12)
        required = operation_linear.ne(0)
        for product, (first, second) in enumerate(product_channels.tolist()):
            used = operation_product[..., product].ne(0)
            required[..., first] |= used
            required[..., second] |= used
        for name, value in (
            ("pool", pool), ("centers", centers), ("basis", basis),
            ("field_reduction", field_reduction), ("proposal_group", proposal_group),
            ("blocks", blocks), ("operation_group", operation_group),
            ("operation_required", required.flatten(1).T.to(positions.dtype)),
            ("linear_projection", operation_linear.flatten(1).T.contiguous()),
            ("product_projection", operation_product.flatten(1).T.contiguous()),
        ):
            self.register_buffer(name, value, persistent=False)
        self.sites = sites
        self.channels = channels
        self.groups = centers.size(0)
        self.rows = rows
        self.outputs = channels + products
        self.operations_count = operations
        self.basis_size = 1 + spatial_dim
        self.product_pairs = tuple(map(tuple, product_channels.tolist()))

    def use_proposal_rows(self, other):
        """Change the planning reductions of an isolated support while preserving the native scorer."""
        if self.sites != other.sites or self.channels != other.channels or self.operations_count != other.operations_count:
            raise ValueError("Proposal resolution must preserve the native positions, channels and operations")
        self.rows = other.rows
        self.reduction = other.reduction
        self.moment_rows = other.moment_rows
        self.operation_rows = other.operation_rows
        self.blocks = other.blocks
        membership = F.one_hot(self.group_index, num_classes=self.groups).to(self.positions.dtype)
        self.proposal_group = self.reduction @ membership

    def native(self, coefficients):
        """Decode [base, ..., group, basis, channel] to [base, ..., location, channel]."""
        return (coefficients.flatten(-3, -2).transpose(-2, -1) @ self.basis.T).transpose(-2, -1)

    def grouped(self, field, valid):
        """Pool current native levels for response encoding."""
        return self._reduce(field, valid, self.pool)

    @staticmethod
    def _reduce(field, valid, weights):
        weight = weights @ valid.to(field.dtype)
        value = weights @ torch.where(valid, field, 0.0)
        floor = torch.finfo(field.dtype).tiny
        return value / weight.clamp_min(floor), weight

    def moments(self, field, valid):
        """Return pointwise products and the intersections of their factor masks."""
        first, second = self.product_channels.unbind(-1)
        products = field.index_select(-1, first) * field.index_select(-1, second)
        common = valid.index_select(-1, first) & valid.index_select(-1, second)
        return products, common

    def reduce(self, field, valid):
        """Return rowwise field means and means of same-cell products."""
        moment, common = self.moments(field, valid)
        values = torch.cat((field, moment), -1)
        eligible = torch.cat((valid, common), -1)
        reduced, weight = self._reduce(values, eligible, self.reduction)
        mask = weight > 0
        mask[..., self.channels:] &= self.moment_rows
        return SupportedValues(torch.where(mask, reduced, 0.0), mask)

    def reduce_error(self, observed, predicted, valid):
        """Reduce errors of levels and products after forming them on common sites."""
        actual = self.reduce(observed, valid)
        forecast = self.reduce(predicted, valid)
        return SupportedValues(actual.values - forecast.values, actual.valid)

    def operations(self, field, valid):
        """Evaluate scaled operations at the exact native physical positions."""
        safe_field = torch.where(valid, field, 0.0)
        linear = safe_field.flatten(-2) @ self.linear_projection
        moments, common = self.moments(safe_field, valid)
        products = torch.where(common, moments, 0.0).flatten(-2) @ self.product_projection
        missing = (~valid).flatten(-2).to(field.dtype) @ self.operation_required
        return SupportedValues(linear + products + self.operation_constant, missing.eq(0))

    def operation_delta(self, base, after, valid):
        """Evaluate finite differences, retaining both first-order terms and the product cross term."""
        return self.operation_change(base, after - base, valid)

    def operation_change(self, base, change, valid):
        """Reduce an explicitly signed change without subtracting two large operation levels."""
        delta = torch.where(valid, change, 0.0)
        base = torch.where(valid, base, 0.0)
        linear = delta.flatten(-2) @ self.linear_projection
        first, second = self.product_channels.unbind(-1)
        dx, dy = delta.index_select(-1, first), delta.index_select(-1, second)
        x, y = base.index_select(-1, first), base.index_select(-1, second)
        _, common = self.moments(base, valid)
        contributions = tuple(
            torch.where(common, part, 0.0).flatten(-2) @ self.product_projection
            for part in (dx * y, x * dy, dx * dy)
        )
        return linear + sum(contributions), contributions

    def sensitivity(self, field):
        """Native derivative of each operation with respect to its field measurements."""
        result = self.operation_linear.expand(field.size(0), -1, -1, -1).clone()
        for product, (first, second) in enumerate(self.product_pairs):
            coefficient = self.operation_product[..., product]
            result[..., first] += coefficient * field[:, None, :, second]
            result[..., second] += coefficient * field[:, None, :, first]
        return result

    def row_weights(self, eligible, reliability=None):
        """Share unit mass across represented blocks and across channels within each block."""
        weight = eligible.to(self.positions.dtype)
        if reliability is not None:
            weight = weight * reliability
        by_channel = self.blocks @ weight
        channel_count = by_channel.gt(0).sum(-1, keepdim=True)
        denominator = by_channel * channel_count
        block_count = channel_count.gt(0).sum(-2, keepdim=True)
        denominator = self.blocks.T @ (denominator * block_count)
        return torch.where(eligible, weight / denominator.clamp_min(1e-12), 0.0)


def update_history(previous, error, common, *, retention=0.7, maximum=9.0):
    """Update squared standardized error memory only for observed common rows."""
    return torch.where(common, retention * previous + (1.0 - retention) * error.square().clamp_max(maximum), previous)


def analytic_lift(sensitivity, requested, covariance, *, rtol=None):
    """Minimum field perturbation and unsatisfied linearized operation change."""
    oriented = covariance @ sensitivity.transpose(-2, -1)
    gram = sensitivity @ oriented
    inverse = torch.linalg.pinv(gram, hermitian=True) if rtol is None else torch.linalg.pinv(
        gram, hermitian=True, rtol=rtol
    )
    increment = (oriented @ (inverse @ requested[..., None])).squeeze(-1)
    remainder = requested - (sensitivity @ increment[..., None]).squeeze(-1)
    return increment, remainder


def fit_edit_covariance(changes, valid, *, weights=None, rank=8, shrinkage=0.1, steps=20):
    """Fit a shrunk PSD covariance of signed edits using only observed entries.

    Supply fixed total weight per training base. Low-rank factors reconstruct
    observed standardized edits, with an independent observed-variance diagonal.
    """
    if changes.ndim != 2 or valid.shape != changes.shape or rank < 1 or not 0 < shrinkage <= 1:
        raise ValueError("Expected flattened edits, matching valid entries, an active rank and diagonal shrinkage")
    if weights is None:
        weights = changes.new_ones(changes.size(0))
    weight = weights[:, None] * valid
    mass = weight.sum(0)
    tiny = torch.finfo(changes.dtype).eps
    center = (weight * torch.where(valid, changes, 0.0)).sum(0) / mass.clamp_min(tiny)
    centered = torch.where(valid, changes - center, 0.0)
    variance = (weight * centered.square()).sum(0) / mass.clamp_min(tiny)
    rank = min(rank, *centered.shape)
    root_weight = weights.sqrt()[:, None]
    observed = centered * root_weight
    reconstruction = observed
    for _ in range(steps + 1):
        if rank == min(reconstruction.shape):
            left, singular, right = torch.linalg.svd(reconstruction, full_matrices=False)
            left, singular, right = left[:, :rank], singular[:rank], right[:rank].T
        else:
            # Fork a fixed stream so a covariance fit never advances the training sampler's RNG.
            devices = [changes.device.index] if changes.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(0)
                if changes.is_cuda:
                    with torch.cuda.device(changes.device):
                        torch.cuda.manual_seed(0)
                left, singular, right = torch.svd_lowrank(reconstruction, q=rank)
        approximation = (left * singular) @ right.T
        reconstruction = torch.where(valid, observed, approximation)
    loadings = right * singular / weights.sum().clamp_min(tiny).sqrt()
    loadings = torch.where(mass[:, None] > 0, loadings, 0.0)
    return (1.0 - shrinkage) * (loadings @ loadings.T) + torch.diag(shrinkage * variance)
