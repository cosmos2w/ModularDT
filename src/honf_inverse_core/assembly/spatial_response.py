"""Learn spatial changes for candidate edits without learning a vocabulary of requests."""

import torch
from torch import nn


class EditPotential(nn.Module):
    """Shared query/member basis. A difference of potentials is antisymmetric by construction.

    Positions and queries use the same isotropic units. The case owns the conversion
    of channel values, allowed sites, attributes and controls to numerical features.
    """

    def __init__(self, coordinates, attributes, controls, channels, width=32):
        super().__init__()
        self.coordinates = coordinates
        self.register_buffer("radii", torch.tensor([0.5, 1., 2., 4.]))
        self.relative = nn.Sequential(
            nn.Linear(coordinates * 2 + attributes + controls + len(self.radii), width),
            nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width),
        )
        self.readout = nn.Sequential(
            nn.Linear(width + coordinates + controls, 2 * width), nn.SiLU(),
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, channels),
        )

    def forward(self, members, present, controls, sites):
        # Keep individual offsets until after the nonlinear query-member interaction.
        n = self.coordinates
        offset = sites[:, :, None] - members[:, None, :, :n]
        radial = (-0.5 * offset.square().sum(-1, keepdim=True) / self.radii.square()).exp()
        meta = torch.cat((members, controls[:, None].expand(-1, members.size(1), -1)), -1)
        features = torch.cat((offset, radial, meta[:, None].expand(-1, sites.size(1), -1, -1)), -1)
        pooled = (self.relative(features) * present[:, None, :, None]).sum(2)
        return self.readout(torch.cat((pooled, sites, controls[:, None].expand(-1, sites.size(1), -1)), -1))


def paired_errors(predicted, truth, patch_size):
    """Return level, increment, within-action and sibling interaction errors.

    Each batch item has layouts [source, child, sibling]. The first two groups
    of sites are equal-size disjoint patches. Remaining sites are auxiliary.
    """
    error = predicted - truth
    change = error[:, 1:] - error[:, :1]
    left, right = change[:, :, :2 * patch_size].split(patch_size, dim=2)
    contrast = (left - right).mean(2)
    interaction = contrast[:, 0] - contrast[:, 1]
    return error, change, contrast, interaction


def damped_direction(jacobian, residual, damping):
    """Minimum regularized displacement toward all requested row changes together."""
    flat = jacobian.flatten(2)
    gram = flat @ flat.transpose(1, 2)
    eye = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    dual = torch.linalg.solve(gram + damping * eye, residual.unsqueeze(-1))
    return (flat.transpose(1, 2) @ dual).reshape_as(jacobian[:, 0])


class RequestedChanges:
    """Apply signed, possibly nonlinear field rows to a proposed field change.

    The model supplies pointwise increments. Physical functionals operate on
    the source observation and the implied child, including the product cross term.
    """

    def __init__(self, condition, factors, observed, sites):
        self.start = observed
        index = {site: i for i, site in enumerate(sites)}
        self.rows = []
        targets = []
        for row in condition.rows:
            if not row.terms:
                raise ValueError("Guidance requires a nonempty physical row")
            def ids(sequence):
                return torch.tensor(list(sequence), device=observed.device, dtype=torch.long)
            site = ids(index[t.site] for t in row.terms)
            first = ids(factors.index(t.factors[0]) for t in row.terms)
            second = ids(factors.index(t.factors[-1]) for t in row.terms)
            product = ids(len(t.factors) == 2 for t in row.terms).bool()
            reference = observed.new_tensor([t.reference for t in row.terms])
            weight = observed.new_tensor([t.weight / row.scale for t in row.terms])
            self.rows.append((site, first, second, product, reference, weight))
            lo = None if row.low is None else row.low / row.scale
            hi = None if row.high is None else row.high / row.scale
            if lo is not None and hi is not None:
                targets.append((lo + hi) * .5)
            else:
                targets.append(lo + .2 if lo is not None else hi - .2)
        start = self.levels(observed)
        relative = observed.new_tensor([r.mode == "relative" for r in condition.rows])
        self.target = observed.new_tensor(targets) + relative * start

    def levels(self, field):
        result = []
        for site, first, second, product, reference, weight in self.rows:
            multiplier = torch.where(product, field[..., site, second] - reference, 1.)
            result.append((field[..., site, first] * multiplier * weight).sum(-1))
        return torch.stack(result, -1)

    def residual(self, change):
        return self.target - self.levels(self.start + change)


def active_members(jacobian, residual, permitted, uniform):
    """Sample a subset without replacement using the squared local response."""
    influence = (jacobian * residual[..., None, None]).sum(1)
    scores = (influence * permitted).square().sum(-1)
    available = permitted.any(-1)
    gumbel = -(-uniform.clamp(1.e-7, 1 - 1.e-7).log()).log()
    priority = (scores + .01 * scores.mean(-1, keepdim=True) + 1.e-8).log() + gumbel
    rank = priority.masked_fill(~available, -torch.inf).argsort(descending=True).argsort()
    count = (available.sum(-1, keepdim=True) * 3 + 4) // 5
    return permitted & (rank < count)[..., None]
