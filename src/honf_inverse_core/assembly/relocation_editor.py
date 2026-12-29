"""Shared distribution over singleton or unordered-pair movements in unit disks."""

from math import log, pi

import numpy as np
import torch
from torch import nn

from .relocation_context import group_index


def bounded_motion(latent):
    return latent / (1 + latent.square().sum(-1, keepdim=True)).sqrt()


def log_motion(mixture, mean, scale, delta, paired):
    """Pre-legality density. The second slot of a singleton is integrated out."""
    residual = 1 - delta.square().sum(-1)
    if delta.device.type == "cpu" and not (residual > 0).all():
        raise ValueError("Target is not inside the open unit disk")
    latent = delta / residual.sqrt().unsqueeze(-1)
    standardized = (latent.unsqueeze(-3) - mean) / scale
    per_member = -0.5 * standardized.square().sum(-1) - log(2 * pi) - scale.log().sum(-1)
    per_member = per_member - 2 * residual.log().unsqueeze(-2)
    joint = per_member[..., 0] + paired.unsqueeze(-1) * per_member[..., 1]
    return torch.logsumexp(mixture.log_softmax(-1) + joint, dim=-1)


def preference_shift(scores):
    """Last two dimensions index request, then the two fixed actions."""
    difference = scores[..., 0, :] - scores[..., 1, :]
    return difference[..., 0] - difference[..., 1]


def _network(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class ExchangeLayer(nn.Module):
    """Bidirectional field/member attention with additive geometric and path terms."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.member = nn.Linear(width, width * 2)
        self.field = nn.Linear(width, width * 2)
        self.geometry = _network(3, 24, heads)
        self.receiver = nn.Linear(8, width, bias=False)
        self.path = nn.Linear(width, heads, bias=False)
        self.member_update = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))
        self.field_update = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))

    def forward(self, member, field, state):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        query, sent = map(split, self.member(member).chunk(2, -1))
        key, value = map(split, self.field(field).chunk(2, -1))
        edges = state["edges"]
        bias = self.geometry(edges[..., :3]) + self.path(self.receiver(edges[..., 3:]).tanh())
        logits = query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5 + bias.permute(0, 3, 2, 1)
        # A bounded prior on where to receive information. Never remove guards
        # or change the forward predictor's physical edges.
        if "goal_bias" in state:
            logits = logits + state["goal_bias"][:, None, None, :]
        to_member = logits.masked_fill(~state["observed"][:, None, None], -torch.inf).softmax(-1)
        to_field = (
            logits.transpose(-1, -2).masked_fill(~state["present"][:, None, None], -torch.inf).softmax(-1)
        )
        member = member + self.member_update((to_member @ value).transpose(1, 2).flatten(2))
        field = field + self.field_update((to_field @ sent).transpose(1, 2).flatten(2))
        return member, field


class RelocationEditor(nn.Module):
    """The same decoder is applied to both members, with a shared mixture draw."""

    def __init__(self, member_features, field_features, members, width=96, heads=4, components=4, early_request=False):
        super().__init__()
        self.components = components
        self.early_request = early_request
        self.register_buffer("groups", torch.as_tensor(group_index(members)), persistent=False)
        self.member = nn.Linear(member_features, width)
        self.field = nn.Linear(field_features, width)
        self.motion = _network(width + 3, width, width)
        self.response = _network(width + 2, width, width)
        self.transport = nn.Linear(width, width)
        self.layers = nn.ModuleList(ExchangeLayer(width, heads) for _ in range(2))
        self.request = _network(2 * width + 4, width, width)
        self.fusion = nn.Sequential(_network(4 * width, width, width), nn.LayerNorm(width))
        self.group = _network(3 * width + 2, width, width)
        self.score = nn.Linear(width, 1 + components)
        self.decode = _network(3 * width, width, 4 * components)

    def encode(self, state):
        member, field = self.member(state["member"]), self.field(state["field"])
        moves, changes = state["move"], state["change"]
        active = moves.square().sum(-1, keepdim=True) > 0
        valid = state["valid"][:, :, None, None]
        motion = (
            self.motion(torch.cat((member[:, None].expand(-1, 8, -1, -1), moves, valid.expand_as(active)), -1))
            * active
        )
        response = self.response(
            torch.cat(
                (field[:, None].expand(-1, 8, -1, -1), changes[..., None], valid.expand_as(changes[..., None])),
                -1,
            )
        )
        response = response * state["observed"][:, None, :, None]
        # Each measured effect belongs to the joint probe. Keep both move embeddings.
        joint = motion.sum(2)
        measured = response.sum(2) / state["observed"].sum(1)[:, None, None]
        member = member + self.transport((motion * (joint + measured).unsqueeze(2)).sum(1) / 4)
        field = field + self.transport((response * joint.unsqueeze(2)).mean(1))
        for layer in self.layers:
            member, field = layer(member, field, state)
        return member, field, motion

    def forward(self, state, requests):
        """Score all groups. Requests have axes family, brief, signed row, coefficient."""
        if self.early_request:
            # Keep each request separate, including when the two requests
            # share their root, permitted groups and public observations.
            batch, briefs = requests.shape[:2]
            flat = {key: value.repeat_interleave(briefs, dim=0) for key, value in state.items()}
            goals = requests.flatten(0, 1)[:, 0, :-4].abs()
            flat["goal_bias"] = torch.log1p(goals * flat["observed"].sum(1, keepdim=True))
            output = self._score(flat, requests.reshape(batch * briefs, 1, *requests.shape[2:]))
            return tuple(t.reshape(batch, briefs, *t.shape[2:]) for t in output)
        return self._score(state, requests)

    def _score(self, state, requests):
        member, field, motion = self.encode(state)
        weights, bounds = requests[..., :-4], requests[..., -4:]
        positive, negative = weights.relu(), (-weights).relu()
        pos = positive @ field[:, None]
        neg = negative @ field[:, None]
        rows = self.request(torch.cat((pos, neg, bounds), -1)) * bounds[..., 3:]
        goal = rows[:, :, 0]
        guards = rows[:, :, 1:].sum(2) / bounds[:, :, 1:, 3].sum(2, keepdim=True).clamp_min(1)
        # Preserve local goal support and signed finite changes in addition to global rows.
        path = state["edges"][..., 3]
        geometric = state["edges"][..., 2]
        effect = weights[:, :, 0] @ state["change"].transpose(1, 2)
        directed = torch.einsum("bqp,bpnw->bqnw", effect, motion) / 4
        focus = weights[:, :, 0] @ (path + geometric)
        shared = member[:, None].expand(-1, goal.size(1), -1, -1)
        guided = self.fusion(
            torch.cat(
                (shared, directed, goal[:, :, None].expand_as(shared), guards[:, :, None].expand_as(shared)), -1
            )
        )
        guided = guided + focus.unsqueeze(-1).tanh() * goal[:, :, None]
        first, second = self.groups.unbind(-1)
        paired = first != second
        left, right = guided[:, :, first], guided[:, :, second]
        separation = (state["xy"][:, first] - state["xy"][:, second]).norm(dim=-1) / 10
        flags = torch.stack((separation, paired.expand_as(separation)), -1)
        features = self.group(
            torch.cat(
                (
                    left + right * paired[:, None],
                    (left - right).abs(),
                    (goal + guards)[:, :, None].expand_as(left),
                    flags[:, None].expand(-1, goal.size(1), -1, -1),
                ),
                -1,
            )
        )
        scores = self.score(features)
        allowed = state["allowed"][:, first] & state["allowed"][:, second]
        logits = scores[..., 0].masked_fill(~allowed[:, None], -torch.inf)
        return logits, scores[..., 1:], features, guided

    def parameters_for(self, output, indices):
        """Decode only the selected groups, including cross-request scoring."""
        _, mixture, features, guided = output
        batch, briefs = indices.shape[:2]
        family = torch.arange(batch, device=indices.device)[:, None, None]
        request = torch.arange(briefs, device=indices.device)[None, :, None]
        selected = self.groups[indices]
        members = guided[family[..., None], request[..., None], selected]
        context = features[family, request, indices].unsqueeze(-2).expand_as(members)
        params = self.decode(torch.cat((members, members.flip(-2), context), -1))
        params = params.unflatten(-1, (self.components, 4)).transpose(-3, -2)
        mean = 3 * bounded_motion(params[..., :2])
        scale = 0.05 + 1.45 * params[..., 2:].sigmoid()
        return mixture[family, request, indices], mean, scale, selected[..., 0] != selected[..., 1]

    def likelihood(self, output, indices, delta):
        mix, mean, scale, paired = self.parameters_for(output, indices)
        return log_motion(mix, mean, scale, delta, paired)

    @torch.no_grad()
    def draw(self, output, *, count, seed, family=0, brief=0, identities=None):
        """Eight ordered draws with common random numbers in stable physical ID order."""
        rng = np.random.default_rng(seed)
        groups = self.groups.cpu().numpy()
        ids = np.arange(count) if identities is None else np.asarray(identities)
        logit = output[0][family, brief].double().cpu().numpy()
        order = sorted(np.flatnonzero(np.isfinite(logit)), key=lambda j: tuple(sorted(ids[groups[j]])))
        if not order:
            raise ValueError("No eligible mover group")
        indices, probabilities, pool = [], [], []
        for k, uniform in enumerate(rng.random(8)):
            if k >= 4 or not pool:
                pool = order.copy()
            scores = logit[pool]
            prob = np.exp(scores - scores.max())
            prob /= prob.sum()
            index = min(int(np.searchsorted(prob.cumsum(), uniform)), len(pool) - 1)
            indices.append(pool.pop(index))
            probabilities.append(float(prob[index]))
        chosen = torch.tensor(indices, device=self.groups.device)[None, None]
        subset = tuple(x[family : family + 1, brief : brief + 1] for x in output)
        mix, mean, scale, _ = self.parameters_for(subset, chosen)
        laws, mus, sigmas = [x[0, 0].double().cpu().numpy() for x in (mix.softmax(-1), mean, scale)]
        draws = []
        for k, index in enumerate(indices):
            component = int(rng.choice(len(laws[k]), p=laws[k] / laws[k].sum()))
            pair = groups[index]
            noise = rng.normal(size=(2, 2))[np.argsort(np.argsort(ids[pair], kind="stable"))]
            z = mus[k, component] + sigmas[k, component] * noise
            delta = np.zeros((count, 2))
            group = tuple(map(int, np.unique(pair)))
            delta[list(group)] = (z / np.sqrt(1 + (z**2).sum(1, keepdims=True)))[: len(group)]
            draws.append(
                (
                    delta,
                    group,
                    {
                        "component": component,
                        "sequential_probability": probabilities[k],
                        "group_index": int(index),
                        "scale": sigmas[k, component],
                        "mean": mus[k, component],
                    },
                )
            )
        motions = torch.as_tensor(
            np.stack([d[g] for (d, _, _), g in zip(draws, groups[indices], strict=True)]),
            device=self.groups.device,
            dtype=mean.dtype,
        )[None, None]
        densities = self.likelihood(subset, chosen, motions)[0, 0]
        prior = output[0][family, brief].log_softmax(-1)[chosen[0, 0]]
        for (_, _, meta), mass, density in zip(draws, prior.tolist(), densities.tolist(), strict=True):
            meta.update(single_log_mass=mass, log_density=density)
        return draws


@torch.no_grad()
def propose_relocations(model, state, request, *, seed, identities=None, rows=10, diagnostics=None):
    """Make one proposal batch for the allocation callback in search_relocations."""
    from .relocation_context import request_rows

    device = model.groups.device
    fields = len(state["field"])
    inputs = {k: torch.as_tensor(v, device=device).unsqueeze(0) for k, v in state.items()}
    target = torch.as_tensor(request_rows(request, fields, rows), device=device)[None, None]
    output = model(inputs, target)
    proposals = model.draw(output, count=int(state["present"].sum()), seed=seed, identities=identities)
    if diagnostics is not None:
        diagnostics["probability"] = output[0].softmax(-1)[0, 0].cpu().numpy()
    return proposals
