"""Private, balanced replay of the two conditional laws for each reliable preference."""

from dataclasses import replace

import numpy as np
import torch

from .field_bank_sampling import FieldVisit, _paired_example
from .field_bridge import sampled_action_indices
from .field_objective import _paired_velocity
from .field_visits import BRIDGE_TIMES, pack_visits
from .joint_network import FLOW_EVALUATIONS, project

REPLAY_TERMS = ("replay_flow", "replay_velocity")
REPLAY_DRAWS = 8


def focused_examples(source, questions, groups, *, neutral):
    """Reuse the sampler's exact support and weights, ordered by the two request indices."""
    pairs = (pair for law in groups for family in law for pair in family)
    for question in sorted(pairs, key=lambda pair: pair.request_indices):
        example = _paired_example(questions, question.request_indices, question.paired, True,
                                  "preference", neutral=neutral)
        yield source, FieldVisit((), (example,), {})


def protected_reversals(source, requests, questions):
    """Reuse paired hard laws with simultaneous demands under protection, including partial progress."""
    groups = questions.paired.get("hard_reversal", ())
    pairs = dict(item for group in groups for item in group)
    for indices, answers in sorted(pairs.items()):
        rows = requests[indices[0]].hard.rows
        if not any(row.role == "guard" for row in rows) or sum(row.role == "demand" for row in rows) < 2:
            continue
        example = _paired_example(questions, indices, answers, True, "hard_reversal")
        yield source, FieldVisit((), (example,), {})


def replay_batch(batch, *, seed, epoch, index, offset, monitor):
    """Regenerate draws directly from their epoch address. Monitor draws never advance."""
    device = batch.weight.device
    n, _, members, axes = batch.actions.shape
    pass_index = 0 if monitor else epoch
    random = np.random.default_rng([20261222, seed, pass_index, index, 314])
    phase = (np.arange(n) + offset + max(0, pass_index - 1)) % len(BRIDGE_TIMES)
    times = torch.as_tensor(BRIDGE_TIMES[phase], device=device)

    def uniform(*shape):
        return torch.as_tensor(random.random(shape, dtype=np.float32), device=device)

    noise = random.standard_normal((n, REPLAY_DRAWS, members, axes), dtype=np.float32)
    bridge = replace(batch.bridge, time=times, uniforms=uniform(n, REPLAY_DRAWS))
    return (replace(batch, noise=torch.as_tensor(noise, device=device), bridge=bridge),
            uniform(n, 2, REPLAY_DRAWS), uniform(n, REPLAY_DRAWS))


@torch.no_grad()
def analytic_path_targets(projector, actions, probabilities, origin, time):
    """Assign one Euler step per draw on each private posterior-mean trajectory."""
    if time.shape[1] != FLOW_EVALUATIONS:
        raise ValueError("Analytic replay requires one matched draw per flow evaluation")
    # Permute the eight integration times with the same private keys for both signs.
    steps = time.argsort(dim=1, stable=True).repeat_interleave(2, dim=0)
    projected = projector.repeat_interleave(2, dim=0)
    support = actions.flatten(-2).repeat_interleave(2, dim=0)
    log_probability = probabilities.flatten(0, 1).log()[:, None]
    current = origin
    state = torch.zeros_like(origin)
    target = torch.zeros_like(origin)
    for index in range(FLOW_EVALUATIONS):
        tau = index / FLOW_EVALUATIONS
        difference = current.flatten(-2)[:, :, None] - tau * support[:, None]
        posterior = (log_probability - .5 * (difference / (1. - tau)).square().sum(-1)).softmax(-1)
        velocity = ((posterior @ support).reshape_as(current) - current) / (1. - tau)
        active = (steps == index)[..., None, None]
        state = torch.where(active, current, state)
        target = torch.where(active, velocity, target)
        current = project(projected, current + velocity / FLOW_EVALUATIONS)
    return state, target, steps.to(time.dtype) / FLOW_EVALUATIONS


def replay_loss_values(model, batch, uniforms, time, *, analytic_path=False, context=None, return_work=False, nearest=None):
    """Absolute and relative velocity loss per paired comparison before confidence."""
    if context is None:
        context = model.encode(batch.conditions)
    projector = context.projector[::2]
    rank = batch.conditions["rank"][::2].clamp_min(1)
    actions = project(projector, batch.actions)
    origin = project(projector, batch.noise).repeat_interleave(2, dim=0)
    if analytic_path:
        if batch.action_scale is not None:
            raise ValueError("Scale-conditioned replay needs realized actions for its absolute targets")
        state, velocity, times = analytic_path_targets(projector, actions, batch.probabilities, origin, time)
    else:
        choice = sampled_action_indices(batch.probabilities, uniforms)
        selected = actions.gather(1, choice.flatten(1)[..., None, None].expand(-1, -1, *actions.shape[2:]))
        velocity = selected.reshape_as(origin) - origin
        times = time.repeat_interleave(2, dim=0)
        state = origin + times[..., None, None] * velocity
    absolute_context = context
    if nearest is not None:
        indices = nearest.gather(1, choice.flatten(0, 1))
        free = (context.choice_uniforms[..., 1] < .25) | ~context.probe_valid.any(-1, keepdim=True)
        absolute_context = model.condition(context, indices.masked_fill(free, -1))
    if batch.action_scale is not None:
        classes = batch.action_scale[:, None].expand_as(batch.probabilities).gather(2, choice).flatten(0, 1)
        absolute_context = model.condition_rollout_scale(context, classes)
    estimated = model.velocity(absolute_context, state, times)
    flow = (velocity - estimated).square().sum((-1, -2)).reshape(len(rank), -1).mean(1) / rank
    if return_work:
        paired, _, work = _paired_velocity(model, batch, context, return_parts=False, return_work=True)
        control_only = batch.control_only[:, None].expand_as(batch.probabilities).gather(2, choice)
        return flow, paired, dict(scale_posterior_velocity_evaluations=work, scale_absolute_draws=choice.numel(),
                                  scale_control_only_absolute_draws=control_only.sum())
    paired, _ = _paired_velocity(model, batch, context, return_parts=False)
    return flow, paired


def replay_loss(model, batch, uniforms, time, *, analytic_path=False):
    """Estimate absolute flow and relative velocity using matched Gaussian noise."""
    flow, paired = replay_loss_values(model, batch, uniforms, time, analytic_path=analytic_path)
    return (flow * batch.weight).mean(), (paired * batch.weight).mean()


class PreferenceReplay:
    """Cache only fixed private labels and public input tensors for this training process."""

    def __init__(self, examples, packet, *, seed, device, batches, analytic_path=False):
        visits = tuple(examples)
        if not visits:
            raise ValueError("Conditional replay requires eligible preference comparisons")
        self.size = len(visits)
        self.seed = seed
        self.analytic_path = analytic_path
        # Packing by position permits several comparisons on one source in the same batch.
        # The packer stores the oriented probabilities needed by the neutral control.
        self.batches = []
        for index in range(batches):
            start, end = index * self.size // batches, (index + 1) * self.size // batches
            group = visits[start:end]
            if not group:
                self.batches.append(None)
                continue
            pairs = [(i, visit) for i, (_, visit) in enumerate(group)]
            owners = max(visit.pairs[0].actions.shape[1] for _, visit in group)
            axes = group[0][1].pairs[0].actions.shape[-1]
            noise = np.zeros((len(group), 16, owners, axes), np.float32)
            draws = (np.zeros((len(group), 2), np.float32), np.zeros((len(group), 2, 2), np.float32))
            _, packed = pack_visits(pairs, lambda i, k, group=group: packet(group[i][0], k), noise, None,
                                    device=device, bridge_draws=draws)
            self.batches.append((start, packed))

    def calculate(self, model, index, epoch, *, monitor):
        item = self.batches[index]
        if item is None:
            return None
        start, batch = item
        inputs = replay_batch(batch, seed=self.seed, epoch=epoch, index=index, offset=start, monitor=monitor)
        return len(batch.weight), replay_loss(model, *inputs, analytic_path=self.analytic_path)
