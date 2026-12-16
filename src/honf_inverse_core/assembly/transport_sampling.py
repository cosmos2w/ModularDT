"""Execute dated observations and a fixed number of stochastic member actions."""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch

from .transport_network import INITIAL, MEMBER
from .transport_objective import gaussian_log_density


@dataclass
class Attempt:
    request: object
    geometry: object
    start: object
    mode: np.ndarray
    noise: np.ndarray
    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    failure: str | None = None

    def __post_init__(self):
        self.members = self.start.members
        self.failure = self.start.failure
        if self.members is not None:
            self.previous = np.zeros_like(self.members)

    @property
    def passed(self):
        return self.failure is None and self.states[-1].measured.success

    @property
    def initial_pass(self):
        return bool(self.states) and self.states[0].measured.success

    @property
    def task(self):
        return 4.0 if self.failure else self.states[-1].measured.cost

    def motion(self, name):
        return sum(getattr(a, name) for a in self.actions) / len(self.noise)

    @property
    def cost(self):
        return (
            self.task
            + 0.5 * (self.initial_pass and not self.passed)
            + 0.02 * (self.motion("movement") + self.motion("correction"))
        )


@dataclass
class State:
    members: np.ndarray
    observation: object
    measured: object
    seconds: float
    stage: int


@dataclass
class Action:
    mean: np.ndarray
    sample: np.ndarray
    raw: np.ndarray
    move: object
    log_density: torch.Tensor
    movement: float
    correction: float
    exchange: list
    seconds: float


def sample_actions(model, encoder, views, modes, noises, stage, configuration, *, intervention="aligned", trace=False):
    device = next(model.parameters()).device
    batch = encoder.batch(views, device, intervention=intervention)
    mode = torch.as_tensor(np.stack(modes), dtype=torch.float32, device=device)
    mean, exchanges = model(batch, mode, stage, expose_reads=configuration == MEMBER, trace=trace)
    padded = np.zeros(tuple(mean.shape), dtype=np.float32)
    for row, eps in enumerate(noises):
        padded[row, : len(eps)] = eps
    sigma = model.spec.sigma[stage]
    sample = (mean.detach() + sigma * torch.as_tensor(padded, device=device)).masked_fill(~batch.free, 0)
    logp = gaussian_log_density(mean, sample, sigma, batch.free)
    commands = torch.stack((mean.detach(), sample, sample.tanh())).cpu().numpy()
    if not np.isfinite(commands).all():
        raise FloatingPointError("Nonfinite action, no design submitted")
    return commands, logp, exchanges


def rollout(model, encoder, attempts, configuration, read, visible, span, *, trace=False, operational=False):
    """Read accepted layouts only. No selection, second chances, or survivor reweighting.

    The callable read receives all current attempts and returns matching observations.
    Cheap initial-only inference deliberately omits unobserved intermediate measurements.
    """
    horizon = len(model.spec.ranges)
    if operational and configuration != INITIAL:
        raise ValueError("Only the initial observation policy can skip intermediate reads")
    for stage in range(horizon + 1):
        live = [p for p in attempts if p.failure is None]
        if not live:
            break
        if not operational or stage in (0, horizon):
            begin = perf_counter()
            observations = read(live)
            elapsed = (perf_counter() - begin) / len(live)
            for path, obs in zip(live, observations, strict=True):
                measured = encoder.measure(path.request, obs)
                path.states.append(State(path.members, obs, measured, elapsed, stage))
                if not measured.measurable:
                    path.failure = "required_support_unavailable"
            live = [p for p in live if p.failure is None]
        if not live or stage == horizon:
            break
        begin = perf_counter()
        views = []
        for p in live:
            source = p.states[0] if configuration == INITIAL else p.states[-1]
            views.append(
                visible(
                    p.request,
                    p.members,
                    source.observation,
                    source.measured,
                    p.previous,
                    p.geometry.free,
                    stage - source.stage,
                )
            )
        commands, logp, details = sample_actions(
            model,
            encoder,
            views,
            [p.mode for p in live],
            [p.noise[stage] for p in live],
            stage,
            configuration,
            trace=trace,
        )
        inference = (perf_counter() - begin) / len(live)
        step = model.spec.ranges[stage]
        for index, p in enumerate(live):
            mean, sample, fraction = commands[:, index, : len(p.members)]
            raw = fraction * (step * span)
            move = p.geometry.move(p.members, p.members + raw, step_fraction=step)
            actual = move.members - p.members if move.members is not None else np.zeros_like(raw)
            if move.members is None:
                p.failure = move.failure or "protection_failed"
            else:
                p.previous = actual
                p.members = move.members
            free = p.geometry.free

            def cost(value, free=free, step=step):
                return float(np.square(value / (step * span))[free].sum() / max(1, int(free.sum())))

            exchange = [
                {name: tensor[index].detach().cpu().numpy() for name, tensor in layer.items()} for layer in details
            ]
            p.actions.append(
                Action(
                    mean,
                    sample,
                    raw,
                    move,
                    logp[index],
                    cost(actual),
                    cost(raw - actual),
                    exchange,
                    inference + move.seconds,
                )
            )
    return attempts
