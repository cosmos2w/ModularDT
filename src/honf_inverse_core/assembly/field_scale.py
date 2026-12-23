"""Private scale supervision and public categorical sampling for whole-edit flows."""

from dataclasses import dataclass
from math import fsum

import torch
from torch.nn.functional import one_hot

from honf_runtime.scalar_history import read_scalar_rows

from .field_bridge import normalized_bridge_laws, sampled_action_indices

SCALE_LOSS = "replay_scale"
SCALE_WEIGHT = .1


def class_marginal(probabilities, action_scale, scale_count):
    """Sum each conditional whole-action law over the adapter's disjoint classes."""
    laws, _ = normalized_bridge_laws(probabilities)
    return laws @ one_hot(action_scale, scale_count).to(laws)


@torch.no_grad()
def sample_scale(probability, uniforms):
    """Draw one class per uniform, with the request axis shared by its draws."""
    if uniforms.ndim == 1:
        return sampled_action_indices(probability, uniforms[:, None]).squeeze(-1)
    return sampled_action_indices(probability, uniforms)


def posterior_velocity(model, context, state, time, posterior):
    """Mix class velocities at one state using its private Gaussian posterior weights."""
    signs, draws, scales = posterior.shape
    rows, classes = posterior.gt(0).any(dim=1).nonzero(as_tuple=True)
    if not len(rows):
        return state * 0. + next(model.parameters()).reshape(-1)[0] * 0., 0
    chosen = model.condition_rollout_scale(context.select_rows(rows), classes)
    values = model.velocity(chosen, state.index_select(0, rows), time.index_select(0, rows))
    mass = posterior.transpose(1, 2)[rows, classes]
    weighted = values * mass[..., None, None]
    scattered = weighted.new_zeros(signs * scales, draws, *state.shape[-2:])
    values_by_class = scattered.index_copy(0, rows * scales + classes, weighted)
    return values_by_class.reshape(signs, scales, draws, *state.shape[-2:]).sum(dim=1), len(rows) * draws


@dataclass(frozen=True)
class ScaleReplayEvaluation:
    loss: torch.Tensor
    visits: int
    statistics: dict


def scale_columns(classes):
    columns = [
        dict(name="scale_absolute_draws", dtype="int", unit="count",
             meaning="Realized absolute replay draws across signs"),
        dict(name="scale_control_only_absolute_draws", dtype="int", unit="count",
             meaning="Realized absolute replay draws with a control change and no spatial change"),
        dict(name="scale_control_only_target_mass", dtype="float", unit="dimensionless",
             meaning="Replay-weighted target probability mass on control-only edits, averaged over signs"),
        dict(name="scale_posterior_velocity_evaluations", dtype="int", unit="count",
             meaning="Replay velocity evaluations at shared bridge states across supported sign and class combinations"),
    ]
    for label in classes:
        columns.append(dict(name=f"scale_target_{label}", dtype="float", unit="dimensionless",
                            meaning=f"Replay-weighted target mass for {label}, averaged over signs"))
        columns.append(dict(name=f"scale_predicted_{label}", dtype="float", unit="dimensionless",
                            meaning=f"Replay-weighted predicted mass for {label}, averaged over signs with a target law"))
    return columns


def replay_scale_loss(model, context, batch, weights, work):
    """Cross-entropy under the same confidence and allocation as the replay velocities."""
    classes = model.scale_classes
    logits = model.rollout_scale_logits(context).reshape(len(weights), 2, len(classes))
    marginal = class_marginal(batch.probabilities, batch.action_scale, len(classes))
    loss = -((logits.log_softmax(-1) * marginal).sum(-1).mean(1) * weights).sum()
    with torch.no_grad():
        valid = marginal.sum(-1, keepdim=True) > 0
        target = (marginal.mean(1) * weights[:, None]).sum(0)
        prediction = ((logits.softmax(-1) * valid).mean(1) * weights[:, None]).sum(0)
        laws, _ = normalized_bridge_laws(batch.probabilities)
        control = ((laws * batch.control_only[:, None]).sum(-1).mean(1) * weights).sum()
        statistics = dict(work, scale_control_only_target_mass=control)
        for label, declared, predicted in zip(classes, target, prediction, strict=True):
            statistics[f"scale_target_{label}"] = declared
            statistics[f"scale_predicted_{label}"] = predicted
    return ScaleReplayEvaluation(loss, len(weights), statistics)


def training_scale_marginal(history, classes, *, epoch):
    """Build a fixed comparison prior from recorded TRAIN replay mass through a checkpoint."""
    records = [row for row in read_scalar_rows(history) if int(row["epoch"]) <= epoch]
    if [int(row["epoch"]) for row in records] != list(range(1, epoch + 1)):
        raise ValueError("The training history must cover every epoch through the selected checkpoint")
    masses = [fsum(float(row[f"scale_target_{label}"]) for row in records) for label in classes]
    total = fsum(masses)
    if total <= 0:
        raise ValueError("The declared replay history contains no training scale mass")
    return tuple(mass / total for mass in masses)
