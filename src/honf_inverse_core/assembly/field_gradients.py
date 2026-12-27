"""Inspect competing terms on the same fixed FIT draws without updating the model."""

from collections import defaultdict
from itertools import combinations

import torch


def _term_gradients(model, losses, weights):
    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad}
    vectors, report = {}, {}
    for name, loss in losses.items():
        gradients = torch.autograd.grad(loss, tuple(parameters.values()), allow_unused=True, retain_graph=True)
        blocks = defaultdict(list)
        for (key, parameter), grad in zip(parameters.items(), gradients, strict=True):
            blocks[key.partition(".")[0]].append((grad if grad is not None else torch.zeros_like(parameter)).flatten())
        grouped = {key: torch.cat(parts).double() for key, parts in blocks.items()}
        vector = vectors[name] = torch.cat(tuple(grouped.values()))
        norm = float(vector.norm())
        raw = float(loss.detach())
        report[name] = dict(raw=raw, weighted=weights[name] * raw, norm=norm,
                            weighted_norm=weights[name] * norm,
                            block_norms={key: float(value.norm()) for key, value in grouped.items()})
    cosines = {}
    for first, second in combinations(vectors, 2):
        denom = report[first]["norm"] * report[second]["norm"]
        cosines[f"{first}_vs_{second}"] = float(vectors[first] @ vectors[second]) / denom if denom else None
    return dict(terms=report, cosines=cosines,
                combined_norm=float(sum(weights[key] * vector for key, vector in vectors.items()).norm()))


def review_field_gradients(model, data, epoch, *, objective, definitions, replay=None):
    """Separate fixed diagnostic visits from the provider's sampler and validation."""
    weights = {item["name"]: item["weight"] for item in definitions["loss_terms"]}
    from .field_feasibility import FEASIBILITY_LOSS
    from .field_physical_progress import PROGRESS_LOSS
    from .field_replay import REPLAY_TERMS
    from .field_choice_replay import CHOICE_TERMS
    from .field_replay_fit import EFFECT_TERMS
    from .field_scale import SCALE_LOSS

    study = getattr(data, "replay_study", None)

    device = next(model.parameters()).device
    indices = list(range(min(16, data.size("monitoring"))))
    review = {}
    with torch.enable_grad():
        for visit, family in enumerate(("hard_reversal", "preference")):
            flow, pairs = data.diagnostic_batch(indices, visit=visit, device=device)
            values = objective(model, flow, pairs, sources=len(indices), pair_diagnostics=True)
            losses = {key: getattr(values, key) for key in weights
                      if key not in REPLAY_TERMS + CHOICE_TERMS + EFFECT_TERMS + (FEASIBILITY_LOSS, SCALE_LOSS, PROGRESS_LOSS)}
            endpoint = None
            if replay is not None:
                if study is None:
                    group = next(i for i, item in enumerate(replay.batches) if item is not None)
                    count, terms = replay.calculate(model, group, epoch, monitor=True)
                else:
                    group = 0
                    result = replay.calculate(model, group, epoch, monitor=True)
                    count, terms = result.scheduled, result.losses
                    endpoint = result.feasibility
                    if result.choice is not None:
                        losses[CHOICE_TERMS[0]] = result.choice[0][0]
                    if result.progress is not None and result.progress.loss_sum.requires_grad:
                        losses[PROGRESS_LOSS] = result.progress.loss_sum / result.progress.visits
                    if result.scale is not None:
                        losses[SCALE_LOSS] = result.scale.loss
                    if study.effect_mode:
                        errors, _ = study.effect_terms(
                            model, [data.monitor[i] for i in indices], epoch=epoch, device=device, training=False,
                        )
                        losses.update(zip(EFFECT_TERMS, errors.mean(1), strict=True))
                losses.update(zip(REPLAY_TERMS, terms, strict=True))
                if endpoint is not None and endpoint.loss_sum.requires_grad:
                    losses[FEASIBILITY_LOSS] = endpoint.loss_sum / endpoint.visits
            stats = _term_gradients(model, losses, weights)
            stats["paired_components"] = {k: float(v.detach()) for k, v in values.pair_diagnostics.items()}
            stats["fixed_monitor_indices"] = indices
            if replay is not None:
                stats["fixed_replay_batch"] = group
                stats["fixed_replay_questions"] = count
            if endpoint is not None:
                stats["fixed_feasibility_visits"] = endpoint.visits
                stats["fixed_feasibility_loss"] = float(endpoint.loss_sum.detach()) / endpoint.visits
                stats["fixed_feasibility_velocity_evaluations"] = endpoint.statistics["feasibility_velocity_evaluations"]
            review[family] = stats
    return {"fixed_fit_gradients": review}
