"""Matched optimization and component recording for action scoring and proposal heads."""

import math

import torch

from .action_network import PROPOSER_CONFIGURATIONS, SCORER_CONFIGURATIONS
from .response_fit import fit_packed
from .response_recording import total


def action_definitions(configuration):
    def column(name, unit, meaning, dtype="float"):
        return {"name": name, "unit": unit, "meaning": meaning, "dtype": dtype}

    if configuration in SCORER_CONFIGURATIONS:
        components = [
            column("immediate_gain", "dimensionless", "Huber loss on measured scaled interval gain"),
            column("pairwise_rank", "nats", "Logistic ordering loss on comparable moves, zero in gain-only control"),
        ]
    elif configuration in PROPOSER_CONFIGURATIONS:
        components = [
            column("motion_flow", "squared scaled motion", "Velocity error toward individual executed motions"),
            column("action_utility", "nats", "Binary utility loss on observed actions, excluding unknown labels"),
        ]
    else:
        raise ValueError(configuration)
    common = [
        column("epoch", "epoch", "Completed child epoch", "int"),
        column("total", "objective units", "Ordered sum of the two loss components"),
        *components,
        *(
            column(c["name"] + "_examples", "count", "State and demand pairs contributing to " + c["name"], "int")
            for c in components
        ),
        column("examples", "count", "State and public demand combinations visited", "int"),
    ]
    return {
        "training_columns": common
        + [
            column("optimizer_updates", "count", "Batches advancing the new optimizer", "int"),
            column("learning_rate", "scalar", "Current AdamW learning rate"),
            column("gradient_norm", "scalar", "Mean gradient norm before clipping"),
        ],
        "validation_columns": common,
        "loss_terms": [{"name": c["name"], "weight": 1.0} for c in components],
        "total_accumulation_order": [c["name"] for c in components],
        "selection_metric": "total",
        "selection": "Lowest diagnostic total on held FIT actions, earlier epoch for ties. Raw terminal for comparison.",
        "batch_order": "Independent epoch permutation of the recorded state and demand pairs, CPU generator",
        "training_reduction": "Mean per eligible state and request, separately per term at training weights",
        "validation_reduction": "Mean over eligible state and request pairs for each held FIT action diagnostic at fixed weights and noise",
    }


def action_epoch(
    model, loss, packed, size, *, batch_size, definitions, optimizer=None, generator=None, masks=None, gradient_clip=1.0
):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    order = torch.randperm(size, generator=generator) if training else torch.arange(size)
    terms = definitions["total_accumulation_order"]
    sums = torch.zeros(len(terms), dtype=torch.float64, device=device)
    counts = torch.zeros_like(sums, dtype=torch.int64)
    norm = torch.zeros((), dtype=torch.float64, device=device)
    updates = 0
    for ids in order.to(device).split(batch_size):
        batch = {k: v.index_select(0, ids) for k, v in packed.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            parts = loss(model, batch)
            values = torch.stack([parts[k] for k in terms])
            if training:
                total(parts, definitions).backward()
                norm += torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip).detach()
                optimizer.step()
                updates += 1
        eligible = torch.stack([parts[k + "_examples"] for k in terms])
        sums += values.detach().double() * eligible
        counts += eligible
    result = dict(zip(terms, (sums / counts.clamp_min(1)).tolist(), strict=True))
    result.update({name + "_examples": n for name, n in zip(terms, counts.tolist(), strict=True)})
    result.update(total=total(result, definitions), examples=size)
    if training:
        result.update(
            optimizer_updates=updates,
            learning_rate=optimizer.param_groups[0]["lr"],
            gradient_norm=norm.item() / updates,
        )
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError("Non-finite action training or validation statistic")
    return result


def fit_action(head, loss, train, held, *, config, normalization, **options):
    device = next(head.parameters()).device

    def size(tensors):
        lengths = {len(value) for value in tensors.values()}
        if len(lengths) != 1 or 0 in lengths or any(value.device != device for value in tensors.values()):
            raise ValueError("Expect one device-resident row per state and demand")
        return lengths.pop()

    provider = {"sizes": (size(train), size(held)), "rollout_inputs": config["rollout_sha256"]}
    return fit_packed(
        head,
        loss,
        train=train,
        validation=held,
        config=config,
        provider=provider,
        masks=None,
        normalization=normalization,
        definitions=action_definitions(config["configuration"]),
        epoch_fn=action_epoch,
        **options,
    )
