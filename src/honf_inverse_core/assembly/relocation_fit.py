"""Domain-balanced visits and diagnostics for the continuous relocation editor."""

import torch

from .multiregion_recording import recording_definitions
from .relocation_objective import TERMS


def editor_definitions():
    definitions = recording_definitions(TERMS)
    extra = {}
    for name in ("thermal", "wind"):
        extra[name + "_active"] = "scheduled families contributing any supervised term"
        extra[name + "_switch"] = "scheduled families contributing an exchange loss"
    for source in ("forecast", "measured"):
        for suffix, text in (
            ("goals", "active preferred goals"),
            ("switch", "active two-way reversals"),
            ("compared", "families with two or more observed groups"),
            ("first", "first action favored under its own request"),
            ("second", "second action favored under its own request"),
            ("both", "both actions favored under their respective requests"),
            ("positive", "positive exchange statistic"),
            ("within", "reversals within the same mover group"),
        ):
            extra[source + "_" + suffix] = text
    for key in ("training_columns", "validation_columns"):
        for column in definitions[key]:
            if column["name"] in definitions["total_accumulation_order"]:
                column["meaning"] = "Scheduled family mean with missing terms zero, " + column["name"]
        definitions[key].extend(
            {"name": name, "dtype": "int", "unit": "count", "meaning": text} for name, text in extra.items()
        )
    reduction = (
        "Half weight per domain. Forecast to measured menu weights 0.25 to 1, normalized over "
        "observed menus per family. Average the two goal losses. Missing terms contribute zero. "
        "Apply the switch weight once per exchange. Divide by scheduled family count."
    )
    definitions.update(
        training_reduction=reduction,
        validation_reduction=reduction,
        batch_order="Two independent permutations per epoch, half a batch per domain.",
        fixed_base_denominator=True,
    )
    return definitions


def balanced_order(size, batch_size, generator):
    if batch_size % 2 or size % batch_size:
        raise ValueError("A complete epoch requires balanced batches")
    halves = [torch.randperm(size // 2, generator=generator) + offset for offset in (0, size // 2)]
    return torch.cat([p.reshape(-1, batch_size // 2) for p in halves], dim=1)


def _counts(t, info, thermal):
    enabled = t["active"]
    switching = enabled[..., 2]
    counts = []
    for domain in (thermal, ~thermal):
        counts.extend([(enabled.any((1, 2)) & domain).sum(), (switching.any(1) & domain).sum()])
    for source in range(2):
        active = switching[:, source]
        difference = info["differences"][:, source]
        first = active & (difference[:, 0] > 0)
        second = active & (difference[:, 1] < 0)
        selected = t["indices"][:, source, 2:]
        counts.extend(
            [
                enabled[:, source, :2].sum(),
                active.sum(),
                (t["tested"][:, source].sum(1) > 1).sum(),
                first.sum(),
                second.sum(),
                (first & second).sum(),
                (active & (info["shift"][:, source] > 0)).sum(),
                (active & (selected[:, 0] == selected[:, 1])).sum(),
            ]
        )
    return torch.stack(counts)


def editor_epoch(
    model,
    objective,
    data,
    split,
    *,
    epoch,
    batch_size,
    definitions,
    device,
    optimizer=None,
    generator=None,
    trainable=(),
    gradient_clip=1.0,
    capture_gradients=False,
):
    training = optimizer is not None
    model.train(training)
    size = data.size(split)
    order = balanced_order(size, batch_size, generator) if training else torch.arange(size).split(batch_size)
    weights = {t["name"]: t["weight"] for t in definitions["loss_terms"]}
    names = definitions["total_accumulation_order"]
    if names != [k for k, _ in TERMS]:
        raise ValueError("Changed loss accumulation order")
    total = torch.zeros(len(names), device=device, dtype=torch.float64)
    eligible = total.clone()
    norms, counts = [], []
    for indices in order:
        state, targets, thermal = data.batch(split, indices, epoch)
        with torch.set_grad_enabled(training):
            means, info = objective(model, state, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses = means.mean(0)
                loss = sum(losses[i] * weights[key] for i, key in enumerate(names))
                loss.backward()
                norms.append(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
                )
                optimizer.step()
        total += means.detach().sum(0, dtype=torch.float64)
        active = targets["active"].any(1)
        preferred = active[:, :2].any(1).sum()
        eligible += torch.stack((preferred, preferred, active[:, 2].sum()))
        counts.append(_counts(targets, info, thermal))
    row = dict(zip(names, (total / size).tolist(), strict=True))
    row.update(epoch=epoch, total=sum(row[k] * weights[k] for k in names), base_visits=size)
    if not torch.isfinite(total).all():
        raise FloatingPointError("Nonfinite family objective")
    row.update({k + "_eligible": int(v) for k, v in zip(names, eligible.tolist(), strict=True)})
    if training:
        row.update(
            optimizer_updates=len(norms),
            learning_rate=optimizer.param_groups[0]["lr"],
            gradient_norm=torch.stack(norms).mean().item(),
        )
    keys = [
        c["name"]
        for c in definitions["validation_columns"]
        if c["name"] not in row and c["name"] != "partition"
    ]
    row.update(dict(zip(keys, torch.stack(counts).sum(0).tolist(), strict=True)))
    return row, {}
