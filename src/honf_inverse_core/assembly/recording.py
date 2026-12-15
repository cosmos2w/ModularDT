"""Run-owned scientific definitions and history-only inverse loss curves."""

from pathlib import Path

from honf_runtime.scalar_history import (
    column_differences,
    read_csv_training_history,
    resolve_training_recording,
    training_recording_definitions,
)

from .objective import DIAGNOSTICS, TERMS


def recording_definitions():
    terms = {
        key: {
            "weight": weight,
            "meaning": description,
            "unit": "weighted objective units",
            "reduction": "Batch mean of per-example means, zero for empty support",
        }
        for key, (weight, description) in TERMS.items()
    }
    overrides = {
        f"train_diagnostics.{key}": {
            "dtype": "float" if key.endswith("_mass") else "int",
            "unit": unit,
            "meaning": meaning,
        }
        for key, (unit, meaning) in DIAGNOSTICS.items()
    }
    columns = [
        "epoch",
        "case_visits",
        "optimizer_updates",
        "learning_rates.AdamW",
        "train_loss_total",
        *("train_losses." + name for name in terms),
        "work_counts.gradient_norm",
        *overrides,
    ]
    definitions = training_recording_definitions(columns, terms, overrides)
    definitions.update(
        training_reduction="Mean of sampled per-example contributions across all visits",
        validation_reduction="First-draw request scores are separate from the supervised objective",
        validation_total_order=[],
    )
    return definitions


def validate_definitions(saved, incoming):
    columns, _ = resolve_training_recording(saved, incoming)
    for key in ("training_columns", "training_loss_order", "training_total_order"):
        if saved.get(key) != incoming[key]:
            raise ValueError(f"Incompatible {key}: {column_differences(saved.get(key, []), incoming[key])}")
    return columns


def plot_losses(run: Path):
    """Read only completed CSV rows. No surrogate call or extra optimization."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    history = read_csv_training_history(run / "metrics/history.csv")
    epochs = [row["epoch"] for row in history]
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(3, 3).flat
    fig.suptitle("Sampled TRAIN contributions  ·  " + run.name.replace("_", " "), fontsize=13)
    groups = [
        ("Total TRAIN loss", ()),
        ("Total validation loss", ()),
        ("Free design", ("design",)),
        ("Physical observations", ("field", "neutral")),
        ("Context blocks", ("context_member", "context_environment", "context_message")),
        ("Free categories", ("count", "control")),
        ("Member assignment", ("assignment",)),
        ("Read strength", ("strength_member", "strength_environment")),
        ("Availability and geometry", ("valid", "geometry")),
    ]
    for ax, (title, names) in zip(axes, groups, strict=True):
        ax.set_title(title, fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        if title == "Total TRAIN loss":
            ax.plot(epochs, [row["train_loss_total"] for row in history], "o-", ms=4)
        elif not names:
            ax.text(
                0.5, 0.5, "Pending\nNo supervised validation labels", ha="center", va="center", transform=ax.transAxes
            )
            ax.set_axis_off()
        else:
            for name in names:
                ax.plot(epochs, [row["train_losses"][name] for row in history], "o-", ms=4, label=name.split("_")[-1])
            if len(names) > 1:
                ax.legend(fontsize=8)
    output = run / "plots/training"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        target = output / f"loss_curves.{extension}"
        temp = target.with_name("." + target.name)
        fig.savefig(temp, dpi=130)
        temp.replace(target)
        if len(history) == 1:
            initial = output / f"loss_curves_initial.{extension}"
            if not initial.exists():
                initial.hardlink_to(target)
    fig.clear()


def link_history(run):
    """Expose the canonical CSV and curves under logs/ too, without copying them."""
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    for relative in (
        "metrics/history.csv",
        "plots/training/loss_curves.pdf",
        "plots/training/loss_curves.png",
        "plots/training/loss_curves_initial.pdf",
        "plots/training/loss_curves_initial.png",
    ):
        link = logs / Path(relative).name
        if not link.is_symlink():
            link.symlink_to("../" + relative)
