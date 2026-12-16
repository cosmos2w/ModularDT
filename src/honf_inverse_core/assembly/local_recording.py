"""Curves for the sampled fit objective and the paired held-state objective."""

from pathlib import Path

from honf_runtime.scalar_history import read_scalar_rows

from .recording import link_history


def link_local_history(run: Path):
    link_history(run)
    link = run / "logs" / "validation.csv"
    if not link.is_symlink():
        link.symlink_to("../metrics/validation.csv")


def plot_local_losses(run: Path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    training = read_scalar_rows(run / "metrics/history.csv")
    validation = read_scalar_rows(run / "metrics/validation.csv")
    fig = Figure(figsize=(12, 9), layout="constrained")
    fig.suptitle(run.name.replace("_", " "), fontsize=13)
    groups = [
        ("Total objective", "total"),
        ("Common objective", "common"),
        ("Design velocity", "design"),
        ("Physical field velocity", "field"),
        ("Geometry margin (time weighted)", "geometry"),
        ("Context alignment", "context"),
        ("Member supervision", "member"),
    ]
    constrained = bool(training and "loss_early" in training[0])
    if constrained:
        groups = [
            ("Sampled training total", "total"),
            ("Held validation total", "total"),
            ("Design velocity", "design"),
            ("Physical field velocity", "field"),
            ("Geometry violation (time weighted)", "geometry"),
            ("Early field velocity", "early"),
        ]
        fig.set_size_inches(12, 7)
    axes = list(fig.subplots(2 if constrained else 3, 3).flat)
    for ax, (title, name) in zip(axes, groups):
        ax.set_title(title)
        ax.set_xlabel("Completed epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        key = "loss_" + name
        values = []
        for records, label in ((training, "Sampled train"), (validation, "Held validation")):
            if constrained and name == "total" and ((ax is axes[0]) != (records is training)):
                continue
            selected = [(int(row["epoch"]), float(row[key])) for row in records if row.get(key)]
            if selected:
                x, y = zip(*selected)
                values.extend(y)
                ax.plot(x, y, label=label, marker="o" if len(x) < 30 else None, ms=4)
        if values:
            if min(values) > 0:
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=1e-8)
                ax.set_ylabel("Loss (symlog)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            if not validation and not constrained:
                ax.text(0.98, 0.04, "Validation pending", ha="right", transform=ax.transAxes, fontsize=8)
        elif constrained and ax is axes[1]:
            ax.text(0.5, 0.5, "Validation pending", transform=ax.transAxes, ha="center")
        else:
            ax.text(0.5, 0.5, "Inactive", transform=ax.transAxes, ha="center")
            ax.set_axis_off()
    for ax in axes[len(groups) :]:
        ax.set_axis_off()
    output = run / "plots/training"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        target = output / f"loss_curves.{extension}"
        temp = target.with_name("." + target.name)
        fig.savefig(temp, dpi=125)
        temp.replace(target)
        initial = output / f"loss_curves_initial.{extension}"
        if len(training) == 1 and not initial.exists():
            initial.hardlink_to(target)
    fig.clear()
