"""Ordered scalar records and loss curves for the multi-region design fits."""

from math import isfinite, nan

from honf_runtime.scalar_history import read_scalar_rows

from .local_training import _snapshot_alias
from .recording import link_history


def recording_definitions(terms):
    terms = tuple(terms)
    def column(name, meaning, unit="dimensionless", dtype="float"):
        return {"name": name, "dtype": dtype, "unit": unit, "meaning": meaning}

    order = [name for name, _ in terms]
    common = [
        column("epoch", "Completed epoch in this fit", "epoch", "int"),
        column("total", "Sum of the recorded loss components with their saved objective weights"),
        *(column(name, f"Mean normalized {name.replace('_', ' ')} loss over eligible bases") for name in order),
        *(column(f"{name}_eligible", f"Bases contributing to {name.replace('_', ' ')}", "count", "int")
          for name in order),
        column("base_visits", "Visited bases, including visits without eligible labels", "count", "int"),
    ]
    return {
        "training_columns": common + [
            column("optimizer_updates", "Labelled batches advancing AdamW", "count", "int"),
            column("learning_rate", "AdamW learning rate on the saved schedule"),
            column("gradient_norm", "Mean parameter gradient norm before clipping"),
        ],
        "validation_columns": [
            common[0], column("partition", "Fixed development monitor or fixed TRAIN diagnostic", "text", "str"),
            *common[1:],
        ],
        "loss_terms": [{"name": name, "weight": weight} for name, weight in terms],
        "total_accumulation_order": order,
        "training_reduction": (
            "Each AdamW update sums the weighted eligible-base component means in the saved order. "
            "Epoch rows pool eligible-base sums and counts from the training visits; missing terms remain blank."
        ),
        "validation_reduction": (
            "Frozen model in evaluation mode on fixed ordered bases and requests. Component means pool "
            "eligible-base sums and counts. The total is blank when any objective term is unavailable."
        ),
        "batch_order": "One permutation of the training bases per epoch from the saved CPU generator.",
        "selection": (
            "Lowest complete development-monitor total. Until one is measured, use the lowest complete "
            "fixed TRAIN diagnostic total and record its partition explicitly. Keep the earlier epoch on ties."
        ),
    }


def plot_and_link(run, definitions, *, title, stop_reason=None, exposed_fit=False, monitor_label=None):
    """Draw curves from the committed scalar history without evaluating the model."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    training = read_scalar_rows(run / "metrics/history.csv")
    if not training:
        return
    validation = read_scalar_rows(run / "metrics/validation.csv")
    directory = run / "plots/training"
    directory.mkdir(parents=True, exist_ok=True)
    terms = definitions["loss_terms"]
    motion_choice = any(t['name'] == 'probe_cross_entropy' for t in terms)
    rows = (len(terms) + 3 + int(motion_choice)) // 2

    def render(history, held, suffix=""):
        monitor = [record for record in held if record["partition"] == "monitoring"]
        diagnostic = [record for record in held if record["partition"] == "training_diagnostic"]
        sampled = ("Sampled TRAIN", history)
        fixed_train = ("Familiar FIT requests" if exposed_fit else "Fixed TRAIN diagnostic", diagnostic)
        dev = (monitor_label or ("Withheld FIT request forms" if exposed_fit else "Development monitor"), monitor)
        train_series = (sampled,) if exposed_fit else (sampled, fixed_train)
        validation_series = (fixed_train, dev) if exposed_fit else (dev,)
        validation_title = "Exposed FIT validation total" if exposed_fit else "Development monitor total"
        panels = [("TRAIN total", "total", train_series), (validation_title, "total", validation_series)]
        if motion_choice:
            panels[0] = ("TRAIN sum across successive updates", "total", train_series)
            panels[1] = ("Fixed FIT total over available terms", "total", validation_series)
        for term in terms:
            key = term["name"]
            panel_title = key.replace("_", " ").capitalize()
            if term["weight"] != 1:
                panel_title = f"{panel_title} (weight {term['weight']:g})"
            series = (sampled, dev, fixed_train)
            if motion_choice and key in ('raw_contrast', 'corrected_value'):
                series = (sampled,)
                panel_title += " · FIT monitor unavailable"
            panels.append((panel_title, key, series))
        if motion_choice:
            panels.append(("TRAIN gradient norm before clipping", "gradient_norm", train_series))

        figure = Figure(figsize=(10, 2.65 * rows))
        figure.suptitle(title)
        figure.subplots_adjust(left=0.10, right=0.98, bottom=0.32 / rows, top=1 - 0.44 / rows,
                               hspace=0.56, wspace=0.30)
        axes = list(figure.subplots(rows, 2, squeeze=False).flat)
        for axis, (panel_title, key, series) in zip(axes, panels):
            axis.set_title(panel_title, fontsize=10)
            axis.set_xlabel("Completed epoch", fontsize=9)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            measured = []
            for label, records in series:
                values = [float(record[key]) if record[key] else nan for record in records]
                finite = [value for value in values if isfinite(value)]
                if finite:
                    measured.extend(finite)
                    axis.plot([int(record["epoch"]) for record in records], values, label=label,
                              marker="o" if len(finite) <= 10 else None, markersize=2.5)
            if measured:
                if min(measured) > 0:
                    axis.set_yscale("log")
                else:
                    axis.set_yscale("symlog", linthresh=0.001)
                    axis.set_ylabel("Signed symlog", fontsize=8)
                if len(series) > 1:
                    axis.legend(fontsize=7)
                if len(history) == 1:
                    axis.set_xticks([int(history[0]["epoch"])])
            else:
                if series == validation_series:
                    if exposed_fit:
                        message = "Validation pending" if not any(records for _, records in series) else "Objective unavailable"
                    else:
                        message = "Development monitor pending" if not monitor else "Full monitor objective unavailable"
                else:
                    message = "Loss unavailable"
                axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
            axis.grid(alpha=0.25)
        for axis in axes[len(panels):]:
            axis.set_visible(False)
        for extension in ("pdf", "png"):
            path = directory / f"loss_curves{suffix}.{extension}"
            temporary = path.with_name("." + path.name)
            figure.savefig(temporary, dpi=110)
            temporary.replace(path)
        figure.clear()

    render(training, validation)
    initial = [directory / f"loss_curves_initial.{extension}" for extension in ("pdf", "png")]
    if not all(path.exists() for path in initial):
        if len(training) == 1:
            for path in initial:
                _snapshot_alias(directory / path.name.replace("_initial", ""), path)
        else:
            first_epoch = int(training[0]["epoch"])
            render(training[:1], [row for row in validation if int(row["epoch"]) == first_epoch], "_initial")
    link_history(run)
    validation_link = run / "logs/validation.csv"
    if validation and not validation_link.is_symlink():
        validation_link.symlink_to("../metrics/validation.csv")
    if stop_reason:
        suffix = "final" if stop_reason == "terminal" else "paused"
        for extension in ("pdf", "png"):
            name = f"loss_curves_{suffix}.{extension}"
            _snapshot_alias(directory / f"loss_curves.{extension}", directory / name)
            path = run / "logs" / name
            if not path.is_symlink():
                path.symlink_to(f"../plots/training/{name}")
