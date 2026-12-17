"""Ordered scalar records for learning the signed consequences of design edits."""

from functools import reduce
from math import isfinite
from operator import add

from honf_runtime.scalar_history import read_scalar_rows

TERMS = ("field", "operation", "bands")
SOURCES = ("factual", "paired")


def recording_definitions():
    def column(name, meaning, unit, dtype="float"):
        return {"name": name, "dtype": dtype, "unit": unit, "meaning": meaning}

    def count(name, meaning):
        return column(name, meaning, "count", "int")

    common = [
        column("epoch", "Completed epoch in this lineage", "epoch", "int"),
        column("total", "Ordered weighted sum of all three measurable components", "dimensionless"),
        column("field", "Equal mean of the factual and paired source field losses", "dimensionless"),
        column("operation", "Equal mean of the factual and paired source operation losses", "dimensionless"),
        column("bands", "Mean two-band improvement and contrast loss over eligible paired bases", "dimensionless"),
    ]
    for source in SOURCES:
        common.append(count(f"{source}_visited", f"Visited {source} bases including bases without usable labels"))
        common.append(count(f"{source}_unlabelled", f"Visited {source} bases without a usable loss label"))
        for term in TERMS[:2] if source == "factual" else TERMS:
            common.append(count(f"{source}_{term}_eligible", f"{source.capitalize()} bases with a {term} label"))
    training = [
        count("optimizer_updates", "Batches with a measurable loss that advanced AdamW"),
        column("learning_rate", "Learning rate at this epoch on the original AdamW schedule", "scalar"),
        column("gradient_norm", "Mean pre-clipping gradient norm across optimizer updates", "scalar"),
    ]
    return {
        "training_columns": common + training,
        "validation_columns": common,
        "loss_terms": [{"name": name, "weight": weight} for name, weight in zip(TERMS, (1.0, 1.0, 0.5))],
        "total_accumulation_order": list(TERMS),
        "source_weights": {"field": [0.5, 0.5], "operation": [0.5, 0.5], "bands": [0.0, 1.0]},
        "source_order": list(SOURCES),
        "training_reduction": (
            "Each base contributes once at its current fitting weights. Each source's eligible base mean "
            "receives equal field and operation weight. The band mean uses eligible paired bases only. "
            "Each batch contributes its sum divided by the full eligible counts, scaled by the number of "
            "batches. Source means without eligible bases contribute no update. A completely unlabelled "
            "batch advances coverage alone."
        ),
        "validation_reduction": (
            "Frozen model in evaluation mode. Pool the eligible base sums and counts across batches on the "
            "fixed development panel and use the same source weights. A component with a required source "
            "mean unavailable is blank. The full total is blank when any component is unavailable."
        ),
        "selection": "Minimum measured held field loss, keeping the earlier epoch on ties",
        "batch_order": "Independent CPU permutations within sources, proportional source counts in each batch",
    }


def total(values, definitions):
    weights = {term["name"]: term["weight"] for term in definitions["loss_terms"]}
    order = definitions["total_accumulation_order"]
    if any(values[name] is None for name in order):
        return None
    return reduce(add, (values[name] * weights[name] for name in order))


def plot_loss_curves(run, definitions=None, *, validation_label="Held validation", refresh_initial=False):
    """Render canonical PDF masters and PNG previews from the committed scalar tables."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    history, held = (read_scalar_rows(run / f"metrics/{name}.csv") for name in ("history", "validation"))
    if not history:
        return
    directory = run / "plots/training"
    directory.mkdir(parents=True, exist_ok=True)

    def render(training, validation, suffix):
        components = (definitions or recording_definitions())["total_accumulation_order"]
        rows = (len(components) + 3) // 2
        figure = Figure(figsize=(10, rows * 3), layout="constrained")
        figure.suptitle(run.name.replace("_", " "))
        titles = {
            "field": "Field change loss",
            "operation": "Operation change loss",
            "bands": "Two-band improvement loss",
        }
        legend = "Validation" if validation_label == "Held validation" else validation_label
        panels = (
            ("Sampled TRAIN total", "total", (("TRAIN", training),)),
            (f"{validation_label} total", "total", ((legend, validation),)),
            *(
                (
                    titles.get(key, key.replace("_", " ").capitalize()),
                    key,
                    (("TRAIN", training), (legend, validation)),
                )
                for key in components
            ),
        )
        axes = list(figure.subplots(rows, 2).flat)
        units = {v["name"]: v["unit"] for v in (definitions or recording_definitions())["training_columns"]}
        for axis, (title, key, series) in zip(axes, panels):
            unit = units[key].capitalize()
            axis.set_title(title)
            axis.set_xlabel("Completed epoch")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            measured = []
            for name, rows in series:
                values = [float(row[key]) if row[key] else float("nan") for row in rows]
                finite = [value for value in values if isfinite(value)]
                if finite:
                    measured.extend(finite)
                    axis.plot(
                        [int(row["epoch"]) for row in rows],
                        values,
                        label=name,
                        marker="o" if len(finite) <= 15 else None,
                        markersize=3,
                    )
            if measured:
                if min(measured) > 0:
                    axis.set_yscale("log")
                    axis.set_ylabel(unit)
                else:
                    axis.set_yscale("symlog", linthresh=0.001)
                    axis.set_ylabel(f"{unit} (symlog)")
                if len(series) > 1:
                    axis.legend()
                if len(training) == 1:
                    axis.set_xticks([int(training[0]["epoch"])])
            else:
                message = f"{legend} pending" if key == "total" and not validation else "Loss unavailable"
                axis.text(0.5, 0.5, message, ha="center", transform=axis.transAxes)
            axis.grid(alpha=0.25)
        for axis in axes[len(panels) :]:
            axis.set_visible(False)
        for extension in ("pdf", "png"):
            path = directory / f"loss_curves{suffix}.{extension}"
            temporary = path.with_name("." + path.name)
            figure.savefig(temporary, dpi=120)
            temporary.replace(path)
        figure.clear()

    render(history, held, "")
    initial = {ext: directory / f"loss_curves_initial.{ext}" for ext in ("pdf", "png")}
    if not refresh_initial and all(path.exists() for path in initial.values()):
        return
    if len(history) == 1 and not refresh_initial:
        for ext, path in initial.items():
            if not path.exists():
                path.hardlink_to(directory / f"loss_curves.{ext}")
    else:
        first_epoch = int(history[0]["epoch"])
        render(history[:1], [row for row in held if int(row["epoch"]) <= first_epoch], "_initial")
