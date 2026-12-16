"""Ordered, unit-bearing evidence for the finite stochastic assembly objective."""

from honf_runtime.scalar_history import read_scalar_rows


def definitions():
    def column(name, meaning, unit="objective units", dtype="float"):
        return {"name": name, "dtype": dtype, "unit": unit, "meaning": meaning}

    def count(name, meaning, unit="count"):
        return column(name, meaning, unit, "int")

    common = [
        count("epoch", "Completed epoch in this lineage", "epoch"),
        count("age", "Curriculum epoch, offset only for technical fixtures", "epoch"),
        column("total", "Weighted sampled objective on scheduled groups"),
        column("task", "Mean terminal, lost-pass and movement cost"),
        column("terminal", "Mean terminal native task cost including failures"),
        column("movement", "Mean squared accepted step fraction", "fraction squared"),
        column("correction", "Mean squared protection correction fraction", "fraction squared"),
        column("kernel", "Population score averaged over all groups with ineligible scores zero"),
        count("eligible", "Groups with at least two compatible geometry families"),
        count("groups", "Scheduled requests with two independent replicates"),
        count("draws", "Scheduled individual trajectories"),
        count("initial", "Verified passing starts"),
        count("passes", "Verified terminal passes"),
        count("broken", "Initially passing draws lost at termination"),
        count("failures", "Unmeasurable or structurally failed draws"),
        count("calls", "Actually realized forward scenes"),
    ]
    training = [
        column("pair", "Half the mean pair failure summed once per pair over all groups"),
        column("local", "Inverse geometry frequency weighted smooth L1 local action error"),
        column("local_weight", "Curriculum multiplier on local error", "scalar"),
        count("case_visits", "Local visits to recorded training states"),
        count("power_only", "Local visits with prescribed power corruption only"),
        count("pairs", "Scheduled matched disjoint request pairs"),
        count("actions", "Executed joint decisions"),
        count("projected", "Decisions with nonnegligible correction"),
        count("zero", "Decisions accepting zero movement"),
        count("solves", "Constrained action subproblems"),
        column("noise_rms", "RMS difference between sampled latent action and mean", "latent units"),
        column("mean_rms", "RMS commanded latent action mean", "latent units"),
        count("optimizer_updates", "Complete optimizer batches"),
        column("learning_rate", "AdamW learning rate", "scalar"),
        column("gradient_norm", "Mean preclip gradient norm"),
        column("route_gradient", "Mean clipped first learned route gradient norm"),
        column("head_gradient", "Mean clipped final action layer gradient norm"),
        column("read_seconds", "Wall time in live training observation batches", "seconds"),
        column("solve_seconds", "Wall time solving movement constraints", "seconds"),
    ]
    for family in ("broad", "magnitude", "joint"):
        training.extend(
            (
                count(family, f"Scheduled {family} groups"),
                column(
                    family + "_variance",
                    f"Executed {family} score coefficient variance, blank if absent",
                    "objective units squared",
                ),
            )
        )
    return {
        "training_columns": common + training,
        "validation_columns": common,
        "loss_terms": [
            {"name": "task", "weight": 1.0},
            {"name": "kernel", "weight": 0.2},
            {"name": "pair", "weight": 1.0},
            {"name": "local", "weight": "local_weight"},
        ],
        "total_accumulation_order": ["task", "kernel", "pair", "local"],
        "validation_accumulation_order": ["task", "kernel"],
        "training_reduction": "Scheduled groups, pair penalty once, separate weighted local examples",
        "validation_reduction": "39 fixed held keys, two draws per key, empirical distribution from FIT only",
    }


def total(row, saved, *, validation=False):
    weights = {term["name"]: term["weight"] for term in saved["loss_terms"]}
    value = 0.0
    for name in saved["validation_accumulation_order" if validation else "total_accumulation_order"]:
        weight = weights[name]
        value += row[name] * (row[weight] if isinstance(weight, str) else weight)
    return value


def plot(run):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    history, validation = (read_scalar_rows(run / f"metrics/{name}.csv") for name in ("history", "validation"))
    fig = Figure(figsize=(13, 9), layout="constrained")
    fig.suptitle(run.name.replace("_", " "))
    panels = [
        ("Sampled TRAIN total", ("total",)),
        ("Held validation total", ("total",)),
        ("Terminal and pair costs", ("terminal", "pair")),
        ("Local instruction", ("local",)),
        ("Population score", ("kernel",)),
        ("Passing draws", ("initial", "passes", "broken")),
        ("Gradient norm before clipping", ("gradient_norm",)),
        ("Latent action RMS", ("mean_rms", "noise_rms")),
        ("Protection", ("movement", "correction")),
    ]
    for index, (ax, (title, names)) in enumerate(zip(fig.subplots(3, 3).flat, panels, strict=True)):
        ax.set_title(title)
        ax.set_xlabel("Completed epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        records = validation if index == 1 else history
        if len(records) == 1:
            ax.set_xticks([int(records[0]["epoch"])])
        if not records:
            ax.text(0.5, 0.5, "Validation pending", ha="center", transform=ax.transAxes)
            continue
        for name in names:
            ax.plot(
                [int(r["epoch"]) for r in records],
                [float(r[name]) for r in records],
                label=name.replace("_", " "),
                marker="o" if len(records) < 20 else None,
                ms=3,
            )
        if len(names) > 1:
            ax.legend(fontsize=8)
        if index in (0, 1, 2, 3, 4, 6, 7, 8):
            if all(float(row[key]) > 0 for row in records for key in names):
                ax.set_yscale("log")
            else:
                ax.set_yscale("symlog", linthresh=0.001)
                ax.set_ylabel("Symlog")
        ax.grid(alpha=0.25)
    target = run / "plots/training"
    target.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = target / f"loss_curves.{suffix}"
        temp = path.with_name("." + path.name)
        fig.savefig(temp, dpi=120)
        temp.replace(path)
        first = target / f"loss_curves_initial.{suffix}"
        if len(history) == 1 and not first.exists():
            first.hardlink_to(path)
    fig.clear()
