"""Ordered fit records and signed finite-response diagnostics on fixed FIT rows."""


from .local_recording import link_local_history
from .redesign_objective import DECISION_TERMS, active_terms
from .response_recording import plot_loss_curves


def recording_definitions(recipe, *, technical):
    def column(name, meaning, unit="dimensionless", dtype="float"):
        return {"name": name, "dtype": dtype, "unit": unit, "meaning": meaning}

    descriptions = {
        "field_change": "Teacher field finite-change smooth L1 at common valid native locations, scaled by FIT channel standard deviation",
        "operation_change": "Teacher finite-change smooth L1 on exact ordered differences, scaled by FIT operation IQR",
        "band_improvement": "Teacher normalized interval-improvement error over the two opposing bands, their contrast, and eligible joint tasks",
        "mixed_change": "Teacher observed and predicted four-corner effect smooth L1 on additive executed rectangles; diagnostic for a diagonal map",
        "level_bias": "Smooth L1 error of the predicted current HONF minus independent-solver operation offset",
        "change_bias": "Smooth L1 error of the predicted finite change of the HONF minus solver operation offset",
        "choice_regret": "Expected immediate regret at temperature 0.1 over measured common-support alternatives",
        "successor_value": "Smooth L1 plus expected regret of the best measured cost after keeping the first result or taking one successor",
        "redesign": "Expected regret when cost is the worse of target violation and shortfall from the 5 percent source displacement floor",
    }
    terms = active_terms(recipe)
    common = [
        column("epoch", "Completed epoch", "epoch", "int"),
        column("total", "Ordered sum of the recorded objective components weighted at the current epoch"),
        *(column(name, descriptions[name]) for name, _ in terms),
    ]
    for name, _ in terms:
        if name in DECISION_TERMS:
            common += [
                column(f"{name}_physical", f"{descriptions[name]} on independent learning-bank labels only"),
                column(f"{name}_teacher_only", f"{descriptions[name]} on tasks lacking a comparable physical menu"),
            ]
    common.append(column("state_visits", "States in the current epoch or fixed monitoring panel", "count", "int"))
    return {
        "training_columns": common + [
            column("optimizer_updates", "Actual batches advancing AdamW", "count", "int"),
            column("learning_rate", "AdamW learning rate on the saved epoch schedule"),
            column("gradient_norm", "Mean norm of the parameter gradient before clipping"),
        ],
        "validation_columns": common,
        "loss_terms": [{"name": name, "weight": weight} for name, weight in terms],
        "total_accumulation_order": [name for name, _ in terms],
        "decision_ramp": {"after_epoch": 0 if technical else 100, "full_epoch": 1 if technical else 300},
        "selection_metric": "field_change",
        "selection": "Lowest fixed FIT teacher-field diagnostic, preserving earlier epochs on ties. Raw terminal for comparison.",
        "training_reduction": (
            "Equal weights across valid locations within channel, channels within action, actions within family, "
            "families within state and states within owner. Field and operation terms give equal total weights to "
            "the factual and protected sources when both supply labels. Bias and decision weights use their "
            "own eligible owners. Menu tasks enter each decision term once under its available evaluator. "
            "Companion columns are means over bases with a measurable task under that evaluator. Fixed population "
            "weights are multiplied by the number of fitting batches in gradients."
        ),
        "validation_reduction": (
            "Public inference on the fixed matched FIT panel, with the same ordered weights and eligibility "
            "conventions at the recorded epoch. The monitoring total is unavailable if an active term has no labels."
        ),
        "batch_order": "One reproducible CPU-generator permutation of all declared base states per epoch",
        "monitoring_scale": "Mean signed error and MAE are in operation IQR and native units. Sign trials require |change| >= 0.01 IQR.",
    }


def metric_weights(definitions, epoch):
    ramp = definitions["decision_ramp"]
    fractional = min(1.0, max(0.0, (epoch - ramp["after_epoch"]) / (ramp["full_epoch"] - ramp["after_epoch"])))
    return {item["name"]: item["weight"] * (fractional if item["name"] in DECISION_TERMS else 1.0)
            for item in definitions["loss_terms"]}


def plot_and_link(run, definitions, *, terminal=False):
    plot_loss_curves(run, definitions, validation_label="FIT monitor")
    link_local_history(run)
    directory = run / "plots/training"
    for extension in ("pdf", "png"):
        if terminal:
            _link(directory / f"loss_curves_final.{extension}", f"loss_curves.{extension}")
        for suffix in ("", "_initial", "_final"):
            name = f"loss_curves{suffix}.{extension}"
            if (directory / name).is_file():
                _link(run / "logs" / name, f"../plots/training/{name}")


def _link(path, target):
    if not path.is_symlink():
        path.symlink_to(target)


def signed_metrics(prediction, reference, available, scales, *, signed=True):
    """Report native and IQR metrics for each operation without pooling incomparable units."""
    metrics = []
    for index, scale in enumerate(scales):
        mask = available[..., index]
        predicted, measured = prediction[..., index][mask], reference[..., index][mask]
        residual = predicted - measured
        row = {"observations": len(measured)}
        if len(measured):
            mae = float(abs(residual).mean())
            bias = float(residual.mean())
            row.update(mae_iqr=mae, mae_native=mae * scale, bias_iqr=bias, bias_native=bias * scale)
            if signed:
                centered = measured - measured.mean()
                variance = float(centered @ centered)
                positive, negative = measured >= 0.01, measured <= -0.01
                accurate = (positive & (predicted > 0)) | (negative & (predicted < 0))
                correct = int(accurate.sum())
                row.update(
                    slope=float(centered @ (predicted - predicted.mean())) / variance if variance else None,
                    resolvable=int((positive | negative).sum()),
                    excluded_sign=int((~positive & ~negative).sum()),
                    balanced_sign=(float(0.5 * (accurate[positive].mean() + accurate[negative].mean()))
                                   if positive.any() and negative.any() else None),
                    correct_sign=correct,
                    undershoot=(float((abs(predicted[accurate]) < abs(measured[accurate])).mean()) if correct else None),
                    overshoot=(float((abs(predicted[accurate]) > abs(measured[accurate])).mean()) if correct else None),
                )
        metrics.append(row)
    return metrics
