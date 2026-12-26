"""Bookkeeping and gradient boundaries for stratified paired replay."""

from pathlib import Path

import torch

from .field_conditional_replay import REPLAY_EXPOSURE
from .field_effect_scoring import finite_effect_loss
from .field_feasibility import FEASIBILITY_LOSS
from .field_physical_progress import PROGRESS_EXPOSURE, PROGRESS_LOSS
from .field_replay import REPLAY_TERMS
from .field_replay_allocation import REPLAY_STATISTICS
from .field_scale import SCALE_LOSS, SCALE_WEIGHT, scale_columns
from .multiregion_recording import recording_definitions

EFFECT_MODES = ("detached", "coupled", "measured_only", "spatial_contrast")
EFFECT_TERMS = ("measured_change", "measured_contrast", "weak_change", "weak_contrast")
EFFECT_WEIGHTS = (.2 / 1.2, .1 / 1.2, .04 / 1.2, .02 / 1.2)


def record_allocation(metrics, effect_mode, feasibility=None, scale_classes=(), progress=None):
    """Record the coefficient of every term independently of its reduction."""
    if effect_mode:
        effects = recording_definitions(zip(EFFECT_TERMS, EFFECT_WEIGHTS, strict=True))
        metrics["loss_terms"].extend(effects["loss_terms"])
        metrics["total_accumulation_order"].extend(EFFECT_TERMS)
    for table in ("training_columns", "validation_columns"):
        columns = metrics[table]
        if effect_mode:
            for item in effects[table]:
                if item["name"].removesuffix("_eligible") in EFFECT_TERMS:
                    item["meaning"] = ("Sources with available targets" if item["name"].endswith("_eligible")
                                       else "Quadrature-weighted standardized Huber error per scheduled source")
                    if effect_mode == "spatial_contrast" and item["name"].endswith("_contrast"):
                        item["meaning"] = "Huber error of centered action differences in observed spatial RMS units"
                    columns.append(item)
        for column in columns:
            if column["name"] in REPLAY_TERMS:
                column["meaning"] = "Sum of stratum means with confidence and declared population shares"
            if column["name"] == "total":
                column["meaning"] = "Reported weighted component sum across the two successive optimizer applications"
        for name in REPLAY_STATISTICS:
            mass = name.endswith("_mass")
            columns.append(dict(name=name, dtype="float" if mass else "int",
                                unit="dimensionless" if mass else "count",
                                meaning="Sum over slots of " + name.replace("_", " ")))
    metrics["training_reduction"] = metrics["training_reduction"].split(" Replay every")[0] + (
        " Apply the ordinary gradient, then reevaluate replay and apply its gradient with the same AdamW moments."
        " Each replay term averages confidence times loss over scheduled slots in each stratum, including zeros."
        " The batch factor is applications per epoch times stratum share divided by stratum size."
        " Report the mean of those applications. These two updates are evaluated at different parameters.")
    metrics["validation_reduction"] = (
        "Fixed exposed FIT questions and noise. Replay covers original protected preference comparisons only.")
    if effect_mode:
        metrics["training_columns"].extend([
            dict(name="private_gradient_norm", dtype="float", unit="dimensionless",
                 meaning="Mean pre-clip gradient norm on the private decoder at replay applications"),
            dict(name="private_clipped_fraction", dtype="float", unit="fraction",
                 meaning="Fraction of replay applications clipping the private decoder independently"),
        ])
        metrics["training_reduction"] += (
            " Finite changes and within-fidelity contrasts use the original source batch at the replay application."
            " Average per source and channel, include zeros for missing groups. Clip the private decoder separately."
            f" Shared auxiliary gradients use mode {effect_mode}.")
        metrics["validation_reduction"] += " Evaluate the finite changes on a fixed exposed site and action sample."
    if effect_mode == "spatial_contrast":
        description = (
            " Couple both fidelities. Only for action differences, remove the quadrature mean in each pair"
            " and channel and divide by the centered target RMS with a 0.1 standardized-unit floor."
            " Keep the ordinary change error and the same quadrature reduction over pairs.")
        metrics["training_reduction"] += description
        metrics["validation_reduction"] += description
    if feasibility is not None:
        metrics["loss_terms"].append(dict(name=FEASIBILITY_LOSS, weight=feasibility.weight))
        metrics["total_accumulation_order"].append(FEASIBILITY_LOSS)
        for table in ("training_columns", "validation_columns"):
            metrics[table].extend([
                dict(name=FEASIBILITY_LOSS, dtype="float", unit="dimensionless",
                     meaning="Mean of squared positive terminal residuals per free group, then per sign and selected visit"),
                dict(name=f"{FEASIBILITY_LOSS}_eligible", dtype="int", unit="count",
                     meaning="Replay visits selected for terminal feasibility measurement"),
                *feasibility.columns,
            ])
        metrics["training_reduction"] += (
            " Apply terminal feasibility last at the replay update. Give each selected visit equal weight by "
            " multiplying its score by applications per epoch divided by the selected visit count."
            " A sign with no free groups contributes zero. A zero configured weight measures without a gradient."
        )
        metrics["validation_reduction"] += " Measure the terminal loss on the fixed feasibility slots with the saved weight."
    if progress is not None:
        metrics['loss_terms'].append(dict(name=PROGRESS_LOSS, weight=progress.weight))
        metrics['total_accumulation_order'].append(PROGRESS_LOSS)
        for table in ('training_columns', 'validation_columns'):
            metrics[table].extend([
                dict(name=PROGRESS_LOSS, dtype='float', unit='dimensionless',
                     meaning='Mean confidence-weighted initial physical progress loss per selected replay pair'),
                dict(name=f'{PROGRESS_LOSS}_eligible', dtype='int', unit='count',
                     meaning='Scheduled replay pairs including zero-weight unsupported outcomes'),
                *progress.columns,
            ])
        metrics['training_reduction'] += (
            ' Apply the integrated physical progress loss last, retaining all selected slots in its denominator.'
            ' Apply inherited confidence once. Gradients pass through realized edits and the frozen response.'
            ' A zero configured weight takes the same measurements with gradients disabled.'
        )
        metrics['validation_reduction'] += ' Measure the matched rollout slots on fixed FIT monitor questions.'
    if scale_classes:
        metrics["loss_terms"].append(dict(name=SCALE_LOSS, weight=SCALE_WEIGHT))
        metrics["total_accumulation_order"].append(SCALE_LOSS)
        for table in ("training_columns", "validation_columns"):
            metrics[table].extend([
                dict(name=SCALE_LOSS, dtype="float", unit="dimensionless",
                     meaning="Categorical cross-entropy of the replay target scale probabilities, weighted by the allocated visits"),
                dict(name=f"{SCALE_LOSS}_eligible", dtype="int", unit="count",
                     meaning="Replay visits carrying two declared scale laws"),
                *scale_columns(scale_classes),
            ])
        metrics["training_reduction"] += (
            " The realized class conditions each absolute velocity target. Mix relative velocities at the shared "
            "state using private class posterior weights. Sample the ordinary kernel class using one matched uniform "
            "per draw and stop the discrete choice gradient. Append scale cross-entropy once at the replay application."
        )
        metrics["validation_reduction"] += " Score fixed scale laws and matched kernel uniforms on the exposed FIT monitor."


def response_errors(model, example, *, detached, spatial_contrast=False):
    prediction = model.private_decoder(model.response, example.sites, example.actions, detached=detached)
    losses = finite_effect_loss(prediction, example.changes, example.valid, example.weights,
                                action_valid=example.action_valid, spatial_contrast=spatial_contrast)
    available = (example.action_valid & example.valid.any((-1, -2))).sum(1)
    return (losses.absolute, losses.contrast), ((available > 0).sum(), (available > 1).sum())


class ReplayStudy:
    """Keep slot counters and append position under the training provider's recovery state."""

    def __init__(self, batches, run, effect_mode=None, supervision=None):
        self.batches = batches
        self.ledger = Path(run) / "metrics/paired_exposures.bin"
        self.rows = 0
        self.progress_ledger = (Path(run) / 'metrics/physical_progress_exposures.bin'
                                if getattr(batches.get('training'), 'progress', None) is not None else None)
        self.progress_rows = 0
        self.progress_dtype = getattr(getattr(batches.get('training'), 'progress', None),
                                      'exposure_dtype', PROGRESS_EXPOSURE)
        self.effect_mode = effect_mode
        self.supervision = supervision
        if effect_mode is not None and (effect_mode not in EFFECT_MODES or supervision is None):
            raise ValueError("Finite-response fitting requires a private supervision provider and gradient boundary")

    def state_dict(self):
        state = {"rows": self.rows, "training": self.batches["training"].state_dict()}
        if self.progress_ledger is not None:
            state['progress_rows'] = self.progress_rows
        return state

    def load_state_dict(self, state):
        self.batches["training"].load_state_dict(state["training"])
        self.rows = state["rows"]
        if self.rows or self.ledger.exists():
            length = self.rows * REPLAY_EXPOSURE.itemsize
            with self.ledger.open("r+b") as stream:
                if stream.seek(0, 2) < length:
                    raise ValueError("Missing paired exposures before the recovery point")
                stream.truncate(length)
        if self.progress_ledger is not None:
            self.progress_rows = state['progress_rows']
            if self.progress_rows or self.progress_ledger.exists():
                length = self.progress_rows * self.progress_dtype.itemsize
                with self.progress_ledger.open('r+b') as stream:
                    if stream.seek(0, 2) < length:
                        raise ValueError('Missing physical progress exposures before the recovery point')
                    stream.truncate(length)

    def append(self, exposure):
        if exposure.dtype != REPLAY_EXPOSURE:
            raise ValueError("Unexpected paired exposure layout")
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("ab") as stream:
            if stream.tell() != self.rows * exposure.dtype.itemsize:
                raise ValueError("Unexpected paired exposure append position")
            exposure.tofile(stream)
        self.rows += len(exposure)

    def append_progress(self, exposure):
        if self.progress_ledger is None or exposure.dtype != self.progress_dtype:
            raise ValueError('Unexpected physical progress exposure layout')
        with self.progress_ledger.open('ab') as stream:
            if stream.tell() != self.progress_rows * self.progress_dtype.itemsize:
                raise ValueError('Unexpected physical progress exposure append position')
            exposure.tofile(stream)
        self.progress_rows += len(exposure)

    def effect_terms(self, model, sources, *, epoch, device, training):
        values, counts = [], []
        for fidelity in ("measured", "weak"):
            detached = self.effect_mode == "detached" or (self.effect_mode == "measured_only" and fidelity == "weak")
            example = self.supervision.batch(sources, epoch if training else 1001, fidelity=fidelity, device=device)
            errors, eligible = response_errors(
                model, example, detached=detached, spatial_contrast=self.effect_mode == "spatial_contrast",
            )
            values.extend(errors)
            counts.extend(eligible)
        return torch.stack(values), torch.stack(counts)
