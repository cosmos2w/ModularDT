"""Source-balanced training of a conditional flow on measured and weak interventions."""

from functools import partial
import math
from pathlib import Path

import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all

from .field_recipes import CONFIGURATIONS
from .field_choice_replay import CHOICE_TERMS
from .field_feasibility import FEASIBILITY_LOSS
from .field_physical_progress import PROGRESS_LOSS
from .field_replay_fit import EFFECT_TERMS, EFFECT_WEIGHTS, record_allocation
from .field_replay_allocation import REPLAY_STATISTICS
from .field_replay import PreferenceReplay, REPLAY_DRAWS, REPLAY_TERMS
from .field_scale import SCALE_LOSS, SCALE_WEIGHT, scale_columns
from .field_objective import FIELD_LOSS_NAMES as TERMS, FIELD_LOSS_WEIGHTS as WEIGHTS
from .multiregion_fit import fit_multiregion, resolved_configuration
from .multiregion_recording import plot_and_link, recording_definitions

CHECKPOINT_SCHEMA = "honf_field_edit_flow_v1"
PHYSICAL_CHECKPOINT_SCHEMA = 'honf_physical_field_edit_flow_v1'
DIAGNOSTICS = {
    "measured_discrepancy": "Nonnegative descriptive kernel discrepancy on measured comparisons",
    "weak_discrepancy": "Nonnegative descriptive kernel discrepancy on weak comparisons",
    "weak_flow_mass": "Sum of effective question weights divided by four times source count",
    "weak_pair_mass": "Sum of minimum paired question weights divided by source count",
}


def _loss_spec(velocity, weak_velocity_weight=None):
    if not velocity:
        return TERMS, WEIGHTS
    from .field_objective import FIELD_VELOCITY_LOSS_NAMES, FIELD_VELOCITY_LOSS_WEIGHTS
    weights = FIELD_VELOCITY_LOSS_WEIGHTS
    if weak_velocity_weight is not None:
        if not math.isfinite(weak_velocity_weight) or weak_velocity_weight < 0:
            raise ValueError("Expected a finite nonnegative weak velocity weight")
        weights = (weights[0], weak_velocity_weight)
    return TERMS + FIELD_VELOCITY_LOSS_NAMES, WEIGHTS + weights


def definitions(*, velocity=False, focused=False, weak_velocity_weight=None, replay=None, analytic_path=False):
    if analytic_path and replay is None:
        raise ValueError("Analytic path targets require supplementary replay")
    if not velocity and (weak_velocity_weight is not None or replay is not None):
        raise ValueError("Conditional replay and velocity weights require paired velocity")
    terms, weights = _loss_spec(velocity, weak_velocity_weight)
    if replay is not None:
        if replay not in ("joint", "interleaved"):
            raise ValueError("Unknown preference replay mode")
        terms += REPLAY_TERMS
        weights += (1., 1.)
    result = recording_definitions(zip(terms, weights, strict=True))
    result.update(
        training_reduction="Mean across source visits. Divide measured flow by eight and weak flow by four. "
                           "One pair per fidelity at most. Empty slots contribute zero. Apply weak question mass "
                           "once. Paired loss is a signed two-draw estimate. Combine terms in the saved order.",
        validation_reduction="Same fixed-denominator objective on frozen questions and noise for exposed FIT "
                             "diagnostics only. No inverse DEV, TEST or independent verification examples.",
        selection="Minimum exposed FIT diagnostic total for inspection. Comparisons use raw terminal weights.",
    )
    if velocity:
        result["training_reduction"] += (
            " Compare both velocities at a common mixture state, averaging two draws per pair."
            " Weight by density overlap and divide by 0.01 plus squared reference change per free rank."
            " Use the oriented reference for the denominator even for neutral supervision."
        )
    if replay is not None:
        target = "absolute velocity along private posterior-mean paths" if analytic_path else "sampled flow"
        result["training_reduction"] += (
            f" Replay every reliable preference once with {REPLAY_DRAWS} matched Gaussian draws per sign."
            f" Add the question means of confidence-weighted {target} and normalized paired velocity."
            " A joint batch uses a single optimizer update. Interleaved replay updates after its source batch."
        )
        result["validation_reduction"] += " Include fixed replay draws on the same exposed FIT sources."
        result["preference_replay"] = replay
        if analytic_path:
            result["training_reduction"] += " Assign the eight projected Euler stages without replacement."
            result["validation_reduction"] += " Use identical analytic targets on fixed monitor noise."
            result["replay_flow_target"] = "analytic_path"
    if focused:
        result["training_columns"].append(dict(name="clipped_fraction", dtype="float", unit="fraction",
            meaning="Fraction of training batches with pre-clip parameter gradient norm above the limit"))
    for table in ("training_columns", "validation_columns"):
        for column in result[table]:
            name = column["name"]
            if name.removesuffix("_eligible") in REPLAY_TERMS:
                column["meaning"] = ("Number of replayed questions" if name.endswith("_eligible") else
                                     f"Confidence weighted mean {name.replace('_', ' ')} loss per replayed question")
            elif name in terms:
                column["meaning"] = f"Mean {name.replace('_', ' ')} per visited source before outer weighting"
            elif name.endswith("_eligible"):
                column["meaning"] = "Number of eligible sampled draws or paired comparisons"
            elif name == "partition":
                column["meaning"] = "Diagnostic on the fixed exposed FIT sources"
        result[table].extend(dict(name=name, meaning=meaning, dtype="float", unit="dimensionless")
                             for name, meaning in DIAGNOSTICS.items())
    return result


def fit_epoch(model, objective, data, split, *, epoch, batch_size, definitions, device, optimizer=None,
              generator=None, trainable=(), gradient_clip=1., capture_gradients=False,
              replay_batches=None, weak_velocity_weight=None):
    """Keep original source batches and optionally teach paired response at every batch."""
    terms, weights = _loss_spec(data.recipe.velocity, weak_velocity_weight)
    replay = None if replay_batches is None else replay_batches[split]
    probe_reader = getattr(model, 'probe_reader', None)
    mode = definitions.get("preference_replay")
    if (mode is None) != (replay is None):
        raise ValueError("Saved preference replay mode differs from the active batches")
    all_terms, all_weights = (terms, weights) if replay is None else (terms + REPLAY_TERMS, weights + (1., 1.))
    study = getattr(data, "replay_study", None)
    effects = study is not None and study.effect_mode
    progress = getattr(replay, 'progress', None)
    rollout = progress or getattr(replay, 'feasibility', None)
    rollout_loss = PROGRESS_LOSS if progress is not None else FEASIBILITY_LOSS
    scales = getattr(replay, "scale_classes", ())
    choice_weights = getattr(replay, 'choice_weights', ())
    if choice_weights:
        all_terms += CHOICE_TERMS
        all_weights += choice_weights
    if effects:
        all_terms += EFFECT_TERMS
        all_weights += EFFECT_WEIGHTS
    if rollout is not None:
        all_terms += (rollout_loss,)
        all_weights += (rollout.weight,)
    if scales:
        all_terms += (SCALE_LOSS,)
        all_weights += (SCALE_WEIGHT,)
    components_count = len(terms) + 2
    if (tuple(definitions["total_accumulation_order"]) != all_terms
            or tuple(t["weight"] for t in definitions["loss_terms"]) != all_weights):
        raise ValueError("Saved field objective or accumulation order changed")
    training = optimizer is not None
    model.train(training)
    count = data.size(split)
    order = torch.randperm(count, generator=generator) if training else torch.arange(count)
    sums = torch.zeros(len(terms) + len(DIAGNOSTICS), dtype=torch.float64, device=device)
    eligible = torch.zeros(len(terms), dtype=torch.int64, device=device)
    norms = torch.zeros((), dtype=torch.float64, device=device)
    clipped = torch.zeros((), dtype=torch.int64, device=device)
    updates, seen = 0, 0
    gradient_squares = {}
    replayed = 0
    replay_sums = sums.new_zeros(len(REPLAY_TERMS)) if replay is not None else None

    if choice_weights:
        choice_sums = sums.new_zeros(len(CHOICE_TERMS))
        choice_counts = eligible.new_zeros(len(CHOICE_TERMS))
    stats = dict.fromkeys(REPLAY_STATISTICS, 0.)
    shared = [p for name, p in model.named_parameters()
              if p.requires_grad and not name.startswith("private_decoder.")]
    if effects:
        effect_sums = sums.new_zeros(len(EFFECT_TERMS))
        effect_counts = eligible.new_zeros(len(EFFECT_TERMS))
        private_norms, private_clipped = norms.clone(), clipped.clone()
    if rollout is not None:
        selected_count = len(rollout.selection(epoch, monitor=not training))
        rollout_sum = sums.new_zeros(())
        rollout_visits = 0
        rollout_statistics = dict.fromkeys((column['name'] for column in rollout.columns), 0)
    if scales:
        scale_recording = scale_columns(scales)
        scale_statistics = dict.fromkeys((column["name"] for column in scale_recording), 0)
        scale_sum = sums.new_zeros(())
        scale_visits = 0

    @torch.no_grad()
    def advance(*, private=False):
        nonlocal norms, clipped, updates, private_norms, private_clipped
        if capture_gradients:
            for name, parameter in trainable:
                if parameter.grad is not None:
                    group = name.partition(".")[0]
                    gradient_squares[group] = gradient_squares.get(group, 0) + parameter.grad.square().sum()
        norm = torch.nn.utils.clip_grad_norm_(shared, gradient_clip)
        if private:
            magnitude = torch.nn.utils.clip_grad_norm_(model.private_decoder.parameters(), gradient_clip)
            private_norms += magnitude
            private_clipped += magnitude > gradient_clip
        norms += norm
        if data.recipe.focus:
            clipped += norm > gradient_clip
        optimizer.step()
        updates += 1

    for index_in_epoch, indices in enumerate(order.split(batch_size)):
        if probe_reader is not None:
            probe_reader.set_stage('ordinary_supervision')
        size = len(indices)
        flow, pairs = data.batch(split, indices.tolist(), epoch=epoch, device=device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            values = objective(model, flow, pairs, sources=size)
            if training:
                values.total.backward()
            extra = None
            if replay is not None:
                if training and mode == "interleaved":
                    advance()
                    optimizer.zero_grad(set_to_none=True)
                if probe_reader is not None:
                    probe_reader.set_stage('paired_replay')
                extra = replay.calculate(model, index_in_epoch, epoch, monitor=not training)
                endpoint = None
                scale = None
                if study is not None:
                    for name, value in extra.statistics.items():
                        stats[name] += value
                    if training:
                        study.append(extra.exposure)
                    endpoint = extra.progress if progress is not None else extra.feasibility
                    scale = extra.scale
                    choice = extra.choice
                    extra = extra.scheduled, extra.losses
                if extra is not None:
                    replay_loss = sum(extra[1])
                    if choice_weights and choice is not None:
                        choice_sums += torch.stack(choice[0]).detach().double()
                        choice_counts += choice[1]
                        for coefficient, term in zip(choice_weights, choice[0], strict=True):
                            replay_loss = replay_loss + coefficient * term
                    if effects:
                        sources = data.train_indices if training else data.monitor
                        errors, observed = study.effect_terms(
                            model, [sources[i] for i in indices.tolist()], epoch=epoch, device=device, training=training,
                        )
                        effect_sums += errors.detach().double().sum(1)
                        effect_counts += observed
                        for term, weight in zip(errors, EFFECT_WEIGHTS, strict=True):
                            replay_loss = replay_loss + term.sum() * (weight * replay.batches / count)
                    if endpoint is not None:
                        rollout_sum += endpoint.loss_sum.detach()
                        rollout_visits += endpoint.visits
                        for name, value in endpoint.statistics.items():
                            rollout_statistics[name] += value
                        if training and rollout.weight > 0:
                            replay_loss = replay_loss + endpoint.loss_sum * (rollout.weight * replay.batches / selected_count)
                    if scale is not None:
                        scale_sum += scale.loss.detach()
                        scale_visits += scale.visits
                        for name, value in scale.statistics.items():
                            scale_statistics[name] += value
                        replay_loss = replay_loss + SCALE_WEIGHT * scale.loss
                    if training:
                        replay_loss.backward()
                        if progress is not None and endpoint is not None:
                            # Grouped exposures include the gradients of the actual weighted loss.
                            study.append_progress(endpoint.exposure)
        with torch.no_grad():
            seen += size
            components = [getattr(values, key) for key in (*terms, "measured_discrepancy", "weak_discrepancy")]
            sums[:components_count] += torch.stack(components).double() * size
            for index, batch in enumerate((flow, pairs)):
                if batch is None:
                    continue
                live = batch.weight > 0
                eligible[index] += (live & ~batch.weak).sum()
                eligible[index + 2] += (live & batch.weak).sum()
                sums[index + components_count] += (batch.weight * batch.weak).sum(dtype=torch.float64) / (4 if index == 0 else 1)
            if data.recipe.velocity and pairs is not None:
                live = ((pairs.weight > 0) & (pairs.conditions["rank"][::2] > 0)
                        & (pairs.probabilities.sum(-1) > 0).all(1))
                eligible[4] += (live & ~pairs.weak).sum()
                eligible[5] += (live & pairs.weak).sum()
            if training and mode != "interleaved":
                advance()
            if extra is not None:
                questions, losses = extra
                replay_sums += torch.stack(losses).double() * (questions if study is None else 1)
                replayed += questions
                if training and mode == "interleaved":
                    advance(private=effects)
    if seen != count:
        raise ValueError("An epoch must use the entire declared source order exactly once")
    row = dict(zip((*terms, *DIAGNOSTICS), (sums / count).tolist(), strict=True))
    if replay is not None:
        if replayed != replay.size:
            raise ValueError("Replay did not cover every comparison exactly once")
        denominator = replayed if study is None else replay.batches
        row.update(zip(REPLAY_TERMS, (replay_sums / denominator).tolist(), strict=True))
        if choice_weights:
            row.update(zip(CHOICE_TERMS, (choice_sums / denominator).tolist(), strict=True))
            row.update({f'{name}_eligible': count for name, count in zip(CHOICE_TERMS, choice_counts.tolist(), strict=True)})
        if study is not None:
            row.update({key: value if key.endswith("_mass") else int(value) for key, value in stats.items()})
        if effects:
            row.update(zip(EFFECT_TERMS, (effect_sums / count).tolist(), strict=True))
            row.update({f"{key}_eligible": n for key, n in zip(EFFECT_TERMS, effect_counts.tolist(), strict=True)})
            if training:
                row.update(private_gradient_norm=private_norms.item() / replay.batches,
                           private_clipped_fraction=private_clipped.item() / replay.batches)
        row.update({f"{key}_eligible": replayed for key in REPLAY_TERMS})
        if rollout is not None:
            if rollout_visits != selected_count:
                raise ValueError('Terminal rollout measurement did not cover every selected visit exactly once')
            row[rollout_loss] = rollout_sum.item() / max(1, selected_count)
            row[f'{rollout_loss}_eligible'] = rollout_visits
            for column in rollout.columns:
                name = column["name"]
                convert = int if column["dtype"] == "int" else float
                row[name] = convert(rollout_statistics[name])
        if scales:
            row[SCALE_LOSS] = scale_sum.item() / replay.batches
            row[f"{SCALE_LOSS}_eligible"] = scale_visits
            for column in scale_recording:
                name = column["name"]
                value = scale_statistics[name]
                row[name] = int(value) if column["dtype"] == "int" else float(value) / replay.batches
    row.update(epoch=epoch, base_visits=count, total=sum(row[key] * w for key, w in zip(all_terms, all_weights, strict=True)))
    row.update({f"{key}_eligible": value for key, value in zip(terms, eligible.tolist(), strict=True)})
    if training:
        if data.recipe.focus:
            row.update(clipped_fraction=clipped.item() / updates)
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"],
                   gradient_norm=norms.item() / updates)
    gradients = {key: math.sqrt(value.item() / updates) for key, value in gradient_squares.items()}
    if not all(math.isfinite(value) for value in (*row.values(), *gradients.values())):
        raise FloatingPointError(f"Nonfinite field-edit objective or gradient at epoch {epoch} ({split})")
    return row, gradients


def train(data, *, run, device, stop_after=None, resume=False, technical=False, disable_progress=False, started=None,
          probe_cache_bytes=None):
    from .field_objective import field_edit_objective

    seed_all(data.seed)
    model, dimensions = data.model()
    probe_reader = getattr(model, 'probe_reader', None)
    if probe_cache_bytes is not None:
        if probe_reader is None:
            raise ValueError('Finite probe cache settings require a physical field flow')
        from .field_finite_condition import FiniteProbeReader

        model.probe_reader = probe_reader = FiniteProbeReader(cache_bytes=probe_cache_bytes)
    config = resolved_configuration(configuration=data.configuration, seed=data.seed, bank=str(data.bank_path),
                                    dimensions=dimensions, parents=data.parents, technical=technical,
                                    recipe="field_conditioned_continuous_action_flow")
    config.update(batch_size=16, technical_limit=100, technical_review_every_epoch=False,
                  review_epochs=[2, 100, 500, 1000] if technical else [100, 500, 1000], **data.input_paths)
    objective = field_edit_objective
    mode = config.get("preference_replay")
    weak_weight = config.get("weak_velocity_weight")
    analytic_path = config.get("analytic_replay_path", False)
    metrics = definitions(velocity=data.recipe.velocity, focused=bool(data.recipe.focus),
                          weak_velocity_weight=weak_weight, replay=mode, analytic_path=analytic_path)
    if config.get("include_unguarded_preferences"):
        metrics["training_reduction"] += " Include unguarded preference pairs only in supplementary training replay."
        metrics["validation_reduction"] += " The replay monitor uses only the original guarded preference pairs."
    from .field_recipes import GROUPED_CONFIGURATIONS
    if data.configuration in GROUPED_CONFIGURATIONS:
        metrics["training_reduction"] += (
            " Replay rotates multi-direction measured and weak questions with all eligible alternatives."
        )
        metrics["validation_reduction"] += " Monitor the unchanged historical guarded preference questions."
    elif config.get("include_protected_reversals"):
        metrics["training_reduction"] += (
            " Include protected multi-demand hard reversals in the replay mean with their original progress rules."
        )
        metrics["validation_reduction"] += " Exclude supplementary hard reversals from the replay monitor."
    batches = None
    if config.get("replay_allocation"):
        batches = data.prepare_replay(run, device, config["batch_size"])
        study = batches["training"]
        if hasattr(study, 'choice_weights'):
            names = ('Probe cross entropy', 'Raw four-score Huber loss', 'Paired measured correction Huber loss')
            for term, weight, label in zip(CHOICE_TERMS, study.choice_weights, names, strict=True):
                metrics['loss_terms'].append(dict(name=term, weight=weight))
                metrics['total_accumulation_order'].append(term)
                for table in ('training_columns', 'validation_columns'):
                    metrics[table].extend([
                        dict(name=term, dtype='float', unit='dimensionless', meaning=label + ' per scheduled group'),
                        dict(name=term + '_eligible', dtype='int', unit='count', meaning='Groups supporting ' + label),
                    ])
        record_allocation(metrics, data.effect_mode, feasibility=study.feasibility, scale_classes=study.scale_classes,
                          progress=study.progress)
        if hasattr(study, 'choice_weights'):
            metrics['validation_reduction'] += (
                ' Probe targets use fixed monitoring laws. Raw contrasts and measured corrected values are unavailable'
                ' on this panel and recorded as zeros with zero eligible counts.')
    elif mode is not None:
        batches = {split: PreferenceReplay(data.replay_examples(split), data.packet, seed=data.seed, device=device,
                                           analytic_path=analytic_path,
                                           batches=math.ceil(data.size(split) / config["batch_size"]))
                   for split in ("training", "monitoring")}
    if batches is not None:
        config["replay_comparisons"] = {split: lesson.size for split, lesson in batches.items()}
        config["replay_draws"] = REPLAY_DRAWS
    epoch_fn = fit_epoch
    if weak_weight is not None or mode is not None:
        epoch_fn = partial(fit_epoch, replay_batches=batches, weak_velocity_weight=weak_weight)
    review = None
    if data.recipe.focus:
        from .field_gradients import review_field_gradients
        objective = partial(field_edit_objective, paired_velocity=data.recipe.velocity)
        if weak_weight is not None:
            objective = partial(objective, velocity_weights=_loss_spec(True, weak_weight)[1][-2:])
        review = partial(review_field_gradients, objective=objective, definitions=metrics)
        if batches is not None:
            review = partial(review, replay=batches["monitoring"])
    runtime_receipt = None
    if probe_reader is not None:
        work_path = Path(run) / 'logs/finite_probe_work.jsonl'
        runtime_receipt = {'finite_probe_cache_limit_bytes': probe_reader.cache_bytes,
                           'finite_probe_field_cache_limit_bytes': probe_reader.field_capacity,
                           'finite_probe_score_cache_limit_bytes': probe_reader.score_capacity}
        measure_epoch = epoch_fn
        measure_review = review

        def epoch_fn(model, objective, data, split, *, epoch, **options):
            with probe_reader.record_work(work_path, epoch=epoch, partition=split, stage='ordinary_supervision'):
                return measure_epoch(model, objective, data, split, epoch=epoch, **options)

        if measure_review is not None:
            def review(model, data, epoch):
                with probe_reader.record_work(work_path, epoch=epoch, partition='monitoring', stage='gradient_review'):
                    return measure_review(model, data, epoch)

    return fit_multiregion(
        model.to(device), objective, data, terms=None, config=config, run=run, stop_after=stop_after,
        resume=resume, disable_progress=disable_progress, process_started=started, epoch_fn=epoch_fn,
        definitions=metrics,
        checkpoint_schema=PHYSICAL_CHECKPOINT_SCHEMA if 'finite_response' in dimensions else CHECKPOINT_SCHEMA,
        review_diagnostics=review,
        runtime_receipt=runtime_receipt,
        plotter=partial(plot_and_link, exposed_fit=True, monitor_label="Fixed exposed FIT requests"),
    )


def restore_model(checkpoint, device):
    from .field_flow import FieldFlow, ScaleConditionalFieldFlow
    from .field_physical_flow import PhysicalFieldFlow
    from .field_recipes import PHYSICAL_CONFIGURATIONS

    state = load_trusted_checkpoint(checkpoint, map_location="cpu")
    physical = state.get('schema') == PHYSICAL_CHECKPOINT_SCHEMA
    if physical:
        if state.get('configuration') not in PHYSICAL_CONFIGURATIONS or 'finite_response' not in state['dimensions']:
            raise ValueError('Physical field-edit checkpoints must declare the included frozen response')
        if not any(key.startswith('frozen_decoder.') for key in state['model']):
            raise ValueError('Physical field-edit checkpoint is missing frozen response decoder weights')
        if not any(key.startswith('response.') for key in state['model']):
            raise ValueError('Physical field-edit checkpoint is missing frozen response encoder weights')
        from .field_choice_flow import FieldChoiceFlow
        from .field_recipes import CHOICE_CONFIGURATIONS
        cls = FieldChoiceFlow if state['configuration'] in CHOICE_CONFIGURATIONS else PhysicalFieldFlow
        model = cls(**state['dimensions'])
    elif state['schema'] != CHECKPOINT_SCHEMA or state['configuration'] not in CONFIGURATIONS \
            or state['configuration'] in PHYSICAL_CONFIGURATIONS:
        raise ValueError("Expected a field-edit flow checkpoint")
    else:
        cls = ScaleConditionalFieldFlow if "scale_classes" in state["dimensions"] else FieldFlow
        model = cls(**state["dimensions"])
    public = {key: value for key, value in state["model"].items() if not key.startswith("private_decoder.")}
    model.load_state_dict(public)
    return model.eval().to(device), state["normalization"], state["configuration"], state["seed"], state["epoch"]
