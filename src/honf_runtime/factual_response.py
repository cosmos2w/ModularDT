"""One bounded signed-change objective on a native physical-field trainer.

The case supplies measurements on two real scenes in a common frame. The
policy contains no field names, case identifiers or device assignments.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from types import MethodType

import torch

from .supported_response_objective import _fields
from .supported_response_task import SupportedResponseSampler
from .unified_training import LossTerm

LOSS = "factual_response/signed_change"


@dataclass(frozen=True)
class FactualResponsePolicy:
    enabled: bool = True
    seed: int = 19019
    sample_count: int = 128
    reconstruction_fraction: float = 0.5
    consecutive_reviews: int = 2
    ramp_epochs: int = 40
    maximum_gradient_ratio: float = 0.20
    norm_decay: float = 0.95

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.seed) is not int or self.seed < 0:
            raise ValueError("Use an explicit boolean and a nonnegative integer seed.")
        for name in ("sample_count", "consecutive_reviews", "ramp_epochs"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "consecutive_reviews" else 1):
                raise ValueError(f"Invalid {name} for factual supervision.")
        if not (0 < self.reconstruction_fraction <= 1 and 0 < self.maximum_gradient_ratio < 1
                and 0 <= self.norm_decay < 1):
            raise ValueError("Invalid reconstruction fraction, gradient ratio or norm decay.")


def signed_change(example, views):
    """Return a native-view mean on supplied physical mass, or None off support."""
    total, weight, supported, resolved = signed_change_sum(example, views)
    return (total / weight if weight else None), supported, resolved


def signed_change_sum(example, views):
    """Accumulate valid field weights across pairs without rescaling physical masses."""
    return paired_error_sums(example, views, include_fields=False)[1:]


def paired_error_sums(example, views, *, include_fields=True):
    """Evaluate both scene errors and their signed change on the same physical mass.

    The first two returned numerators share a supported field-weight denominator.
    Keeping the original measured-change arithmetic also preserves historical fits.
    """
    if example.get("source_kind", "observed") != "observed":
        raise ValueError("Only measured training pairs have signed-change targets.")
    fields = _fields(example)
    if len({field["name"] for field in fields}) != len(fields):
        raise ValueError("Repeated physical field in a single comparison.")
    absolute, pieces, weights, supported, resolved = [], [], [], 0, 0
    for field in fields:
        pred = field["predictions"]
        if pred.ndim != 3 or pred.shape[1] != 2 or not views or not 0 <= min(views) <= max(views) < len(pred):
            raise ValueError("Expected native prediction views on two aligned states.")
        scale, weight = float(field["scale"]), float(field["weight"])
        floor = float(field["resolution_floor"])
        if not (0 < scale < math.inf and 0 <= weight < math.inf and 0 <= floor < math.inf):
            raise ValueError("Invalid native field scale, weight or resolution.")
        ref = torch.as_tensor(field["references"], device=pred.device).detach()
        mask = torch.as_tensor(field["common_mask"], device=pred.device, dtype=torch.bool)
        mass = torch.as_tensor(field["masses"], device=pred.device).detach()
        if ref.shape != pred.shape[1:] or mask.shape != pred.shape[2:] or mass.shape != mask.shape:
            raise ValueError("Physical observations and weights must align.")
        if not bool((torch.isfinite(mass) & (mass >= 0) & (mask | (mass == 0))).all()):
            raise ValueError("Use nonnegative finite weights and zero mass outside support.")
        valid = mask & (mass > 0)
        if not weight or not bool(valid.any()):
            continue
        # Select *before* subtraction. Missing observations may contain NaNs.
        dtype = torch.promote_types(pred.dtype, torch.promote_types(ref.dtype, mass.dtype))
        ref = ref[:, valid].to(dtype)
        values = pred[list(views)][:, :, valid].to(dtype)
        if include_fields:
            errors = (values - ref) / scale
            absolute.append((errors.square() * mass[valid]).sum(-1).mean() * weight)
        target = ref[1] - ref[0]
        residual = ((values[:, 1] - values[:, 0]) - target) / scale
        pieces.append((residual.square() * mass[valid]).sum(-1).mean() * weight)
        weights.append(weight)
        supported += 1
        resolved += int((target.square() * mass[valid]).sum() > floor ** 2)
    return sum(absolute), sum(pieces), sum(weights), supported, resolved


def review_reconstruction(state, policy, epoch, score):
    """Only scheduled reviews count. Stop-only validation cannot move the trigger."""
    if state["active_from"] is not None:
        return
    if not math.isfinite(score) or score < 0 or epoch <= state["last_review"]:
        raise ValueError("Expected chronological, finite native reconstruction scores.")
    state["last_review"] = epoch
    if state["reference_score"] is None:
        state["reference_score"] = score
    ready = score <= state["reference_score"] * policy.reconstruction_fraction
    state["ready_reviews"] = state["ready_reviews"] + 1 if ready else 0
    if state["ready_reviews"] >= policy.consecutive_reviews:
        state["active_from"] = epoch + 1


def _flat(values, parameters):
    return torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
                      for p, g in zip(parameters, values)])


def apply_bounded_response(parameters, objective, policy, state, epoch):
    """Use one backward per objective and the native gradient already accumulated.

    The response coefficient is detached. The norm ceiling applies before
    joint clipping, independently of the number of observations or groups.
    """
    gradients = torch.autograd.grad(objective, parameters, allow_unused=True)
    native = _flat((p.grad for p in parameters), parameters)
    response = _flat(gradients, parameters)
    nf, nr, dot = torch.stack((native.norm(), response.norm(), native @ response)).tolist()
    if not all(map(math.isfinite, (nf, nr, dot))):
        raise FloatingPointError("Nonfinite native or response gradient.")
    cosine = max(-1., min(1., dot / (nf * nr))) if nf and nr else 0.
    previous = state["recent_norm"]
    recent = nr if previous is None else policy.norm_decay * previous + (1 - policy.norm_decay) * nr
    state["recent_norm"] = recent
    ramp = min(1., (epoch - state["active_from"] + 1) / policy.ramp_epochs)
    limit = policy.maximum_gradient_ratio * ramp * (1 + min(0., cosine))
    coefficient = limit * nf / max(nr, recent) if nr else 0.
    if coefficient:
        for p, gradient in zip(parameters, gradients):
            if gradient is not None:
                if p.grad is None:
                    p.grad = gradient.detach() * coefficient
                else:
                    p.grad.add_(gradient.detach(), alpha=coefficient)
    stats = dict(native_norm=nf, response_norm=nr, cosine=cosine, coefficient=coefficient,
                 applied_ratio=coefficient * nr / nf if nf else 0., conflicts=int(cosine < 0),
                 raw_change=float(objective.detach()))
    return coefficient, stats, native


_MEANINGS = {
    "pairs": "Executed factual pairs including draws with no supported fields",
    "supported": "Field comparisons on positive common mass",
    "resolved": "Field comparisons above the physical resolution floor",
    "applied": "Updates with a nonzero applied change gradient",
    "native_norm": "Sum of native gradient norms on supported pairs before joint clipping",
    "response_norm": "Sum of unweighted response gradient norms on supported pairs",
    "cosine": "Sum of native and response gradient cosines, zero when undefined",
    "conflicts": "Supported pairs with negative gradient alignment",
    "coefficient": "Sum of detached response coefficients on supported pairs",
    "applied_ratio": "Sum of applied response to native gradient norm ratios before clipping",
    "raw_change": "Sum of unweighted signed-change squared errors on supported pairs",
    "clipped": "All native updates whose measured preclip norm exceeded the configured threshold",
    "native_displacement_dot": "Sum of native gradient dot actual parameter displacement on supported pairs",
    "native_ascent": "Supported pairs with positive native gradient dot actual AdamW displacement",
    "neural_queries": "Total neural queries reported by the response binding",
    "scene_preparations": "Total scene preparations reported by the response binding",
    "common_positions": "Common physical positions reported by the response binding",
}


def attach_factual_response(model, provider, settings, *, engine_config=None):
    """Attach the shared method to a native provider exposing factual_binding."""
    if "reconstruction_epochs" in settings:
        from .protected_response import attach_protected_response

        return attach_protected_response(model, provider, settings, engine_config=engine_config)
    policy = FactualResponsePolicy(**settings)
    if not policy.enabled:
        return model, provider
    if getattr(provider, "auxiliary_loss_names", ()) or callable(getattr(provider, "auxiliary_update_terms", None)):
        raise ValueError("Factual training requires a native provider without other auxiliary losses.")
    binding = provider.factual_binding(sample_count=policy.sample_count, seed=policy.seed)
    examples = tuple(binding.deck["factual_examples"])
    records = {str(row["id"]): row for row in examples}
    if len(records) != len(examples) or any(row.get("source_kind") != "observed" for row in examples):
        raise ValueError("Use unique factual TRAIN examples.")
    views = tuple(binding.native_views)
    native_identity = provider.identity_payload
    sampler = SupportedResponseSampler(examples, seed=policy.seed) if examples else None
    identity = dict(policy=asdict(policy), binding=binding.identity_payload(),
                    groups=len(sampler.groups) if sampler else 0, pairs=len(examples),
                    status="supported" if examples else "native only, no factual TRAIN pairs")

    def identity_payload(self):
        return {**native_identity(), "factual_response": copy.deepcopy(identity)}

    provider.identity_payload = MethodType(identity_payload, provider)
    if not examples:
        return model, provider

    native_state = getattr(provider, "training_state_dict", dict)
    load_native = getattr(provider, "load_training_state_dict", None)
    native_columns = tuple(provider.training_history_columns())
    native_definitions = getattr(provider, "training_column_definitions", dict)
    native_metadata = provider.loss_metadata
    native_after = getattr(provider, "after_optimizer_step", None)
    native_complete = getattr(provider, "completed_training_epoch", None)
    state = dict(active_from=1 if policy.consecutive_reviews == 0 else None, reference_score=None,
                 ready_reviews=0, last_review=0, recent_norm=None)
    work = dict.fromkeys(_MEANINGS, 0.)
    preclip_norms = []
    probe = None
    provider.auxiliary_loss_names = (LOSS,)
    provider.factual_observations = binding

    def training_state_dict(self):
        return {"native": native_state(), "factual_response": {**state, "sampler": sampler.state_dict()}}

    def load_training_state_dict(self, saved):
        nonlocal sampler
        restored = dict(saved["factual_response"])
        sampler = SupportedResponseSampler(examples, seed=policy.seed, state=restored.pop("sampler"))
        if set(restored) != set(state):
            raise ValueError("Factual controller state is incomplete or has changed.")
        if load_native:
            load_native(saved["native"])
        state.update(restored)

    def scheduled_reconstruction_review(self, epoch, score):
        review_reconstruction(state, policy, epoch, score)

    def auxiliary_update_terms(self, current_model, *, epoch, update_index, update_count):
        if state["active_from"] is None or epoch < state["active_from"]:
            return
        record = records[sampler.draw(1)[0]]
        observation = binding.example(current_model, record, epoch=epoch)
        loss, supported, resolved = signed_change(observation, views)
        work["pairs"] += 1
        work["supported"] += supported
        work["resolved"] += resolved
        for key in ("neural_queries", "scene_preparations", "common_positions"):
            work[key] += observation.get("work_counts", {}).get(key, 0.)
        if loss is not None:
            yield {LOSS: LossTerm(loss, 1., 1.)}, {}

    def backward_single_auxiliary(self, optimizer, objective, *, epoch):
        nonlocal probe
        parameters = tuple(p for group in optimizer.param_groups for p in group["params"] if p.requires_grad)
        coefficient, stats, native = apply_bounded_response(parameters, objective, policy, state, epoch)
        probe = (parameters, _flat(parameters, parameters), native)
        for key, value in stats.items():
            work[key] += value
        work["applied"] += int(stats["applied_ratio"] > 0)
        return coefficient

    def after_optimizer_step(self, current_model, optimizer, norm, *, epoch, update_index):
        nonlocal probe
        preclip_norms.append(float(norm))
        if probe is not None:
            parameters, before, native = probe
            delta = _flat(parameters, parameters) - before
            dot = float(native @ delta)
            work["native_displacement_dot"] += dot
            work["native_ascent"] += int(dot > 0)
            probe = None
        if native_after:
            native_after(current_model, optimizer, norm, epoch=epoch, update_index=update_index)

    def completed_training_epoch(self, current_model, engine, epoch, output, row):
        if native_complete:
            native_complete(current_model, engine, epoch, output, row)
        work["clipped"] = sum(value > engine.config.gradient_clip for value in preclip_norms)
        preclip_norms.clear()
        row["work_counts"].update({"factual_" + key: value for key, value in work.items()})
        work.update(dict.fromkeys(_MEANINGS, 0.))

    def training_history_columns(self):
        return (*native_columns, "train_losses." + LOSS, *("work_counts.factual_" + key for key in _MEANINGS))

    def training_column_definitions(self):
        definitions = dict(native_definitions())
        definitions["work_counts.gradient_norm"] = dict(dtype="float", unit="1",
            meaning="Sum of actual optimizer gradient norms before clipping, including applied response")
        for key, meaning in _MEANINGS.items():
            definitions["work_counts.factual_" + key] = dict(dtype="float", unit="1", meaning=meaning)
        return definitions

    def loss_metadata(self):
        return {**native_metadata(), LOSS: dict(panel="physics", label="factual signed change",
            unit="scaled squared error", formula="Common-mass squared change residual in native physical scales",
            weight="Per-update detached coefficient bounded by the gradient policy",
            reduction="Mean over native updates including inactive zeros")}

    for method in (training_state_dict, load_training_state_dict, scheduled_reconstruction_review,
                   auxiliary_update_terms, backward_single_auxiliary, after_optimizer_step,
                   completed_training_epoch, training_history_columns, training_column_definitions, loss_metadata):
        setattr(provider, method.__name__, MethodType(method, provider))
    return model, provider
