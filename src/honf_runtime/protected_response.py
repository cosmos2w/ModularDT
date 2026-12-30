"""Fixed native prefix, then separately sampled factual changes on one AdamW update."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from types import MethodType
import copy
import json
import math
import time

import torch

from .factual_response import _flat, paired_error_sums
from .supported_response_objective import _fields
from .supported_response_task import CyclingAlternativeSampler, SupportedResponseSampler


PAIRED_OBJECTIVES = ("paired_fields", "paired_fields_and_change")


@dataclass(frozen=True)
class ProtectedResponsePolicy:
    reconstruction_epochs: int = 500
    enabled: bool = True
    seed: int = 19019
    sample_count: int = 128
    cycle_length: int = 15
    extra_operating: int = 4
    structural: int = 5
    ramp_epochs: int = 40
    maximum_gradient_ratio: float = .2
    norm_decay: float = .95
    structural_objective: str | None = None
    local_objective: str | None = None

    def __post_init__(self):
        for name in ("reconstruction_epochs", "seed", "extra_operating", "structural",
                     "sample_count", "cycle_length", "ramp_epochs"):
            value = getattr(self, name)
            if type(value) is not int or value < int(name in ("sample_count", "cycle_length", "ramp_epochs")):
                raise ValueError(f"Invalid {name} for factual supervision.")
        if self.structural + self.extra_operating > self.cycle_length:
            raise ValueError("At most one extra pair is allowed per native update.")
        if self.structural_objective not in (None, "unused", *PAIRED_OBJECTIVES):
            raise ValueError("Invalid structural objective.")
        if self.local_objective not in (None, *PAIRED_OBJECTIVES):
            raise ValueError("Invalid local objective.")
        if (type(self.enabled) is not bool or not 0 < self.maximum_gradient_ratio < 1
                or not 0 <= self.norm_decay < 1):
            raise ValueError("Invalid factual supervision settings.")

    def cycle(self):
        """Space structural slots first, then distribute extra operating draws in the gaps."""
        slots = [None] * self.cycle_length
        for i in range(self.structural):
            slots[i * self.cycle_length // self.structural] = "structural"
        gaps = [j for j, label in enumerate(slots) if label is None]
        for i in range(self.extra_operating):
            slots[gaps[i * len(gaps) // self.extra_operating]] = "operating"
        return tuple(slots)

    def draw_counts(self, active_updates: int) -> dict[str, int]:
        """Count scheduled draws for populated streams, including any partial cycle."""
        if type(active_updates) is not int or active_updates < 0:
            raise ValueError("Expected a nonnegative number of response updates.")
        cycle = self.cycle()
        periods, tail = divmod(active_updates, len(cycle))
        draws = {k: periods * cycle.count(k) + cycle[:tail].count(k) for k in BRANCHES}
        draws["operating"] += active_updates
        if self.structural_objective == "unused":
            draws["structural"] = 0
        if self.local_objective:
            draws["local"] = active_updates // 5
        return draws

    def settings(self):
        return {key: value for key, value in asdict(self).items() if value is not None}


def field_response_schedule(*, response_epochs: int = 1500, **settings) -> dict:
    """Create the staged profile for a new flat recipe, leaving native settings to its reader.

    An explicit reconstruction_epochs also distinguishes this policy from
    historical recipes whose activation was controlled by validation scores.
    """
    if type(response_epochs) is not int or response_epochs <= 0:
        raise ValueError("response_epochs must be a positive number of epochs.")
    policy = ProtectedResponsePolicy(**settings)
    return dict(training_profile="field_response", factual_pair_support="auto",
                factual_response=policy.settings(), total_epochs=policy.reconstruction_epochs + response_epochs)


BRANCHES = ("operating", "structural")
LOSSES = {name: f"factual_response/{name}_change" for name in BRANCHES}


def declared_train_pairs(inputs, changes):
    """Discover pairs for readers exposing ordinary named input conditions.

    A branch lists the conditions that must differ. Everything else is held
    fixed. Supply canonical input values, including any comparison frame.
    More specialized readers can supply their own measured pairs instead.
    """
    if not changes or set(changes) - set(BRANCHES):
        raise ValueError("Declare operating or structural input changes.")
    keys = sorted(inputs)
    if not keys:
        return []
    columns = set(inputs[keys[0]]["conditions"])
    values = {}
    for key in keys:
        row = inputs[key]
        if (row.get("source_partition") != "train" or set(row["conditions"]) != columns
                or any(v is None for v in row["conditions"].values())):
            raise ValueError("Declare the same complete physical conditions for every TRAIN scene.")
        values[key] = {k: json.dumps(v, sort_keys=True, allow_nan=False)
                       for k, v in row["conditions"].items()}
    pairs = []
    declarations = set()
    for branch in BRANCHES:
        if branch not in changes:
            continue
        changed = changes[branch]
        if (not isinstance(changed, (list, tuple)) or not changed or len(set(changed)) != len(changed)
                or not set(changed) <= columns):
            raise ValueError(f"Invalid changed conditions for {branch}.")
        if frozenset(changed) in declarations:
            raise ValueError("Operating and structural changes require distinct sets of conditions.")
        declarations.add(frozenset(changed))
        fixed = sorted(columns - set(changed))
        strata = {}
        for key in keys:
            strata.setdefault(tuple(values[key][k] for k in fixed), []).append(key)
        for index, members in enumerate(strata.values()):
            for first, second in combinations(members, 2):
                if all(values[first][k] != values[second][k] for k in changed):
                    pairs.append(dict(id=json.dumps([branch, first, second]), left=first, right=second,
                                      group_id=f"{branch}_{index}", source_kind="observed",
                                      action_family=branch, changed_inputs=list(changed), held_inputs=fixed))
    return pairs


def train_field_scales(observations):
    """Streaming population standard deviations on original valid physical mass.

    For readers without fitted native scales. Each block is a single named field
    of one native TRAIN scene. Weights specify its intended population measure.
    """
    moments = {}
    for block in observations:
        if block["source_partition"] != "train":
            raise ValueError("Only native TRAIN observations can determine field scales.")
        name, unit = block["name"], block["unit"]
        values = torch.as_tensor(block["values"], dtype=torch.float64).detach()
        masses = torch.as_tensor(block["masses"], dtype=torch.float64, device=values.device).detach()
        if (values.shape != masses.shape or not torch.isfinite(masses).all() or (masses < 0).any()):
            raise ValueError(f"Invalid native physical masses for {name}.")
        valid = masses > 0
        if not valid.any():
            continue
        x, w = values[valid], masses[valid]
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite TRAIN observations for {name}.")
        mass = float(w.sum())
        mean = float((x * w).sum()) / mass
        centered = float(((x - mean).square() * w).sum())
        prior_unit, size, center, total = moments.get(name, (unit, 0., 0., 0.))
        if prior_unit != unit:
            raise ValueError(f"Inconsistent TRAIN units for {name}.")
        delta = mean - center
        moments[name] = (unit, size + mass, center + delta * mass / (size + mass),
                         total + centered + delta ** 2 * size * mass / (size + mass))
    return {key: (unit, math.sqrt(total / size)) for key, (unit, size, _, total) in moments.items()}


def _field_plan(binding):
    """Resolve the native TRAIN scales once for any combination of physical fields."""
    definitions = {}
    fields = (*binding.fields, *getattr(binding, "additional_factual_fields", ()))
    inferred = {}
    if any("scale" not in f and "train_std" not in f for f in fields):
        inferred = train_field_scales(binding.train_observations())
    for item in fields:
        name = item["name"]
        if (not isinstance(name, str) or not name.strip() or name in definitions
                or not isinstance(item.get("unit"), str) or not item["unit"].strip()):
            raise ValueError("Each physical field requires a unique name and a unit.")
        if "scale" in item or "train_std" in item:
            source = "scale" if "scale" in item else "train_std"
            scale = float(item[source])
        else:
            if name not in inferred or inferred[name][0] != item["unit"]:
                raise ValueError(f"No matching TRAIN observations for {name}.")
            source, scale = "native_train_observations", inferred[name][1]
        weight = float(item.get("weight", 1.))
        floor = float(item.get("resolution_floor", scale * torch.finfo(torch.float32).eps))
        if not (0 < scale < math.inf and 0 <= weight < math.inf and 0 <= floor < math.inf):
            raise ValueError(f"Invalid TRAIN scale, weight or resolution for {name}.")
        definitions[name] = dict(unit=item["unit"], scale=scale, weight=weight,
                                 resolution_floor=floor, source=source)
    if not any(d["weight"] > 0 for d in definitions.values()):
        raise ValueError("Response pairs require at least one field with positive weight.")
    return definitions


def _normalized_observations(example, fields):
    observations = []
    for observation in _fields(example):
        if observation["name"] not in fields:
            raise ValueError(f"Undeclared response field {observation['name']!r}.")
        spec = fields[observation["name"]]
        row = dict(observation)
        for key in ("unit", "scale", "weight", "resolution_floor"):
            if key in row and row[key] != spec[key]:
                raise ValueError(f"Observation changed {key} for {row['name']}.")
            row[key] = spec[key]
        observations.append(row)
    return dict(observations=observations, source_kind=example.get("source_kind", "observed"))


def _prepare_pools(binding, policy, config):
    inputs = binding.deck["inputs"]
    if not inputs or any(row.get("source_partition") != "train" for row in inputs.values()):
        raise ValueError("Factual supervision requires the native TRAIN inputs only.")
    records = {}
    pools = {name: [] for name in BRANCHES}
    if policy.local_objective:
        pools["local"] = []
    pairs = binding.deck.get("factual_examples")
    if pairs is None:
        pairs = declared_train_pairs(inputs, binding.deck["changes"])
    for pair in pairs:
        key = str(pair["id"])
        left, right = pair["left"], pair["right"]
        if (key in records or pair.get("source_kind") != "observed" or left == right or
                left not in inputs or right not in inputs):
            raise ValueError("Use distinct measured TRAIN pairs with unique identities.")
        family = pair["action_family"]
        if family in BRANCHES:
            branch = family
        elif policy.local_objective and family in getattr(binding, "local_families", ()):
            branch = "local"
        elif family in getattr(binding, "structural_families", ()):
            branch = "structural"
        elif family and family == inputs[left].get("action_name") == inputs[right].get("action_name"):
            branch = "operating"
        else:
            raise ValueError(f"Undeclared physical change family {family!r}.")
        records[key] = pair
        pools[branch].append(pair)
    if policy.local_objective and not pools["local"]:
        raise ValueError("Local supervision requires measured TRAIN relocation pairs.")
    cycle = policy.cycle()
    updates = math.ceil(len(inputs) / config.effective_cases)
    active_updates = (config.total_epochs - policy.reconstruction_epochs) * updates
    if active_updates <= 0:
        raise ValueError("The native prefix must leave time for factual training.")
    draws = policy.draw_counts(active_updates)
    budget = {}
    for name, pool in pools.items():
        scenes = {pair[k] for pair in pool for k in ("left", "right")}
        budget[name] = dict(pairs=len(pool), groups=len({str(pair["group_id"]) for pair in pool}),
                            scenes=len(scenes), draws=draws[name] if pool else 0,
                            families=sorted({pair["action_family"] for pair in pool}))
    return records, pools, dict(train_scenes=len(inputs), updates_per_epoch=updates,
        response_epochs=config.total_epochs - policy.reconstruction_epochs,
        second_pair_cycle=list(cycle), branches=budget)


def _branch_gradient(model, binding, records, parameters, fields, epoch, stats, *, objective=None):
    # Release each graph before evaluating another scene pair. The common denominator
    # is known only after observing the masks for all pairs of this branch.
    gradient = None
    numerator = denominator = 0.
    absolute_sum = change_sum = 0.
    started = time.perf_counter()
    for record in records:
        example = binding.example(model, record, epoch=epoch)
        absolute, change, weight, supported, resolved = paired_error_sums(
            _normalized_observations(example, fields), binding.native_views,
            include_fields=objective in PAIRED_OBJECTIVES)
        stats["pairs"] += 1
        stats["supported"] += supported
        stats["resolved"] += resolved
        for key in ("neural_queries", "scene_preparations", "common_positions"):
            stats[key] += example.get("work_counts", {}).get(key, 0)
        del example
        if not weight:
            continue
        if objective in PAIRED_OBJECTIVES:
            absolute_sum += float(absolute.detach())
            change_sum += float(change.detach())
            value = absolute if objective == "paired_fields" else absolute + change
        else:
            value = change
        del absolute, change
        if not torch.isfinite(value.detach()):
            raise FloatingPointError("Nonfinite factual loss on common support.")
        part = torch.autograd.grad(value, parameters, allow_unused=True)
        flat = _flat(part, parameters)
        if gradient is None:
            gradient = flat
        else:
            gradient.add_(flat)
        numerator += float(value.detach())
        denominator += weight
        del value, part, flat
    stats["valid_weight"] += denominator
    if "presentation_seconds" in stats:
        stats["presentation_seconds"] += time.perf_counter() - started
    if objective in PAIRED_OBJECTIVES and denominator:
        stats["raw_paired_fields"] += absolute_sum / denominator
        stats["raw_signed_change"] += change_sum / denominator
    if gradient is None:
        return None, 0.
    return gradient.div_(denominator), numerator / denominator


def _cosine(first, second, norm_product):
    return max(-1., min(1., float(first @ second) / norm_product)) if norm_product else 0.


def bounded_gradients(native, gradients, recent, policy, epoch):
    """Limit the combined vector, including when branch gradients reinforce each other."""
    nf = float(native.norm())
    ramp = min(1., (epoch - policy.reconstruction_epochs) / policy.ramp_epochs)
    limit = nf * policy.maximum_gradient_ratio * ramp
    norms = {k: float(g.norm()) for k, g in gradients.items()}
    if not all(map(math.isfinite, (nf, *norms.values()))):
        raise FloatingPointError("Nonfinite factual or reconstruction gradient.")
    ratios, cosines = {}, {}
    for name, g in gradients.items():
        norm = norms[name]
        previous = recent[name]
        recent[name] = (norm if previous is None else
                        policy.norm_decay * previous + (1 - policy.norm_decay) * norm)
        cosines[name] = _cosine(native, g, nf * norm)
        ratios[name] = (limit * (1 + min(0., cosines[name])) /
                        max(norm, recent[name])) if norm else 0.
    alignment = None
    if "operating" in gradients and "structural" in gradients:
        alignment = _cosine(gradients["operating"], gradients["structural"],
                            norms["operating"] * norms["structural"])
        if norms["structural"]:
            cap = ratios["operating"] * norms["operating"] / norms["structural"]
            ratios["structural"] = min(cap, ratios["structural"]) * (1 + min(0., alignment))
    addition = torch.zeros_like(native)
    for name, gradient in gradients.items():
        addition.add_(gradient, alpha=ratios[name])
    total = float(addition.norm())
    if total > limit:
        factor = limit / total
        addition.mul_(factor)
        ratios = {k: v * factor for k, v in ratios.items()}
    return addition, ratios, norms, cosines, alignment


_BRANCH_STATS = {
    "pairs": "Measured draws, including those without positive common mass",
    "supported": "Positive-weight pair-field comparisons with valid physical observations",
    "resolved": "Supported field changes above the physical resolution floor",
    "valid_weight": "Sum of supported native field weights before branch averaging",
    "neural_queries": "Total auxiliary neural queries",
    "scene_preparations": "Total auxiliary scene preparations",
    "common_positions": "Total auxiliary common physical locations",
    "observed": "Native updates with a supported branch mean",
    "raw_loss": "Sum of branch means before coefficient weighting",
    "raw_norm": "Sum of gradient norms before response weighting",
    "cosine": "Sum of native and raw branch cosines, zero for zero norms",
    "conflicts": "Negative native and branch gradient alignments",
    "coefficient": "Sum of detached branch coefficients",
    "bounded_norm": "Sum of applied branch norms before joint clipping",
    "clipped_norm": "Sum of applied branch norms after joint clipping",
    "displacement_dot": "Sum of raw branch gradient dot actual AdamW displacement",
    "ascent": "Updates with positive raw branch gradient dot actual displacement",
}
_JOINT_STATS = {
    "native_norm": "Sum of native gradient norms during active supervision",
    "native_displacement_dot": "Sum of native gradient dot actual AdamW displacement during supervision",
    "native_ascent": "Active updates with positive native gradient dot actual displacement",
    "clipped": "Active updates with global clipping",
    "applied_ratio": "Sum of combined response to native norm ratios before clipping",
    "joint": "Updates observing both branches",
    "joint_cosine": "Sum of operating and structural cosines on joint updates",
    "joint_conflicts": "Joint updates with negative operating and structural cosine",
    "joint_operating_ascent": "Joint updates with positive operating gradient dot actual AdamW displacement",
    "joint_structural_dominates": "Joint updates with larger structural than operating absolute weighted displacement projection",
}

_PAIRED_STATS = {
    "raw_paired_fields": "Sum of unweighted paired field means on common support",
    "raw_signed_change": "Sum of unweighted signed-change means, including detached diagnostics",
}


def attach_protected_response(model, provider, settings, *, engine_config):
    policy = ProtectedResponsePolicy(**settings)
    if not policy.enabled:
        return model, provider
    if (getattr(provider, "auxiliary_loss_names", ()) or
            callable(getattr(provider, "auxiliary_update_terms", None))):
        raise ValueError("Use a native provider without other auxiliary losses.")
    binding = provider.factual_binding(sample_count=policy.sample_count, seed=policy.seed)
    # Both automatic and explicit pair lists budget draws from the full input
    # inventory, including scenes that have no partner. Check the same IDs as
    # the native epoch before using any observation to fit a scale.
    members = provider.epoch_cases(1, engine_config.seed)
    keys = [str(row.get("native_key", key)) for key, row in binding.deck["inputs"].items()]
    if len(keys) != len(set(keys)) or sorted(keys) != sorted(map(str, members)):
        raise ValueError("Response inputs must cover exactly the original native TRAIN membership.")
    records, pools, plan = _prepare_pools(binding, policy, engine_config)
    if records and (not binding.native_views or len(set(binding.native_views)) != len(binding.native_views)
                    or any(type(i) is not int or i < 0 for i in binding.native_views)):
        raise ValueError("Declare unique nonnegative native prediction view indices.")
    fields = _field_plan(binding) if records else {}
    cycle = plan["second_pair_cycle"]
    native_identity = provider.identity_payload
    identity = dict(policy=policy.settings(), binding=binding.identity_payload(), fields=fields,
                    pairs=len(records), **plan)

    def identity_payload(self):
        payload = {**native_identity(), "factual_response": copy.deepcopy(identity)}
        if policy.structural_objective or policy.local_objective:
            payload.update(native_only_training=False, response_supervision="measured TRAIN pairs")
            if "objective" in payload:
                payload["objective"] = dict(payload["objective"], response_fit=True)
        return payload

    provider.identity_payload = MethodType(identity_payload, provider)
    if not records:
        return model, provider
    native_state = getattr(provider, "training_state_dict", dict)
    load_native = getattr(provider, "load_training_state_dict", None)
    native_columns = tuple(provider.training_history_columns())
    native_definitions = getattr(provider, "training_column_definitions", dict)
    native_metadata = provider.loss_metadata
    native_before = getattr(provider, "before_optimizer_step", None)
    native_after = getattr(provider, "after_optimizer_step", None)
    native_complete = getattr(provider, "completed_training_epoch", None)

    def make_samplers(saved=None):
        result = {}
        for index, (name, pool) in enumerate(pools.items()):
            if not pool or (name == "structural" and policy.structural_objective == "unused"):
                continue
            sampler = CyclingAlternativeSampler if name == "local" else SupportedResponseSampler
            result[name] = sampler(pool, seed=policy.seed + index,
                                   state=saved[name] if saved is not None else None)
        return result

    samplers = make_samplers()
    active_updates = 0
    recent = dict.fromkeys("structural" if name == "local" else name for name in samplers)
    objectives = {"operating": None, "structural": policy.structural_objective, "local": policy.local_objective}
    loss_names = {name: (f"factual_response/{name}_{objectives[name]}" if objectives[name]
                         else LOSSES[name]) for name in samplers}
    definitions = {name: dict(_BRANCH_STATS) for name in samplers}
    joint_definitions = dict(_JOINT_STATS)
    for name, columns in definitions.items():
        if policy.structural_objective or policy.local_objective:
            columns["presentation_seconds"] = "Elapsed seconds for pair preparation, prediction and gradient"
        if objectives[name] in PAIRED_OBJECTIVES:
            columns.update(_PAIRED_STATS)
    if "local" in samplers:
        joint_definitions.update(
            structural_mixtures="Active updates combining historical and local structural gradients equally",
            mixed_structural_norm="Sum of structural norms after mixing and before the shared bound",
            mixed_structural_coefficient="Sum of structural coefficients before dividing between contributing streams")
    stats = {name: dict.fromkeys(columns, 0.) for name, columns in definitions.items()}
    joint = dict.fromkeys(joint_definitions, 0.)
    probe = None
    provider.auxiliary_loss_names = tuple(loss_names.values())
    provider.factual_observations = binding

    def training_state_dict(self):
        return dict(native=native_state(), factual_response=dict(active_updates=active_updates,
            recent_norm=dict(recent), samplers={k: v.state_dict() for k, v in samplers.items()}))

    def load_training_state_dict(self, saved):
        nonlocal active_updates, samplers
        restored = saved["factual_response"]
        count = restored["active_updates"]
        if (type(count) is not int or count < 0 or set(restored["samplers"]) != set(samplers)
                or set(restored["recent_norm"]) != set(recent)):
            raise ValueError("Invalid response stream state.")
        samplers = make_samplers(restored["samplers"])
        expected = policy.draw_counts(count)
        for k, stream in samplers.items():
            if stream.draws != expected[k]:
                raise ValueError(f"Saved {k} draws do not match the continuous cycle.")
        if load_native:
            load_native(saved["native"])
        active_updates = count
        recent.update(restored["recent_norm"])

    def before_optimizer_step(self, current_model, optimizer, losses, work, *, epoch, update_index):
        nonlocal active_updates, probe
        if native_before:
            native_before(current_model, optimizer, losses, work, epoch=epoch, update_index=update_index)
        losses.update(dict.fromkeys(self.auxiliary_loss_names, 0.))
        if epoch <= policy.reconstruction_epochs:
            return
        parameters = tuple(p for group in optimizer.param_groups for p in group["params"] if p.requires_grad)
        native = _flat((p.grad for p in parameters), parameters)
        extra = cycle[active_updates % len(cycle)]
        gradients, means = {}, {}
        for name, sampler in samplers.items():
            count = (int((active_updates + 1) % 5 == 0) if name == "local" else
                     int(name == "operating") + int(name == extra))
            if not count:
                continue
            selected = [records[key] for key in sampler.draw(count)]
            gradient, mean = _branch_gradient(current_model, binding, selected, parameters, fields, epoch,
                                              stats[name], objective=objectives[name])
            if gradient is not None:
                gradients[name], means[name] = gradient, mean
        structural = [name for name in ("structural", "local") if name in gradients]
        branches = gradients.copy()
        if "local" in branches:
            local = branches.pop("local")
            if "structural" in branches:
                branches["structural"] = (branches["structural"] + local) * .5
                joint["structural_mixtures"] += 1
            else:
                branches["structural"] = local
        addition, coefficients, norms, cosines, alignment = bounded_gradients(
            native, branches, recent, policy, epoch)
        nf = float(native.norm())
        if "local" in samplers and structural:
            joint["mixed_structural_norm"] += norms["structural"]
            joint["mixed_structural_coefficient"] += coefficients["structural"]
            per_stream = coefficients.pop("structural") / len(structural)
            for name in structural:
                coefficients[name] = per_stream
                norms[name] = float(gradients[name].norm())
                cosines[name] = _cosine(native, gradients[name], nf * norms[name])
        joint["native_norm"] += nf
        joint["applied_ratio"] += float(addition.norm()) / nf if nf else 0.
        if alignment is not None:
            joint["joint"] += 1
            joint["joint_cosine"] += alignment
            joint["joint_conflicts"] += int(alignment < 0)
        for name, coefficient in coefficients.items():
            losses[loss_names[name]] = means[name] * coefficient
            row = stats[name]
            row["observed"] += 1
            row["raw_loss"] += means[name]
            row["raw_norm"] += norms[name]
            row["cosine"] += cosines[name]
            row["conflicts"] += int(cosines[name] < 0)
            row["coefficient"] += coefficient
            row["bounded_norm"] += norms[name] * coefficient
        for p, chunk in zip(parameters, addition.split([p.numel() for p in parameters])):
            if p.grad is not None:
                p.grad.add_(chunk.view_as(p))
            elif torch.count_nonzero(chunk):
                p.grad = chunk.view_as(p).clone()
        probe = (parameters, _flat(parameters, parameters), native, gradients, coefficients, norms)
        active_updates += 1

    def after_optimizer_step(self, current_model, optimizer, norm, *, epoch, update_index):
        nonlocal probe
        if probe is not None:
            parameters, before, native, gradients, coefficients, norms = probe
            movement = _flat(parameters, parameters) - before
            factor = min(1., engine_config.gradient_clip / (float(norm) + 1.e-6))
            joint["clipped"] += int(factor < 1.)
            dot = float(native @ movement)
            joint["native_displacement_dot"] += dot
            joint["native_ascent"] += int(dot > 0)
            impacts = {}
            for name, gradient in gradients.items():
                dot = float(gradient @ movement)
                stats[name]["clipped_norm"] += norms[name] * coefficients[name] * factor
                stats[name]["displacement_dot"] += dot
                stats[name]["ascent"] += int(dot > 0)
                impacts[name] = coefficients[name] * dot
                if name == "operating" and len(gradients) > 1:
                    joint["joint_operating_ascent"] += int(dot > 0)
            if "operating" in impacts and len(gradients) > 1:
                structural = impacts.get("structural", 0.) + impacts.get("local", 0.)
                joint["joint_structural_dominates"] += int(abs(structural) > abs(impacts["operating"]))
            probe = None
        if native_after:
            native_after(current_model, optimizer, norm, epoch=epoch, update_index=update_index)

    def measurements():
        for name, row in stats.items():
            for key, description in definitions[name].items():
                yield f"factual_{name}_{key}", f"{name.capitalize()} — {description}", row[key]
        for key, description in joint_definitions.items():
            yield f"factual_{key}", description, joint[key]

    def completed_training_epoch(self, current_model, engine, epoch, output, row):
        if native_complete:
            native_complete(current_model, engine, epoch, output, row)
        row["work_counts"].update({key: value for key, _, value in measurements()})
        for values in (*stats.values(), joint):
            values.update(dict.fromkeys(values, 0.))

    def training_history_columns(self):
        return (*native_columns, *("train_losses." + name for name in self.auxiliary_loss_names),
                *("work_counts." + key for key, _, _ in measurements()))

    def training_column_definitions(self):
        definitions = dict(native_definitions())
        definitions["work_counts.gradient_norm"] = dict(dtype="float", unit="1",
            meaning="Sum of actual optimizer gradient norms before joint clipping")
        for key, meaning, _ in measurements():
            definitions["work_counts." + key] = dict(dtype="float", unit="s" if key.endswith("_seconds") else "1",
                                                      meaning=meaning)
        return definitions

    def loss_metadata(self):
        result = dict(native_metadata())
        for name in samplers:
            objective = objectives[name]
            formula = "Squared signed-change residual on common physical support"
            if objective in PAIRED_OBJECTIVES:
                formula = "Mean squared error on both scenes at shared valid positions"
                if objective == "paired_fields_and_change":
                    formula += " plus squared signed-change residual"
            result[loss_names[name]] = dict(
                panel="physics", label=name + " " + (objective or "signed_change").replace("_", " "),
                unit="scaled squared error", formula=formula,
                weight="Detached bounded coefficient times the valid field-weighted branch mean",
                reduction="Mean over native updates including inactive zeros")
        return result

    for method in (training_state_dict, load_training_state_dict, before_optimizer_step,
                   after_optimizer_step, completed_training_epoch, training_history_columns,
                   training_column_definitions, loss_metadata):
        setattr(provider, method.__name__, MethodType(method, provider))
    return model, provider
