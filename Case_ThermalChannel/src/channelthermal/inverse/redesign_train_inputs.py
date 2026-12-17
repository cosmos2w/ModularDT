"""Prepare one device-resident bank of permitted Thermal states and finite labels."""

from collections import defaultdict
from dataclasses import dataclass
from zlib import crc32

import numpy as np
import torch

from honf_inverse_core.assembly.redesign_objective import active_terms

from .assembly_bank import FIELD_CHANNELS
from .redesign_bank import proposal_site_mask
from .response_bank import FIELD_LABEL_MASK, OPERATION_SUPPORTS
from .response_inputs import encode_state

TASKS = ("near", "far", "joint")


def encode_redesign_observation(
    observation, reynolds, free, physical, *, required_indices=(), context_mode="plus_eight", context=None,
    capacity=None,
):
    """Shared train and live features with a reproducible joint column permutation."""
    row = encode_state(observation, reynolds, free, physical.get("physical", physical), capacity=capacity)
    row["context"] = (proposal_site_mask(required_indices, observation.positions, mode=context_mode)
                      if context is None else np.asarray(context, dtype=bool))
    # The same permutation is used on every query of this scene. Its key is
    # invariant to the array order and uses current geometry and operating input.
    records = np.asarray(observation.members, dtype="<f8")
    order = np.lexsort(records.T[::-1])
    key = crc32(records[order].tobytes() + np.asarray(reynolds, dtype="<f8").tobytes())
    generator = np.random.default_rng(key)
    shuffled = generator.permutation(order)
    if np.array_equal(shuffled, order) and len(order) > 1:
        shuffled = np.roll(order, 1)
    row["shuffle_index"] = np.arange(len(row["active"]))
    row["shuffle_index"][order] = shuffled
    return row


def normalized_operator(bank):
    """Map field-scale outputs to the existing operation scales, excluding zero scales."""
    field_scales = np.asarray(bank.field_scales, dtype=np.float64)
    operation_scales = np.asarray(bank.operation_scales, dtype=np.float64)
    raw_fields = np.asarray(bank.normalization["physical"]["field_std"], dtype=np.float64)
    raw_iqr = np.asarray(bank.normalization["demand"]["difference_iqr"], dtype=np.float64)
    raw_operations = np.asarray([raw_iqr[index] for index in OPERATION_SUPPORTS])
    use_field = np.isfinite(raw_fields) & (raw_fields > 0)
    use_operation = np.isfinite(raw_operations) & (raw_operations > 0)
    field_scales = np.where(use_field, field_scales, 1.0)
    operation_scales = np.where(use_operation, operation_scales, 1.0)
    matrix = np.asarray(bank.operation_matrix)
    if (np.any(~np.isfinite(field_scales)) or np.any(field_scales <= 0)
            or np.any(~np.isfinite(operation_scales)) or np.any(operation_scales <= 0)):
        raise ValueError("Usable Thermal normalization scales must be finite and positive")
    label_mask = FIELD_LABEL_MASK & use_field[None]
    use_operation = use_operation & ~((matrix != 0) & ~label_mask).any((1, 2))
    operator = matrix * field_scales / operation_scales[:, None, None]
    operator[~use_operation] = 0
    return operator, field_scales, operation_scales, label_mask, use_operation


def _family_weights(valid, families, power):
    """Normalize valid locations, channels, actions and families in that order."""
    weight = valid.astype(np.float64)
    if weight.ndim == 3:
        weight /= np.maximum(weight.sum(1, keepdims=True), 1)
    axes = tuple(range(1, weight.ndim))
    weight /= np.maximum(weight.sum(axes, keepdims=True), 1)
    count = 0
    for name in dict.fromkeys(families):
        section = families == name
        total = weight[section].sum()
        if total:
            weight[section] /= total
            if name not in power:
                count += 1
    # Preserve the capped role of R5 auxiliary mixed edits within their original family.
    for auxiliary, parent in power.items():
        section, primary = families == auxiliary, families == parent
        if weight[section].any():
            if weight[primary].any():
                weight[section] *= 0.25
                weight[primary] *= 0.75
            else:
                weight[section] = 0
    return (weight / max(count, 1)).astype(np.float32)


def _weights(valid, families):
    return _family_weights(valid, families, {"reused_mixed": "mixed"})


def _task_rows(records, operation_scales):
    bounds = np.broadcast_to((-np.inf, np.inf), (len(TASKS), len(OPERATION_SUPPORTS), 2)).copy()
    required = np.zeros(bounds.shape[:-1], dtype=bool)
    closed = np.ones(bounds.shape, dtype=bool)
    for index, name in enumerate(TASKS):
        task = records.get(name)
        if task is None:
            continue
        for term in task["terms"]:
            supports = term["supports"]
            if (term["reducer"] != "difference" or len(supports) != 2
                    or any(s["kind"] != "point" for s in supports)):
                raise ValueError("Round 6 learning tasks require the inherited ordered point differences")
            left, right = [int(s["name"][1:]) for s in supports]
            slot = OPERATION_SUPPORTS.index((left, right, FIELD_CHANNELS.index(term["channel"])))
            scale = operation_scales[slot]
            lower, upper = term["lower"], term["upper"]
            if term.get("value") is not None:
                lower, upper = term["value"] - term["tolerance"], term["value"] + term["tolerance"]
            if required[index, slot]:
                raise ValueError("A learning task repeats one operation")
            bounds[index, slot] = (-np.inf if lower is None else lower / scale,
                                   np.inf if upper is None else upper / scale)
            required[index, slot] = True
            closed[index, slot] = (term["lower_closed"], term["upper_closed"])
    return bounds, required, closed


def _interval_cost(values, valid, bounds, required):
    lower, upper = np.moveaxis(bounds, -1, 0)
    if bounds.ndim == 4:
        lower, upper, required = lower[:, None], upper[:, None], required[:, None]
    error = np.maximum(lower - values[..., None, :], 0) + np.maximum(values[..., None, :] - upper, 0)
    measured = (valid[..., None, :] | ~required).all(-1) & required.any(-1)
    return np.where(measured, np.where(required, error, 0).max(-1), 0).astype(np.float32), measured


def _exact_hits(values, bounds, required, closed, measured):
    lower, upper = np.moveaxis(bounds, -1, 0)
    lower_closed, upper_closed = np.moveaxis(closed, -1, 0)
    if bounds.ndim == 4:
        lower, upper, required = lower[:, None], upper[:, None], required[:, None]
        lower_closed, upper_closed = lower_closed[:, None], upper_closed[:, None]
    rows = values[..., None, :]
    above = (rows > lower) | ((rows == lower) & lower_closed)
    below = (rows < upper) | ((rows == upper) & upper_closed)
    return measured & ((above & below) | ~required).all(-1)


@dataclass
class PreparedRedesignData:
    training: dict
    monitoring: dict
    provider: dict
    normalization: dict
    operator: torch.Tensor
    monitoring_children: dict


def _pack(rows, recipe, device):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["owner"]].append(index)
    terms = [term for term, _ in active_terms(recipe)]
    targets = np.stack([row["target_counts"] for row in rows])
    weights = np.zeros_like(targets, dtype=np.float64)
    factual = np.asarray([row["factual"] for row in rows], dtype=bool)
    for term_index, term in enumerate(terms):
        eligible = np.flatnonzero(targets[:, term_index])
        if term in ("field_change", "operation_change") and factual[eligible].any() and not factual[eligible].all():
            groups = ((eligible[factual[eligible]], 0.5), (eligible[~factual[eligible]], 0.5))
        else:
            groups = ((eligible, 1.0),)
        for allowed, source_weight in groups:
            selected = set(allowed)
            owners = [list(selected.intersection(indices)) for indices in grouped.values()]
            count = sum(bool(indices) for indices in owners)
            for indices in owners:
                if indices:
                    weights[indices, term_index] = source_weight / (count * len(indices))
    excluded = {"owner"}
    tensors = {key: torch.as_tensor(np.stack([row[key] for row in rows]), device=device)
               for key in rows[0] if key not in excluded}
    tensors["term_weights"] = torch.as_tensor(weights, dtype=torch.float32, device=device)
    receipt = {name: {"valid_targets": int(targets[:, i].sum()), "eligible_states": int((targets[:, i] > 0).sum()),
                      "factual_weight": float(weights[factual, i].sum()),
                      "protected_weight": float(weights[~factual, i].sum())} for i, name in enumerate(terms)}
    return tensors, receipt


def prepare_redesign_data(bank, recipe, device):
    """Build physically separate labels once; no observation or I/O on the optimization path."""
    operator, field_scale, operation_scale, label_mask, use_operation = normalized_operator(bank)
    supports = tuple(np.asarray(row) for row in zip(*OPERATION_SUPPORTS, strict=True))
    left, right, channels = supports
    physical = dict(bank.normalization["physical"])
    factual_panel = set(bank.monitor_ids["factual"])
    physical_panel = set(bank.monitor_ids["physical_learning"])
    calibration_panel = {item.root_id for item in bank.states.values() if item.role == "calibration"}
    supplemental = [root for root in bank.monitor_ids["protected"]
                    if root not in physical_panel and root not in calibration_panel]
    protected_panel = physical_panel | set(supplemental[:max(0, len(bank.monitor_ids["protected"]) - len(physical_panel))])
    sections = ("both", "root" if recipe.root_only else "visited")
    action_rows = bank.actions_by_state

    def training_actions(state, comparison):
        return tuple(action for action in action_rows.get(state, ()) if action.comparison in comparison)

    train = [(state, training_actions(state, sections)) for state, item in bank.states.items()
             if not recipe.root_only or item.depth == 0]
    train = [(state, actions) for state, actions in train if actions]
    panel = factual_panel | protected_panel | physical_panel
    monitor = [(state, training_actions(state, ("both", "visited"))) for state, item in bank.states.items()
               if item.root_id in panel]
    monitor = [(state, actions) for state, actions in monitor if actions]
    if not train or not monitor:
        raise ValueError("Redesign bank must supply training states and the fixed FIT monitoring panel")

    def physical_second_actions(key):
        item = bank.states[key]
        if item.depth == 0 or item.role != "learning" or item.physical is None:
            return ()
        return tuple(action for action in action_rows.get(key, ())
                     if action.comparison in ("successor", "physical_path")
                     and bank.states[action.child_id].physical is not None)

    train_auxiliary = {key: physical_second_actions(key) for key, _ in train}
    monitor_auxiliary = {key: physical_second_actions(key) if bank.states[key].root_id in physical_panel else ()
                         for key, _ in monitor}
    all_rows = tuple((key, actions + auxiliary[key]) for section, auxiliary in (
        (train, train_auxiliary), (monitor, monitor_auxiliary),
    ) for key, actions in section)
    max_actions = max(len(actions) for _, actions in all_rows)
    max_rectangles = max(1, max((len(bank.mixed.get(state, ())) for state, _ in all_rows), default=0))
    members = max(len(item.observation.members) for item in bank.states.values())
    field_shape = label_mask.shape
    operations = len(operator)
    num_tasks = len(TASKS)
    terms = tuple(name for name, _ in active_terms(recipe))

    def observation_values(observation):
        if observation is None:
            return np.zeros(field_shape), np.zeros(field_shape, bool), np.zeros(operations), np.zeros(operations, bool)
        fields = observation.fields.astype(np.float64)
        valid = observation.valid & np.isfinite(fields) & label_mask
        fields = np.where(valid, fields, 0.0)
        op_valid = valid[left, channels] & valid[right, channels] & use_operation
        values = (fields[left, channels] - fields[right, channels]) / operation_scale
        return fields, valid, np.where(op_valid, values, 0), op_valid

    teacher_values, solver_values = {}, {}

    def state_values(key, allow_physical):
        item = bank.states[key]
        if key not in teacher_values:
            teacher_values[key] = observation_values(item.observation)
        if not allow_physical or item.role != "learning":
            return teacher_values[key], observation_values(None)
        if key not in solver_values:
            solver_values[key] = observation_values(item.physical)
        return teacher_values[key], solver_values[key]

    def public_row(item):
        req = [int(query[1:]) if isinstance(query, str) else query for query in item.required_queries]
        return encode_redesign_observation(item.observation, item.reynolds, item.free, physical,
                                           required_indices=req, capacity=members)

    def pack_row(key, actions, *, monitoring):
        item = bank.states[key]
        allow_physical = not monitoring or item.root_id in physical_panel
        (base_field, base_valid, base_op, base_op_valid), (_, _, base_solver, base_solver_valid) = state_values(
            key, allow_physical,
        )
        motion = np.zeros((max_actions, members, 3), np.float32)
        field_delta = np.zeros((max_actions, *field_shape), np.float32)
        field_valid = np.zeros_like(field_delta, dtype=bool)
        teacher_delta = np.zeros((max_actions, operations), np.float32)
        teacher_valid = np.zeros_like(teacher_delta, dtype=bool)
        teacher_level = np.zeros(teacher_delta.shape, np.float64)
        physical_delta, physical_level = np.zeros_like(teacher_delta), np.zeros_like(teacher_level)
        physical_valid = np.zeros_like(teacher_valid)
        distance = np.zeros(max_actions, np.float32)
        families = np.full(max_actions, "", dtype="U40")
        is_hold = np.zeros(max_actions, dtype=bool)
        additional_physical = np.zeros(max_actions, dtype=bool)
        auxiliary = (monitor_auxiliary if monitoring else train_auxiliary)[key]
        additional_physical[len(actions):len(actions) + len(auxiliary)] = True
        actions = actions + auxiliary
        action_indices = {action.action_id: i for i, action in enumerate(actions)}
        bounds, required, closed = _task_rows(bank.tasks_by_root.get(item.root_id, {}), operation_scale)
        successors_teacher = np.zeros((max_actions, num_tasks), np.float32)
        successors_physical = np.zeros_like(successors_teacher)
        successors_teacher_valid = np.zeros_like(successors_teacher, dtype=bool)
        successors_physical_valid = np.zeros_like(successors_teacher, dtype=bool)
        for slot, action in enumerate(actions):
            (child_field, child_valid, child_op, child_op_valid), (_, _, child_solver, child_solver_valid) = state_values(
                action.child_id, allow_physical,
            )
            motion[slot, :len(action.motion)] = action.motion
            families[slot], distance[slot] = action.family, action.distance
            is_hold[slot] = not np.any(action.motion)
            field_valid[slot] = base_valid & child_valid
            teacher_valid[slot] = base_op_valid & child_op_valid
            if action.response_valid is not None:
                field_valid[slot] &= action.response_valid
                teacher_valid[slot] &= field_valid[slot, left, channels] & field_valid[slot, right, channels]
            if action.operation_valid is not None:
                teacher_valid[slot] &= action.operation_valid
            physical_valid[slot] = teacher_valid[slot] & base_solver_valid & child_solver_valid
            field_delta[slot] = np.where(field_valid[slot], (child_field - base_field) / field_scale, 0)
            teacher_delta[slot] = np.where(teacher_valid[slot], child_op - base_op, 0)
            physical_delta[slot] = np.where(physical_valid[slot], child_solver - base_solver, 0)
            teacher_level[slot], physical_level[slot] = child_op, child_solver
            next_actions = bank.successors.get(action.action_id, ())
            if additional_physical[slot] or not recipe.successor or (not next_actions and not is_hold[slot]):
                continue
            successors = [state_values(bank.actions[next_id].child_id, allow_physical) for next_id in next_actions]
            for source, values, valid, data, available in (
                (0, child_op, teacher_valid[slot], successors_teacher, successors_teacher_valid),
                (1, child_solver, physical_valid[slot], successors_physical, successors_physical_valid),
            ):
                immediate, immediate_valid = _interval_cost(values, valid, bounds, required)
                next_cost = [_interval_cost(next_state[source][2], next_state[source][3], bounds, required)
                             for next_state in successors]
                best = np.minimum.reduce([immediate, *(np.where(good, value, np.inf) for value, good in next_cost)])
                data[slot], available[slot] = np.where(immediate_valid, best, 0), immediate_valid

        common_valid = teacher_valid & ~additional_physical[:, None]
        common_physical = physical_valid & ~additional_physical[:, None]
        teacher_cost, teacher_task_valid = _interval_cost(teacher_level, common_valid, bounds, required)
        physical_cost, physical_task_valid = _interval_cost(physical_level, common_physical, bounds, required)
        band_valid = np.stack((teacher_task_valid[:, 0] & teacher_task_valid[:, 1], teacher_task_valid[:, 2]), -1)
        band_valid[families == "reused_mixed"] = False
        band_valid &= (band_valid & ~is_hold[:, None]).any(0)
        menu = is_hold.copy()
        family_slots = defaultdict(list)
        for slot in range(len(actions)):
            if not is_hold[slot] and not additional_physical[slot]:
                family_slots[families[slot]].append(slot)
        # Match slot allocation without looking at teacher or solver outcomes.
        family_order = [slots[i] for i in range(max(map(len, family_slots.values()), default=0))
                        for slots in family_slots.values() if i < len(slots)]
        menu[family_order[:max(0, 24 - int(menu.sum()))]] = True
        rectangle_indices = np.zeros((max_rectangles, 3), np.int64)
        mixed_target = np.zeros((max_rectangles, operations), np.float32)
        mixed_valid = np.zeros_like(mixed_target, dtype=bool)
        for rectangle_index, corners in enumerate(bank.mixed.get(key, ())):
            if all(action in action_indices for action in corners):
                first, second, both = rectangle_indices[rectangle_index] = [action_indices[action] for action in corners]
                mixed_valid[rectangle_index] = teacher_valid[[first, second, both]].all(0)
                mixed_target[rectangle_index] = teacher_delta[both] - teacher_delta[first] - teacher_delta[second]
        bias_valid = base_op_valid & base_solver_valid
        power = item.observation.members[:, 2].mean()
        weight = {
            "field": _weights(field_valid & ~(is_hold | additional_physical)[:, None, None], families),
            "operation": _weights(common_valid & ~is_hold[:, None], families),
            "band": _weights(band_valid, families),
            "mixed": _weights(mixed_valid, np.full(max_rectangles, "rectangle")),
            "level_bias": (bias_valid / max(1, bias_valid.sum())).astype(np.float32),
            "change_bias": _weights(physical_valid & ~is_hold[:, None], families),
        }

        def decision_count(physical_mask, teacher_mask):
            selected = np.where(physical_mask.sum(0) >= 2, physical_mask, teacher_mask)
            return (selected * (selected.sum(0) >= 2)).sum()

        counts = {name: int(np.count_nonzero(weight[key])) for name, key in (
            ("field_change", "field"), ("operation_change", "operation"), ("band_improvement", "band"),
            ("mixed_change", "mixed"), ("level_bias", "level_bias"), ("change_bias", "change_bias"),
        )}
        counts.update({"choice_regret": decision_count(physical_task_valid, teacher_task_valid),
                       "redesign": decision_count(physical_task_valid, teacher_task_valid),
                       "successor_value": decision_count(successors_physical_valid, successors_teacher_valid)})
        return {
            **public_row(item),
            "context_required": proposal_site_mask(
                [int(q[1:]) if isinstance(q, str) else q for q in item.required_queries],
                item.observation.positions, mode="required",
            ),
            "owner": item.owner_id,
            "factual": item.population in ("fit_factual", "factual"),
            "base_teacher": base_op.astype(np.float32),
            "base_physical": base_solver.astype(np.float32),
            "motion": motion,
            "field_target": field_delta,
            "operation_target": teacher_delta,
            "physical_change": physical_delta,
            "physical_level": physical_level.astype(np.float32),
            "operation_valid": common_valid,
            "physical_valid": physical_valid,
            "bounds": bounds.astype(np.float32),
            "closed": closed,
            "required_terms": required,
            "rectangles": rectangle_indices,
            "mixed_target": mixed_target,
            "level_bias_target": (base_op - base_solver).astype(np.float32),
            "change_bias_target": teacher_delta - physical_delta,
            "teacher_cost": teacher_cost,
            "physical_cost": physical_cost,
            "teacher_task_valid": teacher_task_valid,
            "physical_task_valid": physical_task_valid,
            "teacher_hits": _exact_hits(teacher_level, bounds, required, closed, teacher_task_valid),
            "physical_hits": _exact_hits(physical_level, bounds, required, closed, physical_task_valid),
            "fixed_menu": menu,
            "teacher_successor": successors_teacher,
            "physical_successor": successors_physical,
            "teacher_successor_valid": successors_teacher_valid,
            "physical_successor_valid": successors_physical_valid,
            "distance": distance,
            "slack": np.asarray((power - 1, 1.5 - power), np.float32),
            "remaining_reads": np.float32(max(0, 8 - item.depth)),
            "target_counts": np.asarray([counts[name] for name in terms], np.int64),
            **{name + "_weight": array for name, array in weight.items()},
        }

    training_rows = [pack_row(state, actions, monitoring=False) for state, actions in train]
    monitor_rows = [pack_row(state, actions, monitoring=True) for state, actions in monitor]
    training, train_weights = _pack(training_rows, recipe, device)
    monitoring, monitor_weights = _pack(monitor_rows, recipe, device)
    # Evaluation of offset consistency uses fresh public observations of just
    # the selected child states. No archived calibration or solver input enters it.
    from .response_inputs import stack_batch

    children = dict.fromkeys(action.child_id for key, actions in monitor for action in actions + monitor_auxiliary[key])
    child_rows = stack_batch([public_row(bank.states[key]) for key in children], device)
    positions = {name: index for index, name in enumerate(children)}
    child_ids = np.zeros((len(monitor), max_actions), dtype=np.int64)
    for row, (key, actions) in enumerate(monitor):
        actions = actions + monitor_auxiliary[key]
        child_ids[row, :len(actions)] = [positions[action.child_id] for action in actions]
    monitoring_children = {"rows": child_rows, "indices": torch.as_tensor(child_ids, device=device)}
    provenance = {
        "sizes": [len(train), len(monitor)],
        "training_owners": len({row["owner"] for row in training_rows}),
        "monitor_state_ids": [state for state, _ in monitor],
        "monitor_root_ids": {"factual": sorted(factual_panel), "protected": sorted(protected_panel),
                             "physical_learning": sorted(physical_panel)},
        "monitor_action_ids": [[action.action_id for action in actions] for _, actions in monitor],
        "training_physical_second_actions": {key: [action.action_id for action in actions]
                                             for key, actions in train_auxiliary.items() if actions},
        "monitor_physical_second_actions": {key: [action.action_id for action in actions]
                                            for key, actions in monitor_auxiliary.items() if actions},
        "weights": {"training": train_weights, "monitoring": monitor_weights},
        "zero_scale_exclusions": {"fields": np.flatnonzero(~label_mask.any(0)).tolist(),
                                  "operations": np.flatnonzero(~use_operation).tolist()},
        "actions_per_state": max_actions,
    }
    normalization = {"physical": physical, "field_scales": field_scale.tolist(), "operation_scales": operation_scale.tolist()}
    return PreparedRedesignData(training, monitoring, provenance, normalization,
                                torch.as_tensor(operator, dtype=torch.float32, device=device), monitoring_children)
