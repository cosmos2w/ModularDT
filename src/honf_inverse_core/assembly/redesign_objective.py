"""Matched finite-response, physical discrepancy and measured action objectives."""

from dataclasses import dataclass

import torch

from .redesign_network import decode_operations
from .response_objective import _huber


@dataclass(frozen=True)
class Recipe:
    treatment: str = "Fields"
    rank: int = 4
    offset: bool = False
    change_bias: bool = False
    choice: bool = False
    successor: bool = False
    redesign: bool = False
    root_only: bool = False


CONFIGURATIONS = {
    "Root_Finite_Fields": Recipe(rank=0, root_only=True),
    "Visited_Finite_Fields": Recipe(rank=0),
    **{f"Interaction_{treatment}": Recipe(treatment) for treatment in ("Fields", "Mass", "Aligned", "Shuffled")},
    "Offset_Fields": Recipe(offset=True),
    **{f"Physical_{treatment}": Recipe(treatment, offset=True, change_bias=True)
       for treatment in ("Fields", "Mass", "Aligned", "Shuffled")},
    "Choice_Physical_Fields": Recipe(offset=True, change_bias=True, choice=True),
    "Horizon_Physical_Fields": Recipe(offset=True, change_bias=True, choice=True, successor=True),
    "Redesign_Physical_Fields": Recipe(offset=True, change_bias=True, choice=True, successor=True, redesign=True),
}

OPTIONAL_CONFIGURATIONS = {
    f"Redesign_Physical_{treatment}": Recipe(treatment, offset=True, change_bias=True, choice=True,
                                             successor=True, redesign=True)
    for treatment in ("Mass", "Aligned")
}


def active_terms(recipe):
    terms = [("field_change", 1.0), ("operation_change", 1.0), ("band_improvement", 0.5),
             ("mixed_change", 0.5 if recipe.rank else 0.0)]
    for enabled, name, weight in (
        (recipe.offset, "level_bias", 1.0),
        (recipe.change_bias, "change_bias", 1.0),
        (recipe.choice, "choice_regret", 0.5),
        (recipe.successor, "successor_value", 0.25),
        (recipe.redesign, "redesign", 0.5),
    ):
        if enabled:
            terms.append((name, weight))
    return tuple(terms)


DECISION_TERMS = ("choice_regret", "successor_value", "redesign")


def interval_cost(values, bounds, terms):
    """Worst normalized distance to interval closure over the required terms."""
    lower, upper = bounds[:, None].unbind(-1)
    by_term = (lower - values[:, :, None]).relu() + (values[:, :, None] - upper).relu()
    return torch.where(terms[:, None], by_term, 0.0).amax(-1)


def expected_regret(predicted, measured, mask, temperature=0.1):
    """Expected excess measured violation over the best measured alternative."""
    safest = measured.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
    gap = torch.where(mask, measured - safest, 0.0)
    logits = torch.where(mask, -predicted / temperature, -1e9)
    probabilities = logits.softmax(dim=1) * mask
    return (probabilities * gap).sum(1)


def _reduce(values, weights):
    return (values * weights).flatten(1).sum(1)


def _mean(values, valid, dim):
    return torch.where(valid, values, 0.0).sum(dim) / valid.sum(dim).clamp_min(1)


def _menu_loss(predicted, physical_cost, teacher_cost, physical_valid, teacher_valid, *, regress=False):
    # Each task uses a single evaluator. A teacher task contributes only when
    # there is no comparable physical task, and is recorded independently.
    physical_task = physical_valid.sum(1) >= 2
    teacher_task = (teacher_valid.sum(1) >= 2) & ~physical_task
    physical = expected_regret(predicted, physical_cost, physical_valid)
    teacher = expected_regret(predicted, teacher_cost, teacher_valid)
    if regress:
        physical = physical + _mean(_huber(predicted - physical_cost), physical_valid, 1)
        teacher = teacher + _mean(_huber(predicted - teacher_cost), teacher_valid, 1)
    mean = _mean(torch.where(physical_task, physical, teacher), physical_task | teacher_task, 1)
    return mean, physical, teacher, physical_task, teacher_task


class RedesignObjective:
    """Per-base terms. All masks and nested family weights are fixed by the bank."""

    def __init__(self, recipe, operator):
        self.recipe = recipe
        self.operator = operator

    def __call__(self, model, batch, *, use_decisions, diagnostics=False):
        features = model.encode_state(batch)
        pred = model.predict(features, batch["motion"])
        operation = decode_operations(pred["field_change"], self.operator)
        after = batch["base_teacher"][:, None] + operation
        bounds, terms = batch["bounds"], batch["required_terms"]
        teacher_distance = interval_cost(after, bounds, terms)
        band_error = teacher_distance - batch["teacher_cost"]
        # The common hold value cancels in the residual of signed improvement.
        pair = _huber(band_error[..., :2]).mean(-1) + 0.5 * _huber(band_error[..., 0] - band_error[..., 1])
        band = _reduce(torch.stack((pair, _huber(band_error[..., 2])), -1), batch["band_weight"])
        if model.rank:
            corners = batch["rectangles"]
            row = torch.arange(operation.size(0), device=operation.device)[:, None]
            mixed = operation[row, corners[..., 2]] - operation[row, corners[..., 0]] - operation[row, corners[..., 1]]
        else:
            mixed = torch.zeros_like(batch["mixed_target"])
        values = {
            "field_change": _reduce(_huber(pred["field_change"] - batch["field_target"]), batch["field_weight"]),
            "operation_change": _reduce(_huber(operation - batch["operation_target"]), batch["operation_weight"]),
            "band_improvement": band,
            "mixed_change": _reduce(_huber(mixed - batch["mixed_target"]), batch["mixed_weight"]),
        }
        offset, change_bias = torch.zeros_like(batch["base_teacher"]), torch.zeros_like(operation)
        if self.recipe.offset:
            offset = decode_operations(pred["level_bias"], self.operator)
            values["level_bias"] = _reduce(_huber(offset - batch["level_bias_target"]), batch["level_bias_weight"])
        if self.recipe.change_bias:
            change_bias = decode_operations(pred["change_bias"], self.operator)
            values["change_bias"] = _reduce(_huber(change_bias - batch["change_bias_target"]), batch["change_bias_weight"])

        extra = {}
        if use_decisions and self.recipe.choice:
            corrected_base = batch["base_teacher"] - offset
            corrected_after = after - offset[:, None] - change_bias
            corrected_distance = interval_cost(corrected_after, bounds, terms)
            # Teacher-only companions use the model's teacher, rather than its corrected, prediction.
            physical_valid = batch["physical_task_valid"]
            physical_tasks = physical_valid.sum(1) >= 2
            chooser = torch.where(physical_tasks[:, None], corrected_distance, teacher_distance)

            def decision(name, predicted, measured, teacher, physical_valid, teacher_valid, regress=False):
                mean, physical, teacher, physical_task, teacher_task = _menu_loss(
                    predicted, measured, teacher, physical_valid, teacher_valid, regress=regress,
                )
                values[name] = mean
                extra[name] = (physical, teacher, physical_task, teacher_task)

            decision("choice_regret", chooser, batch["physical_cost"], batch["teacher_cost"], physical_valid,
                     batch["teacher_task_valid"])

            if self.recipe.successor:
                physical_successors = batch["physical_successor_valid"]
                physical_horizon = physical_successors.sum(1) >= 2
                candidate = torch.where(physical_horizon[:, None, :, None], corrected_after[:, :, None], after[:, :, None])
                current = torch.where(physical_horizon[..., None], corrected_base[:, None], batch["base_teacher"][:, None])
                operation_valid = terms[:, None] & (
                    torch.where(physical_horizon[:, None], physical_successors, batch["teacher_successor_valid"])
                )[..., None]
                estimate = model.successor_cost(
                    features, current, candidate, bounds, operation_valid, batch["motion"], batch["distance"],
                    batch["slack"], batch["remaining_reads"],
                )
                decision("successor_value", estimate, batch["physical_successor"], batch["teacher_successor"],
                         physical_successors, batch["teacher_successor_valid"], regress=True)

            if self.recipe.redesign:
                shortfall = ((0.05 - batch["distance"]) / 0.05).relu()[..., None]
                decision("redesign", torch.maximum(chooser, shortfall),
                         torch.maximum(batch["physical_cost"], shortfall), torch.maximum(batch["teacher_cost"], shortfall),
                         physical_valid, batch["teacher_task_valid"])

        if diagnostics:
            extra["predictions"] = {"teacher_change": operation, "teacher_level": after,
                                    "corrected_change": operation - change_bias,
                                    "corrected_level": after - offset[:, None] - change_bias,
                                    "level_bias": offset, "change_bias": change_bias, "mixed": mixed}
        return values, extra
