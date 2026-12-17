"""Matched FIT response and fixed-menu monitoring in the Thermal case."""

from collections import defaultdict

import numpy as np
import torch

from honf_inverse_core.assembly.redesign_network import decode_operations
from honf_inverse_core.assembly.redesign_recording import signed_metrics

from .assembly_bank import FIELD_CHANNELS
from .local_assembly import FIELD_UNITS
from .redesign_train_inputs import TASKS, _exact_hits, _interval_cost
from .response_bank import OPERATION_SUPPORTS


class RedesignMonitor:
    def __init__(self):
        self.rows = defaultdict(list)

    def add(self, batch, prediction):
        keys = (
            "operation_target", "base_teacher", "physical_change", "physical_level", "operation_valid", "physical_valid",
            "bounds", "closed", "required_terms", "physical_task_valid", "teacher_task_valid", "physical_hits",
            "teacher_hits", "teacher_cost", "physical_cost", "fixed_menu", "mixed_target", "mixed_weight", "rectangles",
            "level_bias_weight", "level_bias_target", "change_bias_target",
        )
        for name, array in {**{key: batch[key] for key in keys}, **prediction}.items():
            self.rows[name].append(array.detach().cpu().numpy())

    @torch.inference_mode()
    def finish(self, model, data, batch_size):
        rows = {name: np.concatenate(parts) for name, parts in self.rows.items()}
        scale = data.normalization["operation_scales"]

        def stats(predicted, measured, valid, signed=True):
            return signed_metrics(predicted, measured, valid, scale, signed=signed)

        raw_change, raw_level = rows["teacher_change"], rows["teacher_level"]
        corrected_change, corrected_level = rows["corrected_change"], rows["corrected_level"]
        teacher_valid, physical_valid = rows["operation_valid"], rows["physical_valid"]
        physical_change, physical_level = rows["physical_change"], rows["physical_level"]
        rectangle = rows["rectangles"]
        base = np.arange(len(rectangle))[:, None]
        first, second, both = rectangle.transpose(2, 0, 1)
        physical_mixed = physical_change[base, both] - physical_change[base, first] - physical_change[base, second]
        corrected_mixed = corrected_change[base, both] - corrected_change[base, first] - corrected_change[base, second]
        mixed_available = rows["mixed_weight"] > 0
        physical_mixed_available = mixed_available & (
            physical_valid[base, first] & physical_valid[base, second] & physical_valid[base, both]
        )
        metrics = {
            "operations": [{"left": left, "right": right, "channel": FIELD_CHANNELS[channel], "unit": FIELD_UNITS[channel],
                            "scale": scale[index]} for index, (left, right, channel) in enumerate(OPERATION_SUPPORTS)],
            "teacher_change": stats(raw_change, rows["operation_target"], teacher_valid),
            "teacher_level": stats(raw_level, rows["base_teacher"][:, None] + rows["operation_target"], teacher_valid, False),
            "raw_physical_change": stats(raw_change, physical_change, physical_valid),
            "corrected_physical_change": stats(corrected_change, physical_change, physical_valid),
            "raw_physical_level": stats(raw_level, physical_level, physical_valid, False),
            "corrected_physical_level": stats(corrected_level, physical_level, physical_valid, False),
            "offset": stats(rows["level_bias"], rows["level_bias_target"], rows["level_bias_weight"] > 0, False),
            "offset_change": stats(rows["change_bias"], rows["change_bias_target"], physical_valid),
            "teacher_mixed": stats(rows["mixed"], rows["mixed_target"], mixed_available),
            "zero_teacher_mixed": stats(np.zeros_like(rows["mixed"]), rows["mixed_target"], mixed_available),
            "raw_physical_mixed": stats(rows["mixed"], physical_mixed, physical_mixed_available),
            "corrected_physical_mixed": stats(corrected_mixed, physical_mixed, physical_mixed_available),
            "zero_physical_mixed": stats(np.zeros_like(corrected_mixed), physical_mixed, physical_mixed_available),
        }
        if model.has_change_bias:
            children = data.monitoring_children["rows"]
            offsets = []
            for ids in torch.arange(len(children["valid"]), device=children["valid"].device).split(batch_size):
                child = {name: value.index_select(0, ids) for name, value in children.items()}
                features = model.encode_state(child)
                offsets.append(decode_operations(features.level_bias, data.operator))
            subsequent = torch.cat(offsets)[data.monitoring_children["indices"]].cpu().numpy()
            observed_change = subsequent - rows["level_bias"][:, None]
            metrics["offset_change_consistency"] = stats(rows["change_bias"], observed_change, physical_valid)
        metrics["menus"] = {
            "teacher_response": _menu_metrics(raw_level, rows, "teacher"),
            "raw_physical_response": _menu_metrics(raw_level, rows, "physical"),
            "corrected_physical_response": _menu_metrics(corrected_level, rows, "physical"),
        }
        metrics["monitor_root_ids"] = data.provider["monitor_root_ids"]
        return metrics


def _menu_metrics(predicted, rows, evaluator):
    mask = rows[f"{evaluator}_task_valid"] & rows["fixed_menu"][..., None]
    needed = rows["bounds"], rows["required_terms"]
    prediction, _ = _interval_cost(predicted, np.ones_like(predicted, dtype=bool), *needed)
    predicted_hit = _exact_hits(predicted, *needed, rows["closed"], mask)
    measured_hit = rows[f"{evaluator}_hits"] & mask
    measured = np.where(mask, rows[f"{evaluator}_cost"], np.inf)
    best = measured.min(1)
    chosen = np.where(mask, prediction, np.inf).argmin(1)
    selected = np.take_along_axis(measured, chosen[:, None], axis=1).squeeze(1)
    selected_hit = np.take_along_axis(measured_hit, chosen[:, None], axis=1).squeeze(1)
    eligible = mask.any(1)
    result = {}
    for slot, name in enumerate(TASKS):
        available = eligible[:, slot]
        selected_cost, best_cost = selected[available, slot], best[available, slot]
        result[name] = {
            "menus": int(available.sum()),
            "measured_candidates": int(mask[..., slot].sum()),
            "predicted_reachable": int(predicted_hit[..., slot].any(1).sum()),
            "measured_reachable": int(measured_hit[..., slot].any(1).sum()),
            "selected_hit": int(selected_hit[available, slot].sum()),
            "mean_regret_iqr": float((selected_cost - best_cost).mean()) if available.any() else None,
        }
    return result
