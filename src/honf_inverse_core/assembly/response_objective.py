"""Supervision by changes over common physical support and both requested intervals."""

import torch
from torch import nn
from torch.nn import functional as F

from .response_network import coefficients, contract


def _huber(error):
    return F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.1, reduction="none")


def _valid_mean(values, mask, dim=-1):
    return torch.where(mask, values, 0.0).sum(dim) / mask.sum(dim).clamp_min(1)


def _reduce(errors, weights):
    # Precomputed weights include validity, per-family means and the capped auxiliary contribution.
    return (errors * weights).flatten(1).sum(-1)


def interval_distance(delta, bounds):
    """Distances to the closure. Exact open-bound acceptance stays in the native scorer."""
    return (bounds[:, None, :, 0] - delta).relu() + (delta - bounds[:, None, :, 1]).relu()


class ResponseLoss(nn.Module):
    def __init__(self, operation_matrix, field_scales, operation_scales):
        super().__init__()
        matrix = torch.as_tensor(operation_matrix, dtype=torch.float32)
        scaled = matrix * torch.as_tensor(field_scales, dtype=torch.float32)
        scaled = scaled / torch.as_tensor(operation_scales, dtype=torch.float32)[:, None, None]
        self.register_buffer("operator", scaled.flatten(1).T.contiguous())

    def forward(self, model, batch):
        prediction = contract(coefficients(model, batch), batch["motion"])
        field = _reduce(_huber(prediction - batch["field_target"]), batch["field_weight"])
        operation = prediction.flatten(2) @ self.operator
        op = _reduce(_huber(operation - batch["operation_target"]), batch["operation_weight"])
        change = operation.gather(2, batch["band_index"][:, None, None].expand(-1, operation.size(1), 1))
        # The hold distances cancel exactly from predicted minus realized improvement.
        error = batch["target_distance"] - interval_distance(change, batch["bounds"])
        pair = _huber(error).mean(-1) + 0.5 * _huber(error[..., 0] - error[..., 1])
        bands = _valid_mean(pair, batch["band_available"])
        return dict(
            field=field,
            operation=op,
            bands=bands,
            **{key + "_eligible": batch[key + "_eligible"] for key in ("field", "operation", "bands")},
        )
