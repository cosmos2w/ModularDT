"""Detached receiver-by-donor features and independent checks of applied HONF paths."""

import torch
from torch.nn.functional import linear


def receiver_contrasts(prepared):
    """Match the final native exchange, including its zero-support convention."""
    state = prepared.receiver_specific_message
    scene = prepared.scene
    receiver = scene.environment_mask & (scene.environment_measure > 0)
    for observed, expected in (
        (state.receiver_ids, scene.environment_ids), (state.donor_ids, scene.module_ids),
        (state.receiver_mask, receiver), (state.receiver_present_mask, scene.environment_mask),
        (state.donor_mask, scene.module_mask),
    ):
        if not torch.equal(observed, expected):
            raise ValueError("Inconsistent final receiver, donor or support identity")
    coefficient = state.coefficients.detach()
    measure = torch.where(receiver, scene.environment_measure.to(coefficient), 0.)
    total = measure.sum(1, keepdim=True)
    weight = measure / torch.where(total > 0, total, 1.)
    mean = torch.einsum("be,bemh->bmh", weight, coefficient)
    torch.testing.assert_close(mean, state.receiver_mean, rtol=1e-6, atol=2e-7)
    if (coefficient.shape[:3] != (*receiver.shape, scene.module_ids.size(1))
            or state.donor_values.shape[:3] != mean.shape):
        raise ValueError("Inconsistent receiver or head dimensions")
    valid = (state.receiver_present_mask[:, :, None] & state.donor_mask[:, None, :]
             & receiver.any(-1)[:, None, None])
    return torch.where(valid[..., None], coefficient - state.receiver_mean.detach()[:, None], 0.)


def check_message(prepared, query, message, contrast, reads, anchors, read_index, donor_slot,
                  original, is_module, coefficient, union_index, coalesced):
    """Contract per-edge values directly, independently of native union coalescing."""
    state = prepared.receiver_specific_message
    read = read_index[is_module]
    batch, row, _ = reads[read].unbind(-1)
    receiver, donor = anchors[read], donor_slot[is_module]
    weighted = contrast[batch, receiver, donor] * coefficient[is_module, None]
    values = (weighted[..., None] * state.donor_values[batch, donor]).flatten(1)
    accumulated = values.new_zeros((query.batch_size * query.num_queries, values.size(-1)))
    accumulated.index_add_(0, batch * query.num_queries + row, values)
    result = linear(accumulated, state.output_weight).reshape_as(message)
    torch.testing.assert_close(result, message, rtol=2e-5, atol=2e-6)
    return (result - message).abs().amax()


@torch.no_grad()
def projected_donor_values(prepared):
    """Retain the output of each native value head before receiver weighting."""
    state = prepared.receiver_specific_message
    values = state.donor_values.detach()
    weight = state.output_weight.detach()
    if values.ndim != 4 or weight.ndim != 2 or weight.shape[1] != values.shape[-2] * values.shape[-1]:
        raise ValueError("Native donor value heads and output projection disagree")
    blocks = weight.reshape(weight.shape[0], *values.shape[-2:])
    return torch.einsum("bmhd,ohd->bmho", values, blocks)


@torch.no_grad()
def check_projected_message(query, message, contrast, projected, reads, anchors, read_index,
                            donor_slot, original, is_module, coefficient, union_index, coalesced):
    """Reconstruct the native addition from the exact detached values offered to the inverse."""
    read = read_index[is_module]
    batch, row, _ = reads[read].unbind(-1)
    receiver, donor = anchors[read], donor_slot[is_module]
    scales = contrast[batch, receiver, donor] * coefficient[is_module, None]
    values = (scales[..., None] * projected[batch, donor]).sum(-2)
    flat = values.new_zeros(query.batch_size * query.num_queries, values.size(-1))
    flat.index_add_(0, batch * query.num_queries + row, values)
    restored = flat.reshape_as(message)
    torch.testing.assert_close(restored, message, rtol=2e-5, atol=2e-6)
    return (restored - message).abs().amax()
