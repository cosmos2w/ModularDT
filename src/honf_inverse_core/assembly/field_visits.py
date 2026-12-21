"""Draw source-aligned latent noise independently of the available answer counts."""

import numpy as np
import torch

from .field_flow_batch import stack_field_conditions


def pack_visits(visits, packet, noise, time, *, device):
    """Gather sampled public requests. Private answer labels bypass the condition encoder."""
    from .field_objective import FlowMatchingBatch, PairedFieldBatch

    flows, pairs = [], []
    for index, visit in visits:
        slot = [0, 8]
        for item in visit.flows:
            offset = int(item.weak)
            key = slot[offset]
            if key >= (12 if offset else 8):
                raise ValueError("Sampled more than the fixed flow budget")
            flows.append((index, key, item))
            slot[offset] += 1
        if len({p.weak for p in visit.pairs}) != len(visit.pairs):
            raise ValueError("Only one paired comparison per fidelity is allowed")
        for item in visit.pairs:
            pairs.append((index, 14 if item.weak else 12, item))

    def tensor(x):
        return torch.as_tensor(x, device=device)

    def weights(rows):
        return tensor([bool(item.weak) for _, _, item in rows]), tensor([float(item.weight) for _, _, item in rows])

    direct = paired = None
    if flows:
        conditions = stack_field_conditions([packet(i, item.request_index) for i, _, item in flows], device)
        n, owners, axes = conditions["free"].shape
        target = np.zeros((n, owners, axes), np.float32)
        for j, (_, _, item) in enumerate(flows):
            target[j, :len(item.action)] = item.action
        indices, slots, _ = zip(*flows, strict=True)
        direct = FlowMatchingBatch(conditions, tensor(target), tensor(noise[indices, slots, :owners]),
                                   tensor(time[indices, slots]), *weights(flows))
    if pairs:
        conditions = stack_field_conditions([packet(i, idx) for i, _, item in pairs for idx in item.request_indices], device)
        _, owners, axes = conditions["free"].shape
        children = max(len(item.actions) for _, _, item in pairs)
        actions = np.zeros((len(pairs), children, owners, axes), np.float32)
        probabilities = np.zeros((len(pairs), 2, children), np.float32)
        for j, (_, _, item) in enumerate(pairs):
            width, members, _ = item.actions.shape
            actions[j, :width, :members] = item.actions
            probabilities[j, :, :width] = item.probabilities
        paired_noise = np.stack([noise[i, key:key + 2, :owners] for i, key, _ in pairs])
        paired = PairedFieldBatch(conditions, tensor(actions), tensor(probabilities), tensor(paired_noise), *weights(pairs))
    return direct, paired


def visit_noise(seed, epoch, count, owners, axes):
    """Stateless epoch stream keyed by original source ordinal, independent of provider fallback."""
    rng = np.random.default_rng([20261221, seed, epoch, 1701])
    return (rng.standard_normal((count, 16, owners, axes), dtype=np.float32),
            rng.random((count, 12), dtype=np.float32))
