"""Draw source-aligned latent noise independently of the available answer counts."""

import numpy as np
import torch

from .field_flow_batch import stack_field_conditions


def pack_visits(visits, packet, noise, time, *, device, bridge_draws=None):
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
        packets = [packet(i, idx) for i, _, item in pairs for idx in item.request_indices]
        conditions = stack_field_conditions(packets, device)
        _, owners, axes = conditions["free"].shape
        children = max(len(item.actions) for _, _, item in pairs)
        actions = np.zeros((len(pairs), children, owners, axes), np.float32)
        probabilities = np.zeros((len(pairs), 2, children), np.float32)
        for j, (_, _, item) in enumerate(pairs):
            width, members, _ = item.actions.shape
            actions[j, :width, :members] = item.actions
            probabilities[j, :, :width] = item.probabilities
        paired_noise = np.stack([noise[i, key:key + 2, :owners] for i, key, _ in pairs])
        bridge = None
        if bridge_draws is not None:
            from .field_bridge import PairedBridgeDraws

            for positive, negative in zip(packets[::2], packets[1::2], strict=True):
                left, right = positive.source, negative.source
                if left is not right and (left.member_ids != right.member_ids or any(
                    not np.array_equal(getattr(left, name), getattr(right, name))
                    for name in ("projector", "free", "scales", "axis_reference")
                )):
                    raise ValueError("Paired bridge requests must share one standardized action chart")
            indices, _, items = zip(*pairs, strict=True)
            slots = [int(item.weak) for item in items]
            times, uniforms = bridge_draws
            neutral = [item.oriented_probabilities is not None for item in items]
            oriented = None
            if any(neutral):
                oriented = probabilities.copy()
                for row, item in enumerate(items):
                    if neutral[row]:
                        oriented[row, :, :len(item.actions)] = item.oriented_probabilities
                oriented = tensor(oriented)
            bridge = PairedBridgeDraws(tensor(times[indices, slots]), tensor(uniforms[indices, slots]),
                                       oriented, tensor(neutral) if oriented is not None else None)
        paired = PairedFieldBatch(conditions, tensor(actions), tensor(probabilities), tensor(paired_noise),
                                  *weights(pairs), bridge=bridge, kinds=tuple(item.kind for _, _, item in pairs))
    return direct, paired


def visit_noise(seed, epoch, count, owners, axes):
    """Stateless epoch stream keyed by original source ordinal, independent of provider fallback."""
    rng = np.random.default_rng([20261221, seed, epoch, 1701])
    return (rng.standard_normal((count, 16, owners, axes), dtype=np.float32),
            rng.random((count, 12), dtype=np.float32))


def visit_bridge_draws(seed, epoch, count):
    """Use a separate stream indexed by source, fidelity slot and original noise draw."""
    rng = np.random.default_rng([20261222, seed, epoch, 1702])
    phase = max(epoch - 1, 0) + np.arange(count)[:, None] + np.arange(2)
    times = np.array([0., .125, .25], dtype=np.float32)[phase % 3]
    return times, rng.random((count, 2, 2), dtype=np.float32)
