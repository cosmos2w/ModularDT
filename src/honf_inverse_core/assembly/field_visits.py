"""Pack field visits with source-aligned noise and paired bridge times."""

import numpy as np
import torch

from .field_flow_batch import stack_field_conditions

BRIDGE_TIMES = np.array([0., .125, .25], dtype=np.float32)


def pack_visits(visits, packet, noise, time, *, device, bridge_draws=None, response=False, receiver_value_dim=None,
                scale_labels=None, scale_uniforms=None):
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

    collate = {"response": response, "receiver_value_dim": receiver_value_dim} if response else {}
    direct = paired = None
    if flows:
        conditions = stack_field_conditions([packet(i, item.request_index) for i, _, item in flows], device, **collate)
        n, owners, axes = conditions["free"].shape
        target = np.zeros((n, owners, axes), np.float32)
        for j, (_, _, item) in enumerate(flows):
            target[j, :len(item.action)] = item.action
        indices, slots, _ = zip(*flows, strict=True)
        flow_scale = None
        if scale_labels is not None:
            labels = [scale_labels(i, item.weak, (item.answer_index,))[0] for i, _, item in flows]
            flow_scale = tensor(np.concatenate(labels))
        direct = FlowMatchingBatch(conditions, tensor(target), tensor(noise[indices, slots, :owners]),
                                   tensor(time[indices, slots]), *weights(flows), action_scale=flow_scale)
    if pairs:
        packets = [packet(i, idx) for i, _, item in pairs for idx in item.request_indices]
        conditions = stack_field_conditions(packets, device, **collate)
        _, owners, axes = conditions["free"].shape
        children = max(len(item.actions) for _, _, item in pairs)
        actions = np.zeros((len(pairs), children, owners, axes), np.float32)
        probabilities = np.zeros((len(pairs), 2, children), np.float32)
        classes = None if scale_labels is None else np.zeros((len(pairs), children), dtype=np.int64)
        control_only = None if scale_labels is None else np.zeros((len(pairs), children), dtype=bool)
        for j, (index, _, item) in enumerate(pairs):
            width, members, _ = item.actions.shape
            actions[j, :width, :members] = item.actions
            probabilities[j, :, :width] = item.probabilities
            if scale_labels is not None:
                classes[j, :width], control_only[j, :width] = scale_labels(index, item.weak, item.answer_indices)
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
        uniforms = None
        if scale_uniforms is not None:
            uniforms = tensor(np.stack([scale_uniforms[i, int(item.weak)] for i, _, item in pairs]))
        paired = PairedFieldBatch(conditions, tensor(actions), tensor(probabilities), tensor(paired_noise),
                                  *weights(pairs), bridge=bridge, kinds=tuple(item.kind for _, _, item in pairs),
                                  action_scale=None if classes is None else tensor(classes),
                                  control_only=None if control_only is None else tensor(control_only), scale_uniforms=uniforms)
    return direct, paired


def visit_noise(seed, epoch, count, owners, axes):
    """Stateless epoch stream keyed by original source ordinal, independent of provider fallback."""
    rng = np.random.default_rng([20261221, seed, epoch, 1701])
    return (rng.standard_normal((count, 16, owners, axes), dtype=np.float32),
            rng.random((count, 12), dtype=np.float32))


def visit_bridge_draws(seed, epoch, count):
    """Set one time per source and fidelity, and draw a uniform for each original noise draw."""
    rng = np.random.default_rng([20261222, seed, epoch, 1702])
    phase = max(epoch - 1, 0) + np.arange(count)[:, None] + np.arange(2)
    times = BRIDGE_TIMES[phase % 3]
    return times, rng.random((count, 2, 2), dtype=np.float32)


def visit_scale_uniforms(seed, epoch, count):
    """Give every source and fidelity two independent uniforms shared by request signs."""
    rng = np.random.default_rng([20261223, seed, epoch, 1703])
    return rng.random((count, 2, 2), dtype=np.float32)


class QuestionVisitBridgeSchedule:
    """Rotate each paired question through the three times on successive training visits."""

    def __init__(self):
        self._visits = {}

    def state_dict(self):
        return [(*key, count) for key, count in self._visits.items()]

    def load_state_dict(self, state):
        visits = {tuple(row[:-1]): row[-1] for row in state}
        if len(visits) != len(state) or any(
            len(key) != 5 or any(type(value) is not int or value < 0 for value in key)
            or key[1] not in (0, 1) or key[2] > key[1] or key[3] > key[4]
            or type(count) is not int or count < 1
            for key, count in visits.items()
        ):
            raise ValueError("Invalid saved paired question visit counts")
        self._visits = visits

    def next_time(self, source, request_indices, *, weak, focused):
        """Advance the count for this source, fidelity, exposure type and request pair."""
        first, second = sorted(map(int, request_indices))
        key = (int(source), int(weak), int(focused), first, second)
        visit = self._visits.get(key, 0)
        self._visits[key] = visit + 1
        phase = (key[0] + key[1] + visit) % len(BRIDGE_TIMES)
        return BRIDGE_TIMES[phase]

    def draws(self, draws, visits):
        """Replace times for packed pairs and retain source-aligned mixture draws."""
        times, uniforms = draws
        times = times.copy()
        for source, visit in visits:
            for pair in visit.pairs:
                # Focused visits must cover all times even when ordinary visits interleave.
                focused = pair.weak and visit.displacement is not None
                times[source, int(pair.weak)] = self.next_time(source, pair.request_indices,
                                                              weak=pair.weak, focused=focused)
        return times, uniforms
