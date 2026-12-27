"""Train public probe probabilities, raw score contrasts and correction gains."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch
from torch.nn.functional import huber_loss

from .field_choice_targets import target_law, threshold_law
from .field_conditional_replay import ReplayQuestion, make_replay_pair
from .field_finite_score import FEATURE_COUNT, packet_sites, score_request
from .field_multi_request import read_request
from .field_pair_progress import PairProgress
from .field_replay_allocation import MULTI_REQUEST_REPLAY, StratifiedReplay


CHOICE_TERMS = ('probe_cross_entropy', 'raw_contrast', 'corrected_value')
CATEGORIES = ('resolved', 'shared', 'input', 'limited')


def category(value, allowance, eligible, input_drawn):
    if input_drawn:
        return 'input'
    live = eligible.all(0)
    gain = value[:, live]
    width = allowance[:, live]
    delta = gain[:, :, None] - gain[:, None, :]
    resolved = delta > width[:, :, None] + width[:, None, :]
    if (resolved[0] & resolved[1].T).any():
        return 'resolved'
    return 'shared' if ((gain > width).all(0)).sum() >= 2 else 'limited'


def schedule(pools, count, seed):
    """Reserve fidelity and category before rotating owners. Leave missing places empty."""
    if count % 2:
        raise ValueError('Equal fidelity allocation needs an even comparison budget')
    rng = np.random.default_rng(seed)
    used = Counter()
    slots = []
    ends = np.rint(np.array([0., .4, .65, .85, 1.]) * (count // 2)).astype(int)
    for label, quota in zip(CATEGORIES, np.diff(ends), strict=True):
        for weak in (False, True):
            owners = list(pools[weak, label])
            rng.shuffle(owners)
            filled = 0
            for _ in range(16):
                for key in owners:
                    if filled == quota:
                        break
                    if used[key] < 16:
                        slots.append((weak, label, key))
                        filled += 1
                        used[key] += 1
                if filled == quota:
                    break
            slots.extend([None] * (quota - filled))
    rng.shuffle(slots)
    return slots


def regression_losses(logits, corrected, values, widths, eligible, observed, weak):
    """Average within comparison, including both gradients in each four-score contrast."""
    def differences(matrix):
        return matrix[..., :, None] - matrix[..., None, :]

    def mean(loss, mask):
        return (loss * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)

    joint = eligible.all(1)
    pairs = (joint[:, :, None] & joint[:, None, :]).triu(1)
    contrast = differences(values[:, 0] - values[:, 1])
    errors = widths.sum(1)
    allowance = errors[:, :, None] + errors[:, None, :]
    remaining = (contrast.abs() - allowance).clamp_min(0.)
    confidence = torch.where(weak[:, None, None], remaining / contrast.abs().clamp_min(1.e-12), 1.)
    tau = widths.amax((1, 2))[:, None, None].clamp_min(.1)
    raw = huber_loss(differences(logits[:, 0] - logits[:, 1]), contrast.sign() * remaining / tau,
                     reduction='none')
    known = torch.isfinite(observed) & ~weak[:, None, None]
    matched = (known[..., :, None] & known[..., None, :]).triu(1)
    correction = huber_loss(differences(corrected), differences(observed.nan_to_num()), reduction='none')
    return mean(raw * confidence, pairs), mean(correction, matched), pairs.any((1, 2)), matched.any((1, 2, 3))


def _questions(records, owner, threshold):
    declarations, labels = {}, {}
    pools = defaultdict(lambda: defaultdict(list))
    for row in records:
        source, weak = row['source'], row['weak']
        offset = len(declarations)
        for i, wire in enumerate(row['requests']):
            declarations[source, offset + i] = wire, row['law']
        values = np.asarray(row['quality'], float)
        eligible = np.asarray(row['eligible'], bool)
        widths = np.asarray(row['allowance'], float)
        observed = np.asarray(row.get('corrected', np.full_like(values, np.nan)), float)
        if not values.shape == eligible.shape == widths.shape == observed.shape == (
                len(row['requests']), len(row['actions'])):
            raise ValueError('One quality, error, availability and optional correction per request and action')
        classes = row.get('classes') or np.count_nonzero(np.any(np.asarray(row['actions']) != 0, -1), -1)
        laws = np.stack([target_law(q, live, error, list(map(str, classes)))
                         for q, live, error in zip(values, eligible, widths, strict=True)])
        historical = None
        if 'closeness' in row:
            historical = np.stack([threshold_law(distance, live, error, list(map(str, classes)))
                                   for distance, live, error in zip(row['closeness'], eligible, widths, strict=True)])
        pairs = row.get('pairs') or (dict(indices=ij) for ij in combinations(range(len(values)), 2))
        for spec in pairs:
            indices = list(spec['indices'])
            ids = tuple(offset + i for i in indices)
            target = laws[indices]
            if not target.sum(1).all():
                continue
            control = spec.get('probabilities', target if historical is None else historical[indices])
            old = np.asarray(control, float) * eligible[indices]
            old = np.where(old.sum(1, keepdims=True) > 0, old, target)
            old = old / old.sum(1, keepdims=True)
            label = category(values[indices], widths[indices], eligible[indices],
                             spec.get('origin') == 'input' or row.get('input_drawn', False))
            pair = make_replay_pair(ids, row['answer_ids'], row['actions'], old if threshold else target,
                                    weight=spec.get('weight', 1.) if threshold else 1., weak=weak)
            key = (weak, label)
            pools[key][owner(source)].append(ReplayQuestion(source, ids, 'original', pair, category=label))
            labels[ids] = tuple(array[indices][:, pair.answer_indices]
                                for array in (values, widths, eligible, observed))
    return declarations, labels, pools


class ChoiceReplay(StratifiedReplay):
    """Keep private alternatives separate from the public finite list."""

    def __init__(self, originals, packet, *, medians, threshold, progress_weight, monitor=False, **kwargs):
        self.threshold = threshold
        self.choice_weights = (.1, 0., 0.) if threshold else (.1, .1, .05)
        progress = PairProgress(progress_weight, [q for q in originals if q is not None], medians,
                                pair_reward=True, detached_contrast=False)
        super().__init__(originals, (), (), packet, monitor=monitor, allocation=MULTI_REQUEST_REPLAY,
                         progress=progress, **kwargs)
        self.shares = (1., 0., 0.)
        self.labels = {}
        self.rotation = {}
        self._predictions = lru_cache(maxsize=32768)(self._raw_predictions)
        self._nearest = lru_cache(maxsize=16384)(self._assign)

    @classmethod
    def training(cls, records, *, owner, pack, count, threshold, **kwargs):
        declarations, labels, pools = _questions(records, owner, threshold)
        slots = schedule(pools, count, kwargs['seed'])
        originals, rotation = [], {}
        offsets, occurrences = Counter(), Counter(slots)
        for index, slot in enumerate(slots):
            if slot is None:
                originals.append(None)
                continue
            weak, label, key = slot
            options = pools[weak, label][key]
            rotation[index] = (options, offsets[slot], occurrences[slot])
            offsets[slot] += 1
            originals.append(replace(options[0], anchor=(index, index)))

        @lru_cache(maxsize=16384)
        def packet(source, index):
            wire, law = declarations[source, index]
            return pack(source, read_request(wire), law)

        replay = cls(originals, packet, threshold=threshold, **kwargs)
        replay.labels, replay.rotation = labels, rotation
        return replay

    @property
    def definition(self):
        result = super().definition
        result['motion_choice'] = dict(
            threshold=self.threshold, free_share=.25, weights=self.choice_weights,
            unfilled=self.size - sum(item is not None for item in self.strata[0]),
            eligible_by_fidelity_and_category=dict(Counter(
                ('weak_' if item.pair.weak else 'measured_') + item.category
                for item in self.strata[0] if item is not None)))
        return result

    def resolve(self, question):
        if self.monitor:
            return question
        options, offset, stride = self.rotation[question.anchor[0]]
        visit = self.sampler.slot_visit(question)
        selected = options[(offset + stride * visit) % len(options)]
        return replace(selected, anchor=question.anchor, slot_source=question.source)

    @staticmethod
    def _assign(binding, actions, probes):
        return binding.nearest_probes(np.frombuffer(actions, 'f').reshape(-1, *binding.current.shape),
                                      np.frombuffer(probes, 'f').reshape(-1, *binding.current.shape))

    @torch.no_grad()
    def _raw_predictions(self, model, source, index, actions):
        packet = self.packet(source, index)
        sites = packet_sites(packet)
        chart = np.frombuffer(actions, 'f').reshape(-1, *packet.motion_map.current.shape)
        realized = packet.motion_map.realize(torch.tensor(chart))
        support = packet.motion_map.site_support(realized, sites)
        change, coupled = model.probe_reader.predict(model.response, model.frozen_decoder, packet.source,
                                                     sites, realized.actions, parts=True).cpu()
        scores = score_request(packet, sites, change, support, coupled=coupled)
        return scores.rows.transpose(0, 1).numpy(), scores.available.numpy() & realized.legal

    def prepare_choice(self, model, sample, context):
        batch = sample.batch
        groups, _, count = batch.probabilities.shape
        device = context.members.device
        packets = batch.conditions['finite_packets']
        probes = context.probe_actions.cpu().numpy()
        valid = context.probe_valid.cpu().numpy()
        nearest = np.zeros((2 * groups, count), dtype=np.int64)
        raw = np.zeros((2 * groups, batch.conditions['rows'].shape[1], count, FEATURE_COUNT), 'f')
        targets = np.zeros((4, groups, 2, count), 'f')
        targets[3] = np.nan
        uniforms = np.empty((groups, sample.times.shape[1], 2), dtype='f')
        for i, question in enumerate(sample.questions):
            pair = question.pair
            address = self.sampler.draw_address(question, sample.slot_visits[i], monitor=self.monitor)
            uniforms[i] = np.random.default_rng([*address, 4]).random(uniforms[i].shape, dtype=np.float32)
            n, members, _ = pair.actions.shape
            actions = pair.actions.tobytes()
            if not self.monitor:
                targets[:, i, :, :n] = self.labels[pair.request_indices]
            for side, request in enumerate(pair.request_indices):
                row = 2 * i + side
                binding = packets[row].motion_map
                slots = np.flatnonzero(valid[row])
                if len(slots):
                    motions = probes[row, slots, :members].tobytes()
                    nearest[row, :n] = slots[self._nearest(binding, actions, motions)]
                if not self.monitor:
                    features, live = self._predictions(model, question.source, request, actions)
                    raw[row, :len(features), :n] = features
                    targets[2, i, side, :n] *= live
                    targets[3, i, side, :n][~live] = np.nan

        def tensor(array):
            return torch.as_tensor(array, device=device)

        conditioned = context._replace(choice_uniforms=tensor(uniforms).repeat_interleave(2, dim=0))
        nearest = tensor(nearest)
        logp = context.probe_logits.masked_fill(~context.probe_valid, -1.e9).log_softmax(-1)
        has_probe = context.probe_valid.any(-1)
        ce = -(batch.probabilities.flatten(0, 1) * logp.gather(1, nearest)).sum(1)
        ce = (ce * has_probe).view(groups, 2).mean(1)
        logits, corrected, _ = model.score(context, batch.conditions, tensor(raw),
                                            batch.actions.repeat_interleave(2, dim=0))
        value, width, live, observed = tensor(targets)
        contrast, gain, ranked, paired = regression_losses(
            logits.view(groups, 2, count), corrected.view(groups, 2, count), value, width, live.bool(),
            observed, batch.weak)
        counts = torch.stack((has_probe.view(groups, 2).any(1), ranked, paired)).sum(1)
        return conditioned, nearest, (ce, contrast, gain), counts
