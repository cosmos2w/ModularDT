"""Owner-capped comparisons over fixed eligible Thermal FIT contexts."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .field_alternative import collate_alternatives
from .field_progress import ThermalFiniteMotion, admissible_distance


@dataclass
class EditorChart:
    """Only the executable chart is needed for integrated replay."""
    source: dict
    reference: np.ndarray
    scales: np.ndarray
    final: np.ndarray
    active: np.ndarray
    projector: np.ndarray


@dataclass
class TrainingQuestion:
    source: int
    owner: int
    label: str
    chart: EditorChart
    sites: tuple
    records: dict
    identities: list
    corrected: list

    def __post_init__(self):
        if len(set(self.identities)) != len(self.identities):
            raise ValueError('A physical endpoint may enter only once in a question')

    def pairs(self):
        """A replay comparison has a hold and up to two distinct physical edits."""
        r = self.records
        active = r['available'].all(0)
        # Aliases may represent different physical bindings of a single edit.
        # Preserve their factual labels but never pair two identical layouts.
        layout = r.get('layout')
        successful = (r['quality'] > r['allowance']) & r['safe']
        for weak in (False, True):
            ids = np.flatnonzero(active & (r['weak'] == weak))
            ids = ids[ids > 0]
            pairs = combinations([0, *ids], 2)
            for i, j in pairs:
                if layout is not None and layout[i] == layout[j]:
                    continue
                if weak:
                    category = 'weak'
                elif i and (r['corrected_mask'][:, i] & r['corrected_mask'][:, j]).any():
                    category = 'correction'
                elif i and (successful[:, i] & successful[:, j]).any():
                    category = 'co_valid'
                else:
                    category = 'ordinary'
                yield category, int(i), int(j)

    def protected_examples(self):
        r = self.records
        layout = self.chart.reference + self.chart.scales * r['actions'][:, :len(self.chart.reference)]
        for side in range(2):
            good = np.flatnonzero(r['resolved_hit'][side] & r['available'][side] & ~r['weak'])
            for i, j in combinations(good, 2):
                distance = admissible_distance(self.chart.source, layout[i], layout[j])
                if distance > .05:
                    yield dict(source=self.source, owner=self.owner, question=self.label,
                               side=side, left=self.identities[i], right=self.identities[j], distance=distance)


def quotas(epoch, *, technical=False):
    correction = 482 + (epoch - 1) % 2
    if technical:
        return dict(correction=16, co_valid=16, ordinary=16, weak=16)
    return dict(correction=correction, co_valid=965 - correction, ordinary=965 - correction, weak=correction)


class EditorReplay:
    """Rotate unique comparisons within owner and assign a bounded subset to integration."""

    def __init__(self, questions, *, technical=False):
        self.technical = technical
        self.pools = defaultdict(lambda: defaultdict(list))
        self.questions = questions
        self.exposure = set()
        for k, q in enumerate(questions):
            for category, a, b in q.pairs():
                self.pools[category][q.owner].append((k, a, b))
        rng = np.random.default_rng(0)
        for pool in self.pools.values():
            for choices in pool.values():
                rng.shuffle(choices)
        self.offsets = Counter()

    def schedule(self, epoch):
        rng = np.random.default_rng([0, epoch])
        planned = quotas(epoch, technical=self.technical)
        usage, counts = Counter(), Counter()
        visits = []
        for category, quota in planned.items():
            pool = self.pools[category]
            owners = sorted(pool)
            rng.shuffle(owners)
            total = 0
            consumed = Counter()
            for turn in range(16):
                for owner in owners:
                    if total >= quota:
                        break
                    if usage[owner] == 16 or turn >= len(pool[owner]):
                        continue
                    choices = pool[owner]
                    pos = (self.offsets[category, owner] + turn) % len(choices)
                    visits.append(choices[pos])
                    usage[owner] += 1
                    consumed[owner] += 1
                    counts[category] += 1
                    total += 1
                if total == quota:
                    break
            self.offsets.update({(category, owner): n for owner, n in consumed.items()})
        if len(set(visits)) != len(visits) or max(usage.values(), default=0) > 16:
            raise ValueError("Duplicate or excessive replay visits")
        self.exposure.update(visits)
        rng.shuffle(visits)
        # Keep a deterministic vacant slot for every unfilled visit. Never
        # promote a missing visit into an extra integrated group.
        schedule = sum(planned.values())
        vacancies = schedule - len(visits)
        subset = set(rng.permutation(schedule)[:(epoch * schedule // 16 - (epoch - 1) * schedule // 16)])
        result = defaultdict(list)
        for i, (k, a, b) in enumerate(visits):
            result[self.questions[k].source].append((k, a, b, i in subset))
        counts.update(comparisons=len(visits), vacant=vacancies, owners=len(usage),
                      max_owner=max(usage.values(), default=0), unique_groups=len(self.exposure))
        return result, counts

    def state_dict(self):
        # Store exposure once as bit flags aligned with deterministic pair order.
        return dict(offsets=dict(self.offsets),
                    seen=[np.packbits([visit in self.exposure for visit in group]).tobytes()
                          for pool in self.pools.values() for group in pool.values()])

    def load_state_dict(self, state):
        self.offsets = Counter(state['offsets'])
        self.exposure = set()
        groups = (group for pool in self.pools.values() for group in pool.values())
        for choices, bits in zip(groups, state['seen'], strict=True):
            mask = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), count=len(choices))
            self.exposure.update(choices[i] for i in np.flatnonzero(mask))


def make_block(positions, questions, raw, *, members):
    """Pack each public request once. Sparse site edges are shared across its visits."""
    keys = [k for k, q in enumerate(questions) if q.source in positions]
    packets = [packet for k in keys for packet in raw[k][0]]
    if not packets:
        return positions, keys, {}
    public = [entry for k in keys for entry in raw[k][1]]
    return positions, keys, collate_alternatives(packets, public, owners=members)


def calibration(questions):
    """Equal owner weights, measured FIT only. Anchor the proxy at exact zero."""
    sums = defaultdict(list)
    for q in questions:
        r = q.records
        for side in range(2):
            live = r['available'][side] & ~r['weak']
            live[0] = False
            if not live.any():
                continue
            prediction = r['actions'][live].reshape(int(live.sum()), -1) @ r['slope'][side]
            actual = r['observed'][side, live]
            by_role = np.argsort(r['guard'][side])
            sums[q.owner].append(np.stack(((prediction * actual).mean(0), (prediction**2).mean(0)))[:, by_role])
    grouped = np.stack([np.mean(values, axis=0) for values in sums.values()])
    cross, normal = grouped.mean(0)
    return dict(factors=(cross / (normal + 1.e-6)).tolist(), owners=len(grouped),
                method='No intercept. Mean of measured row cross-products per owner, ridge 1e-6. Demand then guard.')


class EditorData:
    def __init__(self, prepared, device, *, technical=False):
        self.provider = prepared['provider']
        self.normalization = prepared['normalization']
        self.questions = prepared['questions']
        self.blocks = prepared['blocks']
        self.replay = EditorReplay(self.questions['training'], technical=technical)
        self.totals = Counter()
        self.device = device
        self.calibration = self.provider['calibration']['factors']
        self.technical = technical
        self.fixed = defaultdict(list)
        for k, q in enumerate(self.questions['monitoring']):
            # A fixed FIT monitoring panel, outside all acquisition and calibration.
            for _, a, b in list(q.pairs())[:4]:
                self.fixed[q.source].append((k, a, b, False))
        for split, blocks in self.blocks.items():
            for _, _, batch in blocks:
                for key, value in batch.items():
                    batch[key] = value.to(device)

    def size(self, split):
        return sum(len(positions) for positions, _, _ in self.blocks.get(split, []))

    def state_dict(self):
        return dict(replay=self.replay.state_dict(), totals=dict(self.totals))

    def load_state_dict(self, state):
        self.replay.load_state_dict(state['replay'])
        self.totals = Counter(state['totals'])

    def begin(self, split, epoch, generator):
        blocks = self.blocks[split]
        if split == 'training':
            self.schedule, self.counts = self.replay.schedule(epoch)
            # Shuffle intact blocks to preserve one visit per scheduled position
            # while reusing the sparse receiver collations. Leave a partial tail.
            full = len(blocks) - int(len(blocks[-1][0]) != 16)
            order = torch.randperm(full, generator=generator).tolist() + list(range(full, len(blocks)))
            self.queue = deque(blocks[i] for i in order)
        else:
            self.schedule = self.fixed
            self.queue = deque(blocks)
        self.stats = []

    def batch(self, split, indices, *, epoch, device):
        positions, keys, public = self.queue.popleft()
        n = len(positions)
        # The generic fit harness supplies the slot count; the schedule owns
        # the geometry grouping and the order of the actual source IDs.
        if len(indices) != n:
            raise ValueError("Scheduled block does not fit the available parent slots")
        selected = [(position, *item) for position, source in enumerate(positions)
                    for item in self.schedule.get(source, ())]
        if not selected:
            return n, None
        label = defaultdict(list)
        integrate, charts = [], []
        for j, (position, k, a, b, rollout) in enumerate(selected):
            q = self.questions[split][k]
            record = q.records
            # A singleton keeps just hold and its one actual endpoint.
            take = [0, a, b]
            label['position'].append(position)
            label['owner'].append(q.owner)
            label['contexts'].append([2 * keys.index(k), 2 * keys.index(k) + 1])
            label['actions'].append(record['actions'][take])
            label['slope'].append(record['slope'])
            label['guard'].append(record['guard'])
            label['confidence'].append(record['confidence'][take].min())
            for name in ('quality', 'allowance', 'corrected', 'corrected_mask', 'corrected_width', 'available',
                         'safe', 'public', 'effects', 'observed'):
                label[name].append(record[name][:, take])
            if a == 0:
                label['available'][-1][:, 1] = False
            if rollout:
                integrate.append(j)
                charts.append((ThermalFiniteMotion(q.chart), q.sites))
        arrays = {k: torch.as_tensor(np.asarray(items), device=device) for k, items in label.items()}
        return n, (public, arrays, integrate, charts)
