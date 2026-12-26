"""Source-capped rotation of fixed physical alternatives under different requests."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from math import ceil

import numpy as np

from .field_conditional_replay import ReplayQuestion, make_replay_pair
from .field_multi_request import read_request
from .field_pair_progress import PairProgress
from .field_replay_allocation import MULTI_REQUEST_REPLAY, StratifiedReplay


def _balanced_sources(pools, owner, count, seed):
    """Distribute visits cyclically over owners, then sources, with weak backfill."""
    by_owner = defaultdict(lambda: defaultdict(list))
    for source, weak in sorted(pools):
        by_owner[weak][owner(source)].append(source)
    owners = {key for roster in by_owner.values() for key in roster}
    if not owners:
        raise ValueError('No eligible replay group')
    cap = 2 * ceil(count / len(owners))
    rng = np.random.default_rng(seed)
    order = {weak: list(by_owner[weak]) for weak in (False, True)}
    for keys in order.values():
        rng.shuffle(keys)
    used, turns, starts = Counter(), Counter(), Counter()
    for slot in range(count):
        preferred = bool(slot % 2)
        for weak in (preferred, not preferred):
            keys = order[weak]
            for _ in range(len(keys)):
                key = keys[turns[weak] % len(keys)]
                turns[weak] += 1
                if used[key] < cap:
                    options = by_owner[weak][key]
                    current = starts[weak, key]
                    source = options[current % len(options)]
                    starts[weak, key] += 1
                    used[key] += 1
                    yield source, weak, preferred != weak
                    break
            else:
                continue
            break
        else:
            raise ValueError('Exhausted eligible replay owners')


class GroupedReplay(StratifiedReplay):
    """Match the R14 replay work, replacing its private questions and endpoints."""

    def __init__(self, records, *, owner, pack, medians, pair_reward, count, progress_weight, **kwargs):
        declarations = {}
        pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for row in records:
            source, weak = row['source'], row['weak']
            offset = len(declarations)
            for i, wire in enumerate(row['requests']):
                declarations[source, offset + i] = wire, row['law']
            for contrast in row['pairs']:
                indices = tuple(offset + i for i in contrast['indices'])
                pair = make_replay_pair(indices, row['answer_ids'], row['actions'], contrast['probabilities'],
                                        weight=contrast['weight'], weak=weak)
                pools[source, weak][contrast['change']][contrast['category']].append(pair)

        @lru_cache(maxsize=16384)
        def packet(source, index):
            wire, law = declarations[source, index]
            return pack(source, read_request(wire), law)

        def groups(modes):
            return tuple(tuple((label, tuple(pairs)) for label, pairs in sorted(categories.items()))
                         for _, categories in sorted(modes.items()))

        self.laws = {key: groups(modes) for key, modes in pools.items()}
        allocation = list(_balanced_sources(pools, owner, count, kwargs['seed']))
        # Randomize physical batch placement independently of content and slot fidelity.
        np.random.default_rng([kwargs['seed'], 308]).shuffle(allocation)
        self.occurrences = Counter((source, weak) for source, weak, _ in allocation)
        offsets = Counter()
        originals = []
        self.offsets = []
        for i, (source, weak, fallback) in enumerate(allocation):
            self.offsets.append(offsets[source, weak])
            offsets[source, weak] += 1
            pair = self.laws[source, weak][0][0][1][0]
            originals.append(ReplayQuestion(source, (i, i), 'original', pair, fallback=fallback))
        self.rates = dict(Counter(weak for _, weak, _ in allocation))
        self.fallback = sum(fallback for _, _, fallback in allocation)
        progress = PairProgress(progress_weight, originals, medians, pair_reward=pair_reward)
        super().__init__(originals, (), (), packet, allocation=MULTI_REQUEST_REPLAY, progress=progress, **kwargs)
        self.shares = (1., 0., 0.)

    def resolve(self, question):
        key = question.source, question.pair.weak
        ordinal = question.anchor[0]
        visit = self.sampler.slot_visit(question)
        position = visit * self.occurrences[key] + self.offsets[ordinal]
        changes = self.laws[key]
        position, change = divmod(position, len(changes))
        categories = changes[change]
        position, category = divmod(position, len(categories))
        label, pairs = categories[category]
        return replace(question, category=label, pair=pairs[position % len(pairs)], direct_patterns=True)

    @property
    def definition(self):
        result = super().definition
        result['rotation'] = dict(
            rule='Half measured, half weak by source owner, then backfill. Cap twice the ceiling of visits per owner. '
                 'Cycle change type, available pair categories, then pairs. One stratum with equal visit weights.',
            measured=self.rates.get(False, 0), weak=self.rates.get(True, 0), backfilled=self.fallback,
            source_fidelities=len(self.laws),
        )
        result['exposure']['edits'] = 'Answer indices in the corresponding ordered family before identity sorting.'
        return result
