"""Family-uniform packet sampling with independent outcomes on repeated requests."""

from collections import defaultdict

import numpy as np


DRAWS = 8
STREAMS = ("packet", "mechanism", "outcome", "permutation", "noise", "time")


def _flatten(groups):
    offsets = np.cumsum([0] + [len(row) for row in groups])
    if (np.diff(offsets) == 0).any():
        raise ValueError("Empty group cannot supply a draw")
    return offsets, np.fromiter((x for row in groups for x in row), dtype=np.int64, count=offsets[-1])


def _sample(table, rows, rng):
    offsets, values = table
    left = offsets[rows]
    size = offsets[rows + 1] - left
    index = left + (rng.random(rows.shape) * size).astype(np.int64)
    return values[index], size


def random_streams(seed, split):
    children = np.random.SeedSequence([seed, split, 20261219]).spawn(len(STREAMS))
    return {name: np.random.default_rng(child) for name, child in zip(STREAMS, children, strict=True)}


def _slots(metadata, candidates):
    """Allocate eight slots before any outcome is sampled. Redistribute within start."""
    primary = [i for i in candidates if metadata[i]["primary"]]
    if not primary:
        raise ValueError("A family has no original source with a witnessed packet")
    active = [i for i in primary if not metadata[i]["preservation"]] or primary
    multiple = [i for i in active if metadata[i]["multiple"]]
    rare = [i for i in active if metadata[i]["rare"]]
    nonmulti = [i for i in active if not metadata[i]["multiple"]]
    slots = [multiple or active] * 4 + [nonmulti or active] * 2 + [
        rare or active, [i for i in primary if metadata[i]["preservation"]] or primary]
    # Demand two active regions where supported, with a separate slot for guarded rows.
    for j in (0, 4):
        slots[j] = ([i for i in slots[j] if metadata[i]["joint"]]
                    or [i for i in active if metadata[i]["joint"]] or slots[j])
    for j in (1, 5):
        slots[j] = ([i for i in slots[j] if metadata[i]["several"]]
                    or [i for i in active if metadata[i]["several"]] or slots[j])
    if "counts" in metadata[primary[0]]:
        # Prefer count-specific requests without changing the conditional answer law.
        for slot, target in enumerate((5, 6, 7, 5, 6, 7)):
            eligible = [i for i in active if target in metadata[i]["counts"]]
            slots[slot] = [i for i in eligible if len(metadata[i]["counts"]) == 1] or eligible or slots[slot]
    # One of eight can draw from another current state. A continuation is never
    # represented as an edit of its ancestor.
    extended = [i for i in candidates if not metadata[i]["primary"]]
    if extended:
        slots[5] = extended
    return slots


class PacketSampler:
    def __init__(self, metadata, answer_groups, *, seed, split):
        """answer_groups[p] contains the distinct edits within each nonempty mechanism."""
        self.seed, self.split = seed, split
        self.streams = random_streams(seed, split)
        self.visits = 0
        family_groups = defaultdict(lambda: defaultdict(list))
        mechanisms, outcomes = [], []
        for index, (info, choices) in enumerate(zip(metadata, answer_groups, strict=True)):
            family_groups[info["family"]][info["start"]].append(index)
            mechanisms.append(list(range(len(outcomes), len(outcomes) + len(choices))))
            outcomes.extend(choices)
        self.mechanism_table = _flatten(mechanisms)
        self.answer_table = _flatten(outcomes)
        self.families = list(family_groups)
        starts, slots = [], []
        for group in family_groups.values():
            offset = len(slots) // DRAWS
            starts.append(list(range(offset, offset + len(group))))
            for possible in group.values():
                slots.extend(_slots(metadata, possible))
        self.start_table = _flatten(starts)
        self.packet_table = _flatten(slots)
        self.metadata = metadata

    def state_dict(self):
        return {"visits": self.visits, "streams": {k: v.bit_generator.state for k, v in self.streams.items()}}

    def load_state_dict(self, state):
        self.visits = state["visits"]
        for key, rng in self.streams.items():
            rng.bit_generator.state = state["streams"][key]

    def draw(self, order, slots):
        # Development and fixed TRAIN diagnostics are identical across reviews and fits.
        streams = self.streams if self.split == 0 else random_streams(0, self.split)
        start, starts = _sample(self.start_table, order, streams["packet"])
        slot = (DRAWS * start[:, None] + np.arange(DRAWS)).ravel()
        packet, packets = _sample(self.packet_table, slot, streams["packet"])
        mechanism, mechanisms = _sample(self.mechanism_table, packet, streams["mechanism"])
        answer, answers = _sample(self.answer_table, mechanism, streams["outcome"])
        shape = (len(packet), slots)
        permutation = np.broadcast_to(np.arange(slots), shape).copy()
        permutation[:, :-1] = np.argsort(streams["permutation"].random((len(packet), slots - 1)), axis=1)
        noise = streams["noise"].standard_normal((*shape, 3), dtype=np.float32)
        time = streams["time"].random(len(packet), dtype=np.float32).clip(1e-7, 1 - 1e-7)
        if self.split == 0:
            self.visits += len(order)
        return dict(packet=packet, answer=answer, permutation=permutation, time=time, noise=noise,
                    probability=1. / (np.repeat(starts, DRAWS) * packets * mechanisms * answers))

    def save(self, path, selection):
        data = {"families": self.families, "selection": selection}
        for label in ("start", "packet", "mechanism", "answer"):
            data[label + "_offsets"], data[label + "_values"] = getattr(self, label + "_table")
        np.savez(path, **data)

    @classmethod
    def load(cls, path, seed, split):
        """Reconstitute the same probability tables without expanding Python answer lists."""
        result = cls.__new__(cls)
        result.seed, result.split, result.visits = seed, split, 0
        result.streams = random_streams(seed, split)
        with np.load(path, allow_pickle=False) as data:
            result.families = data["families"].tolist()
            selection = data["selection"]
            for label in ("start", "packet", "mechanism", "answer"):
                setattr(result, label + "_table", (data[label + "_offsets"], data[label + "_values"]))
        return result, selection
