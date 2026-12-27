"""Replay the scheduled original, supplemental and protected comparisons per epoch."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .field_conditional_replay import (
    EXPOSURE_FLAGS,
    REPLAY_EXPOSURE,
    REPLAY_SLOTS,
    ConditionalReplaySampler,
    exposure_rows,
    replay_values,
)
from .field_feasibility import FeasibilityEvaluation
from .field_physical_progress import ProgressEvaluation
from .field_replay import REPLAY_DRAWS
from .field_scale import ScaleReplayEvaluation, replay_scale_loss

REPEATED_ANCHOR_REPLAY = "Repeated_Anchor_Replay"
MULTI_REQUEST_REPLAY = "Multi_Request_Replay"
POOLED_MULTI_REQUEST_REPLAY = "Pooled_Multi_Request_Replay"
REPLAY_ALLOCATIONS = (REPEATED_ANCHOR_REPLAY, MULTI_REQUEST_REPLAY, POOLED_MULTI_REQUEST_REPLAY)
REPLAY_STRATA = ("original", "supplemental", "hard")
REPLAY_STATISTICS = tuple(
    f"replay_{name}_{metric}"
    for name in (*REPLAY_STRATA, "hard_exact", "hard_partial")
    for metric in ("scheduled", "drawn", "mass")
) + ("replay_supplemental_fallback", "replay_supplemental_direct_patterns")


@dataclass(frozen=True)
class SupplementalReplay:
    repeated: object
    by_category: tuple[tuple, ...] = ()

    @classmethod
    def with_patterns(cls, repeated, options):
        """Cycle available categories, then questions within each category, in a fixed order."""
        grouped = defaultdict(list)
        for sign_pair, direct_pair in options:
            grouped[sign_pair.category].append((sign_pair, direct_pair))
        return cls(repeated, tuple(tuple(grouped[key]) for key in sorted(grouped)))

    def question(self, visit, *, repeat):
        if repeat or not self.by_category:
            return self.repeated
        # Three times and two types of pair per pattern block. Alternation visits
        # each time once per type while keeping the repeated control's time fixed
        # at the same slot address. Without a direct pair all six use the sign pair.
        cycle, within = divmod(visit, 6)
        cycles, group = divmod(cycle, len(self.by_category))
        choices = self.by_category[group]
        sign_pair, direct_pair = choices[cycles % len(choices)]
        return direct_pair if within % 2 and direct_pair is not None else sign_pair


@dataclass(frozen=True)
class ReplayEvaluation:
    losses: tuple[torch.Tensor, torch.Tensor]
    scheduled: int
    exposure: np.ndarray
    statistics: dict
    feasibility: FeasibilityEvaluation | None = None
    scale: ScaleReplayEvaluation | None = None
    progress: ProgressEvaluation | None = None
    choice: tuple | None = None


class StratifiedReplay:
    def __init__(self, original, supplemental, hard, packet, *, allocation, batches, seed,
                 device, response=False, receiver_value_dim=None, monitor=False, feasibility=None,
                 scale_classes=(), scale_labels=None, progress=None):
        if allocation not in REPLAY_ALLOCATIONS or batches < 1:
            raise ValueError("Expected a declared replay allocation and one or more optimizer applications")
        self.strata = tuple(map(tuple, (original, supplemental, hard)))
        self.counts = tuple(map(len, self.strata))
        self.size = sum(self.counts)
        self.batches = batches
        self.packet = packet
        self.device = device
        self.response = response
        self.receiver_value_dim = receiver_value_dim
        self.allocation = allocation
        self.monitor = monitor
        self.feasibility = feasibility
        self.progress = progress
        if feasibility is not None and progress is not None:
            raise ValueError('Use either geometry feasibility or physical progress on the extra rollouts')
        self.scale_classes = tuple(scale_classes)
        self.scale_labels = scale_labels
        if bool(self.scale_classes) != (scale_labels is not None):
            raise ValueError("Declare both the scale classes and the native action labels")
        self.sampler = ConditionalReplaySampler(seed, match_slot_time=True)
        if not self.size:
            raise ValueError("Expected scheduled slots for replay")
        shares = (1., 0., 0.) if monitor else (.4, .2, .4)
        self.shares = (tuple(n / self.size for n in self.counts)
                       if not monitor and allocation == POOLED_MULTI_REQUEST_REPLAY else shares)

    @property
    def definition(self):
        available = Counter()
        for entry in self.strata[1]:
            if entry is None:
                continue
            for category in entry.by_category:
                available[category[0][0].category] += len(category)
        definition = {
            "allocation": self.allocation,
            "slots": dict(zip(REPLAY_STRATA, self.counts, strict=True)),
            "shares": dict(zip(REPLAY_STRATA, self.shares, strict=True)),
            "batch_applications": self.batches,
            "supplemental_availability": dict(sorted(available.items())),
            "draws_per_request": REPLAY_DRAWS,
            "draw_address": "source ordinal, canonical anchor, slot, fidelity, slot visit, member, draw, purpose",
            "replay_seed": self.sampler.seed,
            "exposure": {
                "dtype": REPLAY_EXPOSURE.descr, "slots": REPLAY_SLOTS, "flags_low_to_high": EXPOSURE_FLAGS,
                "edits": "fidelity-specific answer indices in the saved source action bank",
            },
        }
        if self.feasibility is not None:
            definition["feasibility"] = self.feasibility.definition
        if self.progress is not None:
            definition['physical_progress'] = self.progress.definition
        if self.scale_labels is not None:
            definition["scale_classes"] = list(self.scale_classes)
        return definition

    def state_dict(self):
        return self.sampler.state_dict()

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state)

    def resolve(self, question):
        return question

    def calculate(self, model, index, epoch, *, monitor):
        if not 0 <= index < self.batches or monitor != self.monitor:
            raise ValueError("Replay batch position or partition differs from the declared schedule")

        active, factors, scheduled = [], [], 0
        stats = dict.fromkeys(REPLAY_STATISTICS, 0.)
        for stratum, entries, share in zip(REPLAY_STRATA, self.strata, self.shares, strict=True):
            count = len(entries)
            group = entries[index * count // self.batches:(index + 1) * count // self.batches]
            stats[f"replay_{stratum}_scheduled"] += len(group)
            scheduled += len(group)
            for item in group:
                if item is None:
                    continue
                if stratum == "supplemental":
                    visit = self.sampler.slot_visit(item.repeated, monitor=monitor)
                    item = item.question(visit, repeat=self.allocation == REPEATED_ANCHOR_REPLAY)
                    stats["replay_supplemental_fallback"] += item.fallback
                    stats["replay_supplemental_direct_patterns"] += item.direct_patterns
                item = self.resolve(item)
                active.append(item)
                factors.append(self.batches * share / count)
                stats[f"replay_{stratum}_drawn"] += 1
                stats[f"replay_{stratum}_mass"] += item.pair.weight
                if stratum == "hard":
                    family = "hard_partial" if item.pair.progress else "hard_exact"
                    stats[f"replay_{family}_scheduled"] += 1
                    stats[f"replay_{family}_drawn"] += 1
                    stats[f"replay_{family}_mass"] += item.pair.weight

        if not active:
            zero = next(model.parameters()).sum() * 0.
            return ReplayEvaluation((zero, zero), scheduled, np.empty(0, dtype=REPLAY_EXPOSURE), stats)
        sample = self.sampler.draw(active, self.packet, device=self.device, monitor=monitor,
                                   response=self.response, receiver_value_dim=self.receiver_value_dim,
                                   scale_labels=self.scale_labels)
        selected = []
        rollout = self.feasibility or self.progress
        if rollout is not None:
            slots = rollout.selection(epoch, monitor=monitor)
            selected = [i for i, question in enumerate(active) if question.slot_key in slots]
        scaled = self.scale_labels is not None
        choice = nearest = None
        choosing = hasattr(self, 'prepare_choice')
        context = model.encode(sample.batch.conditions) if selected or scaled or choosing else None
        if choosing:
            context, nearest, terms, counts = self.prepare_choice(model, sample, context)
        values = replay_values(model, sample, context=context, return_work=scaled, nearest=nearest)
        flow, velocity = values[:2]
        weights = flow.new_tensor(factors) * sample.batch.weight
        if choosing:
            choice = tuple((weights * term).sum() for term in terms), counts
        exposure = np.empty(0, dtype=REPLAY_EXPOSURE) if monitor else exposure_rows(sample, epoch)
        endpoint = (self.feasibility.evaluate(model, context, sample, selected, sampler=self.sampler, monitor=monitor)
                    if selected and self.feasibility is not None else None)
        progress = (self.progress.evaluate(model, context, sample, selected, sampler=self.sampler, monitor=monitor,
                                           epoch=epoch) if selected and self.progress is not None else None)
        scale = replay_scale_loss(model, context, sample.batch, weights, values[2]) if scaled else None
        return ReplayEvaluation(((weights * flow).sum(), (weights * velocity).sum()), scheduled, exposure, stats,
                                endpoint, scale, progress, choice)
