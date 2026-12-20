"""Prepare matched Thermal source visits and private, affine edit targets for Round 9."""

from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.inventory_paths import projectors

from .inventory_encoding import CAPACITY, CENTER, RANGE, SLOTS, SourceSnapshot, encode_answer, source_arrays
from .inventory_geometry import separation
from .inventory_service import _plain
from .spatial_bank import load_bank
from .spatial_encoding import pack_condition, prepare_source, spatial_model, stack_conditioning
from .spatial_reader import SpatialCapture
from .spatial_visits import SpatialSampler

DRAWS_PER_SOURCE = 8
STRATA = ("simple", "contrast", "joint_guard", "repeated", "reconditioning")
STRATUM_INDEX = {name: index for index, name in enumerate(STRATA)}
MONITORS = {"training_diagnostic": "familiar", "monitoring": "withheld"}


def _streams(seed, split):
    children = np.random.SeedSequence([20261220, seed, split]).spawn(3)
    return dict(zip(("permutation", "flow_noise", "flow_time"),
                    (np.random.default_rng(item) for item in children), strict=True))


def _random_inputs(streams, count):
    # Permute the complete incumbent table, including padding, leaving the birth slot last.
    permutation = np.broadcast_to(np.arange(SLOTS), (count, SLOTS)).copy()
    permutation[:, :CAPACITY] = streams["permutation"].random((count, CAPACITY)).argsort(axis=1)
    noise = streams["flow_noise"].standard_normal((count, SLOTS, 3), dtype=np.float32)
    time = streams["flow_time"].random(count, dtype=np.float32).clip(1e-7, 1 - 1e-7)
    return permutation, noise, time


class SpatialTraining:
    """Read only forward TRAIN observations and encode each recorded edit once."""

    draws_per_family = DRAWS_PER_SOURCE
    strata = STRATA

    def __init__(self, bank, capture, configuration, seed, *, packet_cache_bytes=12 << 30):
        self.bank = load_bank(Path(bank))
        self.capture_path = Path(capture)
        self.configuration, self.seed = configuration, seed
        captures = SpatialCapture(self.capture_path)
        source_by_id = {item["source_id"]: i for i, item in enumerate(self.bank.sources)}
        keys = {source["capture_id"] for source in self.bank.sources}
        self.observations = {key: captures[key] for key in sorted(keys, key=captures.locations.__getitem__)}
        if any(s["reynolds"] != captures.rows[s["capture_id"]]["reynolds"] for s in self.bank.sources):
            raise ValueError("A frozen observation uses a different Reynolds number from its training source")
        self.snapshots = tuple(SourceSnapshot(s, self.observations[s["capture_id"]]) for s in self.bank.sources)
        self.sampler = SpatialSampler(self.bank, seed, observations=self.observations)
        self.streams = _streams(seed, 0)
        self._prepared = {}
        self._packet_cache = OrderedDict()
        self._packet_cache_limit = 2 * packet_cache_bytes // 3
        self._row_cache_limit = (packet_cache_bytes - self._packet_cache_limit) // len(self.bank.sources)
        self._packet_cache_bytes = 0

        source_indices = np.array([source_by_id[edit["source_id"]] for edit in self.bank.edits])
        encoded = [encode_answer(self.bank.sources[i], edit) for i, edit in zip(source_indices, self.bank.edits, strict=True)]
        self.events = {name: np.stack([item[name] for item in encoded]) for name in encoded[0]}
        active = self.events["active"]
        displacement = self.events.pop("displacement")
        reference = self.events.pop("reference")
        scales = np.sqrt(np.square(displacement).sum(0) / active.sum(0).clip(min=1))
        scales[:-1] = np.sqrt(np.square(displacement[:, :-1]).sum((0, 1))
                              / active[:, :-1].sum((0, 1)).clip(min=1))
        scales = np.maximum(scales, RANGE * .01)
        self.normalization = {"field_mean": np.asarray(self.bank.field_mean).tolist(),
                              "field_std": np.asarray(self.bank.field_std).tolist(),
                              "coordinate_scales": scales.tolist()}
        fixed = np.array([source["power_mode"] == "fixed" for source in self.bank.sources])
        present = np.arange(SLOTS)[None] < np.array([len(s["members"]) for s in self.bank.sources])[:, None]
        survivors = self.events["final"] & present[source_indices]
        projector, _ = projectors(active, survivors, fixed[source_indices], scales)
        self.projector = projector.astype(np.float32)
        self.reference = ((reference - CENTER) / RANGE).astype(np.float32)
        self.target = (displacement / scales).astype(np.float32)

        self.monitor_visits = {split: tuple(self.sampler.monitor(name)) for split, name in MONITORS.items()}
        self.monitor_sources = np.asarray(self.bank.monitor_indices)
        for name, visits in self.monitor_visits.items():
            actual = [visit.source_index for visit in visits]
            if actual != np.repeat(self.monitor_sources, DRAWS_PER_SOURCE).tolist():
                raise ValueError(f"The {name} monitor must visit every declared source with eight fixed draws")
        self.provider = {
            "observation_capture": str(self.capture_path),
            "frozen_teacher": captures.teacher,
            "source_order": [source["source_id"] for source in self.bank.sources],
            "monitor_sources": [self.bank.sources[i]["source_id"] for i in self.monitor_sources],
            "monitors": MONITORS,
            "draws_per_source": DRAWS_PER_SOURCE,
            "normalization": "Final Forward TRAIN source observations and real archived edits",
            "sampler": "One pass over the source membership, with fixed per-family strata and positive compatible-answer probability",
        }
        self.archive = defaultdict(list)
        for i, edit in zip(source_indices, self.bank.edits, strict=True):
            self.archive[i].append(edit)

    def state_dict(self):
        return {"visits": self.sampler.state_dict(),
                "streams": {name: stream.bit_generator.state for name, stream in self.streams.items()}}

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state["visits"])
        for name, stream in self.streams.items():
            stream.bit_generator.state = state["streams"][name]

    def size(self, split):
        return len(self.bank.sources) if split == "training" else len(self.monitor_sources)

    def draw_epoch(self, split, order):
        if split == "training":
            visits = tuple(self.sampler.draw(order))
            streams = self.streams
        else:
            fixed = self.monitor_visits[split]
            visits = tuple(fixed[i * DRAWS_PER_SOURCE + slot] for i in order for slot in range(DRAWS_PER_SOURCE))
            streams = _streams(0, 1 + tuple(MONITORS).index(split))
        if len(visits) != len(order) * DRAWS_PER_SOURCE:
            raise ValueError(f"Unequal compatible-answer exposure in {split}")
        return visits, _random_inputs(streams, len(visits))

    def _condition(self, visit):
        i = visit.source_index
        key = (i, visit.group_index, visit.hint_bias)
        condition, override = visit.condition, visit.source_override
        cached = self._packet_cache.get(key)
        if cached is not None and cached[0] == condition and cached[1] == override:
            self._packet_cache.move_to_end(key)
            return cached[2]
        if i not in self._prepared:
            self._prepared[i] = prepare_source(self.snapshots[i], self.normalization, self.configuration,
                                               cache_bytes=self._row_cache_limit)
        arrays = pack_condition(self._prepared[i], condition)
        if override is not None:
            arrays.update(source_arrays(override))
        size = sum(value.nbytes for value in arrays.values() if isinstance(value, np.ndarray))
        if size <= self._packet_cache_limit:
            previous = self._packet_cache.pop(key, None)
            if previous is not None:
                self._packet_cache_bytes -= previous[3]
            while self._packet_cache_bytes + size > self._packet_cache_limit:
                _, discarded = self._packet_cache.popitem(last=False)
                self._packet_cache_bytes -= discarded[3]
            self._packet_cache[key] = (condition, override, arrays, size)
            self._packet_cache_bytes += size
        return arrays

    def model(self):
        example = self._condition(self.monitor_visits["training_diagnostic"][0])
        return spatial_model(example, self.configuration, width=96, heads=4)

    def batch(self, visits, random_inputs, left, right, device):
        """Use the same new-to-old permutation for routes, masks, targets and noise."""
        batch = visits[left:right]
        permutation, noise, time = (array[left:right] for array in random_inputs)
        edit = np.array([visit.edit_index for visit in batch], dtype=np.int64)
        rows = np.arange(len(batch))
        pair = rows[:, None], permutation
        chosen = {name: array[edit] for name, array in self.events.items()}
        chosen["survivors"] = (permutation == chosen["survivors"][:, None]).argmax(1)
        chosen["final"] = chosen["final"][pair]
        chosen["active"] = chosen["active"][pair]
        chosen["power_activity"] = chosen["active"][:, :-1, 2].astype(np.int64) @ (1 << np.arange(CAPACITY))
        projector = self.projector[edit[:, None, None, None], np.arange(3)[None, :, None, None],
                                   permutation[:, None, :, None], permutation[:, None, None, :]]
        source = stack_conditioning([self._condition(visit) for visit in batch], permutations=permutation, device=device)
        arrays = dict(projector=projector, reference=self.reference[edit][pair], target=self.target[edit][pair],
                      noise=noise[pair], time=time)
        tensors = {name: torch.as_tensor(value, device=device) for name, value in arrays.items()}
        event = {name: torch.as_tensor(value, device=device) for name, value in chosen.items()}
        strata = torch.as_tensor([STRATUM_INDEX[visit.realized_stratum or visit.stratum] for visit in batch], device=device)
        return {"source": source, "event": event, **tensors}, strata

    def monitor_diagnostics(self, model, epoch):
        from .spatial_service import SpatialGenerator

        generator = SpatialGenerator(model, self.normalization, self.configuration, self.seed, epoch)
        records = []
        for partition, visits in self.monitor_visits.items():
            for ordinal in range(len(self.monitor_sources)):
                questions = visits[ordinal * DRAWS_PER_SOURCE:(ordinal + 1) * DRAWS_PER_SOURCE]
                # One fixed joint question (or a documented fallback) per source and monitor stream.
                visit = next((item for item in questions if item.stratum == "joint_guard"), questions[0])
                snapshot = self.snapshots[visit.source_index]
                seed = int(np.random.SeedSequence([20261221, visit.source_index, tuple(MONITORS).index(partition)])
                           .generate_state(1)[0])
                output = generator.draw(snapshot, visit.condition, seed=seed, count=2)
                for proposal in output["draws"]:
                    nearest = None
                    if proposal["legal"]:
                        nearest = min(separation(proposal["members"], item["members"])["distance"]
                                      for item in self.archive[visit.source_index])
                    records.append({"partition": MONITORS[partition], "source_id": snapshot.source["source_id"],
                                    "stratum": visit.stratum, "seed": seed, "draw": proposal["index"],
                                    "kind": proposal["kind"], "raw_legal": proposal["raw_legal"], "legal": proposal["legal"],
                                    "physical_id": proposal["physical_id"], "nearest_archive_distance": nearest,
                                    "discrete_log_probability": proposal["log_probability"]})
        summaries = {}
        for name in MONITORS.values():
            panel = [item for item in records if item["partition"] == name]
            legal = [item for item in panel if item["legal"]]
            n = len(panel)
            summaries[name] = {"draws": n, "raw_legal": sum(item["raw_legal"] for item in panel),
                               "legal": len(legal), "mechanisms": dict(Counter(item["kind"] for item in panel)),
                               "repeated_layouts": len(legal) - len({(item["source_id"], item["physical_id"]) for item in legal}),
                               "discrete_entropy_nats": -sum(item["discrete_log_probability"] for item in panel) / n,
                               "mean_nearest_archive_distance": (sum(item["nearest_archive_distance"] for item in legal)
                                                                 / len(legal) if legal else None)}
        exposure = np.asarray(self.sampler.exposure)
        effective = float(exposure.sum() ** 2 / np.square(exposure.astype(float)).sum()) if exposure.any() else None
        mechanisms = Counter()
        for edge, count in zip(self.bank.edits, exposure, strict=True):
            if count:
                mechanisms[edge["mechanism"]] += int(count)
        return {"exposed_generated_draws": records, "exposed_generated_summary": summaries,
                "sampler_audit": _plain(dict(self.sampler.audit)),
                "archive_exposure": {"distinct_edges": int(np.count_nonzero(exposure)), "effective_edges": effective,
                                     "draws_by_mechanism": dict(mechanisms)}}
