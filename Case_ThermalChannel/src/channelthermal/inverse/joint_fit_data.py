"""Prepare Thermal FIT-only draws and action charts for the joint proposal trainer."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.joint_network import JointFlow, model_dimensions
from honf_inverse_core.assembly.joint_network_inputs import EDGE_KEYS, stack_joint_conditions
from honf_inverse_core.assembly.joint_objective import AUXILIARY_MEASURED, AUXILIARY_TEACHER, CLEARANCE, SOURCE_MEASURED

from .inventory_encoding import CAPACITY, CENTER, RANGE, SLOTS, SourceSnapshot, encode_answer
from .joint_bank import JointComparison, JointSampler, load_joint_bank
from .joint_chart import chart
from .inventory_geometry import LOWER, MIN_CENTER_DISTANCE, REQUIRED_FLUID_DISTANCE, UPPER
from .spatial_conditions import XY
from .joint_encoding import JointEncoder
from .spatial_guidance import SpatialGuidance
from .spatial_reader import SpatialCapture


POSITIVE_SLOTS = 8
PAIR_SLOT, AUXILIARY_SLOT = 8, 9
MONITOR_SPLITS = {"training_diagnostic": "familiar", "monitoring": "withheld"}
DRAWS_PER_EPOCH_ENTRY = 12
EXPOSURE_DTYPE = np.dtype([
    ("source", "<i4"), ("group", "<i4", (DRAWS_PER_EPOCH_ENTRY,)),
    ("edit", "<i4", (DRAWS_PER_EPOCH_ENTRY,)), ("child_probability", "<f8", (DRAWS_PER_EPOCH_ENTRY,)),
    ("measured_sampling_probabilities", "<f8", (POSITIVE_SLOTS, 3)),
    ("comparison", "<i4", (2,)), ("comparison_probability", "<f8"),
    ("origin", "i1"), ("auxiliary_probability", "<f8"),
])


def _streams(seed, partition):
    numbers = np.random.SeedSequence([20261220, seed, partition, 100]).spawn(3)
    return {name: np.random.default_rng(number) for name, number in zip(("permutation", "noise", "time"), numbers, strict=True)}


def _random_inputs(streams, count):
    permutation = np.broadcast_to(np.arange(SLOTS), (count, AUXILIARY_SLOT + 1, SLOTS)).copy()
    permutation[..., :-1] = np.argsort(streams["permutation"].random(permutation[..., :-1].shape), axis=-1)
    noise = streams["noise"].standard_normal((*permutation.shape, 3), dtype=np.float32)
    time = streams["time"].random(permutation.shape[:2], dtype=np.float32).clip(1e-7, 1 - 1e-7)
    return permutation, noise, time


def _encode(source, edit, scales):
    previous = encode_answer(source, edit)
    final = previous["final"]
    active = np.zeros_like(previous["active"])
    if not previous["hold"]:
        active[:len(source["members"])] = ~np.asarray(source["locked_axes"], bool)
        active[-1] = True
        active &= final[:, None]
    reference, projector = chart(source, final, active, scales)
    destination = previous["reference"] + previous["displacement"]
    target = np.where(active, (destination - reference) / scales, 0.)
    if np.max(abs((projector @ target.ravel()).reshape(target.shape) - target)) > 2e-6:
        raise ValueError(f"Recorded edit {edit.get('edit_id')} leaves the permitted tangent space")
    return dict(event={**{name: previous[name] for name in ("hold", "inventory", "survivors", "final")}, "active": active},
                reference=((reference - CENTER) / RANGE).astype("f"), projector=projector.astype("f"),
                physical_reference=reference, target=target.astype("f"))


def _tensors(answers, permutations):
    order = np.arange(len(answers))[:, None]
    coordinate = (permutations[..., None] * 3 + np.arange(3)).reshape(len(answers), -1)
    event = {name: np.stack([a["event"][name] for a in answers]) for name in answers[0]["event"]}
    event["final"] = event["final"][order, permutations]
    event["active"] = event["active"][order, permutations]
    event["survivors"] = (permutations == event["survivors"][:, None]).argmax(1)
    projector = np.stack([a["projector"] for a in answers])[
        np.arange(len(answers))[:, None, None], coordinate[:, :, None], coordinate[:, None, :]
    ]
    result = {name: np.stack([answer[name] for answer in answers])[order, permutations] for name in ("reference", "target")}
    result["projector"] = projector
    return {key: torch.from_numpy(value) for key, value in result.items()}, {
        key: torch.from_numpy(value) for key, value in event.items()
    }


def _to_device(batch, device):
    return {key: _to_device(value, device) if isinstance(value, dict) else value.to(device, non_blocking=True)
            for key, value in batch.items()}


def _separation(answers, visits, permutations):
    """Use the service chart after box projection and the request's original fluid mask."""
    shape = len(answers)
    reference = np.stack([a["physical_reference"][:, :2] for a in answers])
    protected = [v.condition.required_sites for v in visits]
    width = max(1, max(map(len, protected)))
    # Keep graph shapes stable for common support sizes. Padded sites never bind.
    sites = np.zeros((shape, max(256, width), 2), dtype=np.float32)
    required = np.zeros(sites.shape[:2], bool)
    for i, indices in enumerate(protected):
        sites[i, :len(indices)] = XY[list(indices)]
        required[i, :len(indices)] = True
    return dict(reference=torch.from_numpy(reference[np.arange(shape)[:, None], permutations].astype("f")),
                lower=torch.tensor(LOWER[:2], dtype=torch.float32), upper=torch.tensor(UPPER[:2], dtype=torch.float32),
                spacing=torch.tensor(MIN_CENTER_DISTANCE), clearance=torch.tensor(REQUIRED_FLUID_DISTANCE),
                sites=torch.from_numpy(sites), required=torch.from_numpy(required))


def _padding(packet):
    return dict(packet, **{key: packet[key][:0] for key in EDGE_KEYS})


class JointTraining:
    """Draw matched physical, paired and weak evidence while reusing immutable source inputs."""

    def __init__(self, bank, r9_bank, capture, response, derivatives, configuration, seed, *, run, device,
                 technical_sources=None, packet_cache_bytes=18 << 30, positive_records=72, comparison_pairs=16,
                 cuda_graph=True, prefetch=True):
        self.bank_path = str(Path(bank).resolve())
        self.configuration = configuration
        self.seed = seed
        self.input_paths = {key: str(Path(value).resolve()) for key, value in (
            ("r9_bank", r9_bank), ("capture", capture), ("response", response), ("derivatives", derivatives),
        )}
        self.input_paths["technical_sources"] = technical_sources
        self.bank = load_joint_bank(self.bank_path, self.input_paths["r9_bank"])
        self.sampler = JointSampler(self.bank, seed)
        self.sources, self.edits = self.bank.sources, self.bank.edits
        self.capture = SpatialCapture(self.input_paths["capture"])
        self.guidance = SpatialGuidance(self.input_paths["response"], torch.device("cpu"))
        if self.guidance.seed != seed:
            raise ValueError("The frozen auxiliary response must match the proposal seed")
        self.parents = [dict(kind="frozen_local_response", path=self.input_paths["response"],
                             configuration=self.guidance.name, seed=seed, epoch=1000, weights="raw"),
                        dict(kind="frozen_applied_paths_and_fields", identity=self.capture.teacher)]
        self.mode = "nominal" if "Nominal" in configuration else "guarded" if "Guarded" in configuration else "physical"
        self.runtime = dict(packet_cache_bytes=packet_cache_bytes, positive_records=positive_records,
                            comparison_pairs=comparison_pairs, prefetch=prefetch and device.type == "cuda")
        self.graph = cuda_graph and device.type == "cuda"
        self.per_source_cache = packet_cache_bytes // len(self.sources)
        self.prefetch = self.runtime["prefetch"]
        self.positive_records, self.comparison_pairs = positive_records, comparison_pairs
        edge_density = 760 if configuration.startswith(("Geometry", "Marginal")) else 410
        self.edge_capacity = {"positive": positive_records * edge_density, "order": 2 * comparison_pairs * edge_density}
        self.rows = 5
        self.streams = _streams(seed, 0)
        self.draw_counts = Counter()
        self._exposures = Path(run) / "metrics/exposures.bin"
        self._encoders, self._answers = {}, {}
        by_id = {source["source_id"]: source for source in self.sources}
        r9_fields = self.bank.r9
        legacy = tuple(encode_answer(by_id[edit["source_id"]], edit) for edit in self.edits)
        active = np.stack([entry["active"] for entry in legacy])
        displacement = np.stack([entry["displacement"] for entry in legacy])
        scales = np.sqrt(np.square(displacement).sum(0) / active.sum(0).clip(min=1))
        scales[:-1] = np.sqrt(np.square(displacement[:, :-1]).sum((0, 1)) / active[:, :-1].sum((0, 1)).clip(min=1))
        self.scales = np.maximum(scales, RANGE * .01).astype(np.float32)
        self.normalization = dict(field_mean=np.asarray(r9_fields.field_mean).tolist(),
                                  field_std=np.asarray(r9_fields.field_std).tolist(), coordinate_scales=self.scales.tolist())
        monitor = tuple(map(int, r9_fields.monitor_indices))
        self.training_sources = np.arange(len(self.sources)) if technical_sources is None else np.asarray(monitor[:technical_sources])
        ids = [source["capture_id"] for source in self.sources]
        keys = {ids[i] for i in set(self.training_sources) | set(monitor)}
        self.observations = {key: self.capture[key] for key in sorted(keys, key=self.capture.locations.__getitem__)}
        self.monitors = {split: tuple(self.sampler.monitor(name, source_indices=monitor))
                         for split, name in MONITOR_SPLITS.items()}
        self.provider = dict(inputs=self.input_paths, source_order=[self.sources[i]["source_id"] for i in self.training_sources],
                             monitor_sources=[self.sources[i]["source_id"] for i in monitor], normalization=self.normalization,
                             sampler="Eight measured compatible answers, one aligned measured comparison where available, and one auxiliary slot",
                             exposure=dict(path="metrics/exposures.bin", order="epoch then shuffled source order",
                                           fields=EXPOSURE_DTYPE.descr, missing_integer=-2147483648,
                                           group_and_edit_slots="Eight measured answers, two measured comparison sides, two auxiliary sides",
                                           measured_sampling_probabilities="Question, mechanism and conditional child probability per measured slot",
                                           origin={"measured": AUXILIARY_MEASURED, "teacher": AUXILIARY_TEACHER}))

    def source(self, visit):
        return self.sources[visit.source_index] if visit.source_override is None else visit.source_override

    def snapshot(self, visit):
        source = self.source(visit)
        index = self.sources[visit.source_index]["capture_id"]
        captured = self.observations[index]
        if tuple(source["member_ids"]) != tuple(captured.field.member_ids):
            captured = replace(captured, field=replace(captured.field, member_ids=tuple(source["member_ids"])))
        return SourceSnapshot(source, captured)

    def pack(self, visit, *, ignore_intervals=False):
        index = visit.source_index
        if index not in self._encoders:
            source = self.sources[index]
            snapshot = SourceSnapshot(source, self.observations[source["capture_id"]])
            self._encoders[index] = JointEncoder(snapshot, self.normalization, self.configuration, self.guidance,
                                                 derivative_root=self.input_paths["derivatives"],
                                                 cache_bytes=self.per_source_cache // 3,
                                                 packet_bytes=2 * self.per_source_cache // 3)
        return self._encoders[index].pack(visit.condition, source=visit.source_override, ignore_intervals=ignore_intervals)

    def answer(self, visit):
        source = self.source(visit)
        bounds = (source["power_mode"], tuple(source["power_bounds"]), tuple(source["allowed_counts"]),
                  np.asarray(source["locked_axes"], dtype=bool).tobytes())
        key = visit.source_index, visit.edit_index, bounds
        if key not in self._answers:
            edit = self.edits[visit.edit_index] if visit.edit_override is None else visit.edit_override
            self._answers[key] = _encode(source, edit, self.scales)
        return self._answers[key]

    def state_dict(self):
        return {"sampler": self.sampler.state_dict(), "rng": {name: deepcopy(stream.bit_generator.state)
                                                              for name, stream in self.streams.items()},
                "draw_counts": dict(self.draw_counts)}

    def load_state_dict(self, saved):
        self.sampler.load_state_dict(saved["sampler"])
        self.draw_counts.update(saved["draw_counts"])
        for name, stream in self.streams.items():
            stream.bit_generator.state = saved["rng"][name]

    def size(self, split):
        return len(self.training_sources) if split == "training" else len(self.monitors[split])

    def model(self):
        arrays = self.pack(self.monitors["training_diagnostic"][0].physical[0])
        dimensions = model_dimensions(arrays)
        return JointFlow(**dimensions), dimensions

    def monitor_diagnostics(self, model, epoch):
        from .joint_fit_monitor import diagnostics

        return diagnostics(self, model, epoch)

    def _prepare(self, visits, random_inputs):
        positive, pairs = [], []
        for index, node in enumerate(visits):
            for slot, visit in enumerate(node.physical):
                positive.append((visit, random_inputs[0][index, slot], random_inputs[1][index, slot],
                                 random_inputs[2][index, slot], SOURCE_MEASURED))
            if node.comparison is not None:
                pairs.append((node.comparison, random_inputs[0][index, PAIR_SLOT],
                              random_inputs[1][index, PAIR_SLOT], SOURCE_MEASURED))
            extra = node.auxiliary
            if isinstance(extra, JointComparison):
                pairs.append((extra, random_inputs[0][index, AUXILIARY_SLOT],
                              random_inputs[1][index, AUXILIARY_SLOT], AUXILIARY_TEACHER))
            else:
                origin = AUXILIARY_MEASURED if extra.edit_index >= 0 else AUXILIARY_TEACHER
                positive.append((extra, random_inputs[0][index, AUXILIARY_SLOT], random_inputs[1][index, AUXILIARY_SLOT],
                                 random_inputs[2][index, AUXILIARY_SLOT], origin))
        batches = []
        for start in range(0, len(positive), self.positive_records):
            selected = positive[start:start + self.positive_records]
            items, permutations, noise, time, origins = zip(*selected, strict=True)
            batch, captured = self._assemble(items, permutations, noise, origins, len(visits), "positive", time=time)
            batches.append(("positive", batch, captured))
        for start in range(0, len(pairs), self.comparison_pairs):
            selected = pairs[start:start + self.comparison_pairs]
            items, permutations, noise, origins = zip(*selected, strict=True)
            batch, captured = self._assemble(items, permutations, noise, origins, len(visits), "order")
            batches.append(("order", batch, captured))
        return batches

    def _assemble(self, items, permutations, noise, origins, normalizer, kind, *, time=None):
        paired = kind == "order"
        chart_count = len(items)
        if paired:
            visits = [visit for pair in items for visit in (pair.first, pair.second)]
        else:
            visits = items
        packets = [self.pack(visit) for visit in visits]
        answers = [self.answer(visit) for visit in visits]
        if paired:
            difference, valid = self._paired_targets(answers)
        else:
            valid = np.ones(chart_count, dtype=bool)
        row_count = max(len(packet["groups"]) for packet in packets)
        edge_count = sum(len(packet["edge_index"]) for packet in packets)
        captured = self.graph and row_count <= self.rows and edge_count <= self.edge_capacity[kind]
        if captured:
            full_count = self.comparison_pairs if paired else self.positive_records
            padding = full_count - chart_count
            copies = padding * (2 if paired else 1)
            packets.extend([_padding(packets[0])] * copies)
            answers.extend([answers[0]] * copies)
            permutations = (*permutations, *([permutations[0]] * padding))
            noise = (*noise, *([noise[0]] * padding))
            origins = (*origins, *([0] * padding))
            valid = np.pad(valid, (0, padding))
            if paired:
                difference = np.pad(difference, ((0, padding), (0, 0), (0, 0)))
            else:
                time = (*time, *([time[0]] * padding))
        permutations, noise = np.stack(permutations), np.stack(noise)
        if paired:
            difference = difference[np.arange(len(permutations))[:, None], permutations].copy()
            permutations, noise = np.repeat(permutations, 2, axis=0), np.repeat(noise, 2, axis=0)
        physical, event = _tensors(answers, permutations)
        batch = dict(source=stack_joint_conditions(packets, permutations=permutations,
                                                    rows=self.rows if captured else None,
                                                    edges=self.edge_capacity[kind] if captured else None),
                     scales=torch.from_numpy(self.scales),
                     noise=torch.from_numpy(noise[np.arange(len(noise))[:, None], permutations].copy()),
                     origin=torch.as_tensor(origins, dtype=torch.int64), record_valid=torch.from_numpy(valid),
                     batch_inverse=torch.tensor(1. / normalizer, dtype=torch.float32), **physical)
        if paired:
            batch.update(final=event["final"], active=event["active"], difference=torch.from_numpy(difference))
            del batch["target"]
        else:
            batch.update(event=event, time=torch.as_tensor(time, dtype=torch.float32))
        if self.configuration == CLEARANCE:
            batch["separation"] = _separation(answers, visits, permutations) if paired else {}
            if paired and batch["separation"]["sites"].shape[1] > 256:
                captured = False
        return batch, captured

    @staticmethod
    def _paired_targets(answers):
        differences, ok = [], []
        for left, right in zip(answers[::2], answers[1::2], strict=True):
            same = all(np.array_equal(left["event"][key], right["event"][key]) for key in ("hold", "inventory", "final", "active"))
            same &= np.array_equal(left["projector"], right["projector"])
            same &= np.array_equal(left["reference"], right["reference"])
            delta = left["target"] - right["target"]
            eligible = same and np.square(delta).sum() > 1e-8
            differences.append(delta if eligible else np.zeros_like(delta))
            ok.append(eligible)
        return np.stack(differences), np.asarray(ok)

    def _record(self, visits, order, epoch):
        receipt = np.zeros(len(visits), dtype=EXPOSURE_DTYPE)
        missing = np.iinfo(np.int32).min
        receipt["source"] = order
        for key in ("group", "edit", "comparison"):
            receipt[key].fill(missing)
        receipt["child_probability"].fill(np.nan)
        source_counts = Counter()
        for row, item in zip(receipt, visits, strict=True):
            extra = item.auxiliary
            extra_pair = isinstance(extra, JointComparison)
            weak = extra_pair or extra.edit_index < 0
            row["origin"] = AUXILIARY_TEACHER if weak else AUXILIARY_MEASURED
            row["measured_sampling_probabilities"] = item.probabilities
            row["comparison_probability"] = item.comparison_probability
            row["auxiliary_probability"] = item.auxiliary_probability
            chosen = dict(enumerate(item.physical))
            for side, pair, first_slot in ((0, item.comparison, 8), (1, extra if extra_pair else None, 10)):
                if pair is not None:
                    row["comparison"][side] = pair.index
                    chosen.update({first_slot: pair.first, first_slot + 1: pair.second})
                    source_counts["teacher_order" if side else "measured_order"] += 1
            if not extra_pair:
                chosen[10] = extra
                source_counts["teacher_compatible" if weak else "auxiliary_measured"] += 1
            for slot, visit in chosen.items():
                row["group"][slot], row["edit"][slot] = visit.group_index, visit.edit_index
                row["child_probability"][slot] = visit.child_probability
                self.draw_counts[f"drawn:{visit.realized_stratum or visit.stratum}"] += 1
            self.draw_counts["measured_compatible"] += len(item.physical)
        self.draw_counts.update(source_counts)
        self._exposures.parent.mkdir(parents=True, exist_ok=True)
        offset = (epoch - 1) * receipt.nbytes
        with self._exposures.open("r+b" if self._exposures.exists() else "w+b") as stream:
            if stream.seek(0, 2) < offset:
                raise ValueError("Exposure log is missing a completed epoch")
            stream.seek(offset)
            stream.write(receipt.tobytes())
            stream.truncate()

    def batches(self, split, order, sources_per_batch, *, epoch, device):
        if split == "training":
            source_order = self.training_sources[order]
            visits = self.sampler.draw(source_order, mode=self.mode)
            streams = self.streams
            self._record(visits, source_order, epoch)
        else:
            visits = tuple(self.monitors[split][i] for i in order)
            streams = _streams(0, 1 + tuple(MONITOR_SPLITS).index(split))
        random_inputs = _random_inputs(streams, len(visits))
        bounds = [(start, min(start + sources_per_batch, len(visits))) for start in range(0, len(visits), sources_per_batch)]

        def prepare(bound):
            start, stop = bound
            return self._prepare(visits[start:stop], tuple(value[start:stop] for value in random_inputs))

        if self.prefetch:
            with ThreadPoolExecutor(max_workers=1) as worker:
                first, *pending = bounds
                future = worker.submit(prepare, first)
                for stop in (*pending, None):
                    batches = future.result()
                    if stop is not None:
                        future = worker.submit(prepare, stop)
                    yield [(kind, _to_device(batch, device), ready) for kind, batch, ready in batches]
        else:
            for bound in bounds:
                yield [(kind, _to_device(batch, device), ready) for kind, batch, ready in prepare(bound)]
