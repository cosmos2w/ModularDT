"""Bind the shared sampler to original Thermal FIT sources and recorded weak fields."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.field_encoding import DERIVATIVE, LIMITED
from honf_inverse_core.assembly.field_flow import FieldFlow, field_model_dimensions, stack_field_conditions
from honf_inverse_core.assembly.field_visits import pack_visits, visit_noise

from .field_bank import FieldBank
from .field_bank_capture import PER_SOURCE_LIMIT, child_slots, thermal_authority
from .field_flow import prepare_thermal_field
from .field_reader import load_contrast
from .inventory_encoding import SourceSnapshot
from .spatial_population import policy_source
from .spatial_reader import SpatialCapture

EXPOSURE = np.dtype([
    ("source", "<i4"), ("request", "<i4", (12,)), ("answer", "<i4", (12,)),
    ("probability", "<f8", (12,)), ("weight", "<f8", (12,)), ("fallback", "<i4", (2,)),
    ("paired_requests", "<i4", (2, 2)), ("pair_mass", "<f8", (2,)), ("progress", "?", (2,)),
])


def _exposure(source, visit):
    record = np.zeros((), EXPOSURE)
    record["source"] = source
    record["request"] = record["answer"] = record["paired_requests"] = -1
    slot = [0, 8]
    for item in visit.flows:
        key = int(item.weak)
        j = slot[key]
        record["request"][j] = item.request_index
        record["answer"][j] = item.answer_index
        record["probability"][j] = item.sampling_probability
        record["weight"][j] = item.weight
        slot[key] += 1
    for item in visit.pairs:
        j = int(item.weak)
        record["paired_requests"][j] = item.request_indices
        record["pair_mass"][j] = item.weight
        record["progress"][j] = item.progress
    record["fallback"] = [visit.audit.get(key, 0) for key in ("fallback", "weak_fallback")]
    return record


def _inventory_identity(root, source_count):
    """Require a closed intervention inventory and bind formal recovery to its stored observations."""
    slots = child_slots(root / "coverage")
    expected = {(i, j) for i in range(source_count) for j in range(PER_SOURCE_LIMIT)}
    if len(slots) != len(expected) or {(s["source_index"], s["slot"]) for s in slots} != expected:
        raise ValueError("Missing or repeated intervention slot in the formal training inventory")
    digest = hashlib.sha256()
    for pattern in ("capture/sources_*.npz", "contrasts/*.npz", "coverage/slots_*.jsonl",
                    "coverage/children_*.npz", "coverage/honf_attempts.jsonl"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.relative_to(root).as_posix().encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return dict(slots=len(slots), legal=sum(s["legal"] for s in slots), sha256=digest.hexdigest())


class FieldTraining:
    def __init__(self, *, bank, r9, normalization_path, configuration, seed, run, device, technical,
                 response=None, derivatives=None):
        self.bank_path = Path(bank)
        self.input_paths = dict(r9=r9, normalization_path=normalization_path, response=response, derivatives=derivatives)
        self.seed, self.configuration = seed, configuration
        self.normalization = json.loads(Path(normalization_path).read_text())["normalization"]
        authority = thermal_authority(r9)
        self.sources = authority.sources
        self.monitor = authority.monitor
        self.train_indices = self.monitor if technical else tuple(range(len(self.sources)))
        inventory = None if technical else _inventory_identity(self.bank_path, len(self.sources))
        self.capture = SpatialCapture(self.bank_path / "capture")
        if self.capture.teacher != authority.inventory["frozen_reader"]:
            raise ValueError("Current source and teacher provenance differ")
        self.parents = dict(observer=self.capture.teacher)
        self.guidance = None
        if configuration == DERIVATIVE:
            from .spatial_guidance import SpatialGuidance
            self.guidance = SpatialGuidance(response, device)
            if self.guidance.seed != seed:
                raise ValueError("Mismatched derivative control seed")
            self.parents.update(response=response)
        elif response or derivatives:
            raise ValueError("Only the derivative control has response access")
        self.bank = FieldBank(r9, self.bank_path / "capture", self.bank_path / "coverage",
                              limited=configuration == LIMITED, seed=seed, normalization=self.normalization,
                              source_indices=self.train_indices, workers=8)
        self.provider = dict(source_order=[self.sources[i]["source_id"] for i in self.train_indices],
                             monitor_sources=[self.sources[i]["source_id"] for i in self.monitor],
                             normalization=self.normalization, exposure=EXPOSURE.descr,
                             noise="original source ordinal, seed, epoch with separate measured and weak slots")
        if inventory is not None:
            inventory["observed"] = len(self.bank.children.locations)
            self.provider["inventory"] = inventory
        self.exposures = Path(run) / "metrics/exposures.bin"
        self.records = 0
        self.observations = {}
        for key in sorted((self.sources[i]["capture_id"] for i in self.train_indices), key=self.capture.locations.__getitem__):
            obs = self.capture[key]
            self.observations[key] = obs, load_contrast(self.bank_path, key, obs)
        self.owners = max(len(s["members"]) for s in self.sources)
        self._noise = lru_cache(maxsize=2)(self._make_noise)
        self._binding = lru_cache(maxsize=None)(self._prepare)
        self.packet = lru_cache(maxsize=160_000)(self._packet)

    def size(self, split):
        return {"training": len(self.train_indices), "monitoring": len(self.monitor), "training_diagnostic": 0}[split]

    def state_dict(self):
        return dict(records=self.records, sampler=self.bank.state_dict())

    def load_state_dict(self, state):
        self.bank.load_state_dict(state["sampler"])
        self.records = state["records"]
        length = self.records * EXPOSURE.itemsize
        if self.records or self.exposures.exists():
            with self.exposures.open("r+b") as stream:
                if stream.seek(0, 2) < length:
                    raise ValueError("Exposure ledger ends before recovery checkpoint")
                stream.truncate(length)

    def _make_noise(self, epoch):
        return visit_noise(self.seed, epoch, len(self.sources), self.owners, 3)

    def _prepare(self, index, law):
        source = policy_source(self.sources[index], law)
        source = dict(source, allowed_counts=[len(source["members"])])
        obs, gamma = self.observations[source["capture_id"]]
        jacobian = None
        if self.guidance is not None:
            from .field_flow import ThermalFieldDerivatives
            jacobian = ThermalFieldDerivatives(SourceSnapshot(source, obs), self.guidance, self.input_paths["derivatives"])
        return prepare_thermal_field(SourceSnapshot(source, obs), self.normalization, contrast=gamma,
                                     treatment=self.configuration, derivatives=jacobian)

    def _packet(self, index, request_index):
        law = self.bank.power_laws(index)[request_index]
        return self._binding(index, "fixed" if law == "conserved" else law).pack(self.bank.requests(index)[request_index])

    def model(self):
        index = self.monitor[0]
        example = stack_field_conditions([self.packet(index, 0)])
        dims = field_model_dimensions(example)
        return FieldFlow(**dims), dims

    def batch(self, split, indices, *, epoch, device):
        monitor = split != "training"
        ids = self.monitor if monitor else self.train_indices
        visits = [(ids[i], self.bank.visit(ids[i], monitor=monitor)) for i in indices]
        if not monitor:
            self.exposures.parent.mkdir(parents=True, exist_ok=True)
            with self.exposures.open("ab") as stream:
                if stream.tell() != self.records * EXPOSURE.itemsize:
                    raise ValueError("Exposure append position differs from restored sampler")
                np.asarray([_exposure(i, visit) for i, visit in visits], dtype=EXPOSURE).tofile(stream)
            self.records += len(visits)
        return pack_visits(visits, self.packet, *self._noise(0 if monitor else epoch), device=device)
