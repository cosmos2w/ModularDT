"""Bind the shared sampler to original Thermal FIT sources and recorded weak fields."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.field_encoding import (
    ALIGNED_RESPONSE, DERIVATIVE, GEOMETRIC_RESPONSE, LIMITED, REASSIGNED_RESPONSE,
)
from honf_inverse_core.assembly.field_flow import (
    FieldFlow, ScaleConditionalFieldFlow, field_model_dimensions, stack_field_conditions,
)
from honf_inverse_core.assembly.field_flow_batch import PHYSICAL_RESPONSE
from honf_inverse_core.assembly.field_physical_progress import PROGRESS_WEIGHT
from honf_inverse_core.assembly.field_recipes import (
    CONTROLS, DONOR_CONTROL, GEOMETRIC_PROGRESS_FLOW, PHYSICAL_CONFIGURATIONS, PREDICTED_EFFECT_FLOW,
    REASSIGNED_PROGRESS_FLOW, SHARED_FEATURE_FLOW, SIGNED, field_recipe, GEOMETRY_USEFUL_PAIR_FLOW,
    GROUPED_CONFIGURATIONS, SAME_SUPPORT_GEOMETRIC_RESPONSE, CHOICE_CONFIGURATIONS, GEOMETRY_FIELD_CHOICE_FLOW,
)
from honf_inverse_core.assembly.field_visits import (
    QuestionVisitBridgeSchedule, pack_visits, visit_bridge_draws, visit_noise, visit_scale_uniforms,
)

from .field_bank import FieldBank
from .field_bank_capture import PER_SOURCE_LIMIT, child_slots, thermal_authority
from .field_flow import prepare_thermal_field
from .field_reader import load_contrast, load_projected_values
from .field_scale import CLOSE_LIMIT, THERMAL_SCALE_CLASSES
from .inventory_encoding import SourceSnapshot
from .spatial_population import policy_source
from .spatial_reader import SpatialCapture

EXPOSURE = np.dtype([
    ("source", "<i4"), ("request", "<i4", (12,)), ("answer", "<i4", (12,)),
    ("probability", "<f8", (12,)), ("weight", "<f8", (12,)), ("fallback", "<i4", (2,)),
    ("paired_requests", "<i4", (2, 2)), ("pair_mass", "<f8", (2,)), ("progress", "?", (2,)),
])
FOCUSED_EXPOSURE = np.dtype(EXPOSURE.descr + [
    ("focused_orientation", "i1"), ("witness", "<i4", (2,)),
    ("displaced_request", "<i4"), ("displaced_answer", "<i4"), ("displaced_probability", "<f8"),
    ("displaced_weight", "<f8"), ("displaced_fallback", "?"),
    ("displaced_paired_requests", "<i4", (2,)), ("displaced_pair_mass", "<f8"),
    ("focused_spatial_distance", "<f8"), ("displaced_spatial_distance", "<f8"),
    ("focused_pair_wide_probability", "<f8", (2,)), ("displaced_pair_wide_probability", "<f8", (2,)),
])


def _exposure(source, visit, distances=None):
    record = np.zeros((), EXPOSURE if distances is None else FOCUSED_EXPOSURE)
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
    if distances is not None:
        record["focused_orientation"] = record["witness"] = -1
        record["displaced_request"] = record["displaced_answer"] = record["displaced_paired_requests"] = -1
        if visit.displacement is not None:
            _record_displacement(record, visit, distances)
    return record


def _record_displacement(record, visit, distances):
    displaced = visit.displacement
    single = displaced.single
    record["focused_orientation"] = displaced.orientation
    record["witness"] = displaced.witness
    record["displaced_request"] = single.request_index
    record["displaced_answer"] = single.answer_index
    record["displaced_probability"] = single.sampling_probability
    record["displaced_weight"] = single.weight
    record["displaced_fallback"] = displaced.fallback
    # The preference stratum is the third weak single slot.
    record["focused_spatial_distance"] = distances[record["answer"][10]]
    record["displaced_spatial_distance"] = distances[single.answer_index]

    def wide_probability(pair):
        return pair.probabilities @ (distances[list(pair.answer_indices)] > .10)

    record["focused_pair_wide_probability"] = wide_probability(next(pair for pair in visit.pairs if pair.weak))
    if displaced.pair is not None:
        record["displaced_paired_requests"] = displaced.pair.request_indices
        record["displaced_pair_mass"] = displaced.pair.weight
        record["displaced_pair_wide_probability"] = wide_probability(displaced.pair)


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
                 response=None, derivatives=None, teaching=None, receiver_values=None, bridge_time_schedule=None,
                 preference_replay=None, weak_velocity_weight=None, include_unguarded_preferences=None,
                 include_protected_reversals=None, analytic_replay_path=None,
                 replay_allocation=None, replay_records=None, effect_mode=None, feasibility_weight=None,
                 scale_conditional=None, finite_response_checkpoint=None):
        self.bank_path = Path(bank)
        self.input_paths = dict(r9=r9, normalization_path=normalization_path, response=response, derivatives=derivatives)
        if teaching is not None:
            self.input_paths["teaching"] = teaching
        if configuration == SIGNED and receiver_values is None:
            raise ValueError("Signed receiver fitting requires detached values from the frozen parent")
        if receiver_values is not None:
            if configuration not in (*CONTROLS, SIGNED, *PHYSICAL_CONFIGURATIONS):
                raise ValueError("Only a signed receiver or its matched controls can use projected values")
            self.input_paths["receiver_values"] = str(receiver_values)
        self.projected_values = {}
        self.seed, self.configuration = seed, configuration
        self.recipe = field_recipe(configuration, teaching, bridge_time_schedule=bridge_time_schedule)
        self.physical = configuration in PHYSICAL_CONFIGURATIONS
        if self.physical != (finite_response_checkpoint is not None):
            raise ValueError('Physical field flow requires its matched frozen finite response checkpoint')
        self.condition_response = PHYSICAL_RESPONSE if self.physical else effect_mode is not None
        self.receiver_value_dim = None
        self.progress_weight = None
        if self.physical:
            from honf_inverse_core.assembly.field_replay_allocation import MULTI_REQUEST_REPLAY

            if (effect_mode or feasibility_weight is not None or scale_conditional or replay_allocation != MULTI_REQUEST_REPLAY
                    or receiver_values is None):
                raise ValueError('Physical field flow requires the matched signed, interleaved replay recipe')
            if weak_velocity_weight not in (None, 1.):
                raise ValueError('Physical field flow uses the inherited weak velocity coefficient of one')
            weak_velocity_weight = 1.
            self.progress_weight = (0. if configuration in (SHARED_FEATURE_FLOW, PREDICTED_EFFECT_FLOW)
                                    else PROGRESS_WEIGHT)
            self.input_paths['finite_response_checkpoint'] = str(finite_response_checkpoint)
            bridge_time_schedule = self.recipe.bridge_time_schedule
        self.replay_study = None
        self.effect_mode = effect_mode
        self.feasibility_weight = feasibility_weight
        self.scale_conditional = bool(scale_conditional)
        if self.scale_conditional:
            if replay_allocation is None or effect_mode != "coupled" or self.recipe.neutral:
                raise ValueError("Scale-conditioned editing requires coupled response and allocated oriented replay")
            self.input_paths["scale_conditional"] = True
        if feasibility_weight is not None:
            if not np.isfinite(feasibility_weight) or feasibility_weight < 0:
                raise ValueError("Expected a finite nonnegative feasibility weight")
            if replay_allocation is None or effect_mode != "coupled":
                raise ValueError("Feasibility measurement or training requires coupled response and allocated replay")
            self.input_paths["feasibility_weight"] = float(feasibility_weight)
        if replay_allocation or replay_records or effect_mode:
            if (not replay_records or not replay_allocation or preference_replay != "interleaved"
                    or analytic_replay_path or include_unguarded_preferences or not include_protected_reversals
                    or not self.recipe.velocity or not bridge_time_schedule):
                raise ValueError("Allocated replay requires protected hard slots and per-question interleaved replay")
            self.input_paths.update(replay_allocation=replay_allocation, replay_records=str(replay_records))
            if effect_mode:
                if receiver_values is None:
                    raise ValueError("The response comparison requires the signed parent configuration")
                self.input_paths["effect_mode"] = effect_mode
        if analytic_replay_path:
            self.input_paths["analytic_replay_path"] = True
        if (include_unguarded_preferences or include_protected_reversals) and preference_replay is None:
            raise ValueError("Expanded paired coverage requires replay")
        if include_protected_reversals:
            self.input_paths["include_protected_reversals"] = True
        if include_unguarded_preferences:
            self.input_paths["include_unguarded_preferences"] = True
        if preference_replay is not None:
            self.input_paths["preference_replay"] = preference_replay
        if weak_velocity_weight is not None:
            self.input_paths["weak_velocity_weight"] = weak_velocity_weight
        self._bridge_schedule = None
        if self.recipe.bridge_time_schedule is not None:
            self.input_paths["bridge_time_schedule"] = self.recipe.bridge_time_schedule
            self._bridge_schedule = QuestionVisitBridgeSchedule()
        self.normalization = json.loads(Path(normalization_path).read_text())["normalization"]
        if self.physical:
            from honf_inverse_core.assembly.field_effects import load_finite_response
            from .field_response_data import MIXED

            self.frozen_encoder, self.frozen_decoder, metadata = load_finite_response(finite_response_checkpoint)
            expected_treatment = {GEOMETRY_FIELD_CHOICE_FLOW: SAME_SUPPORT_GEOMETRIC_RESPONSE,
                                  GEOMETRY_USEFUL_PAIR_FLOW: SAME_SUPPORT_GEOMETRIC_RESPONSE,
                                  GEOMETRIC_PROGRESS_FLOW: GEOMETRIC_RESPONSE,
                                  REASSIGNED_PROGRESS_FLOW: REASSIGNED_RESPONSE}.get(configuration, ALIGNED_RESPONSE)
            expected_name = f'{expected_treatment}__{MIXED}'
            if configuration in GROUPED_CONFIGURATIONS:
                if metadata['epoch'] != 600:
                    raise ValueError('Grouped generator fitting requires the terminal epoch-600 response')
                expected_name = ('Geometry_Decision_Contrast_Response' if expected_treatment == SAME_SUPPORT_GEOMETRIC_RESPONSE
                                 else 'Decision_Contrast_Response')
            if (metadata['relation_treatment'] != expected_treatment or metadata['seed'] != seed
                    or not metadata['physical_view'] or metadata['configuration'] != expected_name):
                raise ValueError('The frozen response must match the selected physical relation path and seed')
            for key in ('coordinate_scales', 'field_mean', 'field_std'):
                if not np.array_equal(metadata['normalization'][key], self.normalization[key]):
                    raise ValueError(f'The frozen response uses a different {key} normalization')
            self.finite_metadata = {key: value for key, value in metadata.items() if key != 'normalization'}
            self.receiver_value_dim = metadata['dimensions']['receiver_value_dim']
        authority = thermal_authority(r9)
        self.sources = authority.sources
        self.monitor = authority.monitor
        self.train_indices = self.monitor if technical else tuple(range(len(self.sources)))
        if technical and configuration in GROUPED_CONFIGURATIONS:
            from .field_replay import _order_rows

            # The new teaching roster excludes diagnostic-only owners. Exercise
            # both fidelities on actual training sources during qualification.
            subset = {True: set(), False: set()}
            for row in _order_rows(replay_records):
                owners = subset[row["weak"]]
                if len(owners) < 8:
                    owners.add(row["source"])
                if min(map(len, subset.values())) >= 8:
                    break
            self.train_indices = tuple(sorted(subset[True] | subset[False]))
        inventory = None if technical else _inventory_identity(self.bank_path, len(self.sources))
        self.capture = SpatialCapture(self.bank_path / "capture")
        if self.capture.teacher != authority.inventory["frozen_reader"]:
            raise ValueError("Current source and teacher provenance differ")
        self.parents = dict(observer=self.capture.teacher)
        if self.physical:
            self.parents['finite_response'] = dict(checkpoint=str(finite_response_checkpoint), **self.finite_metadata)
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
                              source_indices=self.train_indices, workers=8, preference_focus=self.recipe.focus,
                              neutral_preference=self.recipe.neutral, include_action_scales=self.scale_conditional)
        self.exposure_dtype = EXPOSURE if self.recipe.focus is None else FOCUSED_EXPOSURE
        self.provider = dict(source_order=[self.sources[i]["source_id"] for i in self.train_indices],
                             monitor_sources=[self.sources[i]["source_id"] for i in self.monitor],
                             normalization=self.normalization, exposure=self.exposure_dtype.descr,
                             noise="original source ordinal, seed, epoch with separate measured and weak slots")
        if self._bridge_schedule is not None:
            self.provider["bridge_time_schedule"] = self.recipe.bridge_time_schedule
        if self.scale_conditional:
            self.provider["edit_scale"] = dict(
                classes=THERMAL_SCALE_CLASSES, close_limit=CLOSE_LIMIT,
                distance="Unordered normalized Thermal spatial distance, or normalized control magnitude for "
                         "sources with every spatial axis locked",
                labels="Existing measured and weak physical actions in their original bank order",
                ordinary_scale_uniforms="Original source ordinal, epoch, seed, fidelity and draw, shared across signs",
            )
        if inventory is not None:
            inventory["observed"] = len(self.bank.children.locations)
            self.provider["inventory"] = inventory
        self.exposures = Path(run) / "metrics/exposures.bin"
        self.records = 0
        self.observations = {}
        for key in sorted((self.sources[i]["capture_id"] for i in set(self.train_indices) | set(self.monitor)),
                          key=self.capture.locations.__getitem__):
            obs = self.capture[key]
            self.observations[key] = obs, load_contrast(self.bank_path, key, obs)
            if receiver_values is not None:
                self.projected_values[key] = load_projected_values(receiver_values, key, obs)
        self.owners = max(len(s["members"]) for s in self.sources)
        self._noise = lru_cache(maxsize=2)(self._make_noise)
        self._bridge_noise = None
        if self.recipe.velocity:
            self._bridge_noise = lru_cache(maxsize=2)(lambda epoch: visit_bridge_draws(self.seed, epoch, len(self.sources)))
        if self.scale_conditional:
            self._scale_uniforms = lru_cache(maxsize=2)(lambda epoch: visit_scale_uniforms(self.seed, epoch, len(self.sources)))
        self._binding = lru_cache(maxsize=None)(self._prepare)
        self.packet = lru_cache(maxsize=160_000)(self._packet)

    def prepare_replay(self, run, device, batch_size):
        from math import ceil

        from honf_inverse_core.assembly.field_replay_fit import ReplayStudy
        from .field_replay import allocation_replay

        supervised = self.effect_mode is not None
        batches = {
            split: allocation_replay(
                self, self.input_paths["replay_records"], allocation=self.input_paths["replay_allocation"],
                batches=ceil(self.size(split) / batch_size), device=device,
                response=self.condition_response, receiver_value_dim=self.receiver_value_dim,
                monitor=split == "monitoring",
            ) for split in ("training", "monitoring")
        }
        supervisor = None
        if supervised:
            from .field_effect_supervision import ThermalEffectSupervision
            from .field_multi_request import Round13FieldOrders

            supervisor = ThermalEffectSupervision(Round13FieldOrders.from_training(self), self._binding, seed=self.seed)
            self.provider["effect_sampling"] = dict(
                seed=self.seed, fidelity_slots={"measured": 2, "weak": 4}, sites=128, diagnostic_epoch=1001,
                selection="Physical identity and distance rotation, systematic quadrature using source, epoch and fidelity",
            )
        self.replay_study = ReplayStudy(batches, run, self.effect_mode, supervisor)
        self.provider["replay"] = {key: replay.definition for key, replay in batches.items()}
        return batches

    def size(self, split):
        return {"training": len(self.train_indices), "monitoring": len(self.monitor), "training_diagnostic": 0}[split]

    def state_dict(self):
        state = dict(records=self.records, sampler=self.bank.state_dict())
        if self._bridge_schedule is not None:
            state["bridge_question_visits"] = self._bridge_schedule.state_dict()
        if self.replay_study is not None:
            state["allocated_replay"] = self.replay_study.state_dict()
        return state

    def load_state_dict(self, state):
        if ("bridge_question_visits" in state) != (self._bridge_schedule is not None):
            raise ValueError("Saved paired velocity bridge time schedule differs")
        if self._bridge_schedule is not None:
            self._bridge_schedule.load_state_dict(state["bridge_question_visits"])
        if self.replay_study is not None:
            self.replay_study.load_state_dict(state["allocated_replay"])
        self.bank.load_state_dict(state["sampler"])
        self.records = state["records"]
        length = self.records * self.exposure_dtype.itemsize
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
        treatment = DONOR_CONTROL if self.configuration == REASSIGNED_PROGRESS_FLOW else self.configuration
        relation = {"relation_seed": self.seed} if treatment == DONOR_CONTROL else {}
        if self.physical:
            relation.update(response_treatment=self.finite_metadata['relation_treatment'], relation_seed=self.seed)
        binding = prepare_thermal_field(SourceSnapshot(source, obs), self.normalization, contrast=gamma,
                                        treatment=treatment, derivatives=jacobian,
                                        projected_values=self.projected_values.get(source["capture_id"]), **relation)
        if self.physical:
            from .field_progress import ThermalFiniteMotion

            return ThermalFiniteMotion(binding)
        return binding

    def _packet(self, index, request_index):
        law = self.bank.power_laws(index)[request_index]
        return self._binding(index, "fixed" if law == "conserved" else law).pack(self.bank.requests(index)[request_index])

    def extra_packet(self, source, request, law):
        """Use the original private sampler's chart for a new public field request."""
        return self._binding(source, "fixed" if law == "conserved" else law).pack(request)

    def model(self):
        index = self.monitor[0]
        example = stack_field_conditions([self.packet(index, 0)], response=self.condition_response,
                                         receiver_value_dim=self.receiver_value_dim)
        if self.physical:
            from honf_inverse_core.assembly.field_physical_flow import PhysicalFieldFlow

            dims = field_model_dimensions(example, response_width=self.finite_metadata['dimensions']['width'])
            dims.update(finite_response=self.finite_metadata, finite_compatibility=self.configuration != SHARED_FEATURE_FLOW)
            from honf_inverse_core.assembly.field_choice_flow import FieldChoiceFlow
            cls = FieldChoiceFlow if self.configuration in CHOICE_CONFIGURATIONS else PhysicalFieldFlow
            model = cls(**dims)
            model.initialize_response(self.frozen_encoder, self.frozen_decoder)
            return model, dims
        dims = field_model_dimensions(example)
        if self.scale_conditional:
            dims["scale_classes"] = list(THERMAL_SCALE_CLASSES)
            model = ScaleConditionalFieldFlow(**dims)
        else:
            model = FieldFlow(**dims)
        if self.effect_mode:
            from honf_inverse_core.assembly.field_effects import FiniteEffectDecoder

            model.private_decoder = FiniteEffectDecoder(model.response.width, dims["axes"])
        return model, dims

    def batch(self, split, indices, *, epoch, device):
        monitor = split != "training"
        ids = self.monitor if monitor else self.train_indices
        visits = [(ids[i], self.bank.visit(ids[i], monitor=monitor)) for i in indices]
        if not monitor:
            self.exposures.parent.mkdir(parents=True, exist_ok=True)
            with self.exposures.open("ab") as stream:
                if stream.tell() != self.records * self.exposure_dtype.itemsize:
                    raise ValueError("Exposure append position differs from restored sampler")
                rows = [_exposure(i, visit, self.bank.weak_spatial_distances(i)) for i, visit in visits]
                np.asarray(rows, dtype=self.exposure_dtype).tofile(stream)
            self.records += len(visits)
        return self._pack(visits, 0 if monitor else epoch, device, training=not monitor)

    def replay_examples(self, split):
        sources = self.train_indices if split == "training" else self.monitor
        expanded = split == "training" and self.input_paths.get("include_unguarded_preferences", False)
        protected = split == "training" and self.input_paths.get("include_protected_reversals", False)
        for source in sources:
            yield from self.bank.preference_examples(source, include_unguarded=expanded)
            if protected:
                yield from self.bank.protected_reversals(source)

    def diagnostic_batch(self, indices, *, visit, device):
        """Evaluate a fixed visit address using the historical bridge times."""
        visits = [(self.monitor[i], self.bank.diagnostic_visit(self.monitor[i], visit)) for i in indices]
        return self._pack(visits, visit + 1, device)

    def _pack(self, visits, epoch, device, *, training=False):
        draws = None if self._bridge_noise is None else self._bridge_noise(epoch)
        if training and self._bridge_schedule is not None:
            draws = self._bridge_schedule.draws(draws, visits)
        scale = {}
        if self.scale_conditional:
            scale.update(scale_labels=self.bank.action_scale_labels, scale_uniforms=self._scale_uniforms(epoch))
        return pack_visits(visits, self.packet, *self._noise(epoch), device=device, bridge_draws=draws,
                           response=self.condition_response, receiver_value_dim=self.receiver_value_dim, **scale)
