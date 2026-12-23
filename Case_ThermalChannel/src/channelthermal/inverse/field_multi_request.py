"""Bind new decision questions and independent effect labels to the saved Thermal FIT bank."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.field_multi_request import relocated_support, signed_similarity, smooth_preference, support_overlap

from .field_bank import FieldBank
from .field_bank_diagnostics import eligible_child
from .field_questions import OUTLET, _supports, thermal_training_allowed
from .inventory_geometry import separation
from .inventory_solver import physical_identity
from .joint_bank_teacher import owner
from .spatial_conditions import DIMENSIONS, FACTOR_MASK
from .spatial_population import policy_source


PROFILE_KEY = 2026122301
EXPANDED_PROFILE_KEY = 2026122307
POLICIES = ("same_support", "relocated")
FROZEN_FIDELITIES = ("measured", "weak")


@dataclass(frozen=True, slots=True)
class ThermalFieldEffect:
    source: int
    fidelity: str
    index: int
    identity: str
    observation: object
    action: np.ndarray
    delta: np.ndarray
    valid: np.ndarray
    hold: bool
    permissions: tuple[str, ...]
    members: np.ndarray
    resource_change: float
    distance_by_type: dict
    permission_identity: tuple
    parent_identity: str
    member_ids: tuple
    child_values: np.ndarray
    field_types: tuple[str, ...] = DIMENSIONS


def physical_parent(source):
    return physical_identity(source["members"], source["reynolds"], unordered=True)


def permission_identity(source, law):
    view = policy_source(source, law)
    return (law, view["power_mode"], tuple(view["power_bounds"]), (len(view["members"]),),
            tuple(map(tuple, view["locked_axes"])), tuple(view["locked_survival"]),
            tuple(view.get("required_public", ())), tuple(tuple(sites) for sites in view.get("socket_sites", ())))


class Round13FieldOrders:
    """A private numerical view of the original observations, opened only on inverse FIT."""

    def __init__(self, bank, r9, normalization_path, *, source_indices=None):
        self.bank_path = Path(bank)
        self.normalization = json.loads(Path(normalization_path).read_text())["normalization"]
        self.field_bank = FieldBank(r9, self.bank_path / "capture", self.bank_path / "coverage", seed=0,
                                    normalization=self.normalization, source_indices=source_indices,
                                    preference_focus="reversal")
        self._configure(cache_size=3)

    @classmethod
    def from_training(cls, training):
        """Share the provider's bank and retain each FIT join for the rotating auxiliary views."""
        instance = cls.__new__(cls)
        instance.bank_path = training.bank_path
        instance.normalization = training.normalization
        instance.field_bank = training.bank
        instance._configure(cache_size=len(training.train_indices))
        return instance

    def _configure(self, cache_size):
        self.authority = self.field_bank.authority
        self.sources = self.field_bank.sources
        self.monitor = self.field_bank.monitor
        self._views = lru_cache(maxsize=cache_size)(self._make_views)

    def _make_views(self, source):
        source_record = self.sources[source]
        measured, measured_layout = self.field_bank._measured_bank(source, source_record)
        frozen, frozen_layout, _ = self.field_bank._weak_bank(source, source_record)
        return (measured, measured_layout), (frozen, frozen_layout)

    def view(self, source, fidelity):
        return self._views(source)[FROZEN_FIDELITIES.index(fidelity)]

    def action_identity(self, source, fidelity, index):
        return self.view(source, fidelity)[0].alternatives[index].identity

    def effect_mask(self, source, fidelity, *, excluded_identities=()):
        join, _ = self.view(source, fidelity)
        if not excluded_identities:
            return np.ones(len(join.alternatives), dtype=bool)
        if physical_parent(self.sources[source]) in excluded_identities:
            return np.zeros(len(join.alternatives), dtype=bool)
        return np.array([alternative.identity not in excluded_identities for alternative in join.alternatives])

    def effect(self, source, fidelity, index, *, excluded_identities=()):
        join, layouts = self.view(source, fidelity)
        if index < 0 or index >= len(layouts):
            raise IndexError("No physical change at this original bank index")
        if not self.effect_mask(source, fidelity, excluded_identities=excluded_identities)[index]:
            raise ValueError("Excluded edit or inverse identity reached an effect input")
        record = self.sources[source]
        origin = np.asarray(record["members"])
        layout = layouts[index]
        scale = self.field_bank.coordinate_scales[:len(origin)]
        alternative = join.alternatives[index]
        valid = join._common[index]
        permissions = tuple(law for law in ("bounded", "fixed") if eligible_child(record, layout, law))
        distances = separation(origin, layout)
        return ThermalFieldEffect(
            source=source, fidelity=fidelity, index=index, identity=alternative.identity,
            observation=join.observation, action=(layout - origin) / scale,
            delta=np.where(valid, join._delta[index], 0.), valid=valid, hold=alternative.hold,
            permissions=permissions, members=layout, resource_change=float((layout[:, 2] - origin[:, 2]).sum()),
            distance_by_type=distances, permission_identity=tuple(permission_identity(record, law) for law in permissions),
            parent_identity=physical_parent(record), member_ids=tuple(record["member_ids"]),
            child_values=np.where(valid, join.fields[index], 0.),
        )

    def effects(self, source, fidelity, *, excluded_identities=()):
        for index in np.flatnonzero(self.effect_mask(source, fidelity, excluded_identities=excluded_identities)):
            yield self.effect(source, fidelity, int(index))

    def withheld_every_fifth(self, sources):
        """Withhold physical child IDs across bank views, including reverse pairs at another parent."""
        withheld = {}
        for source in sorted(sources):
            join, _ = self.view(source, "weak")
            stable = tuple(dict.fromkeys(child.identity for child in join.alternatives if not child.hold))
            withheld[source] = stable[4::5]
        return withheld

    def margin_exclusions(self, held_identities):
        return tuple(dict.fromkeys(owner(source) for source in self.sources if physical_parent(source) in held_identities))


def attempt_pair(observation, requests, source, anchor_id, policy, attempt, *, expanded=False):
    """Construct an input-only same-site or moved-site pair before joining child fields."""
    left, right = requests
    anchor, = left.preferences
    seed = EXPANDED_PROFILE_KEY if expanded else PROFILE_KEY
    policy_index = POLICIES.index(policy)
    rng = np.random.default_rng([seed, source, anchor_id, policy_index, attempt])
    sites = anchor.sites
    if policy == "relocated":
        support_rng = np.random.default_rng([seed, source, anchor_id, policy_index, attempt, 1])
        permitted = FACTOR_MASK[:, anchor.factor].copy()
        permitted[list(OUTLET)] = False
        sites = relocated_support(observation, sites, anchor.factor, support_rng, allowed=permitted)
        if not sites:
            return None, "unavailable_relocated_support", None
        if frozenset(sites) in _supports()[1]:
            return None, "reserved_footprint", None
    profile = smooth_preference(observation, anchor, sites, rng)
    if profile is None:
        return None, "unavailable_profile", None
    pair = replace(left, preferences=(profile,)), replace(right, preferences=(replace(profile, desired=-profile.desired),))
    if not all(map(thermal_training_allowed, pair)):
        return None, "thermal_reserved_operator_or_footprint", None
    overlap = support_overlap(anchor.sites, profile.sites, observation.measure)
    similarity = signed_similarity(anchor, profile, observation.measure)
    return pair, "constructed", {"support_overlap": overlap, "anchor_signed_similarity": similarity}
