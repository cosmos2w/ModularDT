"""Sample labeled finite effects from the retained Thermal FIT observations."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest
from typing import NamedTuple

import numpy as np
import torch

from honf_inverse_core.assembly.field_effect_batch import EffectSites, stack_effect_sites

from .field_bank_diagnostics import eligible_child
from .inventory_geometry import separation
from .spatial_conditions import AREA, XY


@dataclass(frozen=True, slots=True)
class EffectActionExposure:
    index: int
    identity: str
    hold: bool
    distance_by_type: dict


@dataclass(frozen=True, slots=True)
class EffectExposure:
    source: int
    source_id: str
    fidelity: str
    law: str
    sites: tuple
    actions: tuple[EffectActionExposure, ...]


class EffectSupervisionBatch(NamedTuple):
    sites: EffectSites
    actions: torch.Tensor
    changes: torch.Tensor
    valid: torch.Tensor
    weights: torch.Tensor
    action_valid: torch.Tensor
    exposure: tuple[EffectExposure, ...]


def _quadrature(observation, count, rng, restricted=None):
    measure = observation.measure
    support = (measure > 0.) & observation.valid.any(1)
    if restricted is not None:
        nominated = np.zeros_like(support)
        nominated[np.asarray(restricted, dtype=int)] = True
        support &= nominated
    sites = np.flatnonzero(support)
    if len(sites) <= count:
        return sites, measure[sites]
    # Draw systematically in cumulative physical measure. Each draw represents
    # an equal mass, including when several draws land on one large cell.
    candidates = rng.permutation(sites)
    cumulative = np.cumsum(measure[candidates])
    step = cumulative[-1] / count
    draws = np.searchsorted(cumulative, step * (rng.random() + np.arange(count)), side="right")
    selected, multiples = np.unique(candidates[draws], return_counts=True)
    return selected, step * multiples


class ThermalEffectSupervision:
    """Select chart-compatible measured or weak effects once in each source visit."""

    def __init__(self, orders, binding, *, seed=0):
        self.orders = orders
        self.binding = binding
        self.seed = int(seed)
        self._rotation = lru_cache(maxsize=None)(self._rotation)

    def _rotation(self, source, fidelity, law):
        record = self.orders.sources[source]
        origin = np.asarray(record["members"])
        join, layouts = self.orders.view(source, fidelity)
        eligible = [(i, alternative.identity, separation(origin, layout))
                    for i, (alternative, layout) in enumerate(zip(join.alternatives, layouts, strict=True))
                    if not alternative.hold and eligible_child(record, layout, law)]
        eligible.sort(key=lambda item: (item[2]["spatial"], item[2]["power_sq"], item[1]))
        return tuple(i for i, _, _ in eligible)

    def _action_indices(self, source, fidelity, law, epoch, eligible_indices, excluded):
        keep = self.orders.effect_mask(source, fidelity, excluded_identities=excluded)
        if eligible_indices is not None:
            eligible = tuple(eligible_indices.get(source, ()))
            if len(set(eligible)) != len(eligible) or any(index < 0 or index >= len(keep) for index in eligible):
                raise ValueError("Offered effects must have distinct original bank indices")
            if any(not keep[index] for index in eligible):
                raise ValueError("A withheld physical action cannot enter the offered-effect batch")
            return eligible

        count = 2 if fidelity == "measured" else 4
        ordered = np.asarray([index for index in self._rotation(source, fidelity, law) if keep[index]], int)
        if len(ordered) <= count:
            return tuple(ordered)
        # Interleave achieved-distance bands and rotate through physical actions
        # without replacement within a visit.
        bands = np.array_split(ordered, count)
        cycle = tuple(i for group in zip_longest(*bands) for i in group if i is not None)
        start = ((epoch - 1) * count) % len(cycle)
        return (cycle + cycle)[start:start + count]

    @staticmethod
    def _check_alignment(label, parent):
        # Legacy physical and frozen joins use different description strings for
        # the same Thermal frame. Check the actual native grid before indexing.
        if (label.values.shape != parent.values.shape or label.site_ids != parent.site_ids
                or not np.array_equal(label.positions, XY) or not np.array_equal(parent.positions, XY)
                or not np.all(label.measure == AREA) or not np.all(parent.measure == AREA)
                or np.asarray(label.scenario).item() != np.asarray(parent.scenario).item()):
            raise ValueError("Thermal effect labels must match ordered native sites and prescribed flow")

    def batch(self, sources, epoch, *, fidelity, device="cpu", owners=None, site_count=128,
              requested_sites=None, eligible_indices=None, excluded_identities=(), receiver_value_dim=None):
        """Use default fixed fidelity counts or every explicit offered index.

        A source can be an original ordinal or a pair of ordinal and permission
        law. The requested-site override is an independent diagnostic sample.
        """
        sources = tuple((int(source), "bounded") if np.isscalar(source) else tuple(source) for source in sources)
        if not sources or fidelity not in ("measured", "weak") or site_count < 1 or epoch < 1:
            raise ValueError("Expected Thermal FIT sources, a fidelity, a positive epoch and site count")
        scenes, selected, sampled_weights, effects, exposures = [], [], [], [], []
        for source, law in sources:
            law = "fixed" if law == "conserved" else law
            prepared = self.binding(source, law).prepared
            observation = self.orders.view(source, fidelity)[0].observation
            self._check_alignment(observation, prepared.observation)
            subset = None if requested_sites is None else tuple(requested_sites.get(source, ()))
            if subset is not None and any(i < 0 or i >= len(observation.values) for i in subset):
                raise ValueError("Requested effect diagnostics must reference native site indices")
            rng = np.random.default_rng([self.seed, source, epoch, int(fidelity == "weak"), int(subset is not None)])
            sites, weight = _quadrature(observation, site_count, rng, subset)
            indices = self._action_indices(source, fidelity, law, epoch, eligible_indices, excluded_identities)
            answers = tuple(self.orders.effect(source, fidelity, int(i), excluded_identities=excluded_identities)
                            for i in indices)
            for answer in answers:
                action = answer.action.ravel()
                if (law not in answer.permissions
                        or not np.allclose(prepared.projector @ action, action, rtol=0., atol=2.e-6)):
                    raise ValueError("A retained action exceeds its declared Thermal chart")
            scenes.append(prepared)
            selected.append(sites)
            sampled_weights.append(weight)
            effects.append(answers)
            exposures.append(EffectExposure(
                source, self.orders.sources[source]["source_id"], fidelity, law,
                tuple(observation.site_ids[i] for i in sites),
                tuple(EffectActionExposure(answer.index, answer.identity, answer.hold, answer.distance_by_type)
                      for answer in answers),
            ))

        sites = stack_effect_sites(scenes, selected, device, owners=owners, receiver_value_dim=receiver_value_dim)
        parents, capacity, axes = sites.free.shape
        _, queries, fields = sites.standard.shape
        offered = max(1, max(map(len, effects)))
        actions = np.zeros((parents, offered, capacity, axes), "f")
        changes = np.zeros((parents, offered, queries, fields), "f")
        valid = np.zeros(changes.shape, bool)
        weights = np.zeros((parents, queries), "f")
        action_valid = np.zeros((parents, offered), bool)
        visits = zip(effects, selected, sampled_weights, scenes, strict=True)
        for i, (answers, indices, weight, scene) in enumerate(visits):
            weights[i, :len(indices)] = weight
            for j, answer in enumerate(answers):
                actions[i, j, :len(answer.action)] = answer.action
                changes[i, j, :len(indices)] = answer.delta[indices] / scene.field_scale
                valid[i, j, :len(indices)] = answer.valid[indices] & scene.observation.valid[indices]
                action_valid[i, j] = True
        records = (actions, changes, valid, weights, action_valid)
        return EffectSupervisionBatch(sites, *(torch.as_tensor(value, device=device) for value in records),
                                      tuple(exposures))
