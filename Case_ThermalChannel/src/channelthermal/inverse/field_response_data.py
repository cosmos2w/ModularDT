"""Thermal FIT membership, exact action identities and response-only batches."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from honf_inverse_core.assembly.field_bank import FieldAlternative, FieldExampleJoin
from honf_inverse_core.assembly.field_effect_batch import EffectSites, stack_effect_sites
from honf_inverse_core.assembly.field_response_supervision import (
    DECISION_OPERATOR_TYPES, DECISION_SUPPORT_TYPES, OPERATOR_TYPES, interleave_effect_ranges, response_sites,
    rotating_effect_actions,
)

from .field_bank import FieldBank
from .field_bank_diagnostics import class_key, eligible_child
from .field_effect_supervision import ThermalEffectSupervision
from .field_flow import prepare_thermal_field, prepare_thermal_response_scene
from .field_questions import OUTLET, _supports
from .field_reader import load_contrast, load_projected_values
from .field_response_measurements import NATIVE_NUMERICAL_FLOOR, ThermalDecisionMeasurements
from .inventory_bank import read_rows
from .inventory_encoding import SourceSnapshot
from .inventory_geometry import separation
from .inventory_solver import SCHEMA as NATIVE_SOLVE_SCHEMA, physical_identity
from .joint_bank_teacher import owner
from .spatial_conditions import XY, native_observations
from .spatial_reader import SpatialCapture


QUARTER_MEASURED = "Quarter_Measured_Transitions"
FULL_MEASURED = "Full_Measured_Transitions"
MIXED = "Full_Measured_and_Eligible_Weak_Transitions"
RESPONSE_BUDGETS = (QUARTER_MEASURED, FULL_MEASURED, MIXED)
MEASURED_SELECTION_SEED = 2026122401
CADENCE = {"measured": 2, "weak": 4}
MONITOR_OPERATOR_TYPES = tuple(dict.fromkeys(OPERATOR_TYPES))


def _transition(parent, child):
    return tuple(sorted((parent, child)))


def allocate_measured_transitions(authority):
    """Reproduce the input-only stratified allocation and validate physical endpoints."""
    ids = tuple(physical_identity(source["members"], source["reynolds"], unordered=True)
                for source in authority.sources)
    if len(set(ids)) != len(ids):
        raise ValueError("The frozen measured allocation needs distinct physical source records")
    groups = defaultdict(set)
    directed = set()
    changed_controls = []
    for begin, end, edit in zip(authority.begin, authority.end, authority.edits, strict=True):
        begin, end = int(begin), int(end)
        source, child = authority.sources[begin], authority.sources[end]
        if begin == end or len(source["members"]) != edit["final_count"]:
            continue
        if source["reynolds"] != child["reynolds"]:
            changed_controls.append((begin, end))
            continue
        layout = np.asarray(edit["members"])[np.asarray(edit["survivor_map"], dtype=int)]
        if physical_identity(layout, source["reynolds"], unordered=True) != ids[end]:
            raise ValueError("Measured child layout and referenced physical endpoint differ")
        if not eligible_child(source, layout, "bounded"):
            continue
        directed.add((begin, end))
        groups[len(source["members"]), source["reynolds"]].add(_transition(begin, end))
    if changed_controls:
        raise ValueError(f"Measured transitions changed prescribed Thermal Reynolds number: {changed_controls}")
    if directed != {(end, begin) for begin, end in directed}:
        raise ValueError("Measured transition directions differ in physical availability")
    rng = np.random.default_rng(MEASURED_SELECTION_SEED)
    quotas = {key: len(value) // 4 for key, value in groups.items()}
    ties = {key: rng.random() for key in sorted(groups)}
    n_pairs = sum(map(len, groups.values()))
    remaining = round(n_pairs / 4) - sum(quotas.values())
    for key in sorted(groups, key=lambda key: (-(len(groups[key]) % 4), ties[key]))[:remaining]:
        quotas[key] += 1
    quarter = set()
    for key, links in sorted(groups.items()):
        base = sorted(links)
        order = [base[i] for i in rng.permutation(len(base))]
        selected_endpoints = set()
        for _ in range(quotas[key]):
            edge = max(order, key=lambda edge: sum(endpoint in selected_endpoints for endpoint in edge))
            order.remove(edge)
            selected_endpoints.update(edge)
            quarter.add(edge)
    full = set().union(*groups.values())
    return ids, frozenset(full), frozenset(quarter), tuple(changed_controls)


def withheld_weak_transitions(bank, parent_ids):
    held = set()
    requested = {}
    for source in bank.indices:
        parent = parent_ids[source]
        children = sorted({row["physical_id"] for row in bank.slots[source] if row["physical_id"] != parent})
        requested[source] = tuple(children[4::5])
        held.update(_transition(parent, child) for child in requested[source])
    return frozenset(held), requested


@dataclass(frozen=True, slots=True)
class ResponseRunRecipe:
    relation: str
    budget: str
    seed: int
    physical: bool = True
    rotate: bool = True
    functional: bool = True
    horizon: int = 600
    decision_contrast: bool = False


class ResponseBatch(NamedTuple):
    sites: EffectSites
    actions: torch.Tensor
    targets: torch.Tensor
    valid: torch.Tensor
    quadrature: torch.Tensor
    operators: torch.Tensor
    margins: torch.Tensor | None
    channels: torch.Tensor
    decision: tuple[torch.Tensor, ...] | None = None


class _ResponseCatalog(NamedTuple):
    observation: object
    identities: tuple[str, ...]
    layouts: np.ndarray
    actions: np.ndarray
    deltas: np.ndarray
    valid: np.ndarray
    train: tuple[int, ...]
    held: tuple[int, ...]
    monitor_only: tuple[int, ...]
    owners: tuple


class _MeasuredErrorEnvelope:
    """Measure frozen-minus-native change discrepancies on the supplied operators."""

    def __init__(self, bank, edges, field_scale):
        sorted_sources = sorted(bank.offsets, key=bank.offsets.__getitem__)
        frozen, frozen_valid = (np.stack(arrays) for arrays in zip(*(bank.frozen[i] for i in sorted_sources), strict=True))
        valid = frozen_valid & bank.valid & np.isfinite(frozen) & np.isfinite(bank.measured)
        residual = np.where(valid, (frozen - bank.measured) / field_scale, 0.)
        self.residual = np.ascontiguousarray(residual.transpose(1, 0, 2))
        self.valid = np.ascontiguousarray(valid.transpose(1, 0, 2))
        self.owners = {value: index for index, value in enumerate(sorted({owner(s) for s in bank.sources}))}
        left, right = np.asarray(sorted(edges), dtype=int).T
        self.left = np.array([bank.offsets[i] for i in left])
        self.right = np.array([bank.offsets[i] for i in right])
        self.edge_owners = np.array([[self.owners[owner(bank.sources[i])] for i in ends]
                                     for ends in zip(left, right, strict=True)])

    def errors(self, selection):
        operators, sites = selection.operators, selection.indices
        residual, valid = self.residual[sites], self.valid[sites]
        results = np.full((len(self.left), len(operators), residual.shape[-1]), np.nan)
        for index, weights in enumerate(operators):
            support = weights != 0.
            if not support.any():
                continue
            full = valid[support].all(0)
            values = np.einsum("s,snf->nf", weights[support], residual[support], optimize=False)
            errors = np.abs(values[self.right] - values[self.left])
            results[:, index] = np.where(full[self.left] & full[self.right], errors, np.nan)
        return results

    def compare(self, errors, excluded_owners):
        keep = ~np.isin(self.edge_owners, tuple(excluded_owners)).any(1)
        selected, owners = errors[keep], self.edge_owners[keep]
        available = np.isfinite(selected)
        counts = np.zeros(errors.shape[1:], dtype=int)
        margins = np.full(errors.shape[1:], np.nan)
        has_values = available.any(0)
        complete = available.all(0) & has_values
        complete_count = np.unique(owners).size
        counts[complete] = complete_count
        if complete_count >= 10 and complete.any():
            margins[complete] = 2. * np.quantile(selected[:, complete], .9, axis=0)
        for op, field in np.argwhere(has_values & ~complete):
            usable = available[:, op, field]
            counts[op, field] = np.unique(owners[usable]).size
            if counts[op, field] >= 10:
                margins[op, field] = 2. * np.quantile(selected[usable, op, field], .9)
        return margins, counts


MONITOR_EXPOSURE = np.dtype([
    ("epoch", "<i2"), ("source", "<i2"), ("fidelity", "i1"), ("action_indices", "<i2", (4,)),
    ("site_indices", "<i2", (128,)), ("quadrature_bits", "u1", (16,)), ("common_sites", "<i2", (6, 5)),
    ("functional_available", "<i2"), ("functional_calibrated", "<i2"), ("calibration_owners_min", "<i2"),
])


class ThermalResponseLabels:
    """Read added FIT observations by reference to their issued inputs and native archives."""

    def __init__(self, manifest, bank, parents, withheld, measured, *, monitoring):
        self.enabled = manifest is not None
        self.records = defaultdict(list)
        self.edges = set()
        if manifest is None:
            return
        manifest = Path(manifest)
        entry = json.loads(manifest.read_text())
        role = "fit_monitor" if monitoring else "fit_training"
        if entry["role"] != role:
            raise ValueError(f"Expected {role} native Thermal response labels")
        monitor_owners = {owner(bank.sources[index]) for index in bank.monitor}
        for part in entry["archives"]:
            archive = (manifest.parent / part["native"]).resolve(strict=True)
            issued = (manifest.parent / part["issued"]).resolve(strict=True)
            records = read_rows(issued)
            with h5py.File(archive, "r") as physical:
                if (physical.attrs.get("schema") != NATIVE_SOLVE_SCHEMA or "xy" not in physical
                        or not np.allclose(physical["xy"][:].reshape(-1, 2), XY, atol=1.e-12, rtol=0.)):
                    raise ValueError("Added response fields must share native Thermal coordinates and schema")
                cases = physical["cases"]
                for row in records:
                    if not row["legal"]:
                        continue
                    source = row["source_index"]
                    if source not in bank.indices:
                        raise ValueError("Added response labels require an original FIT parent")
                    parent = bank.sources[source]
                    diagnostic = owner(parent) in monitor_owners
                    if (diagnostic != monitoring or (monitoring and source not in bank.monitor)
                            or row["source_id"] != parent["source_id"] or row["reynolds"] != parent["reynolds"]):
                        raise ValueError("Added response labels disagree with the FIT owner allocation")
                    layout = np.asarray(row["members"], dtype=float)
                    identity = physical_identity(layout, row["reynolds"], unordered=True)
                    ordered = physical_identity(layout, row["reynolds"])
                    edge = _transition(parents[source], identity)
                    if (identity != row["physical_id"] or parents[source] == identity or edge in withheld or edge in measured
                            or edge in self.edges or not eligible_child(parent, layout, row["resource_law"])):
                        raise ValueError("An added response transition duplicates, crosses a holdout or exceeds its permissions")
                    self.edges.add(edge)
                    if ordered not in cases:
                        continue
                    saved = cases[ordered]
                    if saved.attrs["reynolds"] != parent["reynolds"] or not np.array_equal(saved["members"][:], layout):
                        raise ValueError("Native addendum does not match its issued physical input")
                    self.records[source].append((archive, ordered, identity, layout))

    def alternatives(self, source, parent):
        origin = np.asarray(parent["members"], dtype=float)
        for archive, ordered, identity, layout in self.records[source]:
            with h5py.File(archive, "r") as physical:
                record = physical["cases"][ordered]
                values, valid = native_observations(record["field"][:], record["module_id"][:], layout)
            yield FieldAlternative(identity, values, valid, class_key(origin, layout)), layout


class ThermalResponseData:
    """Read authorized labels and prepare one matched minibatch of finite physical changes."""

    def __init__(self, *, bank, r9, normalization, response_values, recipe, run, technical=False,
                 fitted_labels=None, monitor_labels=None, exclude_monitor_calibration=False):
        self.run = Path(run)
        self.recipe = recipe
        self.normalization = normalization
        self.capture = SpatialCapture(Path(bank) / "capture")
        self.contrasts = Path(bank)
        self.response_values = Path(response_values)
        self.field_scale = np.asarray(normalization["field_std"], dtype=float)
        self.bank = FieldBank(r9, Path(bank) / "capture", Path(bank) / "coverage", normalization=normalization,
                              include_weak=recipe.budget == MIXED, include_margins=False)
        self.parent_ids, full, quarter, changed = allocate_measured_transitions(self.bank.authority)
        self.measured_edges = quarter if recipe.budget == QUARTER_MEASURED else full
        self.weak_held, self.holdout_nominees = (withheld_weak_transitions(self.bank, self.parent_ids)
                                                if recipe.budget == MIXED else (frozenset(), {}))
        measured_keys = {_transition(self.parent_ids[a], self.parent_ids[b]) for a, b in self.measured_edges}
        self.measured_held_overlap = measured_keys & self.weak_held
        self.measured_selected = measured_keys - self.weak_held
        calibration_edges = frozenset((a, b) for a, b in self.measured_edges
                                      if _transition(self.parent_ids[a], self.parent_ids[b]) in self.measured_selected)
        if exclude_monitor_calibration:
            excluded = {owner(self.bank.sources[i]) for i in self.bank.monitor}
            calibration_edges = frozenset((a, b) for a, b in calibration_edges
                                          if all(owner(self.bank.sources[i]) not in excluded for i in (a, b)))
        self.envelope = (_MeasuredErrorEnvelope(self.bank, calibration_edges, self.field_scale)
                         if recipe.budget == MIXED and recipe.functional and not recipe.decision_contrast else None)
        self._prepared = lru_cache(maxsize=None)(self._prepared)
        self._catalog = lru_cache(maxsize=None)(self._catalog)
        self._compact_support = lru_cache(maxsize=None)(self._compact_support)
        self._tree = cKDTree(XY)
        self._compact_permitted = np.ones(len(XY), dtype=bool)
        self._compact_permitted[list(OUTLET)] = False
        self._reserved = _supports()[1]
        self.operator_types = DECISION_OPERATOR_TYPES if recipe.decision_contrast else OPERATOR_TYPES
        self.decision_measurements = None
        self.fitted_labels = self.monitor_labels = None
        if recipe.decision_contrast:
            self.decision_measurements = ThermalDecisionMeasurements(
                self.bank, self._compact_support, self._compact_permitted, self._reserved, calibration_edges,
                self.field_scale,
            )
            self.monitor_labels = ThermalResponseLabels(monitor_labels, self.bank, self.parent_ids, self.weak_held,
                                                        measured_keys, monitoring=True)
            self.fitted_labels = ThermalResponseLabels(fitted_labels, self.bank, self.parent_ids,
                                                       self.weak_held | self.monitor_labels.edges, measured_keys,
                                                       monitoring=False)
        elif fitted_labels is not None or monitor_labels is not None:
            raise ValueError("Added FIT observations require the decision-contrast response recipe")
        self.monitors = tuple(self.bank.monitor)
        self.train = tuple(self.bank.indices)
        if technical:
            eligible = Counter(index for edge in calibration_edges for index in edge)
            self.train = tuple(i for i in self.monitors if eligible[i] >= 2)[:2]
            if len(self.train) != 2:
                raise ValueError("Expected two FIT technical controls containing measured comparisons")
            self.monitors = self.train
        self._monitor_set = set(self.monitors)
        self.fidelities = ("measured", "weak") if recipe.budget == MIXED else ("measured",)
        self.saved = 0
        self.totals = Counter()
        self.epoch_counts = Counter()
        self.ledger = self.run / "metrics/monitor_exposure.bin"
        self.projected_width = self._prepared(self.train[0]).projected_values.shape[-1]
        sources = self.bank.sources
        self.provider = dict(
            bank=str(bank), input_authority=str(r9), projected_values=str(response_values),
            observer=self.capture.teacher, training_sources=list(self.train), fit_monitors=list(self.monitors),
            source_ids=[sources[index]["source_id"] for index in self.train],
            fit_monitor_ids=[sources[index]["source_id"] for index in self.monitors],
            measured_edges=[list(edge) for edge in sorted(calibration_edges)],
            measured_geometry_owners=len({owner(sources[index]) for edge in calibration_edges for index in edge}),
            measured_edge_count=len(self.measured_selected), measured_changed_control=list(changed),
            measured_holds=sum(int(self.bank.authority.begin[edge] == self.bank.authority.end[edge])
                               for edge in self.bank.edges),
            documented_native_test_geometry_overlap=[["train_0001", "test_0273"]],
            weak_holdout_nominees={str(index): list(ids) for index, ids in self.holdout_nominees.items()},
            weak_held_transitions=[list(edge) for edge in sorted(self.weak_held)],
            weak_draw_count=CADENCE["weak"] if recipe.budget == MIXED else 0,
            measured_exclusions_from_weak_holdout=[list(edge) for edge in sorted(self.measured_held_overlap)],
            weak_records=sum(map(len, self.bank.slots.values())), site_budget=128,
            compact_footprints="Two preselected Thermal physical neighborhoods of radii .45 and .90, up to 32 sites each",
            operator_types=list(OPERATOR_TYPES), exposure_columns=MONITOR_EXPOSURE.descr,
            operator_scale="Inherited FIT field standard deviation with normalized spatial weights",
        )
        if self.decision_measurements is not None:
            self.provider.update(
                fitted_labels=str(fitted_labels) if fitted_labels is not None else None,
                monitor_labels=str(monitor_labels) if monitor_labels is not None else None,
                fitted_child_count=sum(map(len, self.fitted_labels.records.values())),
                monitor_child_count=sum(map(len, self.monitor_labels.records.values())),
                compact_footprints="64 global sites and up to 32 sites in each of two physical footprints with a rotating second footprint",
                footprint_strata=list(DECISION_SUPPORT_TYPES), operator_types=list(self.operator_types),
                operator_scale="Maximum of the 75th percentile of matched FIT projection amplitudes, geometry-owner frozen residual 90th percentile and native-grid floor",
                calibration_source_ordinals=self.decision_measurements.calibration_parents,
                calibration_measure="Same operator quadrature rule as training; six fixed footprints per stratum",
                native_numerical_floor=NATIVE_NUMERICAL_FLOOR,
                site_sampling="Weighted centers and systematic measure-proportional draws; exact inclusion min(1, draws * measure / mass) conditional on each footprint, or 1 when enumerated",
            )

    def _prepared(self, source):
        record = self.bank.sources[source]
        observed = self.capture[record["capture_id"]]
        contrast = load_contrast(self.contrasts, record["capture_id"], observed)
        projected = load_projected_values(self.response_values, record["capture_id"], observed)
        snapshot = SourceSnapshot(record, observed)
        if not self.recipe.physical:
            from .spatial_population import policy_source

            bounded = policy_source(record, "bounded")
            snapshot = SourceSnapshot(dict(bounded, allowed_counts=[len(bounded["members"])]), observed)
            return prepare_thermal_field(snapshot, self.normalization, contrast=contrast, projected_values=projected).prepared
        return prepare_thermal_response_scene(snapshot, self.normalization, contrast=contrast, projected_values=projected,
                                              treatment=self.recipe.relation, relation_seed=self.recipe.seed)

    def _catalog(self, source, fidelity):
        record = self.bank.sources[source]
        if fidelity == "measured":
            joined, layouts = self.bank._measured_bank(source, record)
            if self.fitted_labels is not None:
                extra = tuple(self.fitted_labels.alternatives(source, record)) + tuple(self.monitor_labels.alternatives(source, record))
                if extra:
                    options, native_layouts = zip(*extra, strict=True)
                    joined = FieldExampleJoin(joined.observation, (*joined.alternatives, *options))
                    layouts = np.concatenate((layouts, np.stack(native_layouts)))
        else:
            joined, layouts, _ = self.bank._weak_bank(source, record)
        origin = np.asarray(record["members"])
        identifiers = tuple(alternative.identity for alternative in joined.alternatives)
        edges = tuple(_transition(self.parent_ids[source], identity) for identity in identifiers)
        non_hold = [index for index, alternative in enumerate(joined.alternatives) if not alternative.hold]
        held = tuple(index for index in non_hold if edges[index] in self.weak_held)
        measured = self.measured_selected if self.fitted_labels is None else self.measured_selected | self.fitted_labels.edges
        allowed = [index for index in non_hold if index not in held and (fidelity == "weak" or edges[index] in measured)]
        distances = {index: separation(origin, layouts[index]) for index in allowed}
        allowed.sort(key=lambda index: (distances[index]["spatial"], distances[index]["power_sq"], identifiers[index]))
        train = interleave_effect_ranges(allowed, CADENCE[fidelity])
        monitor_only = tuple(index for index in non_hold if index not in allowed and index not in held)
        owners = tuple(owner({"members": members}) for members in layouts)
        actions = (layouts - origin) / self.bank.coordinate_scales[:len(origin)]
        return _ResponseCatalog(joined.observation, identifiers, layouts, actions, joined._delta, joined._common,
                                train, held, monitor_only, owners)

    def _compact_support(self, center, radius):
        candidates = np.asarray(self._tree.query_ball_point(XY[center], radius), dtype=int)
        return candidates[self._compact_permitted[candidates]], XY[center], radius

    def _sites(self, observation, source, fidelity, epoch, *, monitor=False):
        seed = 0 if monitor else self.recipe.seed
        if self.decision_measurements is not None:
            return self.decision_measurements.select(observation, source, epoch, seed=seed)
        rng = np.random.default_rng([seed, source, epoch, int(fidelity == "weak"), 0])
        if not self.recipe.functional and not monitor:
            return response_sites(observation, 128, rng)
        measure = observation.measure * observation.valid.any(1) * self._compact_permitted
        compact = None
        if measure.sum() > 0.:
            centers = rng.choice(len(measure), size=2, p=measure / measure.sum())
            radii = (.45, .90) if epoch % 2 else (.90, .45)
            compact = tuple(self._compact_support(int(center), radius) for center, radius in zip(centers, radii, strict=True))
        return response_sites(observation, 64, rng, compact=compact, forbidden_supports=self._reserved)

    def size(self, split):
        return len(self.train) if split == "training" else len(self.monitors) if split == "monitoring" else 0

    def state_dict(self):
        return {"saved_monitor_records": self.saved, "effect_counts": dict(self.totals)}

    def load_state_dict(self, state):
        self.saved = state["saved_monitor_records"]
        self.totals = Counter(state["effect_counts"])
        if self.saved or self.ledger.exists():
            with self.ledger.open("r+b") as stream:
                expected = self.saved * MONITOR_EXPOSURE.itemsize
                if stream.seek(0, 2) < expected:
                    raise IOError("Checkpointed FIT monitor exposures are missing")
                stream.truncate(expected)

    def _actions(self, entry, source, fidelity, epoch, monitor):
        if not monitor:
            return rotating_effect_actions(entry.train, CADENCE[fidelity], epoch, horizon=self.recipe.horizon,
                                           seed=self.recipe.seed, parent_identity=self.parent_ids[source],
                                           fidelity=fidelity, rotate=self.recipe.rotate)
        if fidelity == "measured":
            if self.monitor_labels is not None and self.monitor_labels.enabled:
                return tuple(index for index in entry.monitor_only if _transition(self.parent_ids[source], entry.identities[index])
                             in self.monitor_labels.edges)
            return tuple(sorted((*entry.train, *entry.held, *entry.monitor_only)))
        rng = np.random.default_rng([0, source, 601, 31])
        seen = tuple(rng.permutation(entry.train)[:4])
        held = tuple(rng.permutation(entry.held)[:4])
        return tuple(map(int, (*seen, *held)))

    def batch(self, split, indices, *, epoch, device):
        monitor = split == "monitoring"
        roster = self.monitors if monitor else self.train
        sources = tuple(roster[int(index)] for index in indices)
        scenes = tuple(self._prepared(source) for source in sources)
        return {fidelity: self._batch(sources, scenes, fidelity, epoch, monitor, device) for fidelity in self.fidelities}

    def _batch(self, sources, scenes, fidelity, epoch, monitor, device):
        catalogs = tuple(self._catalog(source, fidelity) for source in sources)
        choices, selections = [], []
        for source, entry, scene in zip(sources, catalogs, scenes, strict=True):
            ThermalEffectSupervision._check_alignment(entry.observation, scene.observation)
            choices.append(self._actions(entry, source, fidelity, epoch, monitor))
            selections.append(self._sites(scene.observation, source, fidelity, 601 if monitor else epoch, monitor=monitor))
        sites = stack_effect_sites(scenes, [selection.indices for selection in selections], device,
                                   receiver_value_dim=self.projected_width)
        if not monitor:
            self.epoch_counts[f"{fidelity}_member_paths"] += len(sites.member_index)
            self.epoch_counts[f"{fidelity}_receiver_paths"] += len(sites.receiver_index)
        parents, members, axes = sites.free.shape
        _, queries, fields = sites.standard.shape
        offered = max(1, max(map(len, choices))) if monitor else CADENCE[fidelity]
        if not monitor:
            self.epoch_counts[f"{fidelity}_decoded_action_slots"] += parents * offered
        pair_order = tuple(combinations(range(offered), 2))
        actions = np.zeros((parents, offered, members, axes), dtype=np.float32)
        targets = np.zeros((parents, offered, queries, fields), dtype=np.float32)
        valid = np.zeros(targets.shape, dtype=bool)
        quadrature = np.zeros((parents, queries), dtype=np.float32)
        operators = np.zeros((parents, len(self.operator_types) if self.recipe.functional else 0, queries), dtype=np.float32)
        margins = np.full((parents, len(pair_order), operators.shape[1], fields), np.nan, dtype=np.float32)
        channels = np.zeros((parents, fields), dtype=bool)
        decision = []
        exposure = []
        records = zip(sources, scenes, catalogs, choices, selections, strict=True)
        for index, (source, scene, entry, chosen, selection) in enumerate(records):
            selected = selection.indices
            count = len(selected)
            channels[index] = scene.observation.valid.any(0)
            quadrature[index, :count] = selection.quadrature
            if operators.shape[1] and len(selection.operators):
                operators[index, :, :count] = selection.operators
            if chosen:
                action_indices = np.asarray(chosen, dtype=int)
                change = entry.deltas[action_indices[:, None], selected]
                common = entry.valid[action_indices[:, None], selected] & scene.observation.valid[selected]
                actions[index, :len(chosen), :len(scene.members)] = entry.actions[action_indices]
                targets[index, :len(chosen), :count] = np.where(common, change / self.field_scale, 0.)
                valid[index, :len(chosen), :count] = common
            else:
                common = np.empty((0, count, fields), dtype=bool)
            if self.decision_measurements is None:
                owner_min, available, calibrated = self._audit_batch_parent(
                    source, fidelity, entry, chosen, selection, common, margins[index], pair_order, monitor,
                )
            else:
                weak = fidelity == "weak"
                bands = self.decision_measurements.bands(selection, owner(self.bank.sources[source]),
                                                         tuple(entry.owners[i] for i in chosen), channels[index], weak)
                owner_min, available, calibrated = self._audit_decision_parent(
                    fidelity, selection, common, pair_order, bands, monitor,
                )
                decision.append(bands[:5])
            if not monitor and source in self._monitor_set:
                exposure.append(self._exposure(epoch, source, fidelity, chosen, selection, common,
                                               owner_min, available, calibrated))
        self._append_exposure(exposure)
        arrays = (actions, targets, valid, quadrature, operators, margins, channels)
        tensors = tuple(torch.as_tensor(array, device=device) for array in arrays)
        decision_tensors = tuple(torch.as_tensor(np.asarray(values, dtype=bool if index == 0 else np.float32), device=device)
                                 for index, values in enumerate(zip(*decision, strict=True))) if decision else None
        return ResponseBatch(sites, *tensors[:5], tensors[5] if fidelity == "weak" else None, tensors[6], decision_tensors)

    def _audit_decision_parent(self, fidelity, selection, common, pair_order, bands, monitor):
        requested, _, _, widths, uncertainty, owner_counts = bands
        counts = self.epoch_counts
        support = selection.operators != 0.
        available = requested[None] & ((~support[None, :, :, None]) | common[:, None]).all(2)
        observed_pairs = [available[first] & available[second] for first, second in pair_order if second < len(common)]
        pair = sum(observed_pairs, start=np.zeros_like(requested, dtype=int))
        calibrated = pair * (np.isfinite(uncertainty) if fidelity == "weak" else True)
        if not monitor:
            counts[f"{fidelity}_actions"] += len(common)
            counts[f"{fidelity}_nonempty"] += bool(len(common))
            counts[f"{fidelity}_pairs"] += len(observed_pairs)
            counts[f"{fidelity}_quadrature_sites"] += int(np.count_nonzero(selection.quadrature))
            counts[f"{fidelity}_functional_available"] += int(pair.sum())
            counts[f"{fidelity}_functional_calibrated"] += int(calibrated.sum())
            counts[f"{fidelity}_single_projection_sites"] += int(available.sum())
            counts[f"{fidelity}_edge_available"] += int((available & np.isfinite(widths)[None]).sum())
            for index, name in enumerate(self.operator_types):
                counts[f"{fidelity}_{name}_available"] += int(pair[index].sum())
                counts[f"{fidelity}_{name}_calibrated"] += int(calibrated[index].sum())
        minimum = int(owner_counts[pair > 0].min()) if pair.any() else None
        return minimum, int(pair.sum()), int(calibrated.sum())

    def _audit_batch_parent(self, source, fidelity, entry, chosen, selection, common, margins, pair_order, monitor):
        counts = self.epoch_counts
        if not monitor:
            counts[f"{fidelity}_actions"] += len(chosen)
            counts[f"{fidelity}_nonempty"] += bool(chosen)
            counts[f"{fidelity}_pairs"] += len(chosen) * (len(chosen) - 1) // 2
            counts[f"{fidelity}_quadrature_sites"] += int(np.count_nonzero(selection.quadrature))
        owner_min, available, calibrated = None, 0, 0
        if not self.recipe.functional or len(chosen) < 2 or not len(selection.operators):
            return owner_min, available, calibrated
        support = selection.operators != 0.
        errors = self.envelope.errors(selection) if fidelity == "weak" else None
        if errors is not None:
            owner_lookup = self.envelope.owners
            parent_owner = owner_lookup[owner(self.bank.sources[source])]
            child_owners = [owner_lookup.get(entry.owners[index]) for index in chosen]
            cache = {}
        available_by_operator = np.zeros(len(OPERATOR_TYPES), dtype=int)
        calibrated_by_operator = np.zeros_like(available_by_operator)
        for pair, (first, second) in enumerate(pair_order):
            if second >= len(common):
                continue
            pair_sites = common[first] & common[second]
            functional = support.any(1)[:, None] & ((~support[:, :, None]) | pair_sites).all(1)
            available += int(functional.sum())
            available_by_operator += functional.sum(1)
            if errors is None or not functional.any():
                continue
            owners = frozenset((parent_owner, child_owners[first], child_owners[second])) - {None}
            if owners not in cache:
                cache[owners] = self.envelope.compare(errors, owners)
            margin, remaining = cache[owners]
            margins[pair] = margin
            resolved = functional & np.isfinite(margin)
            calibrated += int(resolved.sum())
            calibrated_by_operator += resolved.sum(1)
            smallest = int(remaining[functional].min())
            owner_min = smallest if owner_min is None else min(smallest, owner_min)
        if not monitor:
            counts[f"{fidelity}_functional_available"] += available
            counts[f"{fidelity}_functional_calibrated"] += calibrated if fidelity == "weak" else available
            if fidelity != "weak":
                calibrated_by_operator = available_by_operator
            operator_types = np.asarray(OPERATOR_TYPES)
            for name in MONITOR_OPERATOR_TYPES:
                key = f"{fidelity}_{name}"
                match = operator_types == name
                counts[f"{key}_available"] += int(available_by_operator[match].sum())
                counts[f"{key}_calibrated"] += int(calibrated_by_operator[match].sum())
        return owner_min, available, calibrated if fidelity == "weak" else available

    @staticmethod
    def _exposure(epoch, source, fidelity, chosen, selection, common, n_owners, available, calibrated):
        row = np.zeros((), dtype=MONITOR_EXPOSURE)
        row["epoch"], row["source"], row["fidelity"] = epoch, source, int(fidelity == "weak")
        row["action_indices"].fill(-1)
        row["site_indices"].fill(-1)
        row["action_indices"][:len(chosen)] = chosen
        row["site_indices"][:len(selection.indices)] = selection.indices
        row["quadrature_bits"] = np.packbits(np.pad(selection.quadrature > 0., (0, 128 - len(selection.indices))))
        for pair, (first, second) in enumerate(combinations(range(len(chosen)), 2)):
            row["common_sites"][pair] = (common[first] & common[second]).sum(0)
        row["functional_available"], row["functional_calibrated"] = available, calibrated
        row["calibration_owners_min"] = -1 if n_owners is None else n_owners
        return row

    def _append_exposure(self, rows):
        if rows:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger.open("ab") as stream:
                if stream.tell() != self.saved * MONITOR_EXPOSURE.itemsize:
                    raise ValueError("FIT monitor exposure recording lost its checkpoint boundary")
                np.asarray(rows, dtype=MONITOR_EXPOSURE).tofile(stream)
            self.saved += len(rows)
