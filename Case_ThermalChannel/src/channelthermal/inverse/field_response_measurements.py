"""Thermal FIT response footprints, physical coefficients and error allowances."""

from functools import lru_cache
import warnings

import numpy as np

from honf_inverse_core.assembly.field_response_supervision import (
    DECISION_OPERATOR_TYPES, DECISION_SUPPORT_TYPES, decision_response_sites,
)

from .field_bank_diagnostics import physical_observation
from .joint_bank_teacher import owner
from .spatial_conditions import DX, DY, XY


# This conservative native-grid floor is expressed in inherited field scales per
# unit absolute row mass, including when the row integrates along a line.
NATIVE_NUMERICAL_FLOOR = .01
GUARD_FIELD = 0
CALIBRATION_FOOTPRINTS_PER_STRATUM = 6


class ThermalDecisionMeasurements:
    """Keep sampling deterministic, with calibration derived only from measured FIT links."""

    def __init__(self, bank, compact_support, permitted, forbidden, edges, field_scale):
        self.compact_support = compact_support
        self.permitted = permitted
        self.forbidden = forbidden
        self.owner_ids = {value: index for index, value in enumerate(sorted({owner(s) for s in bank.sources}))}
        self.line_x, self.line_y = XY.T
        self.boundary = (self.line_y < .3) | (self.line_y > self.line_y.max() - .25)
        self.interior = (self.line_x >= 3.) & (self.line_x <= 11.)
        self.calibration_parents, self.calibration_owners, self.values, self.errors = self._fit_arrays(
            bank, edges, field_scale,
        )

    def select(self, observation, source, epoch, *, seed=0, full_operators=False):
        stratum = DECISION_SUPPORT_TYPES[(source + epoch) % len(DECISION_SUPPORT_TYPES)]
        rng = np.random.default_rng([seed, source, epoch, 917])
        mass = observation.measure * observation.valid.any(1) * self.permitted
        first, p_first = self._draw_center(mass, rng)
        second_mass = mass.copy()
        line = stratum in ("boundary", "protected")
        if stratum == "separated":
            second_mass[np.linalg.norm(XY - XY[first], axis=1) < 3.] = 0.
        elif stratum == "boundary":
            second_mass *= self.boundary & observation.valid[:, GUARD_FIELD]
        elif stratum == "protected":
            second_mass *= self.interior & observation.valid[:, GUARD_FIELD]
        second, p_second = self._draw_center(second_mass, rng)
        regions = [self._compact_region(first, .45, p_first, rng)]
        if line:
            if stratum == "boundary":
                inside = (self.line_y == self.line_y[second]) & (abs(self.line_x - self.line_x[second]) <= .9)
                direction, factor = np.array([1., 0.]), 1. / DY
            else:
                inside = self.line_x == self.line_x[second]
                direction, factor = np.array([0., 1.]), 1. / DX
            sites = np.flatnonzero(inside & self.permitted & observation.valid[:, GUARD_FIELD]) if p_second else np.empty(0, int)
            regions.append((sites, XY[second], .9, direction))
        else:
            factor = 0.
            regions.append(self._compact_region(second, .90, p_second, rng))
        return decision_response_sites(observation, rng, regions, stratum, guard_measure_factor=factor,
                                       center_probabilities=(p_first, p_second), full_operators=full_operators,
                                       forbidden_supports=self.forbidden)

    @staticmethod
    def _draw_center(weights, rng):
        if weights.sum() <= 0.:
            return 0, 0.
        probability = weights / weights.sum()
        center = rng.choice(len(weights), p=probability)
        return int(center), float(probability[center])

    def _compact_region(self, center, radius, probability, rng):
        sites, position, radius = self.compact_support(center, radius)
        direction = rng.standard_normal(2)
        direction /= max(np.linalg.norm(direction), 1.e-12)
        return sites if probability else np.empty(0, int), position, radius, direction

    def _fit_arrays(self, bank, edges, field_scale):
        all_owners = tuple(owner(source) for source in bank.sources)
        monitor_owners = {all_owners[index] for index in bank.monitor}
        groups = {}
        for source in bank.indices:
            if all_owners[source] not in monitor_owners:
                groups.setdefault(all_owners[source], source)
        rng = np.random.default_rng(2026122515)
        count = CALIBRATION_FOOTPRINTS_PER_STRATUM
        choices = rng.choice(tuple(groups.values()), size=count * len(DECISION_SUPPORT_TYPES), replace=False)
        left, right = np.asarray(sorted(edges), dtype=int).T
        owners = np.array([[self.owner_ids[all_owners[int(a)]], self.owner_ids[all_owners[int(b)]]]
                           for a, b in zip(left, right, strict=True)])
        begin = np.array([bank.offsets[i] for i in left])
        end = np.array([bank.offsets[i] for i in right])
        order = sorted(bank.offsets, key=bank.offsets.__getitem__)
        frozen = np.stack([bank.frozen[index][0] for index in order])
        frozen_valid = np.stack([bank.frozen[index][1] for index in order])
        values, errors = {}, {}
        for stratum, label in enumerate(DECISION_SUPPORT_TYPES):
            results = []
            for index, source in enumerate(choices[stratum * count:(stratum + 1) * count]):
                record = bank.sources[source]
                observation = physical_observation(*bank.frozen[source], record)
                epoch = 4 * index + (stratum - int(source)) % len(DECISION_SUPPORT_TYPES)
                selection = self.select(observation, int(source), epoch)
                results.append(self._calibration_comparisons(selection, begin, end, bank.measured, bank.valid,
                                                             frozen, frozen_valid, field_scale))
            # Summarize over footprints first so repeated readings of one physical link
            # do not increase its calibration weight.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                values[label], errors[label] = np.nanquantile(np.asarray(results), .75, axis=0)
        return list(map(int, choices)), owners, values, errors

    @staticmethod
    def _calibration_comparisons(selection, left, right, native, valid, frozen, frozen_valid, field_scale):
        result = np.full((2, len(left), len(DECISION_OPERATOR_TYPES), len(field_scale)), np.nan)
        for row, weight in enumerate(selection.operators):
            supported = weight != 0.
            if not supported.any():
                continue
            sites = selection.indices[supported]
            area = weight[supported]
            good = (valid[:, sites] & frozen_valid[:, sites]).all(1)
            observed = np.einsum("s,psf->pf", area, native[:, sites], optimize=False) / field_scale
            predicted = np.einsum("s,psf->pf", area, frozen[:, sites], optimize=False) / field_scale
            change = observed[right] - observed[left]
            mismatch = predicted[right] - predicted[left] - change
            eligible = good[right] & good[left]
            if row == len(DECISION_OPERATOR_TYPES) - 1:
                eligible[:, np.arange(len(field_scale)) != GUARD_FIELD] = False
            result[:, :, row] = np.where(eligible, np.abs([change, mismatch]), np.nan)
        return result

    @lru_cache(maxsize=2048)
    def _calibration(self, label, excluded):
        keep = ~np.isin(self.calibration_owners, tuple(excluded)).any(1)
        owners = self.calibration_owners[keep]
        values, errors = self.values[label][keep], self.errors[label][keep]
        scale = np.full(values.shape[1:], np.nan)
        uncertainty = np.full_like(scale, np.nan)
        counts = np.zeros_like(scale, dtype=int)
        for row, field in np.ndindex(scale.shape):
            available = np.isfinite(errors[:, row, field])
            labels = owners[available].ravel()
            counts[row, field] = len(np.unique(labels))
            if counts[row, field] < 10:
                continue
            samples = np.zeros(len(self.owner_ids))
            np.maximum.at(samples, labels, np.repeat(errors[available, row, field], 2))
            uncertainty[row, field] = np.quantile(samples[np.unique(labels)], .9)
            scale[row, field] = np.quantile(values[available, row, field], .75)
        return scale, uncertainty, counts

    def bands(self, selection, source_owner, child_owners, channels, weak):
        excluded = frozenset(self.owner_ids[value] for value in (source_owner, *child_owners) if value in self.owner_ids)
        scale, uncertainty, counts = self._calibration(selection.stratum, excluded)
        floor = NATIVE_NUMERICAL_FLOOR * np.maximum(1., abs(selection.operators).sum(1))[:, None]
        widths = np.maximum(uncertainty, floor)
        scales = np.maximum(np.maximum(np.nan_to_num(scale, nan=0.), np.nan_to_num(uncertainty, nan=0.)), floor)
        requested = (selection.operators != 0.).any(1)[:, None] & channels
        requested[-1, np.arange(len(channels)) != GUARD_FIELD] = False
        # Center demand bands above zero and alternate sign independently of labels.
        sign = 1 if selection.center_probabilities[0] >= selection.center_probabilities[1] else -1
        edges = np.sort(sign * scales[..., None] * np.array([.5, 1.5]), axis=-1)
        edges[-1] = scales[-1, :, None] * np.array([-.5, .5])
        if not weak:
            widths = np.where(np.isfinite(widths), widths, floor)
        return requested, scales, edges, widths, np.maximum(uncertainty, floor), counts
