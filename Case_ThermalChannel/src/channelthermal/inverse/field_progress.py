"""Use Thermal's native bound and resource projection for finite field effects."""

from dataclasses import replace
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from honf_inverse_core.assembly.field_finite_motion import RealizedMotions

from .inventory_geometry import LOWER, RANGE, REQUIRED_FLUID_DISTANCE, UPPER, static_failures
from .field_scale import edit_scale
from .joint_chart import project
from .spatial_conditions import XY


def admissible_assignment(source, left, right):
    """Match free, interchangeable owners without exchanging protected identities."""
    cost = np.square((np.asarray(left)[:, None] - np.asarray(right)[None]) / RANGE).sum(-1)
    count = len(source['members'])
    if cost.shape != (count, count):
        raise ValueError("Expected the ordered members of one fixed inventory")
    protected = np.asarray(source['locked_axes'], bool).any(1) | np.asarray(source['locked_survival'], bool)
    protected |= np.isin(source['member_ids'], source.get('named_member_ids', ()))
    cost[protected[:, None] & ~np.eye(count, dtype=bool)] = np.inf
    return linear_sum_assignment(cost)[1]


def admissible_distance(source, left, right):
    order = admissible_assignment(source, left, right)
    return float(np.sqrt(np.square((np.asarray(left) - np.asarray(right)[order]) / RANGE).sum() / len(order)))


class ThermalFiniteMotion:
    """Produce exact physical coordinates and differentiate within a fixed active set."""

    def __init__(self, binding):
        self.binding = binding
        self.current = np.asarray(binding.source['members'], dtype=np.float64)
        self.count = len(self.current)

    def pack(self, request):
        return replace(self.binding.pack(request), motion_map=self)

    @staticmethod
    def measure_scale(motion_map, members):
        return tuple(edit_scale(motion_map.binding.source, layout).index for layout in members)

    def nearest_probes(self, actions, probes):
        """Exact range-normalized assignment, pruning by the independent row minima."""
        origin = self.current / RANGE
        targets = origin + actions * (self.binding.scales / RANGE)
        candidates = origin + probes * (self.binding.scales / RANGE)
        source = self.binding.source
        protected = np.asarray(source['locked_axes'], bool).any(1) | np.asarray(source['locked_survival'], bool)
        protected |= np.isin(source['member_ids'], source.get('named_member_ids', ()))
        blocked = protected[:, None] & ~np.eye(self.count, dtype=bool)
        chosen = []
        for target in targets:
            cost = np.square(target[None, :, None] - candidates[:, None]).sum(-1)
            cost[:, blocked] = np.inf
            upper = cost.diagonal(axis1=1, axis2=2).sum(-1).min()
            possible = np.flatnonzero(cost.min(-1).sum(-1) <= upper + 1.e-14)
            distances = [cost[i][linear_sum_assignment(cost[i])].sum() for i in possible]
            chosen.append(possible[np.argmin(distances)])
        return np.asarray(chosen)

    def separation_squared(self, realized, first, second):
        """Differentiate the realized distance at the minimizing physical assignment."""
        order = admissible_assignment(self.binding.source, realized.physical[first], realized.physical[second])
        actions = realized.actions
        physical = actions.new_tensor(self.current) + actions * actions.new_tensor(self.binding.scales)
        delta = (physical[first] - physical[second, order]) / actions.new_tensor(RANGE)
        return delta.square().sum() / self.count

    @property
    def resource_law(self):
        return self.binding.source['power_mode']

    def realize(self, motion):
        if motion.ndim != 3 or motion.shape[1:] != self.current.shape:
            raise ValueError('Expected standardized chart motions for the current Thermal members')
        binding, count = self.binding, self.count
        raw = motion.detach().cpu().numpy().astype(np.float64, copy=False)
        tangent = (raw.reshape(len(raw), count * 3) @ binding.projector.T).reshape(raw.shape)
        candidates = np.zeros((len(raw), *binding.active.shape))
        candidates[:, :count] = binding.reference + binding.scales * tangent
        source = binding.source
        physical = np.empty_like(raw)
        for index, candidate in enumerate(candidates):
            physical[index] = project(source, binding.final, binding.active, candidate)[:count]
        low, high = source['power_bounds']
        fixed = source['power_mode'] == 'fixed'
        legal = np.array([
            not static_failures(row, allowed_counts=source['allowed_counts'], fixed_total=low if fixed else None)
            for row in physical
        ], dtype=bool)
        actual = (physical - self.current) / binding.scales
        values = torch.as_tensor(actual, dtype=motion.dtype, device=motion.device)
        if motion.requires_grad:
            # The native projector returns FP64 coordinates. Its derivative
            # follows the unsaturated spatial and power axes at that result.
            def tensor(array):
                return torch.as_tensor(np.array(array, copy=True), device=motion.device)

            free = binding.active[:count]
            raw_physical = candidates[:, :count]
            position_free = ((raw_physical[..., :2] >= LOWER[:2])
                             & (raw_physical[..., :2] <= UPPER[:2]) & free[:, :2])
            clipped = np.where(free[:, 2], np.clip(raw_physical[..., 2], LOWER[2], UPPER[2]), self.current[:, 2])
            total = clipped.sum(1)
            constrained = tensor(fixed | (total < low) | (total > high))[:, None]
            interior = (physical[..., 2] > LOWER[2]) & (physical[..., 2] < UPPER[2])
            within = (raw_physical[..., 2] >= LOWER[2]) & (raw_physical[..., 2] <= UPPER[2])
            power_free = torch.where(constrained, tensor(interior), tensor(within)) & tensor(free[:, 2])
            projected = (motion.double().flatten(1) @ tensor(binding.projector).T).reshape_as(motion)
            power = projected[..., 2] * tensor(binding.scales[:, 2]) * power_free
            shift = power.sum(1, keepdim=True) / power_free.sum(1, keepdim=True).clamp_min(1)
            power = (power - shift * constrained * power_free) / tensor(binding.scales[:, 2])
            shadow = torch.cat((projected[..., :2] * tensor(position_free), power[..., None]), -1)
            values = values + (shadow - shadow.detach()).to(values)
        return RealizedMotions(values, physical, legal, tangent)

    @staticmethod
    def site_support(realized, sites):
        """A site covered by an edited cylinder cannot be a comparable fluid observation."""
        positions = realized.physical[..., :2]
        offset = positions[:, :, None] - XY[np.asarray(sites, dtype=int)]
        return (np.linalg.norm(offset, axis=-1) >= REQUIRED_FLUID_DISTANCE).all(axis=1)
