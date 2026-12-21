"""Thermal coordinates and constraints for the shared field-intervention schedule."""

from dataclasses import replace

import numpy as np

from honf_inverse_core.assembly.field_interventions import (
    EditGroup, InterventionFamily, InterventionSpace, balanced_interventions, targeted_intervention,
)

from .inventory_encoding import SLOTS
from .inventory_geometry import LOWER, POWER_ATOL, RANGE, UPPER, realize, separation, static_failures
from .inventory_solver import physical_identity
from .joint_bank_teacher import training_window_pairs
from .joint_chart import project
from .spatial_conditions import XY
from .spatial_response_pairs import _window_pool

SEED = 20261221


def _spatial_distance(left, right):
    return separation(left, right)["spatial"]


_LOCAL = EditGroup((0, 1), ((.01, .03), (.03, .08)), max_owners=1)
_COORDINATED = EditGroup((0, 1), ((.04, .10), (.100000001, .17)), min_owners=2, norm="rms",
                         realized_norm=_spatial_distance)
_POWER = EditGroup((2,), ((.05, .05), (.15, .15)), min_owners=2)
_MIXED_POWER = replace(_POWER, radii=((.045, .055), (.14, .16)))
FAMILIES = (
    InterventionFamily("local_displacement", (_LOCAL,)),
    InterventionFamily("coordinated_displacement", (_COORDINATED,)),
    InterventionFamily("power_exchange", (_POWER,), ("conserved",)),
    InterventionFamily("coordinated_displacement_and_power", (_COORDINATED, _MIXED_POWER), ("conserved", "bounded")),
)


def applicable_families(space):
    """A missing editable attribute removes its intervention stratum."""
    return tuple(family for family in FAMILIES
                 if all(np.count_nonzero(space.free[:, group.axes].any(1)) >= group.min_owners
                        for group in family.groups))


def thermal_intervention_space(source, required_sites=()):
    """Use the original Thermal analytic projection, permissions and geometry checks."""
    members = np.asarray(source["members"], dtype=float)
    locked = np.asarray(source["locked_axes"], dtype=bool)
    surviving = np.asarray(source["locked_survival"], dtype=bool)
    count = len(members)
    keep = np.arange(SLOTS) < count
    required = XY[np.asarray(required_sites, dtype=int)]
    total = float(members[:, 2].sum())
    conserved_row = np.broadcast_to([0., 0., 1.], members.shape)
    fixed_source = source["power_mode"] == "fixed"
    base_policy = {**source, "locked_axes": locked, "locked_survival": surviving, "allowed_counts": (count,)}

    def realize_trial(trial, active, law):
        fixed = fixed_source or law == "conserved"
        policy = ({**base_policy, "power_mode": "fixed", "power_bounds": (total, total)} if fixed else base_policy)
        trial_slots = np.pad(trial, ((0, SLOTS - count), (0, 0)))
        active_slots = np.pad(active, ((0, SLOTS - count), (0, 0)))
        try:
            proposed = project(policy, keep, active_slots, trial_slots)[:count]
        except ValueError as exc:
            return None, False, str(exc)
        result = realize(members, source["member_ids"], keep[:count], active, proposed, fixed_total=total if fixed else None,
                         required_xy=required, locked=locked, must_keep=surviving, allowed_counts=(count,),
                         power_bounds=policy["power_bounds"])
        return result["members"], bool(result["repair_steps"]), result["reason"]

    return InterventionSpace(
        members, ~locked, RANGE, LOWER, UPPER, realize_trial,
        lambda values: physical_identity(values, source["reynolds"], unordered=True),
        lambda left, right: separation(left, right)["distance"],
        equalities=(conserved_row,) if fixed_source else (), conserved_equalities=(conserved_row,),
    )


def intervention_supports(source, ordinal, *, required_sites=None, seed=SEED):
    """Pick clear construction supports from original inputs before any child reads."""
    if required_sites is not None:
        sites = tuple(sorted(set(map(int, required_sites))))
        if not sites or min(sites) < 0 or max(sites) >= len(XY):
            raise ValueError("Supplied audit supports must be valid native Thermal sites")
        return (sites,)
    windows, left, right, excluded = _window_pool()
    if excluded:
        raise ValueError("Reserved windows cannot be used for training interventions")
    pairs = training_window_pairs(source, ordinal, seed=seed)
    return tuple(tuple(np.sort(np.r_[windows[left[index]], windows[right[index]]])) for index in pairs) or ((),)


def thermal_balanced_slots(source, ordinal, *, first_slot, count, excluded=(), required_sites=None, seed=SEED):
    supports = intervention_supports(source, ordinal, required_sites=required_sites, seed=seed)
    seen = set(excluded)
    for slot in range(first_slot, first_slot + count, 2):
        sites = supports[(slot // 2) % len(supports)]
        space = thermal_intervention_space(source, sites)
        families = applicable_families(space)
        for proposal in balanced_interventions(space, families, (seed, ordinal), first_slot=slot, count=2, excluded=seen):
            if proposal.identity is not None:
                seen.add(proposal.identity)
            yield proposal, sites


def thermal_targeted_slot(source, ordinal, slot, preceding, components, *, spatial_components=(), supports=None,
                          excluded=(), seed=SEED):
    supports = supports or intervention_supports(source, ordinal, seed=seed)
    sites = supports[(slot // 2) % len(supports)]
    space = thermal_intervention_space(source, sites)
    return targeted_intervention(space, applicable_families(space), (seed, ordinal), slot, preceding, components,
                                 spatial_components=spatial_components, excluded=excluded), sites


def intervention_record(source, ordinal, slot, sites, *, prefix="round11"):
    record = {
        "attempt_id": f"{prefix}:{source['capture_id']}:slot_{slot.slot:02d}",
        "source_id": source["source_id"], "source_index": ordinal, "slot": slot.slot, "family": slot.family,
        "resource_law": slot.law, "intended_size_regime": slot.regime, "sign": slot.sign,
        "reynolds": source["reynolds"], "member_ids": source["member_ids"], "legal": slot.values is not None,
        "static_attempts": slot.static_attempts, "geometry_repaired": slot.repaired, "rejections": slot.rejections,
        "read_strategy": slot.read_strategy, "targeted_search": slot.selection, "construction_sites": list(map(int, sites)),
    }
    if slot.values is None:
        return record
    members = np.asarray(source["members"], dtype=float)
    distance = separation(members, slot.values)
    total_change = float(slot.values[:, 2].sum() - members[:, 2].sum())
    fixed = slot.law == "conserved" or source["power_mode"] == "fixed"
    if (static_failures(slot.values, required_xy=XY[np.asarray(sites, int)],
                        fixed_total=float(members[:, 2].sum()) if fixed else None)
            or slot.identity != physical_identity(slot.values, source["reynolds"], unordered=True)):
        raise ValueError("The realized intervention no longer matches its static checks")
    return {**record, "physical_id": slot.identity, "members": slot.values.tolist(),
            "nominal_normalized_motion": slot.nominal.tolist(),
            "executed_normalized_motion": ((slot.values - members) / RANGE).tolist(),
            "executed_spatial_distance": distance["spatial"], "executed_joint_distance": distance["distance"],
            "total_power_change": total_change, "exactly_conserved": abs(total_change) <= POWER_ATOL}
