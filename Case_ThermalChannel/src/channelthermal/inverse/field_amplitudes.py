"""Joint position and resource radii for Thermal direction comparisons."""

import numpy as np

from honf_inverse_core.assembly.field_amplitudes import group_radii, prescribe_radii, radii_match

from .field_correction import projected_draws
from .inventory_encoding import SLOTS
from .inventory_geometry import RANGE
from .joint_chart import chart

GROUPS = ((0, 1), (2,))


def thermal_radii(source, members):
    return group_radii(np.asarray(members) - source['members'], RANGE, GROUPS)


def unavailable_stage(reason):
    return dict(members=None, physical_id=None, legal=False, reason=reason, failures=[reason])


def prescribed_draws(source, hard, scales, directions, assignments, *, first_slot=0):
    """The FP64 chart handles projection and locks for both blind and learned inputs."""
    count = len(source['members'])
    active = np.zeros((SLOTS, 3), bool)
    active[:count] = ~np.asarray(source['locked_axes'], bool)
    final = np.arange(SLOTS) < count
    _, projector = chart(source, final, active, scales)
    output = []
    for slot, (direction, assigned) in enumerate(zip(directions, assignments, strict=True), first_slot):
        motion = np.zeros_like(active, dtype=float)
        motion[:count] = direction[:count]
        standardized = (projector @ motion.ravel()).reshape(motion.shape)
        delta = standardized[:count] * scales[:count]
        chosen = None if assigned is None else prescribe_radii(delta, RANGE, GROUPS, assigned)
        record, = projected_draws(source, hard, scales,
                                  [np.zeros_like(delta) if chosen is None else chosen / scales[:count]],
                                  first_slot=slot)
        record.update(assigned_radii=assigned, direction_radii=group_radii(delta, RANGE, GROUPS).tolist())
        if chosen is None:
            record['initial'] = unavailable_stage('no_matching_radii' if assigned is None else 'zero_direction')
        else:
            stage = record['initial']
            actual = thermal_radii(source, stage['members'])
            record.update(mapped_radii=actual.tolist(), nominal_radii=group_radii(chosen, RANGE, GROUPS).tolist())
            if not radii_match(actual, assigned):
                record['failed_projection'] = stage
                record['initial'] = unavailable_stage('amplitude_changed')
        output.append(record)
    return output
