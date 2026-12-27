"""Generate internal, request-independent motions in an existing edit chart."""

from dataclasses import dataclass
from zlib import crc32

import numpy as np
import torch


PROBE_AMPLITUDES = (-.25, .25, -1., 1.)
PROBE_LANES = 12


@dataclass(frozen=True)
class RealizedMotions:
    """Actual displacements in the binding's fixed response scales and legality."""

    actions: torch.Tensor
    physical: np.ndarray
    legal: np.ndarray
    tangent: np.ndarray | None = None


@dataclass(frozen=True)
class FiniteMotions:
    """Keep requested slots and their mapping onto distinct physical motions."""

    realized: RealizedMotions
    index: np.ndarray
    share: np.ndarray
    lane: np.ndarray
    amplitude: np.ndarray
    repeated: np.ndarray

    @property
    def buffer_bytes(self):
        arrays = (self.realized.physical, self.realized.legal, self.index, self.share,
                  self.lane, self.amplitude, self.repeated)
        if self.realized.tangent is not None:
            arrays += (self.realized.tangent,)
        return sum(array.nbytes for array in arrays) + self.realized.actions.untyped_storage().nbytes()


def prescribed_joint_directions(source):
    """The two historical random joint directions in the free chart."""
    owners, axes = source.free.shape
    group = np.array([
        [np.random.default_rng([20261224, ordinal, crc32(str(member).encode())]).standard_normal(axes)
         for member in source.member_ids]
        for ordinal in range(2)
    ]).reshape(2, owners * axes) @ source.projector
    norm = np.linalg.norm(group, axis=1, keepdims=True)
    return group / np.maximum(norm, 1.e-14)


def finite_motions(source, motion_map):
    """Return four probes per free axis and eight coordinated probes."""
    owners, axes = source.free.shape
    free = np.flatnonzero(source.free.ravel())
    if source.rank == 0:
        free = np.empty(0, dtype=int)
    directions = source.projector[:, free].T
    if source.rank:
        # Normalize the projected directions so ordering and the number of
        # locked coordinates do not change their amplitude in the free chart.
        directions = np.concatenate((directions, prescribed_joint_directions(source)))
    amplitudes = np.asarray(PROBE_AMPLITUDES)
    chart = (directions[:, None] * amplitudes[None, :, None]).reshape(-1, owners, axes)
    realized = motion_map.realize(torch.from_numpy(chart))
    actual = realized.actions.detach().cpu().numpy()
    magnitude = np.abs(actual).sum((1, 2))
    live = (magnitude > 0.) & realized.legal

    locations = np.flatnonzero(live)
    keep = np.empty(0, dtype=int)
    index = np.full(len(chart), -1, dtype=int)
    repeated = np.zeros(len(chart), dtype=bool)
    if len(locations):
        _, first, inverse = np.unique(realized.physical[locations].reshape(len(locations), -1), axis=0,
                                      return_index=True, return_inverse=True)
        order = np.argsort(first)
        slots = np.argsort(order)
        index[locations] = slots[inverse]
        keep = locations[first[order]]
        repeated[locations] = True
        repeated[keep] = False

    share = np.abs(actual) / np.where(magnitude > 0., magnitude, 1.)[:, None, None]
    slot = np.arange(len(chart))
    base = slot % 4
    lane = (base // 2 * 2)[:, None, None] + np.where(actual == 0., (base % 2)[:, None, None], actual > 0.)
    # A compensated single-axis proposal has the same four signed amplitudes
    # as a direct probe, with a separate lane and shared group attribution.
    compensated = np.count_nonzero(actual, axis=(1, 2)) > 1
    coordinated = slot >= 4 * len(free)
    lane += np.where(coordinated, 8, 4 * compensated)[:, None, None]
    if len(free):
        # Even a zero or a clipped probe carries a missing/repeated marker on
        # its own axis. A compensated direction is credited by participation.
        absent = (magnitude == 0.) & (slot < 4 * len(free))
        share.reshape(len(share), -1)[slot[absent], free[slot[absent] // 4]] = 1.
    tangent = None if realized.tangent is None else realized.tangent[keep]
    return FiniteMotions(RealizedMotions(realized.actions[keep], realized.physical[keep], realized.legal[keep], tangent),
                         index, share.astype('f'), lane, np.broadcast_to(amplitudes, (len(directions), 4)).ravel(),
                         repeated)
