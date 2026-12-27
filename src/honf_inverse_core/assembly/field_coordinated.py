"""Use shared physical receivers to allocate a fixed number of joint edit probes."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .field_finite_motion import PROBE_AMPLITUDES, prescribed_joint_directions


def shared_receiver_affinity(source, sites, mass):
    """Weight co-membership by the requested physical mass reaching each receiver.

    The incoming mass includes the site's quadrature and absolute coefficient.
    The two incident member weights come from the same prepared observation.
    """
    sites = np.asarray(sites, dtype=int)
    mass = np.asarray(mass, dtype=float)
    if (sites.ndim != 1 or sites.shape != mass.shape or not np.isfinite(mass).all()
            or np.any(mass < 0.) or np.any(sites < 0) or np.any(sites >= len(source.position))):
        raise ValueError("Expected nonnegative finite mass at each addressed site")
    index, receiver, _, weights = source.effect_paths(sites)
    incidence = np.asarray(source.effect_incidence, dtype=float)
    active_mass = np.bincount(receiver, weights=mass[index] * weights, minlength=len(incidence))
    affinity = incidence.T @ (active_mass[:, None] * incidence)
    np.fill_diagonal(affinity, 0.)
    return affinity


@dataclass(frozen=True)
class CoordinatedProbes:
    """Two normalized directions with the same four signed scales per direction."""

    pair: tuple[int, int] | None
    motions: np.ndarray
    fallback: bool

    def triplet(self, slot):
        """Return both component offers and their sum before case-specific realization."""
        if self.pair is None:
            raise ValueError("No shared receiver identified two independent components")
        joint = self.motions[slot]
        first = np.zeros_like(joint)
        first[self.pair[0]] = joint[self.pair[0]]
        return np.stack((first, joint - first, joint))


def isolated_axes(source):
    """Axes that one member can move alone without breaking a linear conservation law."""
    leverage = np.diag(source.projector).reshape(source.free.shape)
    return source.free & (leverage >= 1. - 1.e-12)


def coordinated_probes(source, affinity, signed_effect):
    """Use co-presence to select owners and signed isolated effects to move them.

    The signed input is each coordinate's measured or forecast slope projected
    onto the desired row change. An isolated component must itself respect
    linear locks and conservation. Nonlinear validity is checked by the case.
    """
    owners, axes = source.free.shape
    affinity = np.asarray(affinity, float)
    effect = np.asarray(signed_effect, float)
    if (affinity.shape != (owners, owners) or not np.isfinite(affinity).all()
            or (affinity < 0.).any() or not np.allclose(affinity, affinity.T)
            or effect.shape != (owners, axes) or not np.isfinite(effect).all()):
        raise ValueError("Expected symmetric nonnegative affinities and finite signed axis effects")
    isolated = effect * isolated_axes(source)
    ids = sorted(range(owners), key=lambda i: str(source.member_ids[i]))
    active = [i for i in ids if np.linalg.norm(isolated[i]) > 1.e-12]
    pair = max(combinations(active, 2), key=lambda ij: affinity[ij], default=None)
    if pair is None or affinity[pair] <= 0.:
        pair = None
        directions = prescribed_joint_directions(source)
    else:
        directions = np.zeros((2, owners, axes))
        directions[:, list(pair)] = isolated[list(pair)]
        directions[1, pair[1]] *= -1.
        directions = directions.reshape(2, -1) @ source.projector
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    trials = directions[:, None] * np.asarray(PROBE_AMPLITUDES)[None, :, None]
    return CoordinatedProbes(pair, trials.reshape(-1, owners, axes), pair is None)
