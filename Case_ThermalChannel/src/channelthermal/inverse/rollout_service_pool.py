"""Construct equal-cap Thermal candidate pools using only the current public read."""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

from .local_assembly import MEMBER_HIGH, MEMBER_LOW
from .response_motion import response_step
from .response_motion_terms import number_records
from .transport_geometry import MEMBER_RANGE, MoveResult


@dataclass(frozen=True)
class Candidate:
    slot: str
    radius: float
    move: MoveResult | None
    source: str = "deterministic"
    duplicate_of: str | None = None
    rejected_proposal: dict | None = None

    @property
    def members(self):
        return None if self.move is None else self.move.members

    @property
    def eligible(self):
        return self.members is not None and self.duplicate_of is None

    def to_record(self):
        return {
            "slot": self.slot,
            "radius": self.radius,
            "source": self.source,
            "eligible": self.eligible,
            "members": None if self.members is None else self.members.tolist(),
            "duplicate_of": self.duplicate_of,
            "geometry": None if self.move is None else self.move.to_record(),
            "rejected_proposal": self.rejected_proposal,
        }


def operation_changes(terms, coeff, motions, free):
    """Contract only requested field rows using executed, normalized displacements."""
    linear = terms.response_rows(coeff[0], free)
    result = np.einsum("tma,kma->kt", linear, motions)
    if len(coeff) == 2:
        even = terms.response_rows(coeff[1], free)
        result += np.einsum("tma,kma->kt", even, np.square(motions))
    return result


def _exchange(geometry, members, radius, response, terms):
    """Choose the parent's best available equal-power debit and credit."""
    order = sorted(np.flatnonzero(geometry.free[:, 2]), key=lambda index: str(geometry.member_ids[index]))
    if len(order) < 2:
        return None
    donors, recipients = np.array(list(permutations(order, 2))).T
    amounts = np.minimum(
        np.minimum(members[donors, 2] - MEMBER_LOW[2], MEMBER_HIGH[2] - members[recipients, 2]),
        radius * MEMBER_RANGE[2],
    )
    shifts = (response[:, recipients, 2] - response[:, donors, 2]).T * (amounts / MEMBER_RANGE[2])[:, None]
    distances = np.linalg.norm(terms.exact.violation(terms.values + shifts), axis=1)
    for index in np.argsort(distances, kind="stable"):
        if amounts[index] <= 1e-10:
            continue
        candidate = members.copy()
        candidate[donors[index], 2] -= amounts[index]
        candidate[recipients[index], 2] += amounts[index]
        if not geometry.check(candidate)[1]:
            return candidate
    return None


def _same_layout(left, right):
    return np.max(np.abs((left - right) / MEMBER_RANGE), initial=0.0) <= 1e-10


def _duplicate(members, pool):
    if members is None:
        return None
    return next((other.slot for other in pool if other.eligible and _same_layout(members, other.members)), None)


def _decoded(geometry, members, slot, proposed, radius, previous):
    move = None if proposed is None else geometry.move(members, proposed, step_fraction=radius)
    duplicate = None if move is None else _duplicate(move.members, previous)
    return Candidate(slot, radius, move, duplicate_of=duplicate)


def expanded_pool(geometry, observation, observations, coeff, radius, mode):
    """Hold plus full, half, exchange, wide and both signed alternative moves."""
    members = observation.members

    def solve(cap):
        return response_step(
            geometry,
            members,
            observations,
            observation.fields,
            observation.valid,
            coeff[0],
            step_fraction=cap,
            mode=mode,
        )

    full = solve(radius)
    wide_radius = min(0.06, 2.0 * radius)
    wide = solve(wide_radius)
    half = None if full.members is None else members + 0.5 * (full.members - members)
    response = full.terms.response_rows(coeff[0], geometry.free)
    alternative = radius * np.clip(mode, -1.0, 1.0) * MEMBER_RANGE
    specifications = (
        ("hold", members, 0.0),
        ("full", full.members, radius),
        ("half", half, radius / 2.0),
        ("power_exchange", _exchange(geometry, members, radius, response, full.terms), radius),
        ("wide", wide.members, wide_radius),
        ("signed_alternative_positive", members + alternative, radius),
        ("signed_alternative_negative", members - alternative, radius),
    )
    pool = []
    for slot, raw, cap in specifications:
        pool.append(_decoded(geometry, members, slot, raw, cap, pool))
    return full.terms, pool, {"full": full.audit, "wide": wide.audit}


def proposed_pool(geometry, members, pool, model, encoding, seed, depth):
    """Replace equal-cap alternatives, retaining their deterministic move if unavailable."""
    result = list(pool)
    for index, candidate in enumerate(pool):
        if not candidate.slot.startswith("signed_alternative") or not candidate.eligible:
            continue
        slot_seed = int(np.random.SeedSequence((seed, depth, index)).generate_state(1, dtype=np.uint64)[0])
        (move,) = model.proposal_moves(encoding, geometry, members, radius=candidate.radius, count=1, seed=slot_seed)
        # Check against still-reserved deterministic slots as well as earlier replacements.
        replacement = Candidate(
            candidate.slot,
            candidate.radius,
            move,
            "learned",
            _duplicate(move.members, result[:index] + result[index + 1 :]),
        )
        if replacement.eligible:
            result[index] = replacement
        else:
            result[index] = Candidate(
                candidate.slot, candidate.radius, candidate.move, rejected_proposal=replacement.to_record()
            )
    return result


def forecast_records(terms, changes):
    values = terms.values + changes
    return [
        None
        if not np.isfinite(row).all()
        else {
            "predicted_change": number_records(change),
            **terms.gaps(row),
            "predicted_gain": terms.distance() - terms.distance(row),
        }
        for row, change in zip(values, changes, strict=True)
    ]
