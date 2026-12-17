"""Thermal action features and public inference for scoring and proposing motions."""

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
import torch

from honf_inverse_core.assembly.action_network import (
    PROPOSER_CONFIGURATIONS,
    SCORER_CONFIGURATIONS,
    ActionProposer,
    ActionScorer,
)
from honf_inverse_core.assembly.response_network import STATE_KEYS

from .assembly_bank import FIELD_CHANNELS, MEMBER_HIGH, MEMBER_LOW
from .local_assembly import LOCAL_COUNTS
from .response_inputs import DIMENSIONS, encode_state, stack_batch
from .response_model import ResponseModel
from .response_motion_terms import compile_response_terms
from .transport_geometry import MEMBER_RANGE
from .transport_observations import AXES

CAPACITY = max(LOCAL_COUNTS)
TERM_DIM = 12 + len(FIELD_CHANNELS)
OFFSET_DIM = 6
ENCODER_WIDTH = 128
_FROZEN_INPUTS = tuple(name for name in STATE_KEYS if name != "free")


def build_head(configuration, seed, device):
    """Initialize each matched pair identically without consuming the trainer's RNG."""
    dimensions = {
        "axes": DIMENSIONS["axes"],
        "encoder_width": ENCODER_WIDTH,
        "member_dim": DIMENSIONS["member_dim"],
        "term_dim": TERM_DIM,
        "offset_dim": OFFSET_DIM,
    }
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if configuration in SCORER_CONFIGURATIONS:
            head = ActionScorer(**dimensions)
        elif configuration in PROPOSER_CONFIGURATIONS:
            head = ActionProposer(exchange_axis=2, **dimensions)
        else:
            raise ValueError(f"Unknown Thermal action configuration {configuration!r}")
    return head.to(device)


@torch.no_grad()
def encode_frozen(parent, observations, controls, free_masks):
    """Encode each current observation once; captured organization is not part of these fits."""
    if parent.capture:
        raise ValueError("The action fits inherit the field-only response encoder")
    rows = [
        encode_state(obs, re, free, parent.normalization["physical"], capacity=CAPACITY)
        for obs, re, free in zip(observations, controls, free_masks, strict=True)
    ]
    batch = stack_batch(rows, parent.device)
    members, queries, _ = parent.network.encode(*(batch[name] for name in _FROZEN_INPUTS))
    if members.shape[-1] != ENCODER_WIDTH:
        raise ValueError("The inherited field encoder has an unexpected feature width")
    features = {
        "encoded_members": members,
        "public_members": batch["members"],
        "active": batch["active"],
        "free": batch["free"],
    }
    return features, queries


def request_features(observations, observation, request, queries, terms, *, capacity):
    """Use exact original bands, the just-read values, and the requested observation coordinates."""
    public_terms = np.zeros((capacity, TERM_DIM), dtype=np.float32)
    offsets = np.zeros((CAPACITY, capacity, 2, OFFSET_DIM // 2), dtype=np.float32)
    supports = np.zeros((capacity, 2), dtype=np.int64)
    support_mask = np.zeros_like(supports, dtype=bool)
    members = observation.members[:, :2] / AXES
    rows = observations.rows(request)
    for index, (term, score, (channel, indices, scale)) in enumerate(
        zip(request.terms, terms.scores, rows, strict=True)
    ):
        origin = 0.0 if len(indices) == 2 else observations.offset[channel]
        known = score["value"] is not None
        current = score["value"] if known else origin
        lower, upper = terms.exact.lower[index], terms.exact.upper[index]
        has_lower, has_upper = np.isfinite(lower), np.isfinite(upper)
        public_terms[index, :12] = (
            known,
            score["met"],
            has_lower,
            has_upper,
            has_lower and (term.value is not None or term.lower_closed),
            has_upper and (term.value is not None or term.upper_closed),
            (current - origin) / scale,
            (lower - current) / scale if has_lower else 0.0,
            (upper - current) / scale if has_upper else 0.0,
            score["normalized_violation"] or 0.0,
            scale / observations.scale[channel],
            len(indices) == 2,
        )
        public_terms[index, 12 + channel] = 1.0
        for role, position in enumerate(indices):
            supports[index, role] = position
            support_mask[index, role] = True
            relative = members - observations.coordinates[position]
            offsets[: len(members), index, role] = np.column_stack((relative, np.linalg.norm(relative, axis=-1)))
    device = queries.device
    present = torch.as_tensor(support_mask, device=device)
    gathered = queries[torch.as_tensor(supports, device=device)]
    return {
        "encoded_supports": torch.where(present[..., None], gathered, 0.0),
        "public_terms": torch.as_tensor(public_terms, device=device),
        "support_offsets": torch.as_tensor(offsets.reshape(CAPACITY, capacity, OFFSET_DIM), device=device),
        "term_mask": present.any(dim=1),
    }


def prepare_action_data(parent, bank_path, device):
    """Pack a verified bank with the same state and request encoding used in public inference."""
    from .action_data import prepare_action_data as pack

    return pack(parent, bank_path, device)


def _exchange_motion(proposal, members, free, radius):
    """Allocate a legal two-member power swap using the model's relative power preferences."""
    plus = np.minimum(radius, (MEMBER_HIGH[2] - members[:, 2]) / MEMBER_RANGE[2])
    minus = np.minimum(radius, (members[:, 2] - MEMBER_LOW[2]) / MEMBER_RANGE[2])
    up, down = np.nonzero(free[:, 2] & (plus > 0))[0], np.nonzero(free[:, 2] & (minus > 0))[0]
    result = np.zeros_like(proposal)
    if len(up) and len(down):
        advantage = (proposal[up, 2, None] - proposal[None, down, 2]) / 2
        amount = np.minimum(np.minimum(plus[up, None], minus[None, down]), advantage)
        amount[up[:, None] == down[None, :]] = 0.0
        best = np.unravel_index(np.argmax(amount), amount.shape)
        if amount[best] > 0.0:
            result[up[best[0]], 2] = amount[best]
            result[down[best[1]], 2] = -amount[best]
    return result


@dataclass(frozen=True)
class ActionModel:
    parent: ResponseModel
    head: ActionScorer | ActionProposer

    @torch.no_grad()
    def encode(self, observation, geometry):
        """Cache the current public state for all candidates at one paid stage."""
        if tuple(observation.member_ids) != geometry.member_ids:
            raise ValueError("Current observation and public geometry use different member orders")
        request = geometry.request
        observations = self.parent.observations
        terms = compile_response_terms(observations, request, observation.fields, observation.valid)
        frozen, queries = encode_frozen(self.parent, [observation], [request.re], [geometry.free])
        requested = request_features(observations, observation, request, queries[0], terms, capacity=len(request.terms))
        device = next(self.head.parameters()).device
        features = {**frozen, **{key: values[None] for key, values in requested.items()}}
        return self.head.condition({key: value.to(device) for key, value in features.items()})

    @torch.no_grad()
    def score(self, encoding, normalized_executed_motions):
        """Score motions in member-range units, in candidate input order."""
        motion = np.asarray(normalized_executed_motions, dtype=np.float32)
        if motion.ndim != 3 or motion.shape[1] > CAPACITY or motion.shape[2] != DIMENSIONS["axes"]:
            raise ValueError("Require candidate, member and physical-axis dimensions for the realized motions")
        padded = np.pad(motion, ((0, 0), (0, CAPACITY - motion.shape[1]), (0, 0)))
        tensor = torch.as_tensor(padded, device=encoding.members.device)
        return self.head(encoding, tensor[None])[0].cpu().numpy()

    @torch.no_grad()
    def proposal_moves(self, encoding, geometry, members, *, radius, count, seed, exchange=False, roundtrip=None):
        """Generate and decode exactly one motion per allocated proposal slot, with no teacher reads."""
        if not np.isfinite(radius) or radius <= 0.0 or count < 0:
            raise ValueError("Proposal sampling requires a positive finite radius and nonnegative candidate count")
        members = np.asarray(members, dtype=float)
        axes = DIMENSIONS["axes"]
        noise = np.zeros((1, count, CAPACITY, axes), dtype=np.float32)
        for index, member_id in enumerate(geometry.member_ids):
            key = repr((int(seed), member_id)).encode("utf-8")
            entropy = int.from_bytes(blake2b(key, digest_size=16).digest(), "little")
            noise[0, :, index] = np.random.default_rng(entropy).standard_normal((count, axes))
        device = encoding.members.device
        radii = torch.full((1, count), radius, dtype=encoding.members.dtype, device=device)
        exchanges = torch.full((1, count), exchange, dtype=torch.bool, device=device)
        moves = self.head.sample(encoding, torch.as_tensor(noise, device=device), radii, exchanges)
        proposals = np.clip(moves[0, :, : len(members)].cpu().numpy().astype(float), -radius, radius)
        if exchange:
            proposals = [_exchange_motion(motion, members, geometry.free, radius) for motion in proposals]
        return tuple(
            geometry.move(members, members + motion * MEMBER_RANGE, step_fraction=radius, roundtrip=roundtrip)
            for motion in proposals
        )

    def propose(self, encoding, geometry, members, **options):
        """Return the decoded legal layouts from the allocated draws."""
        moves = self.proposal_moves(encoding, geometry, members, **options)
        layouts = [move.members for move in moves if move.failure is None]
        return np.asarray(layouts, dtype=float).reshape(-1, *np.asarray(members).shape)
