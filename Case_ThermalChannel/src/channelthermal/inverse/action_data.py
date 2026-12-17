"""Pack the shared rollout bank into fixed Thermal action menus and supervisory labels."""

from collections import Counter
from hashlib import blake2b
from itertools import islice
from types import SimpleNamespace

import numpy as np
import torch

from honf_inverse_core.assembly.action_network import MOTION_SCALE

from .action_model import CAPACITY, encode_frozen, request_features
from .response_motion_terms import compile_response_terms, field_validity
from .transport_geometry import MEMBER_RANGE, TransportGeometry

_ENCODER_CHUNK = 32
_SPLITS = ("train", "validation")
_VISITED_HOLDOUT_KEY = b"thermal_action_visited_holdout_v1"


def _held_visited(menu):
    if menu["depth"] <= 0 or menu["response_group"] is not None:
        return False
    digest = blake2b(menu["menu_id"].encode("utf-8"), key=_VISITED_HOLDOUT_KEY, digest_size=8).digest()
    return int.from_bytes(digest, "little") % 10 == 0


def _split_candidates(menu):
    if _held_visited(menu):
        return {"train": [], "validation": menu["candidates"]}
    split = {key: [] for key in _SPLITS}
    for candidate in menu["candidates"]:
        name = "validation" if candidate.get("validation", menu.get("validation", False)) else "train"
        split[name].append(candidate)
    return split


def _available_menus(menus):
    for menu in menus:
        if menu["requests"] and menu["state"]["fields"] is not None and menu["state"]["valid"] is not None:
            split = _split_candidates(menu)
            if any(split.values()):
                yield menu, split


def _observation(menu, observations):
    state = menu["state"]
    members = np.asarray(state["members"], dtype=float)
    fields = np.asarray(state["fields"], dtype=float)
    valid = field_validity(fields, state["valid"])
    ids = tuple(menu.get("member_ids", (f"module:{index}" for index in range(len(members)))))
    obs = SimpleNamespace(
        members=members,
        member_ids=ids,
        fields=fields,
        valid=valid,
        positions=observations.compiler.positions,
        shares=None,
    )
    return obs, np.asarray(menu.get("free", np.ones_like(members, dtype=bool)), dtype=bool)


def _candidate_labels(observations, obs, geometry, before, request_id, candidates, width):
    """Gather exact interval order and distinguish observed continuations from unknown ones."""
    labels = {
        "motion": np.zeros((width, CAPACITY, 3), dtype=np.float32),
        "radius": np.full(width, MOTION_SCALE, dtype=np.float32),
        "exchange": np.zeros(width, dtype=bool),
        "immediate_gain": np.zeros(width, dtype=np.float32),
        "immediate_known": np.zeros(width, dtype=bool),
        "immediate_useful": np.zeros(width, dtype=bool),
        "immediate_utility_known": np.zeros(width, dtype=bool),
        "immediate_flow_weight": np.zeros(width, dtype=np.float32),
        "interval_order": np.full(width, -1, dtype=np.int64),
        "continuation_useful": np.zeros(width, dtype=bool),
        "continuation_utility_known": np.zeros(width, dtype=bool),
        "continuation_flow_weight": np.zeros(width, dtype=np.float32),
    }
    members = obs.members
    ranking = {}
    before_distance = before.distance()
    if not before.measurable or geometry.check(members)[1]:
        return labels

    for index, candidate in enumerate(candidates):
        family = candidate["family"]
        end = candidate.get("members")
        attempted = candidate.get("proposed_members") if end is None else end
        if attempted is None:
            continue
        layout = np.asarray(attempted, dtype=float)
        if layout.shape != members.shape or not np.isfinite(layout).all():
            raise ValueError("A FIT proposal must follow its source's finite member records")
        motion = (layout - members) / MEMBER_RANGE
        labels["motion"][index, : len(members)] = motion
        radius = candidate.get("radius")
        if radius is not None and radius > 0.0:
            labels["radius"][index] = radius
        labels["exchange"][index] = family == "exchange"

        hard_negative = (end is None and candidate.get("status") == "geometry_failed") or (
            end is not None and (bool(geometry.check(layout)[1]) or (motion[~geometry.free] != 0.0).any())
        )
        hold = end is not None and np.array_equal(layout, members)
        if hard_negative or hold:
            labels["immediate_utility_known"][index] = True
            labels["continuation_utility_known"][index] = True
        if end is None or hard_negative:
            continue

        after = None
        measured = candidate.get("fields") is not None and candidate.get("valid") is not None
        if measured:
            after = compile_response_terms(observations, geometry.request, candidate["fields"], candidate["valid"])
        native_pass = False
        if after is not None and after.measurable:
            distance = after.distance()
            gain = before_distance - distance
            labels["immediate_known"][index] = True
            labels["immediate_gain"][index] = gain
            labels["immediate_utility_known"][index] = True
            if gain > 0.0 and not hold:
                labels["immediate_useful"][index] = True
                labels["immediate_flow_weight"][index] = 1.0
            worst = float(after.exact.violation().max())
            native_pass = after.success and candidate["native_verified"]
            if native_pass:
                ranking[index] = (0, 0.0, 0.0)
            elif not after.success and (candidate["native_verified"] or worst > 0.0):
                ranking[index] = (1, worst, distance)

        if hold:
            continue
        witness = candidate.get("continuation", {}).get(request_id)
        if native_pass or witness is not None:
            labels["continuation_utility_known"][index] = True
            if native_pass or witness["hit"]:
                remaining = 0 if native_pass else witness["remaining"]
                if not isinstance(remaining, int) or remaining < 0:
                    raise ValueError("A verified continuation must record its remaining paid reads")
                labels["continuation_useful"][index] = True
                labels["continuation_flow_weight"][index] = 1.0 / (1 + remaining)

    order = {key: value for value, key in enumerate(sorted(set(ranking.values())))}
    for index, key in ranking.items():
        labels["interval_order"][index] = order[key]
    return labels


def _write_row(target, cursor, features, labels, rows, device):
    row = {**features, **{key: torch.from_numpy(value) for key, value in labels.items()}}
    if not target:
        for key, value in row.items():
            target[key] = torch.empty((rows, *value.shape), dtype=value.dtype, device=device)
    for key, value in row.items():
        target[key][cursor].copy_(value)


def _label_counts(labels, candidates):
    known = labels["interval_order"]
    compared = known[known >= 0]
    ranks = (compared[:, None] < compared[None, :]).sum()
    return {
        "candidates": len(candidates),
        "immediate_measured": int(labels["immediate_known"].sum()),
        "immediate_useful": int(labels["immediate_useful"].sum()),
        "immediate_utility_known": int(labels["immediate_utility_known"].sum()),
        "rankable_candidates": len(compared),
        "rank_pairs": int(ranks),
        "continuation_utility_known": int(labels["continuation_utility_known"].sum()),
        "continuation_useful": int(labels["continuation_useful"].sum()),
    }


@torch.no_grad()
def prepare_action_data(parent, bank_path, device):
    from .rollout_bank import iter_menus

    row_counts = Counter()
    held_menu_ids = []
    term_width = candidate_width = 0
    for menu, split in _available_menus(iter_menus(bank_path)):
        if _held_visited(menu):
            held_menu_ids.append(menu["menu_id"])
        term_width = max(term_width, max(len(request["terms"]) for request in menu["requests"].values()))
        for name, candidates in split.items():
            if candidates:
                row_counts[name] += len(menu["requests"])
                candidate_width = max(candidate_width, len(candidates))
    if not all(row_counts[name] for name in _SPLITS) or not term_width:
        raise ValueError("The shared FIT rollout bank needs labeled action menus in both training and validation")

    tensors = {name: {} for name in _SPLITS}
    identity = {name: [] for name in _SPLITS}
    coverage = {name: Counter() for name in _SPLITS}
    depth_counts = {name: {} for name in _SPLITS}
    observations = parent.observations
    menus = _available_menus(iter_menus(bank_path))
    encoded = 0
    while chunk := list(islice(menus, _ENCODER_CHUNK)):
        cases = [_observation(menu, observations) for menu, _ in chunk]
        states, free_masks = zip(*cases, strict=True)
        frozen, queries = encode_frozen(parent, states, [menu["re"] for menu, _ in chunk], free_masks)
        encoded += len(chunk)
        for index, ((menu, split), observation, free) in enumerate(zip(chunk, states, free_masks, strict=True)):
            frozen_state = {key: value[index] for key, value in frozen.items()}
            for request_id, raw_request in menu["requests"].items():
                request = observations.compiler.parse(raw_request)
                if request.re != menu["re"] or request.count != len(observation.members):
                    raise ValueError(f"Public controls differ from the current rollout menu {menu['menu_id']}")
                geometry = TransportGeometry.from_request(
                    observations.compiler, request, member_ids=observation.member_ids, free=free
                )
                before = compile_response_terms(observations, request, observation.fields, observation.valid)
                requested = request_features(
                    observations, observation, request, queries[index], before, capacity=term_width
                )
                features = {**frozen_state, **requested}
                for name, candidates in split.items():
                    if not candidates:
                        continue
                    labels = _candidate_labels(
                        observations, observation, geometry, before, request_id, candidates, candidate_width
                    )
                    if name == "validation":
                        key = repr((menu["menu_id"], request_id)).encode("utf-8")
                        seed = int.from_bytes(blake2b(key, digest_size=16).digest(), "little")
                        rng = np.random.default_rng(seed)
                        labels["flow_noise"] = rng.standard_normal(labels["motion"].shape, dtype=np.float32)
                        labels["flow_time"] = rng.random(candidate_width, dtype=np.float32)
                    _write_row(tensors[name], len(identity[name]), features, labels, row_counts[name], device)
                    identity[name].append([menu["base_id"], menu["menu_id"], request_id, menu["depth"]])
                    counts = _label_counts(labels, candidates)
                    coverage[name].update(counts)
                    depth_counts[name].setdefault(str(menu["depth"]), Counter()).update(counts)

    receipt = {
        "encoded_menus": encoded,
        "candidate_width": candidate_width,
        "term_width": term_width,
        "row_counts": dict(row_counts),
        "packed_bytes": sum(
            value.numel() * value.element_size() for split in tensors.values() for value in split.values()
        ),
        "coverage": coverage,
        "coverage_by_depth": depth_counts,
        "whole_visited_holdout": {
            "eligibility": "Non-root menu outside the matched root and visited response groups",
            "assignment": "Keyed BLAKE2b 64-bit little-endian integer modulo 10 equals zero",
            "key": _VISITED_HOLDOUT_KEY.decode("ascii"),
            "menu_ids": held_menu_ids,
        },
        "rows": identity,
        "row_columns": ["base_id", "menu_id", "request_id", "depth"],
    }
    return tensors["train"], tensors["validation"], receipt
