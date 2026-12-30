"""Align measured legal motions with varied field limits and selective correction targets."""

import numpy as np
import torch

from .field_collection import movers
from .field_editor import project_request
from .guarded_motion import protection_pairs
from .relocation_context import group_index


def request_library(limits, values, response_scale, changes, rng, *, count=64):
    """Two spatial assignments and two guard contrasts from the same legal menu."""
    if len(limits) != 2:
        raise ValueError("Expected two spatial priorities")
    benefit, signed, guard = [np.stack(rows) for rows in zip(
        *(project_request(rule, values, response_scale) for rule in limits), strict=True)]
    matrix = np.tile(benefit, (count, 2, 1, 1))
    deficits = np.tile(signed, (count, 2, 1))
    flags = np.tile(guard, (count, 2, 1))
    nominal = np.arange(count) % 4 == 0
    for index in np.flatnonzero(~nominal):
        for priority, rule in enumerate(limits):
            # Redistribute positive weight only within existing support.
            # A new three-site kernel cannot arise from a two-site row.
            weights = rule.matrix * np.exp(rng.uniform(-.25, .25, size=rule.matrix.shape))
            weights *= abs(rule.matrix).sum(-1, keepdims=True) / np.maximum(abs(weights).sum(-1, keepdims=True), 1.e-12)
            scale = rule.scale * np.exp(rng.uniform(-.15, .15, len(rule.bound)))
            bound = rule.bound + rule.scale * rng.normal(0, .32, len(rule.bound))
            matrix[index, priority] = -weights * response_scale[None] / scale[:, None]
            deficits[index, priority] = (weights @ values - bound) / scale

    finite = changes @ benefit[0].T
    pairs = protection_pairs(finite)
    focus, protect, safer, risky = pairs.T
    advantage = finite[risky, focus] - finite[safer, focus]
    useful = (-finite[risky, protect] > advantage + .02) & (advantage > .005)
    choices = pairs[useful]
    if len(choices):
        focus, protect, safer, risky = choices[rng.integers(len(choices), size=count)].T
        indices = np.arange(count)
        matrix[:, 2:] = benefit[0]
        deficits[:, 2:] = -np.maximum(abs(finite).max(0) + .1, 2.)
        flags[:, 2:] = False
        for slot in (2, 3):
            deficits[indices, slot, focus] = finite[risky, focus]
            deficits[indices, slot, protect] = -.01 if slot == 2 else finite[risky, protect] - .12
            flags[indices, slot, protect] = True
    else:
        # Vary exactly one protected margin, even when a ranking reversal
        # cannot be constructed from this measured menu.
        matrix[:, 2:] = benefit[0]
        for index in range(count):
            row = rng.choice(np.flatnonzero(guard[0]))
            deficits[index, 2:] = signed[0]
            deficits[index, 2:, row] = [-.01, -1.2]
            flags[index, 2:] = guard[0]
    return dict(benefit=matrix, signed=deficits, guard=flags, nominal=nominal), len(choices)


def correction_labels(menu, rule):
    """Keep at most one eligible adjustment per originating direct group."""
    scene, moves, values = menu["scene"], menu["moves"], menu["values"]
    root = rule.measure(scene.values)
    result = rule.measure(values)
    added = (result["violation"] - root["violation"]).clip(0) * rule.protection
    damage = np.linalg.norm(added, axis=-1)
    utility = root["distance"] - result["distance"] - .5 * damage
    new = (rule.protection & (root["signed"] <= 1.e-10) & (result["signed"] > 1.e-10)).any(-1)
    selected, detail = [], []
    for entry in menu.get("adjustments", []):
        direct, length, corrected = entry["indices"]
        if direct < 0:
            continue
        live = movers(moves[direct])
        if not live or live != tuple(sorted(set(entry["group"]))):
            continue
        valid = [i for i in dict.fromkeys([length, corrected]) if i >= 0 and movers(moves[i]) == live
                 and utility[i] > 0 and utility[i] - utility[direct] > .03 and not new[i]
                 and damage[i] <= damage[direct]]
        if not valid:
            continue
        best = max(valid, key=utility.__getitem__)
        improvement = float(utility[best] - utility[direct])
        selected.append((best, min(1., improvement)))
        detail.append(dict(group=list(live), movers=len(live), direct=direct, chosen=best, gain=improvement,
                           kind="length" if best == length else "corrected", utility=float(utility[best])))
    return selected, detail


def _pad(array, shape):
    result = np.zeros(shape, dtype=array.dtype)
    result[tuple(slice(n) for n in array.shape)] = array
    return result


def compile_menu(menu, limits, normalization, *, members, count):
    scene, moves = menu["scene"], menu["moves"]
    scale = scene.scale(normalization)
    changes = (menu["values"] - scene.values) / scale
    if (len(moves) > count or moves.shape[1:] != scene.xy.shape or not len(moves)
            or np.any(moves[:, ~scene.allowed]) or np.max(np.linalg.norm(moves, axis=-1)) > 1. + 1.e-7
            or not np.isfinite(changes).all()):
        raise ValueError("Invalid or unsupported movement menu")
    index = {tuple(pair): i for i, pair in enumerate(group_index(members))}
    ids = np.zeros(count, dtype=np.int64)
    targets = np.zeros((count, 2, 2))
    for slot, move in enumerate(moves):
        active = movers(move)
        if not 1 <= len(active) <= 2:
            raise ValueError("Expected one or two moving members")
        ids[slot] = index[active[0], active[-1]]
        targets[slot, :len(active)] = move[list(active)]

    rng = np.random.default_rng([4017, menu["ordinal"], menu["depth"] + 2])
    # Uniform and targeted slots change which actions teach the editor. Construct
    # their protection requests from the shared moves so the tasks remain paired.
    common = menu.get("common", len(changes))
    if not 0 < common <= len(changes):
        raise ValueError("Missing shared movement prefix")
    requests, contrasts = request_library(limits, scene.values, scale, changes[:common], rng)
    owner_priority = int(menu.get("priority", "lower") == "upper")
    teaching, audit = correction_labels(menu, limits[owner_priority])
    demonstration = np.zeros((4, count))
    for action, weight in teaching:
        demonstration[owner_priority, action] = weight
    readings = len(scene.values)
    data = dict(
        design=_pad(moves, (count, members, 2)), targets=targets, group_ids=ids, valid=np.arange(count) < len(moves),
        observations=_pad(changes, (count, readings)), xy=_pad(scene.xy, (members, 2)),
        allowed=_pad(scene.allowed, (members,)), present=np.arange(members) < len(scene.xy),
        teaching=demonstration, **requests,
    )
    for route in ("applied", "distance"):
        edges, overlap = scene.edges(normalization, route)
        data[f"edges_{route}"] = _pad(edges, (members, readings, edges.shape[-1]))
        data[f"overlap_{route}"] = _pad(overlap, (readings, members, members))
        data[f"slope_{route}"] = _pad(scene.slope(normalization, route), (members, readings, 2))

    def tensor(value):
        return torch.as_tensor(value.astype(np.float32) if value.dtype.kind == "f" else value)

    stats = dict(owner=menu["owner"], split=menu["split"], depth=menu["depth"], actions=len(moves),
                 groups=len(set(ids[:len(moves)])), protection_pairs=contrasts,
                 positive_directions=(changes > 0.).sum(0).tolist(), negative_directions=(changes < 0.).sum(0).tolist(),
                 priority=menu.get("priority"), teaching=audit, reserved_rejections=menu.get("reserved_rejections", 0))
    return {name: tensor(array) for name, array in data.items()}, stats
