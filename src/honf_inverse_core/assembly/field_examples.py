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


ACHIEVED_RECIPES = ("temperature", "speed_or_flow", "local_pair", "reversed", "half",
                    "amplified", "disjoint", "additional_lock")
BAND = .10


def achieved_library(requests, spec, limits, scene, moves, changes, scale, rng):
    """Replace only the designated auxiliary slots with movement-induced bands."""
    matrix, signed, guard = (requests[name].copy() for name in ("benefit", "signed", "guard"))
    row_mask = np.ones_like(guard)
    permissions = np.broadcast_to(scene.allowed, (*guard.shape[:2], len(scene.xy))).copy()
    targets = np.zeros((*guard.shape[:2], len(scene.values)))
    readings = np.zeros_like(targets, dtype=bool)
    transformed = np.zeros(guard.shape[:2], dtype=bool)
    sizes = (moves != 0).any(-1).sum(-1)
    permuted = rng.permutation(len(moves))
    pools = [permuted[sizes[permuted] == size] for size in (1, 2)]
    counters = [0, 0]
    _, baseline, protection = [np.stack(rows) for rows in zip(
        *(project_request(rule, scene.values, scale) for rule in limits), strict=True)]
    audit = []

    for slot, (request_set, auxiliary) in enumerate(
            (index, auxiliary) for index in range(len(matrix)) if index % 8 >= 4 for auxiliary in (2, 3)):
        recipe = ACHIEVED_RECIPES[(slot + slot // 8) % len(ACHIEVED_RECIPES)]
        side = slot % 2
        needed = slot % 2
        available = needed if len(pools[needed]) else 1 - needed
        actions = pools[available]
        anchor = int(actions[counters[available] % len(actions)])
        repeated = counters[available] >= len(actions)
        counters[available] += 1
        temperature, speed = spec["temperature"][side], spec["speed"][side]
        temperature_slot = int(rng.integers(len(temperature)))
        active = [int(temperature[temperature_slot])]
        source = [anchor]
        factor = {"reversed": -1., "half": .5, "amplified": 1.5}.get(recipe, 1.)
        if recipe == "speed_or_flow":
            options = (*speed, *spec["flow"])
            active = [int(options[rng.integers(len(options))])]
        elif recipe == "local_pair":
            active.append(int(speed[temperature_slot % len(speed)]))
            source.append(anchor)
        elif recipe == "disjoint":
            other = spec["temperature"][1 - side]
            active.append(int(other[rng.integers(len(other))]))
            index = np.flatnonzero(permuted == anchor)[0]
            source.append(int(permuted[(index + 1) % len(permuted)]))

        index = (request_set, auxiliary)
        values = factor * changes[source, active]
        targets[index][active] = values
        readings[index][active] = True
        transformed[index] = True
        matrix[index] = 0.
        signed[index] = 0.
        guard[index] = False
        row_mask[index] = False

        for pair, (reading, value) in enumerate(zip(active, values, strict=True)):
            row = 2 * pair
            matrix[index][row:row + 2, reading] = [-1., 1.]
            signed[index][row:row + 2] = [-value - BAND, value - BAND]
            row_mask[index][row:row + 2] = True
        guard_groups = spec["guards"][side]
        start = slot // 2
        chosen = [guard_groups[(start + shift) % len(guard_groups)] for shift in range(3)]
        guard_rows = [group[(start // len(guard_groups)) % len(group)] for group in chosen]
        if not protection[side, guard_rows].all():
            raise ValueError("Achieved requests require existing protected engineering limits")
        rows = slice(2 * len(active), 2 * len(active) + len(guard_rows))
        matrix[index][rows] = -limits[side].matrix[guard_rows] * scale / limits[side].scale[guard_rows, None]
        signed[index][rows] = baseline[side, guard_rows]
        guard[index][rows] = True
        row_mask[index][rows] = True

        locked = None
        if recipe == "additional_lock":
            eligible = np.flatnonzero(scene.allowed)
            locked = int(eligible[np.argmax(scene.power[eligible])] if scene.power is not None else eligible[0])
            permissions[index][locked] = False
        audit.append(dict(slot=[request_set, auxiliary], recipe=recipe, priority=side, source=source,
                          factor=factor, readings=active, guard_rows=guard_rows,
                          anchor_class=available + 1, requested_class=needed + 1, repeated_anchor=repeated,
                          lock=locked, anchor_uses_lock=locked is not None and bool(moves[anchor, locked].any())))

    return dict(changed_benefit=matrix, changed_signed=signed, changed_guard=guard, row_mask=row_mask,
                request_allowed=permissions, band_target=targets, band_readings=readings, transformed=transformed), audit


def compile_menu(menu, limits, normalization, *, members, count, achieved_spec=None):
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
    achieved = None
    if achieved_spec is not None:
        replacement_rng = np.random.default_rng([225189, menu["ordinal"], menu["depth"] + 2])
        additional, achieved = achieved_library(requests, achieved_spec, limits, scene, moves, changes, scale,
                                                replacement_rng)
        additional["request_allowed"] = _pad(additional["request_allowed"], (64, 4, members))
        data.update(additional)
    for route in ("applied", "distance"):
        edges, overlap = scene.edges(normalization, route)
        data[f"edges_{route}"] = _pad(edges, (members, readings, edges.shape[-1]))
        data[f"overlap_{route}"] = _pad(overlap, (readings, members, members))
        data[f"slope_{route}"] = _pad(scene.slope(normalization, route), (members, readings, 2))
        if achieved_spec is not None:
            paths = scene.paths(route)
            data[f"receiver_paths_{route}"] = _pad(paths, (readings, paths.shape[1], members))

    def tensor(value):
        return torch.as_tensor(value.astype(np.float32) if value.dtype.kind == "f" else value)

    stats = dict(owner=menu["owner"], split=menu["split"], depth=menu["depth"], actions=len(moves),
                 groups=len(set(ids[:len(moves)])), protection_pairs=contrasts,
                 positive_directions=(changes > 0.).sum(0).tolist(), negative_directions=(changes < 0.).sum(0).tolist(),
                 priority=menu.get("priority"), teaching=audit, reserved_rejections=menu.get("reserved_rejections", 0))
    if achieved is not None:
        stats["replacement_requests"] = achieved
    return {name: tensor(array) for name, array in data.items()}, stats
