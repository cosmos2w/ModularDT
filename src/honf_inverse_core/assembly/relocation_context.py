"""Construct editor inputs exclusively from a physical root and the public probes."""

from itertools import combinations

import numpy as np

from .finite_probes import allocation_mass


def group_index(count):
    """A repeated member denotes a singleton, never two independent movements."""
    return np.asarray([(i, i) for i in range(count)] + list(combinations(range(count), 2)))


def request_rows(request, fields, rows):
    """Preserve signed coefficients, normalized bounds, roles and physical scales."""
    matrix = request.operator
    n, m = matrix.shape
    result = np.zeros((rows, fields + 4), np.float32)
    norms = np.abs(matrix).sum(-1)
    result[:n, :m] = matrix / norms[:, None]
    result[:n, fields] = np.log(norms)
    result[:n, fields + 1] = np.r_[1.0, -np.ones(n - 1)]
    result[:n, fields + 2] = np.r_[0.0, request.two_sided]
    result[:n, fields + 3] = 1.0
    return result


def receiver_features(root, route, ordinal=0):
    """Integrate receiver moments per (measurement, donor) before applying permissions.

    A linear receiver embedding commutes with integration. Include the raw
    mass, position, role and quadratic offsets, even for locked donors.
    """
    distance = np.asarray(root["receiver_distance"])
    xy = np.broadcast_to(root["receiver_xy"], distance.shape[:2] + (2,))
    offset = xy - np.asarray(root["measurement_xy"])[:, None]
    radius = np.linalg.norm(offset, axis=-1)
    if route == "geometry":
        # Construct both stages without any learned support or totals.
        access = np.exp(-radius / np.maximum(0.1, np.median(radius, axis=1, keepdims=True)))
        access /= access.sum(1, keepdims=True)
        members = np.exp(-distance / max(0.1, np.median(distance)))
        mass = access[:, :, None] * members / members.sum(-1, keepdims=True)
    elif route == "organized":
        mass = np.asarray(root["receiver_mass"])
    elif route == "supported_distance":
        mass = np.stack(
            [
                allocation_mass(a, d, ordinal, "geometry")
                for a, d in zip(root["receiver_mass"], distance, strict=True)
            ]
        )
    elif route == "permuted":
        mass = np.random.default_rng(ordinal).permutation(root["receiver_mass"], axis=2)
    else:
        raise ValueError("Unrecognized path intervention")
    if mass.shape != distance.shape or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError("Invalid physical paths")
    role = np.broadcast_to(root["receiver_role"], radius.shape)
    features = np.concatenate(
        [
            np.ones_like(radius[..., None]),
            role[..., None],
            xy / 10,
            np.tanh(offset / 3),
            np.tanh(offset / 3) ** 2,
        ],
        axis=-1,
    )
    return mass.transpose(0, 2, 1) @ features


def public_context(
    prefix,
    *,
    xy,
    available,
    attributes,
    measurements,
    response_scale,
    route,
    ordinal,
    members,
    fields,
    probe_mode="observed",
):
    """Collate one variable-size physical state. No additional actions are accepted."""
    if len(prefix) != 9 or [r["source"] for r in prefix[1:]] != ["common"] * 8:
        raise ValueError("Only the root and eight public attempts are editor inputs")
    root = prefix[0]["observation"]
    values = np.asarray(root["values"])
    xy = np.asarray(xy)
    n, m = len(xy), len(values)
    live = np.isin(np.arange(n), available)
    if not live.any() or n > members or m > fields:
        raise ValueError("Empty permission or insufficient padding")
    distances = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    member = np.column_stack((xy / 10, distances.min(1) / 5, live, attributes))
    offset = np.asarray(root["measurement_xy"])[:, None] - xy[None]
    separation = np.linalg.norm(offset, axis=-1)
    paths = receiver_features(root, route, ordinal)
    edges = np.concatenate((offset / 10, 1 / (1 + separation[..., None]), paths * n), axis=2)
    moves = np.stack([p["layout"] for p in prefix[1:]])
    valid = np.array([p["status"] == "observed" for p in prefix[1:]])
    if np.any(moves[:, ~live]):
        raise ValueError("Public probes include a locked move")
    changes = np.stack(
        [
            (p["observation"]["values"] - values) / response_scale if ok else np.zeros(m)
            for p, ok in zip(prefix[1:], valid, strict=True)
        ]
    )
    if probe_mode == "exchange":
        changes[valid] = changes[valid][::-1]
    elif probe_mode == "drop":
        changes.fill(0)
    elif probe_mode != "observed":
        raise ValueError("Unknown probe control")

    def pad(array, shape):
        result = np.zeros((*shape, *array.shape[len(shape) :]), np.float32)
        result[tuple(slice(k) for k in array.shape)] = array
        return result

    return {
        "member": pad(member, (members,)),
        "xy": pad(xy, (members,)),
        "field": pad(measurements, (fields,)),
        "edges": pad(edges, (fields, members)),
        "move": pad(moves, (8, members)),
        "change": pad(changes, (8, fields)),
        "valid": valid,
        "present": np.arange(members) < n,
        "observed": np.arange(fields) < m,
        "allowed": np.isin(np.arange(members), available),
    }


def physical_context(
    prefix,
    *,
    xy,
    available,
    receivers,
    bounds,
    quantities,
    flow,
    measures,
    angles,
    strips,
    normalization,
    power=None,
    **options,
):
    """Put physical quantities into the common channels expected by the pooled editor.

    The four calibrated quantities are temperature, channel speed, outlet flux
    and wind speed. Angles map the original decision frame to each flow frame.
    Member positions and wall clearances are in physical diameters.
    """
    xy = np.asarray(xy)
    quantities = np.asarray(quantities)
    root = prefix[0]["observation"]
    n = len(xy)
    center, scale, response = (
        np.asarray(normalization[k])[quantities] for k in ("center", "scale", "response")
    )
    if np.any(scale <= 0) or np.any(response <= 0) or np.any(np.asarray(measures) <= 0):
        raise ValueError("Nonpositive measure or calibration scale")
    value = (np.asarray(root["values"]) - center) / scale
    attributes = np.column_stack(
        (
            np.asarray(bounds) / 10,
            np.zeros(n) if power is None else np.asarray(power) / 2,
            np.full(n, power is not None),
            np.isin(np.arange(n), receivers),
            np.full(n, flow),
        )
    )
    measurements = np.column_stack(
        (
            np.asarray(root["measurement_xy"]) / 10,
            np.eye(4)[quantities],
            value,
            np.log(measures),
            np.cos(angles),
            -np.sin(angles),
            np.sin(angles),
            np.cos(angles),
            np.full(len(quantities), flow),
            strips,
            np.square(strips),
        )
    )
    return public_context(
        prefix,
        xy=xy,
        available=available,
        attributes=attributes,
        measurements=measurements,
        response_scale=response,
        **options,
    )
