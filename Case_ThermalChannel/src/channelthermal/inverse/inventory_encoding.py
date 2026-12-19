"""Thermal source-only features, inventory permissions and affine coordinates."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from honf_inverse_core.assembly.inventory_paths import projectors

from .inventory_geometry import LOWER, UPPER, RANGE, SUPPORTED_COUNTS, project_power, static_failures
from .inventory_packets import OPERATIONS, check_packet
from .multiregion_operations import NEUTRAL, TARGET_MASK, XY

CAPACITY = 12
SLOTS = CAPACITY + 1
MAX_ROWS = 4
PATTERNS = 29
CENTER = (UPPER + LOWER) / 2


@dataclass(frozen=True)
class SourceSnapshot:
    source: dict
    observation: object

    def __post_init__(self):
        data, field = self.source, self.observation.field
        if tuple(data["member_ids"]) != tuple(field.member_ids) or not np.array_equal(data["members"], field.members):
            raise ValueError("Member IDs or physical design differ from the captured source")
        failures = static_failures(data["members"])
        if failures:
            raise ValueError(f"Invalid original layout: {failures}")


@dataclass(frozen=True)
class FieldPacket:
    rows: tuple

    def __post_init__(self):
        check_packet(self.rows)

    @property
    def required_xy(self):
        return XY[np.unique(np.concatenate([OPERATIONS[row["op"]].support for row in self.rows]))]


def resource_masks(source):
    """Mask only provably impossible count/retention buckets and deletions."""
    members = np.asarray(source["members"])
    count = len(members)
    allowed = np.zeros((4, SLOTS), bool)
    fixed = source["power_mode"] == "fixed"
    locks = np.asarray(source["locked_axes"], bool)
    for kind in range(4):
        birth, remove = kind % 2, kind // 2
        final = count + birth - remove
        if final not in SUPPORTED_COUNTS or final not in source["allowed_counts"]:
            continue
        lo, hi = source["power_bounds"]
        lo, hi = max(lo, final), min(hi, final * 1.5)
        for index in (range(count) if remove else (CAPACITY,)):
            if remove and source["locked_survival"][index]:
                continue
            survives = np.arange(count) != index
            copied = (members[survives & locks[:, 2], 2]).sum()
            free = int((survives & ~locks[:, 2]).sum()) + birth
            possible = max(lo, copied + .5 * free) <= min(hi, copied + 2 * free) + 1e-8
            if not kind and not (~locks[:, :2]).any() and free <= int(fixed):
                possible = False
            allowed[kind, index] = possible
    return allowed


def occupancy_patterns(source):
    """Order incumbents as read, followed by empty sites in physical site order."""
    sites = np.asarray(source["socket_sites"])
    occupied = list(source["source_occupancy"])
    if len(sites) != 7 or len(set(occupied)) != len(occupied):
        raise ValueError("A fixture must provide seven sockets and an unambiguous start")
    order = occupied + [i for i in range(7) if i not in occupied]
    if not np.array_equal(sites[occupied], np.asarray(source["members"])[:, :2]):
        raise ValueError("The source occupancy is not aligned with member IDs")
    patterns = np.zeros((PATTERNS, SLOTS), bool)
    valid = np.zeros(PATTERNS, bool)
    total = np.sum(np.asarray(source["members"])[:, 2])
    for i, candidate in enumerate(c for n in (5, 6, 7) for c in combinations(range(7), n)):
        patterns[i, :7] = np.isin(order, candidate)
        valid[i] = (len(candidate) in source["allowed_counts"] and len(candidate) <= total <= 1.5 * len(candidate)
                    and not (np.asarray(source["locked_survival"]) & ~patterns[i, :len(occupied)]).any())
    return order, patterns, valid


def source_arrays(source):
    """No request, hidden child, score or source key is a member descriptor."""
    x = np.asarray(source["members"], float)
    n = len(x)
    occupied = np.arange(SLOTS) < n
    total = x[:, 2].sum()
    locked = np.asarray(source["locked_axes"], bool)
    socket = source["power_mode"] == "socket"
    fixed = source["power_mode"] == "fixed"
    valid = occupied.copy()
    values = np.zeros((SLOTS, 3))
    values[:n] = x
    if socket:
        order, patterns, pattern_valid = occupancy_patterns(source)
        valid[:7] = True
        values[n:7, :2] = np.asarray(source["socket_sites"])[order[n:]]
    else:
        valid[-1] = True
        values[-1] = CENTER
        patterns = np.zeros((PATTERNS, SLOTS), bool)
        pattern_valid = np.zeros(PATTERNS, bool)
    free = np.zeros((SLOTS, 3), bool)
    free[:n] = ~locked
    must_keep = np.zeros(SLOTS, bool)
    must_keep[:n] = source["locked_survival"]
    separation = np.linalg.norm(values[:, None, :2] - x[None, :, :2], axis=-1)
    separation[np.arange(n), np.arange(n)] = 99
    space = (separation.min(-1) - 1.1) / 4
    # Distances at a fixed set of empty-space probes inform births before count choice.
    probes = np.stack(np.meshgrid(np.linspace(1.45, 10.55, 6), np.linspace(1., 5., 4)), -1).reshape(-1, 2)
    vacancy = np.linalg.norm(probes[:, None] - x[None, :, :2], axis=-1).min(1) - 1.1
    members = np.column_stack(((values - CENTER) / RANGE, free, occupied, must_keep, space, valid & ~occupied))
    bounds = np.asarray(source["power_bounds"], float)
    context = np.r_[source["reynolds"] / 100, n / CAPACITY, total / 12, fixed, socket,
                    bounds / 12, vacancy / 4, resource_masks(source).any(1)]
    return dict(
        members=members.astype("f"), context=context.astype("f"), valid=valid, present=occupied,
        allowed=resource_masks(source), socket=np.bool_(socket), patterns=patterns, pattern_valid=pattern_valid,
        fixed=np.bool_(fixed), free=free, bounds=bounds, limits=np.array([.5, 2.]), power=values[:, 2].copy(),
    )


def field_features(fields, valid, operation, normalization):
    """Only physical inputs and the current frozen prediction on the source."""
    mean, scale = (np.asarray(normalization[key]) for key in ("field_mean", "field_std"))
    mask = valid & TARGET_MASK
    required = operation.required
    if not mask[required].all():
        raise ValueError(f"Invalid source support for {operation.name}")
    observed = np.where(mask, (fields - mean) / scale, 0.)
    terms = [np.isin(np.arange(5), operation.channels), [operation.product, operation.reference_shift]]
    needed = operation.support
    for sign in (1, -1):
        w = (operation.weights * sign).clip(min=0)
        mass = w.sum()
        w = w / max(mass, 1e-12)
        point = observed[needed]
        products = (fields[needed, 0] * (fields[needed, 4] - operation.reference_shift)
                    / (scale[0] * scale[4]))
        terms.extend(([mass, float(w @ products)], w @ (XY[needed] / (12., 6.)),
                      w @ point, w @ (point ** 2), w @ mask[needed]))
    neutral = ~np.isin(NEUTRAL, needed)
    terms.extend(((observed[NEUTRAL] * neutral[:, None]).ravel(), (mask[NEUTRAL] & neutral[:, None]).ravel()))
    return np.concatenate(terms).astype("f")


def row_features(row):
    scale = row["scale"]
    # Preserve one-sided limits, closure and signed demand separately from spatial sign.
    return np.array([np.arcsinh((row["low"] or 0) / scale), np.arcsinh((row["high"] or 0) / scale),
                     row["low"] is not None, row["high"] is not None, row["low_closed"], row["high_closed"],
                     row["kind"] == "demand", np.log(scale) / 10], dtype="f")


def affine_reference(source, final, active):
    """Reference in physical units, with a birth centered in the supported box."""
    values = np.zeros((SLOTS, 3), dtype=np.float64)
    x = np.asarray(source["members"])
    values[:len(x)] = x
    total = x[:, 2].sum()
    if final[-1]:
        values[-1] = CENTER
        values[-1, 2] = np.clip(total / final.sum(), .5, 2.)
    adjustable = active[:, 2] & final
    if source["power_mode"] == "fixed" and adjustable.any():
        residual = total - values[final & ~adjustable, 2].sum()
        values[adjustable, 2] = project_power(values[adjustable, 2], residual)
    return values


def free_coordinates(source, final, active, scales):
    """Return offset, physical scales and both projectors for one edit."""
    final, active = np.asarray(final, bool), np.asarray(active, bool)
    reference = affine_reference(source, final, active)
    survive = final.copy()
    survive[-1] = False
    p, q = projectors(active[None], survive[None], [source["power_mode"] == "fixed"], scales)
    return reference, p[0], q[0]


def encode_answer(source, edit):
    """Recover the recorded identity map without matching a birth to a nearby removal."""
    if edit["source_id"] != source["source_id"]:
        raise ValueError("Answer belongs to another input")
    n = len(source["members"])
    final = np.zeros(SLOTS, bool)
    active = np.zeros((SLOTS, 3), bool)
    child = np.zeros((SLOTS, 3), float)
    hold = False
    kind, drop, occupancy = 0, CAPACITY, 0
    if source["power_mode"] == "socket":
        order, patterns, valid = occupancy_patterns(source)
        final[:7] = np.isin(order, edit["child_occupancy"])
        matching = np.flatnonzero(np.all(patterns == final, axis=1) & valid)
        if len(matching) != 1:
            raise ValueError("The example has no unique legal occupancy")
        occupancy = int(matching[0])
    else:
        index = np.asarray(edit["survivor_map"], int)
        final[:n] = index >= 0
        active[:n] = np.asarray(edit["active_axes"]) & final[:n, None]
        child[:n] = np.asarray(edit["members"])[index]
        removed = np.flatnonzero(index < 0)
        births = edit["birth_ids"]
        if len(removed) > 1 or len(births) > 1:
            raise ValueError("Continuous training permits one birth and one removal")
        kind = 2 * len(removed) + len(births)
        if len(removed):
            drop = int(removed[0])
        if births:
            final[-1] = True
            active[-1] = True
            child[-1] = edit["members"][edit["member_ids"].index(births[0])]
        hold = edit["mechanism"] == "hold"
    reference = affine_reference(source, final, active)
    target = np.where(active, child - reference, 0.)
    return dict(hold=np.int64(hold), inventory=np.int64(kind), survivors=np.int64(drop),
                occupancy=np.int64(occupancy), final=final, active=active,
                reference=reference, displacement=target)


def receiver_features(mass, moments):
    """Append known relative receiver positions and the measurement-side sign."""
    x, y = np.meshgrid((np.arange(4) + .5) / 4, (np.arange(4) + .5) / 4)
    geometry = np.stack([x.ravel(), y.ravel()], -1)
    sign = np.array([1., -1.])[:, None]
    return np.concatenate((mass[..., None], moments, np.broadcast_to(geometry, (*mass.shape, 2)),
                           np.broadcast_to(sign, mass.shape)[..., None]), axis=-1).astype("f")
