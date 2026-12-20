"""Input-only native supports and the global Round 9 rectangle exclusions."""

from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np

from .spatial_conditions import FACTOR_MASK, NX, NY, cell_rectangle, legacy_functional, linear_row


SEED = 2026121909
TRAIN_SIZES = ((4, 4), (4, 6), (6, 4), (6, 6), (6, 8), (8, 6), (8, 8), (8, 12), (12, 8), (12, 12))
WITHHELD_SIZES = ((10, 10), (16, 12))
BANDS = ((0.25, 0.75), (0.5, 1.5), (1.0, 2.0))
STRATA = ("simple", "contrast", "joint_guard", "repeated", "reconditioning")
REGRESSION_PAIR = (40, 32, 64, 32)
_POINTS = range(18, 107, 8)


def _origins(width, height):
    upper = [(x, y) for y in range(32, 57 - height, 6) for x in range(16, 113 - width, 8)]
    return (*upper, *((x, NY - y - height) for x, y in upper))


@lru_cache(maxsize=1)
def rectangle_reservations():
    """Reserve seeded spatial blocks and both exact masks of each 24-cell shift."""
    random = np.random.default_rng(SEED)
    reserved, switched = set(), {}
    for width, height in TRAIN_SIZES:
        candidates = _origins(width, height)
        blocks = defaultdict(list)
        for x, y in candidates:
            blocks[x // 16, y // 12].append((x, y))
        centers, selected = [], set()
        for idx in random.permutation(len(blocks)):
            selected.update(tuple(blocks.values())[idx])
            if len(selected) >= round(0.1 * len(candidates)):
                break
        for x, y in sorted(selected):
            partner = x + 24 if x + 24 + width <= 113 else x - 24
            if partner < 16:
                continue
            first, second = sorted((x, partner))
            if (first, second) == (x, x) or not all(FACTOR_MASK[list(cell_rectangle(j, y, width, height)), 4].all()
                                                   for j in (first, second)):
                continue
            centers.append((first, y, second, y))
            reserved.add((partner, y, width, height))
        reserved.update((x, y, width, height) for x, y in selected)
        if (width, height) == (8, 8):
            x, y, x2, y2 = REGRESSION_PAIR
            reserved.update(((x, y, 8, 8), (x2, y2, 8, 8)))
        switched[width, height] = tuple(sorted(set(centers)))
    return frozenset(reserved), switched


def _row(sites, factor, opposing=()):
    for footprint in (sites, opposing):
        if footprint and not FACTOR_MASK[list(footprint), factor].all():
            return None
    return linear_row(sites, factor, opposing=opposing)


def _family(factor, width, height):
    dimension = "temperature" if factor == 4 else "velocity"
    return dimension, "mean", width, height


def training_templates():
    """Return physical rows, input-only request shapes and support metadata."""
    rows, families, identities = [], [], {}

    def register(row, family):
        if row is None:
            return None
        key = tuple((term.atom, term.weight) for term in row.terms)
        if key in identities:
            return identities[key]
        idx = len(rows)
        rows.append(row)
        families.append(family)
        identities[key] = idx
        return idx

    legacy = {}
    from .inventory_packets import OPERATION_NAMES
    for name in OPERATION_NAMES:
        row = legacy_functional(name)
        legacy[name] = register(row, (row.dimension, "named", 0, 0))

    tasks = defaultdict(list)
    for (x, y), factor in product(product(_POINTS, range(9, 60, 10)), (0, 4)):
        single = _row((y * NX + x,), factor)
        pair = _row((y * NX + x,), factor, ((NY - y - 1) * NX + x,))
        if single is not None:
            tasks["point"].append((register(single, _family(factor, 1, 1)),))
        if pair is not None:
            tasks["signed_pair"].append((register(pair, (single.dimension, "difference", 1, 1)),))

    reserved, _ = rectangle_reservations()
    retained = []
    for width, height in TRAIN_SIZES:
        available = {}
        for x, y in _origins(width, height):
            origin = (x, y, width, height)
            if origin in reserved:
                continue
            mask = cell_rectangle(*origin)
            retained.append(origin)
            for factor in (0, 4):
                idx = register(_row(mask, factor), _family(factor, width, height))
                if idx is None:
                    continue
                available[x, y, factor] = idx
                tasks["rectangle"].append((idx,))
                tasks["guarded_patch"].append((idx, legacy["flow"] if (x + y + factor) % 3 else legacy["pressure_drop"]))
        for (x, y, factor), idx in available.items():
            complement = available.get((x, NY - y - height, 0 if factor == 4 else 4))
            if y >= NY // 2 and complement is not None:
                tasks["opposed"].append((idx, complement))
                tasks["guarded_opposed"].append((idx, complement, legacy["flow"]))
            # Include partial overlap and displaced non-overlap without using a held-out component.
            for shift in (2, width // 2, 24):
                other = (x + shift, y, width, height)
                if other in reserved or x + shift + width > 113:
                    continue
                mask = cell_rectangle(x, y, width, height)
                shifted = cell_rectangle(*other)
                contrast = register(_row(mask, factor, shifted), (DIMENSIONS[factor], "difference", width, height))
                if contrast is not None:
                    tasks["contrast"].append((contrast,))
    return rows, families, {name: tuple(dict.fromkeys(task)) for name, task in tasks.items()}, legacy, retained


DIMENSIONS = {0: "velocity", 4: "temperature"}


def withheld_templates():
    """Spatial monitor shapes fixed before consulting any physical fields or answers."""
    reserved, switched = rectangle_reservations()
    for x, y, width, height in sorted(reserved):
        yield "reserved_rectangle", cell_rectangle(x, y, width, height), width, height, ()
    for width, height in WITHHELD_SIZES:
        for x, y in _origins(width, height):
            yield "new_rectangle_size", cell_rectangle(x, y, width, height), width, height, ()
    for x, y in _origins(8, 8):
        large = set(cell_rectangle(x, y, 8, 8))
        corner = set(cell_rectangle(x + 4, y + 4, 4, 4))
        yield "new_L_shape", tuple(sorted(large - corner)), 8, 8, ()
        top = cell_rectangle(x, y, 8, 3)
        bottom = cell_rectangle(x, y + 5, 8, 3)
        yield "new_disconnected_shape", (*top, *bottom), 8, 8, ()
    for first_x, first_y, second_x, second_y in sorted({*switched[8, 8], REGRESSION_PAIR}):
        left = cell_rectangle(first_x, first_y, 8, 8)
        right = cell_rectangle(second_x, second_y, 8, 8)
        clearance = tuple(sorted(set(left) | set(right)))
        yield "switch_upstream", left, 8, 8, clearance
        yield "switch_downstream", right, 8, 8, clearance
