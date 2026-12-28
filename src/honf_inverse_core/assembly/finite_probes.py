"""Choose joint and differential moves on the permitted physical chart."""
import numpy as np


def allocation_mass(mass, distances, ordinal, policy):
    """Change positive donor weights without changing support or incoming mass."""
    mass = np.array(mass, dtype=float, copy=True)
    if mass.ndim != 2 or not np.isfinite(mass).all() or np.any(mass < 0):
        raise ValueError("Expected a nonnegative receiver by member matrix")
    if policy == "geometry":
        distance = np.asarray(distances, float)
        if distance.shape != mass.shape or not np.isfinite(distance).all() or (distance < 0).any():
            raise ValueError("Expected physical distances on the same support")
        positive = distance[(mass > 0) & (distance > 0)]
        scale = np.median(positive) if positive.size else 1.
        weights = np.where(mass > 0, np.exp(-distance / scale), 0.)
        mass = weights * (mass.sum(1) / np.maximum(weights.sum(1), 1.e-300))[:, None]
    elif policy == "permuted":
        rng = np.random.default_rng([2026122814, ordinal, 0, 0, 1])
        for row in mass:
            live = row > 0
            row[live] = rng.permutation(row[live])
    return mass


def _columns(mass):
    totals = mass.sum(1)
    keep = totals > 0
    receivers = np.flatnonzero(keep)
    p = mass[keep] / totals[keep, None]
    coherent = p * np.sqrt(totals[keep, None])
    row, member = np.nonzero(p)
    differences = (np.eye(p.shape[1])[member] - p[row]) * coherent[row, member, None]
    return {"coherent": (coherent, receivers, np.full(len(p), -1)),
            "differential": (differences, receivers[row], member)}


def directions(chart, ordinal, mass, distances, policy):
    """Pivot on the residual but retain the actual projected column for probing."""
    count, width = chart.root.shape
    dim = count * width
    projection = np.asarray(chart.projector, float)
    if projection.shape != (dim, dim) or not np.allclose(projection @ projection, projection):
        raise ValueError("Invalid permission projector")
    columns = {} if policy == "coordinate" else _columns(allocation_mass(mass, distances, ordinal, policy))
    chosen = []
    span = np.empty((0, dim))
    rank = np.linalg.matrix_rank(projection, tol=1.e-8)
    for pair in range(rank):
        axis = pair % width
        preferred = ("coherent", "differential")[pair % 2]
        candidates = []
        if pair in (6, 7):
            rng = np.random.default_rng([2026122814, ordinal, axis, pair])
            random = rng.normal(size=dim) @ projection
            random -= (random @ span.T) @ span
            candidates.append(("coverage", random[None], None, None, None))
        elif columns:
            for offset in range(width):
                family = (axis + offset) % width
                for kind in (preferred, "differential" if preferred == "coherent" else "coherent"):
                    weights, rows, donors = columns[kind]
                    candidates.append((kind, weights, family, rows, donors))
        candidates.append(("coordinate", projection, None, None, None))
        for kind, values, family, rows, donors in candidates:
            vectors = values if family is None else values @ projection[family::width]
            residual = vectors - (vectors @ span.T) @ span
            norms = np.linalg.norm(residual, axis=1)
            top = norms.max(initial=0.)
            if top < 1.e-10:
                continue
            index = np.flatnonzero(norms >= top - 1.e-13)[0]
            unit = residual[index] / norms[index]
            span = np.vstack((span, unit))
            vector = vectors[index] / np.linalg.norm(vectors[index])
            chosen.append(dict(vector=vector, source=kind, axis=family,
                               receiver=None if rows is None else int(rows[index]),
                               member=None if donors is None else int(donors[index]),
                               pivot=int(index), residual=float(norms[index])))
            break
    return chosen


def relocation_masses(mass, distances, available, policy):
    """Integrate paths after replacing each receiver's accessible donors if requested.

    Axes are measurement, physical receiver and movable member. A measurement
    without a permitted path gives both policies the same uniform coverage.
    """
    if policy not in ("honf", "distance"):
        raise ValueError("Unknown relocation policy")
    paths = np.array(mass, dtype=float, copy=True)
    if paths.ndim == 2:
        paths = paths[:, None, :]
    offsets = np.asarray(distances, float)
    if offsets.ndim == 2:
        offsets = offsets[:, None, :]
    if (paths.ndim != 3 or paths.shape != offsets.shape or not len(available)
            or min(available) < 0 or max(available) >= paths.shape[-1]):
        raise ValueError("Expected aligned paths and permitted member IDs")
    paths[:, :, ~np.isin(np.arange(paths.shape[-1]), available)] = 0.
    result = []
    for row, distance in zip(paths, offsets, strict=True):
        weights = allocation_mass(row, distance, 0, "geometry" if policy == "distance" else "organized")
        result.append(weights.sum(axis=0))
    integrated = np.stack(result)
    empty = integrated.sum(axis=1) == 0
    integrated[np.ix_(empty, available)] = 1.
    return integrated / integrated.sum(axis=1, keepdims=True), empty


def relocation_groups(available, ordinal, importance):
    """Choose common axes and then a singleton, two pairs and a seeded exploration."""
    from itertools import combinations

    if len(set(available)) != len(available) or len(available) < 3:
        raise ValueError("Relocation requires at least three distinct eligible movers")
    rng = np.random.default_rng([2026122819, ordinal])
    order = list(map(int, rng.permutation(available)))
    # Exhaust a permutation before repeating movers. With only three left
    # after a lock, alternate pair signs to span the four common directions.
    common = [tuple(order[k % len(order)] for k in (2*i, 2*i+1)) for i in range(4)]
    scores = np.array(importance, float, copy=True)
    groups = []
    pairs = list(combinations(available, 2))
    for size in (1, 2, 2):
        pool = [g for g in combinations(available, size) if g not in groups]
        chosen = max(pool, key=lambda g: sum(scores[k] for k in g))
        groups.append(chosen)
        scores[list(chosen)] *= .5
    unseen = [g for g in pairs if g not in groups and not any(set(g) == set(h) for h in common)]
    if not unseen:
        unseen = [g for g in pairs if g not in groups]
    groups.append(unseen[rng.integers(len(unseen))])
    return common, groups
