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
