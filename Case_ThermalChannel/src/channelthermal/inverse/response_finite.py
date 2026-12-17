"""Single paid choice between fixed feasible motions proposed by a common linear model."""

from dataclasses import replace
from itertools import permutations

import numpy as np

from .response_model import predict_change
from .transport_geometry import MEMBER_RANGE


def finite_choice(step, geometry, obs, radius, coeff):
    start = obs.members
    candidates = {"hold": start, "half": 0.5 * (step.members + start), "full": step.members}
    order = sorted(range(len(start)), key=lambda index: str(geometry.member_ids[index]))
    for donor, recipient in permutations(order, 2):
        if not geometry.free[[donor, recipient], 2].all():
            continue
        amount = min(radius * MEMBER_RANGE[2], start[donor, 2] - 0.5, 2.0 - start[recipient, 2])
        if amount > 1e-10:
            candidate = start.copy()
            candidate[donor, 2] -= amount
            candidate[recipient, 2] += amount
            if not geometry.check(candidate)[1]:
                candidates["exchange"] = candidate
                break
    inputs = []
    names = []
    for label, candidate in candidates.items():
        move = geometry.move(start, candidate, step_fraction=radius)
        if move.members is not None:
            names.append(label)
            inputs.append(move)
    motion = np.stack([move.accepted_increment for move in inputs]) / MEMBER_RANGE
    operation = np.einsum("tqf,kqf->kt", step.terms.rows, predict_change(coeff, motion))
    distance = np.array([step.terms.distance(step.terms.values + change) for change in operation])
    chosen = int(np.lexsort((np.arange(len(inputs)), np.square(motion).sum((1, 2)), distance))[0])
    move = inputs[chosen]
    audit = {
        "proposal": step.audit,
        "choices": names,
        "motions": motion.tolist(),
        "predicted_change": operation.tolist(),
        "predicted_distance": distance.tolist(),
        "selected": names[chosen],
        "geometry": move.to_record(),
        "solves": step.audit["solves"] + sum(row.solves for row in inputs),
    }
    return replace(
        step,
        members=move.members,
        status="hold" if move.zero else "move",
        predicted_change=operation[chosen],
        audit=audit,
    )
