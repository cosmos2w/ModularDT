"""Raw and protected flow integration, with case-supplied local half spaces."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import Tensor

from .constrained_types import Demand, RevisionSource
from .local_sampling import LocalFrame
from .local_types import LocalInitial, LocalPublic, clamp_fields, clamp_members


@dataclass(frozen=True)
class AffineRegion:
    """Increment system matrix @ delta + slack >= 0 and physical box bounds.

    The owning adapter constructs these at the current state. A native-unit
    buffer shrinks each side by at most its current slack, preserving zero.
    """

    lower: np.ndarray
    upper: np.ndarray
    matrix: np.ndarray
    slack: np.ndarray
    names: tuple[str, ...]
    buffer: float

    def margins(self, start, candidate):
        return self.matrix @ (candidate - start).ravel() + self.slack

    def project(self, start, proposed, free):
        """Return a physical increment minimizing squared range-scaled correction."""
        from scipy.optimize import minimize

        width = np.broadcast_to(self.upper - self.lower, start.shape)
        if (width[free] <= 0).any() or self.buffer < 0 or (self.slack < 0).any():
            raise ValueError("Projection requires positive free ranges and feasible starting inequalities")
        if not free.any():
            return np.zeros_like(start)
        scale = width[free]
        target = (proposed - start)[free] / scale
        lower = np.minimum(0, (self.lower + self.buffer - start)[free] / scale)
        upper = np.maximum(0, (self.upper - self.buffer - start)[free] / scale)
        matrix = self.matrix[:, free.ravel()] * scale
        slack = np.maximum(0, self.slack - self.buffer)
        constraints = []
        if len(slack):
            constraints.append(dict(type="ineq", fun=lambda x: matrix @ x + slack, jac=lambda x: matrix))
        solution = minimize(
            lambda x: 0.5 * np.square(x - target).sum(),
            np.zeros_like(target),
            jac=lambda x: x - target,
            method="SLSQP",
            bounds=list(zip(lower, upper, strict=True)),
            constraints=constraints,
            options=dict(ftol=1e-11, maxiter=60),
        )
        if not solution.success or not np.isfinite(solution.x).all() or (matrix @ solution.x + slack < -1e-7).any():
            raise ArithmeticError(f"Invalid coupled projection: {solution.message}")
        increment = np.zeros_like(start)
        increment[free] = scale * solution.x
        return increment


@dataclass(frozen=True)
class ConstrainedSample:
    members: Tensor
    fields: Tensor
    frames: tuple[LocalFrame, ...]
    steps: list[dict]
    failure: str | None


@torch.inference_mode()
def integrate(
    model,
    public: LocalPublic,
    initial: LocalInitial,
    *,
    demand: Demand | None = None,
    source: RevisionSource | None = None,
    protect=None,
    capture: bool = False,
) -> ConstrainedSample:
    """One unranked trajectory. Adapter protection is invoked only at inference.

    Omitting demand and source runs the original local flow, allowing an
    unchanged legacy checkpoint to use exactly the same structural operator.
    """
    public.validate(model.spec)
    if initial.members.shape != public.fixed.shape or initial.fields.shape != public.values.shape:
        raise ValueError("Initial tensor dimensions must match the public request")
    if len(public.active) != 1:
        raise ValueError("One recorded attempt requires one request")
    members = clamp_members(public, initial.members)
    fields = clamp_fields(public, initial.fields)
    if not members.isfinite().all() or not fields.isfinite().all():
        raise ValueError("Invalid initial state")
    if (demand is None) != (source is None):
        raise ValueError("Provide demand and source together")
    if source is not None and source.revision.any() and not torch.equal(source.members, members):
        raise ValueError("Revision must start from the supplied source records")
    extra = () if demand is None else (demand, source)
    frames, steps = [], []
    failure = None
    for index in range(8):
        time = members.new_full((1,), index / 8)
        prediction = model(public, members, fields, time, *extra, capture=capture)
        if capture:
            frames.append(LocalFrame(index, time, members, fields, prediction))
        proposed = clamp_members(public, members + prediction.member_velocity / 8)
        next_fields = clamp_fields(public, fields + prediction.field_velocity / 8)
        step = {"index": index, "solve": False, "solve_seconds": 0.0}
        steps.append(step)
        if not proposed.isfinite().all() or not next_fields.isfinite().all():
            failure = "nonfinite_proposal"
            break
        if protect is not None:
            before = perf_counter()
            try:
                accepted = protect(public, members, proposed, step)
            except ArithmeticError as error:
                failure = str(error)
                break
            finally:
                step["protection_seconds"] = perf_counter() - before
        else:
            accepted = proposed
        members, fields = accepted, next_fields
    return ConstrainedSample(members, fields, tuple(frames), steps, failure)
