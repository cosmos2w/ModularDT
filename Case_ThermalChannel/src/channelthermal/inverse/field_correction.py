"""Use the frozen Thermal correction on recorded initial motions, including crossed goals."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from .inventory_encoding import SLOTS
from .inventory_service import _plain
from .inventory_solver import physical_identity
from .joint_chart import chart, project
from .joint_response import Potential, Response
from .joint_service import _correct, _realize, _stage
from .spatial_conditions import SpatialRow, SpatialTerm, XY, row_levels


def projected_draws(source, hard, scales, motions, *, paths=None, velocities=None, first_slot=0, tangent=False):
    """Expose the full joint displacement and FP64 analytic projection before correction."""
    count = len(source["members"])
    final = np.arange(SLOTS) < count
    active = np.zeros((SLOTS, 3), bool)
    active[:count] = ~np.asarray(source["locked_axes"], bool)
    scales = np.asarray(scales, dtype=float)
    reference, projector = chart(source, final, active, scales)
    required = XY[list(hard.required_sites)]
    rank = int(np.rint(np.trace(projector)))
    draws = []
    for index, motion in enumerate(motions):
        z = np.zeros_like(reference)
        z[:count] = motion[:count]
        projected = (projector @ z.ravel()).reshape(z.shape)
        if tangent:
            if not np.allclose(z, projected, rtol=0., atol=1.e-12):
                raise ValueError("Supplied probe does not lie in the allowed tangent space")
        else:
            z = projected
        decoded = reference + scales * z
        values = project(source, final, active, decoded)
        initial = _stage(source, final, values, required, source["member_ids"])
        initial.update(unprojected_members=decoded[final], projection=(values - decoded)[final])
        draws.append(dict(index=first_slot + index, final=final, active=active, rank=rank,
                          status="integrated" if rank else "zero_rank_hold", initial=initial,
                          normalized_proposal=z, affine_reference=reference,
                          encoded_path=None if paths is None else paths[index],
                          velocity_path=None if velocities is None else velocities[index]))
    return _plain(draws)


def _realized(source, final, active, values, required, slot):
    stage = _realize(source, final, active, values.copy(), required, slot)
    stage["physical_id"] = physical_identity(stage["members"], source["reynolds"]) if stage["legal"] else None
    return stage


def projected_condition(hard, shape):
    """Append fixed soft rows for the derivative calculation without changing guard order."""
    preference = shape.preference
    if (not hard.rows or any(row.role != "guard" for row in hard.rows)
            or not {(site, preference.factor) for site in preference.sites} <= set(hard.required_factors)):
        raise ValueError("Expected fixed guards covering all preferred field sites")
    rows = []
    for direction, target in zip(shape.basis.T, shape.target, strict=True):
        terms = tuple(SpatialTerm(site, (preference.factor,), float(weight))
                      for site, weight in zip(preference.sites, shape.weights * direction, strict=True)
                      if weight != 0.)
        level = float(target * preference.scale)
        rows.append(SpatialRow(terms, "projected field", preference.scale, level, level))
    return replace(hard, rows=hard.rows + tuple(rows))


def complete_draws(snapshot, hard, scales, guidance, draws, *, geometry=False, proposal_scales=None, timing=None,
                   shape=None):
    """Correct in a shared chart and verify the proposal in its original chart."""
    if not draws:
        return []
    started = perf_counter()
    source = snapshot.source
    fields = snapshot.observation.field
    required = XY[list(hard.required_sites)]
    guard_count = None
    if shape is not None:
        guard_count = len(hard.rows)
        hard = projected_condition(hard, shape)
    levels = [row_levels(row, fields.fields, fields.valid) for row in hard.rows]
    if not np.isfinite(levels).all():
        raise ValueError("Unsupported correction row at the current parent")
    response = Response(Potential(source, guidance), hard, fields.fields, levels)
    if not bool(response.supported.all()):
        raise ValueError("Correction requires supported field factors")
    final = np.array([draw["final"] for draw in draws], bool)
    active = np.array([draw["active"] for draw in draws], bool)
    scales = np.asarray(scales, dtype=float)
    proposal_scales = scales if proposal_scales is None else np.asarray(proposal_scales, dtype=float)
    values = np.zeros(active.shape, float)
    initial, projectors, results = [], [], []
    for i, draw in enumerate(draws):
        result = dict(draw)
        first = draw["initial"]
        if first["members"] is None:
            initial.append(None)
            projectors.append(np.zeros((values[i].size,) * 2))
            results.append(result)
            continue
        if (not np.array_equal(final[i], np.arange(SLOTS) < len(source["members"]))
                or list(first["member_ids"]) != list(source["member_ids"])):
            raise ValueError("Fixed-count correction requires the original ordered owners")
        values[i, final[i]] = first["members"]
        reference, projector = chart(source, final[i], active[i], scales)
        if not np.array_equal(reference, draw["affine_reference"]):
            raise ValueError("The correction source differs from the initial chart")
        decoded = reference + proposal_scales * np.asarray(draw["normalized_proposal"])
        check = project(source, final[i], active[i], decoded)
        if not np.array_equal(check, values[i]):
            raise ValueError("Supplied motion and recorded physical input differ")
        initial.append(first)
        projectors.append(projector)
        if geometry:
            result["geometry"] = _realized(source, final[i], active[i], values[i], required, draw["index"])
        results.append(result)
    chart_ready = perf_counter()
    values, statuses, history, evaluations, predicted = _correct(
        source, response, final, active, values, projectors, initial, required, scales, True,
        guard_count=guard_count)
    iterations_done = perf_counter()
    for i, result in enumerate(results):
        if initial[i] is None:
            result.update(corrected=result["initial"], realized=result["initial"], correction_status="unavailable")
            if geometry:
                result["geometry"] = result["initial"]
            continue
        corrected = _stage(source, final[i], values[i], required, initial[i]["member_ids"])
        realized = _realized(source, final[i], active[i], values[i], required, result["index"])
        if corrected["legal"] and corrected["physical_id"] != realized["physical_id"]:
            raise RuntimeError("Realization changed a legal corrected input")
        result.update(corrected=corrected, realized=realized, correction_history=history[i],
                      correction_status=statuses[i], response_evaluations=evaluations[i],
                      correction_final_linearized_response=predicted[i])
    if timing is not None:
        timing.update(source_response_evaluations=1, setup_seconds=chart_ready - started,
                      interval_iterations_seconds=iterations_done - chart_ready,
                      realization_seconds=perf_counter() - iterations_done)
    return _plain(results)


def rank_realized(snapshot, hard, guidance, draws):
    """Rank eligible edits by the post-correction frozen finite response, without simulator feedback."""
    from .joint_service import _evaluate

    source, fields = snapshot.source, snapshot.observation.field
    live = [item for item in draws if item["realized"]["legal"] and
            not np.array_equal(item["realized"]["members"], source["members"])]
    if not live:
        return dict(return_slot=None, scores=[], evaluations=0)
    levels = [row_levels(row, fields.fields, fields.valid) for row in hard.rows]
    response = Response(Potential(source, guidance), hard, fields.fields, levels)
    values = np.zeros((len(live), SLOTS, 3))
    values[:, :len(source["members"])] = [item["realized"]["members"] for item in live]
    predictions, _ = _evaluate(response, values, np.array([d["final"] for d in live], bool))
    low, high = response.low.cpu().numpy(), response.high.cpu().numpy()
    margins = np.minimum(predictions - low, high - predictions)
    guards = [row.role == "guard" for row in hard.rows]
    scores = []
    for item, change, margin in zip(live, predictions, margins, strict=True):
        if not np.isfinite(change).all():
            continue
        deficits = np.maximum(0., -margin)
        scores.append(dict(index=item["index"], changes=change.tolist(), protected=bool((margin[guards] >= 0).all()),
                           worst=float(deficits.max()), total=float(deficits.sum()), inward=float(margin.min())))
    eligible = [item for item in scores if item["protected"]]
    best = min(eligible, key=lambda s: (s["worst"], s["total"], -s["inward"], s["index"]), default=None)
    return dict(return_slot=None if best is None else best["index"], scores=scores, evaluations=len(live))
