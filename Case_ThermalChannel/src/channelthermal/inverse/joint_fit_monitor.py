"""Exposed TRAIN-only intervention diagnostics, separate from independent assessment."""

import numpy as np
import torch

from honf_inverse_core.assembly.joint_network import integrate
from honf_inverse_core.assembly.joint_network_inputs import stack_joint_conditions
from honf_inverse_core.assembly.joint_objective import order_score

from .inventory_encoding import CENTER, RANGE
from .inventory_geometry import separation
from .joint_chart import chart, project
from .joint_service import JointGenerator, _realize, matched_inputs
from .spatial_conditions import XY

DRAWS = 4


def _summarize(values):
    values = np.asarray(values)
    return dict(trials=int(values.size), correct=int(np.sum(values > 0)), ties=int(np.sum(values == 0)),
                accuracy=float(np.mean(values > 0)) if values.size else None,
                mean=float(np.mean(values)) if values.size else None)


def _fixed(data, model, comparison, seed, alternates):
    """Compare two requests against the actual physical action difference."""
    visits = (comparison.first, comparison.second)
    answers = [data.answer(visit) for visit in visits]
    first, second = answers
    event = first["event"]
    for name in ("final", "active"):
        if not np.array_equal(event[name], second["event"][name]):
            raise ValueError(f"Physical comparison has different {name} records")
    source = data.source(visits[0])
    final, active = event["final"], event["active"]
    device = next(model.parameters()).device
    noise = matched_inputs(source, seed, DRAWS, 0, device)[1]
    packets = [data.pack(visit, ignore_intervals=omit) for omit in (False, True) for visit in visits]
    alternate = None
    for candidate in alternates:
        other = data.source(candidate)
        if (len(source["members"]) != len(other["members"]) or source["capture_id"] == other["capture_id"]
                or source["member_ids"] != other["member_ids"] or source["power_mode"] != other["power_mode"]
                or source["locked_axes"] != other["locked_axes"]):
            continue
        from dataclasses import replace
        changed = replace(candidate, condition=visits[0].condition, group_index=-1)
        field = data.snapshot(candidate).observation.field
        if (not field.valid[list(changed.condition.required_sites)].any(1).all()
                or not all(field.valid[i, j] for i, j in changed.condition.required_factors)):
            continue
        alternate = other
        packets.append(data.pack(changed))
        break
    batch = stack_joint_conditions(packets, device=device)
    scales = np.asarray(data.scales)
    context = model.encode(batch, torch.as_tensor(scales, dtype=torch.float32, device=device))
    context = type(context)(*(item.repeat_interleave(DRAWS, dim=0) for item in context))

    def tiled(array, dtype=torch.float32):
        return torch.as_tensor(array, dtype=dtype, device=device).expand(len(packets) * DRAWS, *array.shape)

    reference = tiled(first["reference"])
    if alternate is not None:
        alternate_ref, _ = chart(alternate, final, active, scales)
        reference = reference.clone()
        reference[-DRAWS:] = reference.new_tensor((alternate_ref - CENTER) / RANGE)
    z, _, velocity = integrate(model, context, tiled(final, torch.bool), tiled(active, torch.bool),
                                    reference, tiled(first["projector"]),
                                    noise.repeat(len(packets), 1, 1), return_trace=True)
    difference = tiled(first["target"] - second["target"])[:DRAWS]
    raw, reverse, blank, blank_reverse = z[:4 * DRAWS].chunk(4)
    initial, opposite = velocity[:2 * DRAWS, 0].chunk(2)
    proposal = order_score(difference, raw, reverse)
    projected = []
    for latent in z[:2 * DRAWS].cpu().numpy():
        physical = first["physical_reference"] + latent * scales
        executed = project(source, final, active, physical)
        projected.append((executed - first["physical_reference"]) / scales)
    after = torch.as_tensor(np.stack(projected), device=device, dtype=torch.float32)
    decoded = order_score(difference, *after.chunk(2))
    signed = context.jacobian * context.residual[..., None, None]
    signed = (z.new_tensor(first["projector"]) @ signed.sum(1).flatten(1).T).T
    signed_motion = (signed[:2 * DRAWS] * z[:2 * DRAWS].flatten(1)).sum(-1)
    return dict(alternate_source=None if alternate is None else alternate["source_id"],
                source_distance=None if alternate is None else (raw - z[-DRAWS:]).flatten(1).norm(dim=1).tolist(),
                family=comparison.family, category=comparison.category, comparison_index=int(comparison.index),
                first_edit=int(visits[0].edit_index), second_edit=int(visits[1].edit_index),
                velocity_score=order_score(difference, initial, opposite).tolist(),
                proposal_score=proposal.tolist(), projected_score=decoded.tolist(),
                projected_sign_flips=int(((proposal * decoded) < 0).sum()),
                no_interval_score=order_score(difference, blank, blank_reverse).tolist(),
                signed_projected_motion=signed_motion.tolist(),
                request_distance=(raw - reverse).flatten(1).norm(dim=1).tolist(),
                noise_distance=(raw[1:] - raw[:1]).flatten(1).norm(dim=1).tolist(),
                signed_velocity=(signed[:2 * DRAWS] * velocity[:2 * DRAWS, 0].flatten(1)).sum(-1).tolist())


def _autonomous(data, generator, visit, seed, archive):
    """One fixed joint request per start. No response correction precedes these tests."""
    snapshot = data.snapshot(visit)
    source = snapshot.source
    batch = generator.draw(snapshot, visit.condition, seed=seed, count=DRAWS, keep_inventory=True,
                           correct=False, trace=False)
    choices = []
    required = XY[list(visit.condition.required_sites)]
    for draw in batch["draws"]:
        initial = draw["initial"]
        record = dict(legal=initial["legal"], reason=initial["reason"], repaired=False, kind=draw["kind"])
        if initial["members"] is not None:
            final, active = map(np.asarray, (draw["final"], draw["active"]))
            values = np.zeros_like(active, dtype=float)
            values[final] = initial["members"]
            members = values[final]
            if not initial["legal"]:
                decoded = _realize(source, final, active, values, required, draw["index"])
                record["repaired"] = bool(decoded["legal"])
            nearest = min((separation(members, edge["members"])["distance"], edge["edit_id"])
                          for edge in archive[source["source_id"]])
            motion = np.linalg.norm((members - source["members"]) / data.scales[:len(members)], axis=1)
            record.update(closest_distance=nearest[0], closest_edit=nearest[1],
                          effective_owners=int((motion > 1e-3).sum()), active_axes=int(active.sum()),
                          largest_share=float(motion.max() / max(motion.sum(), 1e-12)),
                          projection=initial["projection_size"])
        choices.append(record)
    return choices


@torch.no_grad()
def diagnostics(data, model, epoch):
    """The correction trigger uses the familiar, fixed-record physical comparisons."""
    from collections import defaultdict

    model.eval()
    generator = JointGenerator(model, data.normalization, data.configuration, data.seed, epoch, data.guidance)
    archive = defaultdict(list)
    for edit in data.bank.edits:
        archive[edit["source_id"]].append(edit)
    result = {}
    for split, visits in data.monitors.items():
        rows = []
        for item in visits:
            visit = next((v for v in item.physical if v.stratum == "joint_guard"), item.physical[0])
            source = data.source(visit)
            seed = [20261220, 19, int(visit.source_index), data.seed]
            row = dict(source_id=source["source_id"], seed=seed,
                       autonomous=_autonomous(data, generator, visit, seed, archive))
            if item.comparison is not None:
                row["fixed"] = _fixed(data, model, item.comparison, seed,
                                      [entry.physical[0] for entry in visits])
            rows.append(row)
        draws = [draw for row in rows for draw in row["autonomous"]]
        pairs = [row["fixed"] for row in rows if "fixed" in row]
        metrics = {key: _summarize([x for pair in pairs for x in pair[key]])
                   for key in ("velocity_score", "proposal_score", "no_interval_score", "projected_score")}
        result[split] = dict(sources=len(rows), comparison_sources=len(pairs), draws=len(draws),
                             legal=sum(d["legal"] for d in draws), repaired=sum(d["repaired"] for d in draws),
                             **metrics, rows=rows)
    return dict(joint_diagnostics=result)
