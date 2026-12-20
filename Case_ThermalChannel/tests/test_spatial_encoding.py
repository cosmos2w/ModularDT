"""Routed spatial packing, legacy transfer and the hybrid objective."""

from dataclasses import replace

import numpy as np
import torch

from channelthermal.inverse.inventory_encoding import CAPACITY, SLOTS, FieldPacket, SourceSnapshot
from channelthermal.inverse.inventory_packets import OPERATIONS, request_row
from channelthermal.inverse.inventory_reader import InventoryObservation
from channelthermal.inverse.inventory_routes import ROUTED
from channelthermal.inverse.inventory_service import conditioning as legacy_conditioning
from channelthermal.inverse.multiregion_operations import CELLS
from channelthermal.inverse.spatial_conditions import FACTOR_MASK, XY, cell_rectangle, compile_condition, legacy_row, linear_row
from channelthermal.inverse.spatial_encoding import conditioning, pack_condition, prepare_source, spatial_model, stack_conditioning
from channelthermal.inverse.spatial_routes import (
    FROZEN_MOMENTS, SPATIAL_GEOMETRY, SPATIAL_MEMBER, SPATIAL_ROUTED, independent_paths,
)
from channelthermal.inverse.transport_reader import TransportObservation
from honf_inverse_core.assembly.inventory_objective import objective


NORMALIZATION = dict(field_mean=[.3, .1, .2, .02, 2.], field_std=[.4, .1, .2, .3, 3.])


def _snapshot():
    members = np.asarray([[2., 2., 1.2], [5., 4., 1.3], [9., 3., 1.4]])
    source = dict(members=members, member_ids=("left", "middle", "right"), capture_id="fixture",
                  locked_axes=np.zeros((3, 3), bool), locked_survival=[True, False, False],
                  allowed_counts=[2, 3, 4], power_mode="bounded", power_bounds=[3., 4.5], reynolds=90.)
    environment = np.array([[1., 1.], [3., 3.], [7., 3.], [11., 5.]])
    factor = np.column_stack((XY[:, 0], XY[:, 1], XY[:, 0] - XY[:, 1], np.zeros(len(XY)), XY.sum(1)))
    factor[~FACTOR_MASK] = 0.
    receiver, donor = np.array([0, 0, 1, 0, 1, 2]), np.array([0, 1, 1, 3, 4, 5])
    path = np.column_stack((np.repeat(np.arange(len(XY)), len(donor)), np.tile(receiver, len(XY)),
                            np.tile(donor, len(XY)))).astype(np.uint16)
    mass = np.tile(np.array([.1, .09, .21, .2, .15, .25], dtype=np.float32), len(XY))
    field = TransportObservation(
        fields=factor, valid=FACTOR_MASK, fluid=np.ones(len(XY), bool), native_support=np.ones(len(XY), bool),
        members=members, member_ids=source["member_ids"], query_ids=tuple(map(str, range(len(XY)))),
        cell_indices=np.arange(len(XY)), positions=XY, identity={}, timing_seconds={}, work={},
    )
    observation = InventoryObservation(field, path, mass, np.arange(3), np.arange(4), environment,
                                      np.full(4, 18.), {}, {})
    return SourceSnapshot(source, observation)


def _crop(snapshot):
    observation = snapshot.observation
    field = observation.field
    sliced = replace(field, fields=field.fields[CELLS], valid=field.valid[CELLS], fluid=field.fluid[CELLS],
                     native_support=field.native_support[CELLS], cell_indices=CELLS, positions=XY[CELLS],
                     query_ids=tuple(str(i) for i in CELLS))
    lookup = np.full(len(XY), -1)
    lookup[CELLS] = np.arange(len(CELLS))
    sites = lookup[observation.indices[:, 0]]
    indices = observation.indices[sites >= 0].copy()
    indices[:, 0] = sites[sites >= 0]
    return SourceSnapshot(snapshot.source, replace(observation, field=sliced, indices=indices,
                                                   coefficients=observation.coefficients[sites >= 0]))


def _band():
    up = linear_row(cell_rectangle(20, 42, 8, 8), 4, scale=3., low=1., high=2.)
    down = linear_row(cell_rectangle(44, 42, 8, 8), 4, scale=3., low=1., high=2.)
    flow = legacy_row(request_row("flow", .5, -.25, .25, kind="guard"))
    return compile_condition([up]), compile_condition([up, flow]), compile_condition([down, flow])


def test_legacy_dynamic_basis_and_unavailable_sentinels():
    snapshot = _snapshot()
    legacy = _crop(snapshot)
    frozen = prepare_source(snapshot, NORMALIZATION, FROZEN_MOMENTS)
    for operation in OPERATIONS:
        row = request_row(operation, 1.7, None, -.2, high_closed=False)
        compiled = compile_condition([legacy_row(row)])
        physical = pack_condition(frozen, compiled)
        reference, _ = legacy_conditioning(legacy, FieldPacket((row,)), NORMALIZATION, ROUTED)
        for key in reference:
            np.testing.assert_allclose(physical[key], reference[key], atol=1e-6, rtol=1e-6, err_msg=operation)

    fields = snapshot.observation.field
    sentinel = replace(fields, fields=np.where(FACTOR_MASK, fields.fields, 123456789.))
    changed = SourceSnapshot(snapshot.source, replace(snapshot.observation, field=sentinel))
    row = linear_row((3015, 3016), 4, scale=1., low=.5, high=1.5)
    compiled = compile_condition([row])
    for treatment in (FROZEN_MOMENTS, SPATIAL_ROUTED):
        first, _ = conditioning(snapshot, compiled, NORMALIZATION, treatment)
        second, _ = conditioning(changed, compiled, NORMALIZATION, treatment)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])


def test_marginal_and_member_remove_only_correspondence():
    snapshot = _snapshot()
    observation = snapshot.observation
    paths, masses, audit = independent_paths(observation.indices, observation.coefficients, len(XY), 4, 3)
    assert all(values["changed_mass"] > 0. and values["unchanged_fraction"] < 1. for values in audit.values())
    assert max(values["receiver_max_error"] for values in audit.values()) < 1e-12
    assert max(values["donor_max_error"] for values in audit.values()) < 1e-12
    changed = SourceSnapshot(snapshot.source, replace(observation, indices=paths, coefficients=masses))
    packet = _band()[1]
    for treatment in (SPATIAL_GEOMETRY, SPATIAL_MEMBER, SPATIAL_ROUTED):
        first, _ = conditioning(snapshot, packet, NORMALIZATION, treatment)
        second, _ = conditioning(changed, packet, NORMALIZATION, treatment)
        if treatment == SPATIAL_ROUTED:
            assert len(first["edge_mass"]) < len(second["edge_mass"])
        else:
            for key in first:
                np.testing.assert_allclose(first[key], second[key], atol=1e-6, rtol=1e-6)


def _training_batch(source):
    n = len(source["present"])
    present = source["present"]
    active = torch.zeros(n, SLOTS, 3, dtype=torch.bool)
    active[:, 1, 0] = True
    nothing = torch.zeros(n, dtype=torch.long)
    event = dict(hold=nothing, inventory=nothing, survivors=nothing + CAPACITY, final=present,
                 active=active, occupancy=nothing, power_activity=nothing)
    projector = torch.zeros(n, 3, SLOTS, SLOTS)
    projector[:, 0, 1, 1] = 1.
    reference = torch.zeros(n, SLOTS, 3)
    return dict(source=source, event=event, projector=projector, reference=reference,
                target=reference.clone(), noise=torch.full_like(reference, .4), time=torch.full((n,), .35))


def test_spatial_padded_objective_gradient_and_permutation():
    torch.manual_seed(37)
    snapshot = _snapshot()
    packets = _band()
    prepared = prepare_source(snapshot, NORMALIZATION, SPATIAL_ROUTED, cache_bytes=2**20)
    entries = [pack_condition(prepared, packet) for packet in packets]
    model, _ = spatial_model(entries[0], SPATIAL_ROUTED, width=32)
    batch = _training_batch(stack_conditioning(entries))
    combined, eligible, _ = objective(model, batch)
    assert torch.isfinite(combined).all() and eligible.any()
    batched = torch.autograd.grad(combined.sum(), tuple(model.parameters()))
    separate = [objective(model, _training_batch(stack_conditioning([entry])))[0] for entry in entries]
    torch.testing.assert_close(combined, torch.cat(separate))
    eager = torch.autograd.grad(sum(row.sum() for row in separate), tuple(model.parameters()))
    for expected, actual in zip(eager, batched, strict=True):
        torch.testing.assert_close(expected, actual, atol=5e-6, rtol=3e-5)
    assert batched[list(dict(model.named_parameters())).index("term.weight")].abs().sum() > 0

    permutation = np.r_[np.arange(CAPACITY)[::-1], CAPACITY]
    original = model.encode(batch["source"])
    permuted = model.encode(stack_conditioning(entries, [permutation] * len(entries)))
    torch.testing.assert_close(original.tokens[:, permutation], permuted.tokens)
    torch.testing.assert_close(original.pooled, permuted.pooled)
    row_order = replace(packets[1], rows=tuple(reversed(packets[1].rows)))
    reversed_context = model.encode(stack_conditioning([pack_condition(prepared, row_order)]))
    torch.testing.assert_close(original.tokens[1:2], reversed_context.tokens)
    logits = model.hold(original.pooled)
    assert not torch.allclose(logits[1], logits[2])
    velocity = model.velocity(original, batch["event"]["final"], batch["event"]["active"],
                              batch["reference"], batch["noise"], batch["time"])
    assert not torch.allclose(velocity[1], velocity[2])
