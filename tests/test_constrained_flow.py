from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from honf_inverse_core.assembly.constrained_network import ConstrainedNetwork, _geometry_features, signed_deficits
from honf_inverse_core.assembly.constrained_objective import constrained_losses, interpolate_constrained
from honf_inverse_core.assembly.constrained_types import ConstrainedBatch, Demand, RevisionSource
from honf_inverse_core.assembly.local_types import (
    LocalInitial,
    LocalPublic,
    LocalSpec,
    clamp_members,
    normalized_measure,
)


@pytest.fixture
def flow():
    spec = LocalSpec(spatial_dim=3, member_dim=5, field_dim=3, member_types=2, term_dim=6, condition_dim=2)
    rng = torch.Generator().manual_seed(161)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        model = ConstrainedNetwork(spec, residual=True)
    batch_size, query_count, member_count, term_count = 2, 4, 4, 6
    active = torch.tensor([[True, True, True, False], [True, True, False, False]])
    measure = torch.tensor([[2.0, 1.0, 3.0, 0.0], [1.0, 3.0, 2.0, 0.0]])
    observed = torch.zeros(batch_size, query_count, spec.field_dim, dtype=torch.bool)
    observed[:, 2, 1] = True
    values = torch.ones_like(observed, dtype=torch.float32).masked_fill(~observed, torch.nan)
    free = active[..., None].expand(-1, -1, spec.member_dim).clone()
    free[:, 0, -1] = False
    fixed = torch.full(free.shape, 0.25).masked_fill(free, torch.nan)
    support = torch.zeros(batch_size, query_count, term_count, 2)
    support[:, 0, :2, 0] = support[:, 1, :2, 1] = 1
    support[:, 2, 2:4, 0] = support[:, 0, 4, 0] = 1
    positions = torch.rand(batch_size, query_count, spec.spatial_dim, generator=rng)
    positions[:, 0] = torch.tensor([0.5, 0.25, 0.5])
    public = LocalPublic(
        terms=torch.randn(batch_size, term_count, spec.term_dim, generator=rng),
        term_mask=torch.ones(batch_size, term_count, dtype=torch.bool),
        global_terms=torch.tensor([[False] * 5 + [True]]).expand(batch_size, -1),
        support=support,
        positions=positions,
        measure=measure,
        observed=observed,
        values=values,
        member_types=torch.tensor([[0, 1, 0, -1], [1, 1, -1, -1]]),
        active=active,
        fixed=fixed,
        free=free,
        condition=torch.randn(batch_size, spec.condition_dim, generator=rng),
    )

    def rows(tensor):
        return torch.tensor(tensor).expand(batch_size, -1).clone()

    bounds = [[[6.0, 9.0], [torch.nan, 3.0], [4.5, 5.5], [10.0, torch.nan], [-6.0, -2.0], [0.0, 1.0]]]
    geometry = torch.tensor([True, False])
    axes = rows([20.0, 8.0, 10.0]).masked_fill(~geometry[:, None], torch.nan)
    demand = Demand(
        channel=rows([0, 0, 1, 0, 2, 0]),
        bounds=torch.tensor(bounds).expand(batch_size, -1, -1).clone(),
        present=torch.tensor(
            [[[True, True], [False, True], [True, True], [True, False], [True, True], [True, True]]]
        ).expand(batch_size, -1, -1),
        closed=torch.tensor(
            [[[True, True], [False, True], [True, True], [False, False], [True, True], [True, True]]]
        ).expand(batch_size, -1, -1),
        scale=rows([2.0, 1.0, 0.5, 2.0, 0.0, 1.0]),
        local=~public.global_terms,
        field_offset=rows([10.0, 2.0, -4.0]),
        field_scale=rows([2.0, 3.0, 0.5]),
        axes=axes,
        member_offset=rows([8.0, 2.0, -1.0]),
        member_scale=rows([4.0, 2.0, 1.0]),
        size=torch.full((batch_size, member_count), 0.5),
        clearance=torch.full((batch_size, member_count, member_count), 0.7),
        length=torch.tensor([4.0, torch.nan]),
        geometry=geometry,
        exact=rows([False, False, True, False, False, False]),
    )
    members = torch.rand(batch_size, member_count, spec.member_dim, generator=rng)
    members[0, 0, :3] = torch.tensor([-0.5, 0.5, 0.0])
    members = clamp_members(public, members)
    fields = torch.randn(batch_size, query_count, spec.field_dim, generator=rng)
    source_fields = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [torch.nan] * spec.field_dim]])
    source_fields = source_fields.expand(batch_size, -1, -1)
    source_shares = torch.tensor(
        [
            [
                [0.9, 0.05, 0.05, torch.nan],
                [0.5, 0.5, 0.0, torch.nan],
                [0.0, 0.0, 0.0, torch.nan],
                [torch.nan] * member_count,
            ]
        ]
    )
    source = RevisionSource(
        revision=torch.tensor([True, False]),
        members=members.clone(),
        fields=source_fields,
        valid=(measure > 0)[..., None].expand_as(fields),
        strength=rows([2.0, 0.0, 0.6, torch.nan]),
        shares=source_shares.expand(batch_size, -1, -1),
        prior=torch.full((batch_size,), True),
        replay=torch.full((batch_size,), False),
    )
    return model, public, LocalInitial(members, fields), torch.tensor([0.4, 0.7]), demand, source


def test_signed_deficit_sides_units_and_missing_support(flow):
    _, public, _, _, demand, source = flow
    measured = signed_deficits(public, demand, source.fields, source.valid)
    torch.testing.assert_close(measured.value[0], torch.tensor([4.0, 4.0, 8.0, 10.0, -4.0, 0.0]))
    torch.testing.assert_close(measured.lower_deficit[0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(measured.upper_deficit[0], torch.tensor([0.0, 1.0, 5.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(measured.signed_deficit[0], torch.tensor([1.0, -1.0, -5.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(measured.lower_slack[0], torch.tensor([-1.0, 0.0, 7.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(measured.upper_slack[0], torch.tensor([2.5, -1.0, -5.0, 0.0, 0.0, 0.0]))
    assert measured.available[0].tolist() == [True, True, True, True, True, False]
    assert measured.scaled[0].tolist() == [True, True, True, True, False, False]
    assert measured.inside[0].tolist() == [False, False, False, False, True, False]

    missing = source.valid.clone()
    missing[0, 1, 0] = False
    provisional = signed_deficits(public, demand, source.fields, missing, provisional=True)
    assert provisional.available[0].tolist() == [False, False, False, True, True, False]
    assert not provisional.signed_deficit[0, :3].any()
    swapped = replace(public, support=public.support.flip(-1))
    reversed_roles = swapped.support.clone()
    reversed_roles[:, :, 2:] = public.support[:, :, 2:]
    negative = signed_deficits(replace(swapped, support=reversed_roles), demand, source.fields, source.valid)
    torch.testing.assert_close(negative.value[0, :2], torch.tensor([-4.0, -4.0]))


def test_physical_geometry_and_joint_permutations(flow):
    model, public, initial, time, demand, source = flow
    geometry = _geometry_features(public, demand, initial.members, model.spec.spatial_dim)
    expected_displacement = torch.tensor([1.0, -0.25, 1.5])
    expected_pair = torch.cat((expected_displacement, expected_displacement.norm().view(1), torch.tensor([0.125, 1.0])))
    torch.testing.assert_close(geometry.query_member[0, 0, 0], expected_pair)
    difference = (initial.members[0, 0, :3] - initial.members[0, 1, :3]) * demand.member_scale[0]
    torch.testing.assert_close(geometry.member_pair[0, 0, 1, 0], (difference.norm() - 0.7) / 4.0)
    assert not geometry.member_pair[0, 0, 0].any()
    assert not geometry.query_member[1].any() and not geometry.member_pair[1].any()

    members, queries, terms = [3, 1, 0, 2], [3, 2, 0, 1], [4, 5, 0, 2, 1, 3]
    moved_public = replace(
        public,
        terms=public.terms[:, terms],
        term_mask=public.term_mask[:, terms],
        global_terms=public.global_terms[:, terms],
        support=public.support[:, queries][:, :, terms],
        positions=public.positions[:, queries],
        measure=public.measure[:, queries],
        observed=public.observed[:, queries],
        values=public.values[:, queries],
        member_types=public.member_types[:, members],
        active=public.active[:, members],
        free=public.free[:, members],
        fixed=public.fixed[:, members],
    )
    moved_demand = replace(
        demand,
        channel=demand.channel[:, terms],
        bounds=demand.bounds[:, terms],
        present=demand.present[:, terms],
        closed=demand.closed[:, terms],
        scale=demand.scale[:, terms],
        local=demand.local[:, terms],
        exact=demand.exact[:, terms],
        size=demand.size[:, members],
        clearance=demand.clearance[:, members][:, :, members],
    )
    moved_source = replace(
        source,
        members=source.members[:, members],
        fields=source.fields[:, queries],
        valid=source.valid[:, queries],
        strength=source.strength[:, queries],
        shares=source.shares[:, queries][:, :, members],
    )
    with torch.no_grad():
        reference = model(public, initial.members, initial.fields, time, demand, source)
        moved = model(
            moved_public,
            initial.members[:, members],
            initial.fields[:, queries],
            time,
            moved_demand,
            moved_source,
        )
        absent = replace(public, active=torch.zeros_like(public.active))
        empty = model(absent, initial.members, initial.fields, time, demand, source, capture=True)
    torch.testing.assert_close(moved.member_velocity, reference.member_velocity[:, members], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(moved.field_velocity, reference.field_velocity[:, queries], atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(moved.assignment, reference.assignment[:, queries][:, :, members])
    assert not empty.member_velocity.any() and not empty.assignment.any() and not empty.prior_available.any()
    assert empty.field_velocity.isfinite().all()


def test_prior_bias_live_in_the_same_exchange_and_local_request_blocking(flow):
    model, public, initial, time, demand, source = flow
    with torch.no_grad():
        use = model(public, initial.members, initial.fields, time, demand, source, capture=True)
        no_prior = replace(source, prior=torch.zeros_like(source.prior))
        off = model(public, initial.members, initial.fields, time, demand, no_prior, capture=True)
        permuted = replace(source, shares=source.shares[:, :, [1, 0, 2, 3]])
        permuted_use = model(public, initial.members, initial.fields, time, demand, permuted)
        replay = model(public, initial.members, initial.fields, time, demand, replace(source, replay=~source.replay))
        end = model(public, initial.members, initial.fields, torch.ones_like(time), demand, source)
        end_off = model(public, initial.members, initial.fields, torch.ones_like(time), demand, no_prior)

        changed = replace(public, terms=public.terms.clone())
        changed.terms[:, 0] *= -1
        changed_demand = replace(demand, bounds=demand.bounds.clone())
        changed_demand.bounds[:, 0] = torch.tensor([-9.0, -6.0])
        blocked = model(public, initial.members, initial.fields, time, demand, source, block_transfer=True)
        blocked_changed = model(
            changed,
            initial.members,
            initial.fields,
            time,
            changed_demand,
            source,
            block_transfer=True,
        )
        live_changed = model(changed, initial.members, initial.fields, time, changed_demand, source)

    assert use.prior_available.tolist() == [[True, False, False, False], [False, False, False, False]]
    gate = use.blocks[0].source_gate[0, 0]
    assert 0 < gate < 1 and not off.blocks[0].source_gate.any()
    multiplier = (0.2 + 0.8 * 3 * source.shares[0, 0, :3]).pow((1 - time[0]) * gate)
    expected = off.blocks[0].assignment[0, 0, :3] * multiplier
    torch.testing.assert_close(use.blocks[0].assignment[0, 0, :3], expected / expected.sum())
    assert torch.equal(use.blocks[0].assignment[0, 1:], off.blocks[0].assignment[0, 1:])
    assert torch.equal(use.member_velocity[1], off.member_velocity[1])
    assert not torch.allclose(use.member_velocity[0], permuted_use.member_velocity[0])
    assert torch.equal(use.member_velocity, replay.member_velocity)
    assert torch.equal(end.member_velocity, end_off.member_velocity)
    assert torch.equal(blocked.member_velocity, blocked_changed.member_velocity)
    assert not torch.equal(blocked.field_velocity, blocked_changed.field_velocity)
    assert not torch.allclose(use.member_velocity, live_changed.member_velocity)
    for block, exchange in zip(model.blocks, use.blocks, strict=True):
        torch.testing.assert_close(exchange.incidence, exchange.assignment * exchange.strength[..., :1])
        mass = (normalized_measure(public.measure)[..., None] * exchange.incidence).sum(dim=1)
        torch.testing.assert_close(exchange.service_mass, mass)
        expected_return = exchange.incidence @ block.return_embedding(exchange.provisional_members)
        torch.testing.assert_close(exchange.returned, expected_return)
    assert torch.count_nonzero(use.field_velocity[public.observed]) == 0
    assert torch.count_nonzero(use.early_field_velocity[public.observed]) == 0
    assert torch.count_nonzero(use.member_velocity[~public.free]) == 0


def test_static_control_uses_the_same_parameters_and_detached_provisional_feature(flow):
    model, public, initial, time, demand, _ = flow
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        control = ConstrainedNetwork(model.spec, residual=False)
    for name, parameter in model.state_dict().items():
        assert torch.equal(parameter, control.state_dict()[name])
    source = RevisionSource.direct(public)
    with torch.no_grad():
        start = model(public, initial.members, initial.fields, torch.zeros_like(time), demand, source)
        control_start = control(public, initial.members, initial.fields, torch.zeros_like(time), demand, source)
    control_late = control(public, initial.members, initial.fields, time, demand, source, capture=True)
    residual = model(public, initial.members, initial.fields, time, demand, source, capture=True)
    assert torch.equal(start.member_velocity, control_start.member_velocity)
    assert torch.equal(start.field_velocity, control_start.field_velocity)
    assert torch.equal(residual.early_field_velocity, control_late.early_field_velocity)
    assert torch.equal(residual.provisional_fields, control_late.provisional_fields)
    assert not torch.allclose(residual.member_velocity, control_late.member_velocity)
    assert torch.equal(residual.provisional_fields[public.observed], public.values[public.observed])
    assert not residual.provisional_deficits.available[:, 2].any()
    (detached_gradient,) = torch.autograd.grad(
        residual.field_velocity.sum(),
        residual.early_field_velocity,
        allow_unused=True,
    )
    assert detached_gradient is None


def test_objective_uses_revision_member_base_and_matched_weighted_losses(flow):
    model, public, initial, time, demand, source = flow
    initial = replace(initial, members=initial.members + 1.0)
    member_base = torch.where(source.revision[:, None, None], source.members, initial.members)
    target_members = member_base + torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0])
    field_valid = torch.zeros_like(public.observed)
    field_valid[0, :3, 0] = field_valid[0, 1, 2] = field_valid[0, 2, 1] = field_valid[1, 0, 1] = True
    target_fields = (initial.fields + torch.tensor([1.0, 2.0, 3.0])).masked_fill(~field_valid, torch.nan)
    batch = ConstrainedBatch(
        public,
        initial,
        target_members,
        target_fields,
        field_valid,
        time,
        torch.tensor([2.0, 0.5]),
        demand=demand,
        source=source,
    )

    class ConstantVelocity:
        spec = model.spec

        def __call__(self, request, members, fields, interpolation_time, terms, current):
            assert request is public and terms is demand and current is source
            return SimpleNamespace(
                member_velocity=torch.zeros_like(members),
                field_velocity=torch.zeros_like(fields),
                early_field_velocity=torch.ones_like(fields),
            )

    def geometry(provisional, request):
        supplied = request.active[..., None] & ~request.free
        assert torch.equal(provisional[supplied], request.fixed[supplied])
        return provisional.new_full((len(time),), 2.0)

    state, target = interpolate_constrained(batch)
    expected = member_base + time[:, None, None] * torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0])
    torch.testing.assert_close(state.members[public.free], expected[public.free])
    torch.testing.assert_close(target.fields[0, 0, 0], torch.tensor(1.0))
    assert torch.equal(state.fields[public.observed], public.values[public.observed])
    losses = constrained_losses(ConstantVelocity(), batch, geometry)
    weights = batch.state_weight
    torch.testing.assert_close(losses["design"], 6.5 * weights)
    torch.testing.assert_close(losses["field"], torch.tensor([5.0, 4.0]) * weights)
    torch.testing.assert_close(losses["early"], torch.tensor([2.0, 1.0]) * weights)
    torch.testing.assert_close(losses["geometry"], 4 * time.square() * weights)
    torch.testing.assert_close(
        losses["total"], losses["design"] + 0.5 * losses["field"] + 0.1 * losses["geometry"] + 0.1 * losses["early"]
    )


def test_live_gradients_reach_relative_geometry_deficits_and_source_gate(flow):
    model, public, initial, time, demand, source = flow
    source = replace(
        source,
        fields=source.fields.clone().requires_grad_(),
        shares=source.shares.clone().requires_grad_(),
    )
    fields = source.fields.detach()
    batch = ConstrainedBatch(
        public, initial, initial.members + 0.2, fields, source.valid, time, torch.ones(2), demand=demand, source=source
    )
    losses = constrained_losses(model, batch, lambda members, request: members.square().mean(dim=(1, 2)))
    first = model.blocks[0]

    def gradients(loss, *parameters):
        derivatives = torch.autograd.grad(loss.sum(), parameters, retain_graph=True)
        assert all(derivative.isfinite().all() and derivative.norm() > 0 for derivative in derivatives)

    gradients(
        losses["design"],
        first.message.weight,
        first.relative_geometry.weight,
        first.clearance_bias.weight,
        first.prior_gate.weight,
        model.source_deficit_input.term_message.weight,
        model.provisional_deficit_input.term_message.weight,
    )
    gradients(losses["field"], first.return_embedding.weight, model.field_output.weight)
    gradients(losses["early"], first.return_embedding.weight, model.field_output.weight)
    losses["total"].mean().backward()
    assert source.fields.grad is None and source.shares.grad is None
