from dataclasses import replace
from math import log

import pytest
import torch
from torch import nn

from honf_inverse_core.assembly.local_network import LocalAssemblyNetwork, LocalPrediction
from honf_inverse_core.assembly.local_objective import LocalBatch, align_local_slots, interpolate_local, local_losses
from honf_inverse_core.assembly.local_sampling import sample_local
from honf_inverse_core.assembly.local_types import LocalInitial, LocalPublic, LocalSpec, normalized_measure


@pytest.fixture
def assembly():
    rng = torch.Generator().manual_seed(129)
    spec = LocalSpec(3, 5, 3, 2, 6, 3, (2, 3, 4))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(842)
        model = LocalAssemblyNetwork(spec)
    active = torch.tensor([[True, True, True, False], [True, False, False, False]])
    fields = torch.randn(2, 4, 3, generator=rng)
    observed = torch.zeros_like(fields, dtype=torch.bool)
    observed[0, 0, 2] = observed[1, 2, 0] = True
    free = active[..., None].expand(-1, -1, 5).clone()
    free[..., -1] = False
    free[0, 2, 0] = False
    fixed = torch.randn(2, 4, 5, generator=rng).masked_fill(free, torch.nan)
    fixed[0, 1, -1] = fixed[0, 0, -1]
    support = torch.zeros(2, 4, 3, 2)
    support[:, 0, 0, 0] = support[:, 1, 0, 1] = 1
    support[:, 1, 1, 0] = support[:, 1, 1, 1] = 0.5
    public = LocalPublic(
        terms=torch.randn(2, 3, 6, generator=rng),
        term_mask=torch.ones(2, 3, dtype=torch.bool),
        support=support,
        global_terms=torch.tensor([[False, False, True], [False, False, True]]),
        positions=torch.rand(2, 4, 3, generator=rng) * torch.tensor([30.0, 0.4, 4.0]),
        measure=torch.tensor([[2.0, 1.0, 3.0, 0.0], [1.5, 0.3, 1.0, 0.0]]),
        observed=observed,
        values=fields.masked_fill(~observed, torch.nan),
        member_types=torch.tensor([[0, 0, 1, -1], [1, -1, -1, -1]]),
        active=active,
        fixed=fixed,
        free=free,
        condition=torch.randn(2, 3, generator=rng),
    )
    initial = LocalInitial(torch.randn(2, 4, 5, generator=rng), fields.masked_fill(observed, torch.nan))
    time = torch.tensor([0.35, 0.8])
    return model, public, initial, time


def test_local_demand_and_applied_exchange(assembly):
    model, public, initial, time = assembly
    public.validate(model.spec)
    reversed_demand = public.terms.clone()
    reversed_demand[:, 0] *= -1
    alternative = replace(public, terms=reversed_demand)
    forward = model(public, initial.members, initial.fields, time, capture=True)
    reversed_forward = model(alternative, initial.members, initial.fields, time, capture=True)
    first, reversed_first = forward.blocks[0], reversed_forward.blocks[0]
    assert not torch.allclose(first.signed_contribution[:, :2], reversed_first.signed_contribution[:, :2])
    assert torch.equal(first.signed_contribution[:, 2:], reversed_first.signed_contribution[:, 2:])
    assert not torch.allclose(first.member_velocity, reversed_first.member_velocity)
    assert not torch.allclose(forward.member_velocity, reversed_forward.member_velocity)
    assert forward.assignment is forward.blocks[-1].assignment
    assert forward.strength is forward.blocks[-1].strength

    weight = normalized_measure(public.measure)[..., None]
    for block, exchange in zip(model.blocks, forward.blocks, strict=True):
        incidence = exchange.assignment * exchange.strength[..., :1]
        torch.testing.assert_close(exchange.service_mass, (weight * incidence).sum(dim=1))
        torch.testing.assert_close(exchange.returned, incidence @ block.return_embedding(exchange.provisional_members))

    blocked = model(public, initial.members, initial.fields, time, block_transfer=True, capture=True)
    blocked_reverse = model(alternative, initial.members, initial.fields, time, block_transfer=True, capture=True)
    assert torch.equal(blocked.member_velocity, blocked_reverse.member_velocity)
    assert not torch.equal(blocked.field_velocity, blocked_reverse.field_velocity)
    for exchange in blocked.blocks:
        for tensor in (exchange.signed_contribution, exchange.service_mass, exchange.returned):
            assert torch.isfinite(tensor).all() and torch.count_nonzero(tensor) == 0


def test_permutations_empty_support_and_public_validation(assembly):
    model, public, initial, time = assembly
    member_order = torch.tensor([3, 2, 0, 1])
    query_order = torch.tensor([3, 2, 0, 1])
    term_order = torch.tensor([2, 0, 1])
    reordered = replace(
        public,
        terms=public.terms[:, term_order],
        term_mask=public.term_mask[:, term_order],
        support=public.support[:, query_order][:, :, term_order],
        global_terms=public.global_terms[:, term_order],
        positions=public.positions[:, query_order],
        measure=public.measure[:, query_order],
        observed=public.observed[:, query_order],
        values=public.values[:, query_order],
        member_types=public.member_types[:, member_order],
        active=public.active[:, member_order],
        fixed=public.fixed[:, member_order],
        free=public.free[:, member_order],
    )
    with torch.no_grad():
        original = model(public, initial.members, initial.fields, time, project_context=True)
        changed = model(reordered, initial.members[:, member_order], initial.fields[:, query_order], time,
                        project_context=True)
        torch.testing.assert_close(changed.member_velocity, original.member_velocity[:, member_order], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(changed.field_velocity, original.field_velocity[:, query_order], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(changed.assignment, original.assignment[:, query_order][:, :, member_order])
        torch.testing.assert_close(changed.context, original.context[:, query_order], atol=1e-6, rtol=1e-5)

        no_members = replace(public, active=torch.zeros_like(public.active))
        empty = model(no_members, initial.members, initial.fields, time, capture=True)
        assert torch.isfinite(empty.field_velocity).all()
        assert torch.count_nonzero(empty.member_velocity) == torch.count_nonzero(empty.assignment) == 0
        assert torch.count_nonzero(empty.strength[..., 0]) == 0
        assert (empty.strength[public.measure > 0][:, 1] > 0).all()

    with pytest.raises(ValueError, match="outside the declared vocabulary"):
        replace(public, member_types=torch.full_like(public.member_types, 10)).validate(model.spec)
    invalid = public.support.clone()
    invalid[:, 0, 0, 0] = -1
    with pytest.raises(ValueError, match="ordered|Ordered"):
        replace(public, support=invalid).validate(model.spec)


def test_euler_clamps_and_intervention_on_same_public_draw(assembly, monkeypatch):
    model, public, initial, _ = assembly

    def projection_used(*args):
        pytest.fail("A public draw evaluated its auxiliary context head")

    monkeypatch.setattr(model.context_projection, "forward", projection_used)
    before = torch.get_rng_state().clone()
    reference = sample_local(model, public, initial, capture=True)
    changed = sample_local(model, public, initial, intervene=True, capture=True)
    assert torch.equal(before, torch.get_rng_state())
    assert len(reference.frames) == len(changed.frames) == 8
    supplied = public.active[..., None] & ~public.free
    member_frozen = ~public.active[..., None] | ~public.free
    field_frozen = (public.measure <= 0)[..., None] | public.observed
    for draw in (reference, changed):
        for frame in draw.frames:
            assert (frame.time == frame.step / 8).all()
            assert torch.equal(frame.members[supplied], public.fixed[supplied])
            assert torch.equal(frame.fields[public.observed], public.values[public.observed])
            assert torch.count_nonzero(frame.prediction.member_velocity[member_frozen]) == 0
            assert torch.count_nonzero(frame.prediction.field_velocity[field_frozen]) == 0
        assert torch.equal(draw.members[supplied], public.fixed[supplied])
        assert torch.equal(draw.fields[public.observed], public.values[public.observed])
    for other, frame in zip(changed.frames[:6], reference.frames[:6], strict=True):
        assert torch.equal(other.prediction.member_velocity, frame.prediction.member_velocity)
        assert torch.equal(other.prediction.field_velocity, frame.prediction.field_velocity)
    first_altered, corresponding = changed.frames[-2], reference.frames[-2]
    assert torch.equal(first_altered.members, corresponding.members)
    assert torch.equal(first_altered.fields, corresponding.fields)
    applied = corresponding.prediction.blocks[0]
    mixed = first_altered.prediction.blocks[0]
    expected = applied.assignment.clone()
    expected[0, :, :2] = expected[0, :, :2].lerp(expected[0, :, :2].mean(dim=-1, keepdim=True), 0.25)
    torch.testing.assert_close(mixed.assignment, expected)
    assert torch.equal(mixed.strength, applied.strength)
    assert not torch.equal(first_altered.prediction.member_velocity, corresponding.prediction.member_velocity)


def test_matching_uses_physical_positions_and_preserves_fixed_slots():
    base = torch.tensor([[[10.0, 0.0], [0.0, 0.0], [50.0, 10.0], [65.0, 20.0]]])
    target = torch.tensor([[[0.1, 2.0], [9.9, -3.0], [65.0, 20.0], [50.0, 10.0]]])
    groups = torch.tensor([[0, 0, -1, -1]])
    index = align_local_slots(base, target, groups, torch.ones_like(groups, dtype=torch.bool))
    assert torch.equal(index, torch.tensor([[1, 0, 2, 3]]))


def test_objective_arithmetic_and_absent_targets():
    class ZeroVelocity(nn.Module):
        spec = LocalSpec(1, 2, 3, 1, 1, 1, (1, 2, 1))

        def forward(self, public, members, fields, time, *, project_context):
            shares = fields.new_tensor([[[0.5, 0.5], [0.75, 0.25], [0.25, 0.75]]]).expand(len(time), -1, -1)
            strength = fields.new_tensor([0.5, 1.0]).expand(len(time), 3, -1)
            return LocalPrediction(torch.zeros_like(members), torch.zeros_like(fields), shares, shares.log(), strength,
                                   fields.new_zeros((len(time), 3, 4)) if project_context else None, ())

    def doubled(tensor):
        return tensor.expand(2, *tensor.shape[1:])

    observed = torch.tensor([[[False, True, False], [False, False, False], [False, False, False]]])
    public = LocalPublic(
        terms=torch.zeros(2, 1, 1), term_mask=torch.zeros(2, 1, dtype=torch.bool), support=torch.zeros(2, 3, 1),
        global_terms=torch.zeros(2, 1, dtype=torch.bool), positions=torch.zeros(2, 3, 1),
        measure=doubled(torch.tensor([[4.0, 1.0, 5.0]])), observed=doubled(observed), values=observed.expand(2, -1, -1) * 7.0,
        member_types=torch.zeros(2, 2, dtype=torch.long), active=torch.ones(2, 2, dtype=torch.bool),
        fixed=doubled(torch.tensor([[[0.0, 5.0], [0.0, 0.0]]])),
        free=doubled(torch.tensor([[[True, False], [True, True]]])), condition=torch.zeros(2, 1),
    )
    nan = float("nan")
    valid = torch.tensor([[[True, True, False], [True, False, False], [False, True, False]]])
    batch = LocalBatch(
        public, LocalInitial(torch.zeros(2, 2, 2), torch.zeros(2, 3, 3)),
        doubled(torch.tensor([[[2.0, 999.0], [4.0, 8.0]]])),
        doubled(torch.tensor([[[2.0, 7.0, nan], [4.0, nan, nan], [nan, 5.0, nan]]])),
        doubled(valid), torch.full((2,), 0.5), torch.tensor([2.0, 0.5]),
        teacher_context=doubled(torch.tensor([[[1.0, 2.0, nan, 4.0], [3.0, 6.0, nan, nan], [nan, nan, nan, nan]]])),
        context_valid=doubled(torch.tensor([[[True, True, True], [True, True, False], [False, False, False]]])),
        context_variable=torch.tensor([True, True, False, True]),
        teacher_incidence=doubled(torch.tensor([[[1.0, 0.0], [0.5, 0.5], [nan, nan]]])),
        teacher_strength=doubled(torch.tensor([[[2.0, 3.0], [1.0, 4.0], [0.0, 5.0]]])),
        teacher_valid=torch.ones(2, 3, dtype=torch.bool),
    )

    def geometry(members, request):
        assert torch.equal(members[~request.free], request.fixed[~request.free])
        return members.new_full((2,), 2.0)

    model = ZeroVelocity()
    losses = local_losses(model, batch, geometry, context_weight=0.25, member_weight=0.20)
    for name, unweighted in (
        ("design", 37.0), ("field", 15.7), ("geometry", 1.0), ("context", 29 / 12),
        ("member", 0.25 * ((8 * log(2) + 0.5 * log(4 / 3)) / 9 + 0.25 * 11.55)),
    ):
        torch.testing.assert_close(losses[name], unweighted * batch.state_weight)
    torch.testing.assert_close(losses["common"], losses["design"] + 0.5 * losses["field"] + 0.1 * losses["geometry"])
    torch.testing.assert_close(losses["total"], losses["common"] + 0.25 * losses["context"] + 0.20 * losses["member"])

    absent = replace(batch, field_valid=torch.zeros_like(batch.field_valid),
                     context_variable=torch.zeros_like(batch.context_variable), teacher_valid=~batch.teacher_valid)
    losses = local_losses(model, absent, geometry, context_weight=0.25, member_weight=0.20)
    for name in ("field", "context", "member"):
        assert (losses[name] == 0).all() and losses[name + "_missing"].all()


def test_generating_and_teacher_gradients_reach_live_exchange(assembly):
    model, public, initial, time = assembly
    valid = (public.measure > 0)[..., None].expand_as(initial.fields).clone()
    valid[0, 1, 2] = False
    valids = public.measure > 0
    shares = public.active[:, None, :].expand(-1, 4, -1).float().clone()
    shares[0, :, 0] *= 3
    shares /= shares.sum(dim=-1, keepdim=True)
    batch = LocalBatch(
        public, initial, initial.members.flip(-1), torch.zeros_like(initial.fields), valid, time, torch.ones(2),
        teacher_context=torch.zeros(2, 4, 9, requires_grad=True), context_valid=valids,
        context_variable=torch.ones(9, dtype=torch.bool), teacher_incidence=shares.requires_grad_(),
        teacher_strength=torch.full((2, 4, 2), 0.2, requires_grad=True), teacher_valid=valids,
    )
    state, _ = interpolate_local(batch)
    trace = model(public, state.members, state.fields, time, capture=True)
    first = model.blocks[0]
    last = model.blocks[-1]
    losses = local_losses(model, batch, lambda members, request: members.square().mean(dim=(1, 2)),
                          context_weight=0.25, member_weight=0.20)

    def active_gradients(loss, *weights):
        assert all(gradient.isfinite().all() and gradient.norm() > 0
                   for gradient in torch.autograd.grad(loss.sum(), weights, retain_graph=True))

    active_gradients(trace.member_velocity.square(), trace.blocks[0].service_mass, trace.blocks[0].signed_contribution)
    active_gradients(losses["design"], first.message.weight, first.strength.weight, first.association.weight)
    active_gradients(losses["field"], first.return_embedding.weight, first.member_velocity.weight)
    active_gradients(losses["context"], model.context_projection.weight, first.message.weight)
    active_gradients(losses["member"], last.association.weight, last.strength.weight, model.query_input.weight)
    losses["total"].sum().backward()
    for teacher in (batch.teacher_context, batch.teacher_incidence, batch.teacher_strength):
        assert teacher.grad is None


def test_shared_initialization_and_projection_independent_generation():
    spec = LocalSpec(2, 3, 2, 1, 2, 2, (2, 2, 2))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        augmented = LocalAssemblyNetwork(spec)
        torch.manual_seed(18)
        physical = LocalAssemblyNetwork(replace(spec, context_dims=()))
    assert physical.context_projection is None
    assert set(augmented.state_dict()) - set(physical.state_dict()) == {"context_projection.weight", "context_projection.bias"}
    for name, parameter in physical.state_dict().items():
        assert torch.equal(parameter, augmented.state_dict()[name])
