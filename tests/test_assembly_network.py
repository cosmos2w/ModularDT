from dataclasses import replace

import pytest
import torch

from honf_inverse_core.assembly.network import AssemblyNetwork
from honf_inverse_core.assembly.types import Public, Spec

ROUTES = ("Joint_Context_Flow", "Shared_Query_Assembly")


@pytest.fixture(params=ROUTES)
def scenario(request):
    torch.manual_seed(517)
    spec = Spec(
        term_dim=6,
        member_dim=5,
        field_dim=2,
        context_dim=3,
        spatial_dim=3,
        counts=(1, 2, 3, 4),
        controls=(12.0, 21.0, 40.0),
    )
    model = AssemblyNetwork(spec, route=request.param)
    members = torch.randn(2, 4, spec.member_dim)
    fixed = torch.randn(2, 2, spec.member_dim)
    fixed[0, 0] = members[0, 2]
    public = Public(
        terms=torch.randn(2, 3, spec.term_dim),
        term_mask=torch.tensor([[True, True, False], [True, False, True]]),
        support=torch.randn(2, 5, 3),
        positions=torch.rand(2, 5, spec.spatial_dim),
        measure=torch.tensor([[0.2, 0.05, 0.4, 0.05, 0.3], [0.0, 0.2, 0.7, 0.1, 0.0]]),
        fixed=fixed,
        fixed_mask=torch.tensor([[True, False], [False, False]]),
        allowed=torch.tensor([[False, False, True, False], [True, True, False, True]]),
        count=torch.tensor([2, -1]),
        control=torch.tensor([1, -1]),
    )
    arguments = {
        "public": public,
        "count": torch.tensor([2, 1]),
        "control": torch.tensor([1, 2]),
        "members": members,
        "active": torch.tensor([[True, True, True, False], [True, True, False, False]]),
        "clamped": torch.tensor([[False, False, True, False], [False, False, False, False]]),
        "queries": torch.randn(2, 5, spec.query_dim),
        "time": torch.tensor([0.25, 0.7]),
    }
    return model, arguments


@torch.no_grad()
def test_discrete_choices_and_flow_masks(scenario):
    model, arguments = scenario
    public = arguments["public"]
    count_logits = model.count_logits(public)
    assert count_logits.shape == (2, 4)
    assert torch.equal(count_logits.isfinite(), public.allowed)
    control_logits = model.control_logits(public, arguments["count"])
    assert control_logits.shape == (2, 3)
    assert control_logits.isfinite().all()
    assert not torch.allclose(control_logits, model.control_logits(public, torch.tensor([1, 2])))

    changed_control = replace(public, control=torch.tensor([1, 2]))
    changed_logits = model.count_logits(changed_control)
    assert not torch.allclose(count_logits[1, public.allowed[1]], changed_logits[1, public.allowed[1]])

    prediction = model(**arguments)
    assert prediction.member_velocity.shape == (2, 4, 5)
    assert prediction.query_velocity.shape == (2, 5, 11)
    assert prediction.valid_logits.shape == (2, 5)
    assert (prediction.strength > 0).all()
    free = arguments["active"] & ~arguments["clamped"]
    assert (prediction.member_velocity[~free] == 0).all()
    assert (prediction.assignment.masked_select(~arguments["active"][:, None, :]) == 0).all()
    torch.testing.assert_close(prediction.assignment.sum(dim=-1), torch.ones(2, 5))

    # A single fully prescribed design still predicts query state and member assignments.
    fully_clamped = {name: value[:1] for name, value in arguments.items() if name != "public"}
    fully_clamped["public"] = replace(
        public.select(slice(0, 1)),
        fixed=arguments["members"][:1, :3],
        fixed_mask=torch.ones(1, 3, dtype=torch.bool),
    )
    fully_clamped["clamped"] = fully_clamped["active"]
    fixed_prediction = model(**fully_clamped)
    assert torch.count_nonzero(fixed_prediction.member_velocity) == 0
    assert fixed_prediction.query_velocity.isfinite().all()
    torch.testing.assert_close(fixed_prediction.assignment.sum(dim=-1), torch.ones(1, 5))


@torch.no_grad()
def test_request_query_and_member_permutations(scenario):
    model, arguments = scenario
    public = arguments["public"]
    reference = model(**arguments)
    term_order = torch.tensor([2, 0, 1])
    query_order = torch.tensor([3, 0, 1, 4, 2])
    member_order = torch.tensor([2, 3, 1, 0])
    reordered = model(
        **(
            arguments
            | {
                "public": replace(
                    public,
                    terms=public.terms[:, term_order],
                    term_mask=public.term_mask[:, term_order],
                    support=public.support[:, query_order][:, :, term_order],
                    positions=public.positions[:, query_order],
                    measure=public.measure[:, query_order],
                    fixed=public.fixed.flip(1),
                    fixed_mask=public.fixed_mask.flip(1),
                ),
                "members": arguments["members"][:, member_order],
                "active": arguments["active"][:, member_order],
                "clamped": arguments["clamped"][:, member_order],
                "queries": arguments["queries"][:, query_order],
            }
        ),
    )
    torch.testing.assert_close(reordered.query_velocity, reference.query_velocity[:, query_order])
    torch.testing.assert_close(reordered.member_velocity, reference.member_velocity[:, member_order])
    torch.testing.assert_close(reordered.assignment, reference.assignment[:, query_order][:, :, member_order])
    torch.testing.assert_close(reordered.strength, reference.strength[:, query_order])
    torch.testing.assert_close(reordered.valid_logits, reference.valid_logits[:, query_order])
    if reference.proposals is not None:
        torch.testing.assert_close(reordered.proposals, reference.proposals[:, query_order][:, :, member_order])


@torch.no_grad()
def test_query_measure_is_preserved_by_subdivision(scenario):
    model, arguments = scenario
    public = arguments["public"]
    reference = model(**arguments)
    duplicated = torch.tensor([0, 1, 2, 3, 4, 2])
    measure = public.measure[:, duplicated].clone()
    measure[:, [2, 5]] *= 0.5
    split = model(
        **(
            arguments
            | {
                "public": replace(
                    public,
                    support=public.support[:, duplicated],
                    positions=public.positions[:, duplicated],
                    measure=measure,
                ),
                "queries": arguments["queries"][:, duplicated],
            }
        ),
    )
    torch.testing.assert_close(split.member_velocity, reference.member_velocity)
    torch.testing.assert_close(split.query_velocity, reference.query_velocity[:, duplicated])

    without_mass = replace(public, measure=torch.zeros_like(public.measure))
    dry_prediction = model(**(arguments | {"public": without_mass}))
    assert dry_prediction.member_velocity.isfinite().all()
    assert dry_prediction.query_velocity.isfinite().all()
    if model.route == "Shared_Query_Assembly":
        assert torch.count_nonzero(dry_prediction.member_velocity) > 0
        changed = model(
            **(
                arguments
                | {
                    "public": replace(without_mass, terms=-public.terms),
                    "queries": -arguments["queries"],
                }
            ),
        )
        torch.testing.assert_close(changed.member_velocity, dry_prediction.member_velocity, atol=0, rtol=0)
        assert not torch.allclose(changed.query_velocity, dry_prediction.query_velocity)


def test_live_assignment_and_component_return(scenario):
    model, arguments = scenario
    public = arguments["public"]
    measure = public.measure.clone()
    measure[0].zero_()
    arguments = arguments | {"public": replace(public, measure=measure)}
    prediction = model(**arguments)
    association_parameters = [parameter for block in model.blocks for parameter in block.association.parameters()]
    member_loss = prediction.member_velocity.square().mean()
    query_loss = prediction.query_velocity.square().mean()
    for loss in (member_loss, query_loss):
        gradients = torch.autograd.grad(loss, association_parameters, retain_graph=True)
        assert all(torch.isfinite(gradient).all() and torch.count_nonzero(gradient) for gradient in gradients)

    if model.route == "Shared_Query_Assembly":
        layer = model.blocks[-1]
        assert prediction.proposals.shape == (2, 5, 4, 5)
        assert (prediction.proposals.masked_select(~arguments["active"][:, None, :, None]) == 0).all()
        (proposal_gradient,) = torch.autograd.grad(member_loss, prediction.proposals, retain_graph=True)
        (return_gradient,) = torch.autograd.grad(query_loss, layer.return_embedding.weight)
        assert proposal_gradient.isfinite().all() and torch.count_nonzero(proposal_gradient[1]) > 0
        assert torch.count_nonzero(proposal_gradient[0]) == 0
        assert return_gradient.isfinite().all() and torch.count_nonzero(return_gradient) > 0

        local_proposals, return_records = [], []
        proposal_hook = layer.proposal_output.register_forward_hook(
            lambda _module, _inputs, output: local_proposals.append(output)
        )
        return_hook = layer.return_embedding.register_forward_pre_hook(
            lambda _module, inputs: return_records.append(inputs[0])
        )
        try:
            with torch.no_grad():
                traced = model(**arguments)
        finally:
            proposal_hook.remove()
            return_hook.remove()
        expected_positions = public.positions[:, :, None, :] + local_proposals[0][..., :3]
        expected_positions = expected_positions.masked_fill(~arguments["active"][:, None, :, None], 0)
        torch.testing.assert_close(traced.proposals[..., :3], expected_positions)
        member_records = arguments["members"].masked_fill(~arguments["active"][..., None], 0)
        estimate = member_records + (1 - arguments["time"][:, None, None]) * traced.member_velocity
        torch.testing.assert_close(return_records[0], estimate)
    else:
        assert prediction.proposals is None

    with torch.no_grad():
        permutation = torch.tensor([[1, 0, 2, 3], [1, 0, 2, 3]])
        rerouted = model(**arguments, permutation=permutation)
        assert not torch.allclose(rerouted.member_velocity, prediction.member_velocity)
        assert not torch.allclose(rerouted.query_velocity, prediction.query_velocity)
        torch.testing.assert_close(rerouted.assignment.sum(dim=-1), prediction.assignment.sum(dim=-1))
        assert (rerouted.assignment.masked_select(~arguments["active"][:, None, :]) == 0).all()


@torch.no_grad()
def test_masked_request_values_and_active_bounds(scenario):
    model, arguments = scenario
    public = arguments["public"]
    reference = model(**arguments)
    masked_values = replace(
        public,
        terms=public.terms.masked_fill(~public.term_mask[..., None], 1000),
        support=public.support.masked_fill(~public.term_mask[:, None, :], 1000),
        fixed=public.fixed.masked_fill(~public.fixed_mask[..., None], 1000),
    )
    masked_members = arguments["members"].masked_fill(~arguments["active"][..., None], 1000)
    masked = model(**(arguments | {"public": masked_values, "members": masked_members}))
    torch.testing.assert_close(masked.member_velocity, reference.member_velocity)
    torch.testing.assert_close(masked.query_velocity, reference.query_velocity)

    terms = public.terms.clone()
    terms[:, 0, -2:] = terms.new_tensor([2.0, 4.0])
    changed_arguments = arguments | {"public": replace(public, terms=terms)}
    changed = model(**changed_arguments)
    assert not torch.allclose(changed.member_velocity, reference.member_velocity)
    assert not torch.allclose(changed.query_velocity, reference.query_velocity)

    if model.route == "Shared_Query_Assembly":
        hooks = [
            block.commitment.register_forward_hook(lambda _module, _inputs, output: torch.zeros_like(output))
            for block in model.blocks
        ]
        try:
            prior_reference = model(**arguments)
            prior_changed = model(**changed_arguments)
        finally:
            for hook in hooks:
                hook.remove()
        torch.testing.assert_close(prior_reference.member_velocity, prior_changed.member_velocity, atol=0, rtol=0)
        assert not torch.allclose(prior_reference.query_velocity, prior_changed.query_velocity)
