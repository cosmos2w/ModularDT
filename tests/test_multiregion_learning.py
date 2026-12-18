"""Small CPU fixtures for the new response, proposal, and decision path."""

import pytest
import torch

from honf_inverse_core.assembly.multiregion_decisions import proposal_normal_equations
from honf_inverse_core.assembly.multiregion_network import CONFIGURATIONS, MultiregionModel
from honf_inverse_core.assembly.multiregion_objective import MultiregionObjective, active_terms
from honf_inverse_core.assembly.multiregion_support import (
    MultiregionSupport,
    analytic_lift,
    fit_edit_covariance,
    update_history,
)


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def support(dtype=torch.float32):
    positions = torch.tensor([[.1, .1], [.1, .8], [.9, .3], [.9, .4], [.5, .4], [.5, .6]], dtype=dtype)
    linear = torch.zeros(3, 6, 2, dtype=dtype)
    linear[0, :2, 1] = torch.tensor([-1., 1.], dtype=dtype)
    linear[2, 4:, 0] = 0.5
    product = torch.zeros(3, 6, 1, dtype=dtype)
    product[1, 2:4, 0] = 0.5
    reduction = torch.tensor(
        [[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, .5, .5, 0, 0], [0, 0, 0, 0, .5, .5]],
        dtype=dtype,
    )
    operator_rows = torch.zeros(3, 4, 3, dtype=dtype)
    operator_rows[0, :2, 1] = linear[0, :2, 1]
    operator_rows[1, 2, 2] = 1.0
    operator_rows[2, 3, 0] = 1.0
    labels = torch.ones(6, 2, dtype=torch.bool)
    labels[5, 1] = False
    return MultiregionSupport(
        positions=positions, group_index=torch.tensor([0, 1, 2, 2, 3, 3]),
        field_groups=torch.tensor([0, 0, 1, 1, 2, 2]), field_weight=torch.ones(6, dtype=dtype),
        label_mask=labels, reduction=reduction, proposal_block=torch.tensor([0, 0, 1, 2]),
        product_channels=torch.tensor([[0, 1]]),
        moment_rows=torch.tensor([[False], [False], [True], [False]]), operation_linear=linear,
        operation_product=product, operation_constant=torch.zeros(3, dtype=dtype), operation_rows=operator_rows,
    )


def batch():
    rng = torch.Generator().manual_seed(63)
    members = torch.rand((2, 3, 4), generator=rng)
    values = torch.rand((2, 6, 2), generator=rng)
    active = torch.tensor([[True, True, False], [True, True, True]])
    free = active[..., None].expand(-1, -1, 3).clone()
    shares = torch.rand((2, 6, 3), generator=rng) * active[:, None]
    shares /= shares.sum(-1, keepdim=True)
    motion = 0.04 * torch.randn((2, 5, 3, 3), generator=rng) * free[:, None]
    motion[:, 0] = 0.0
    motion[:, 1, 1:] = 0.0
    motion[:, 2, 0] = 0.0
    motion[:, 3] = motion[:, 1] + motion[:, 2]
    valid = torch.ones_like(values, dtype=torch.bool)
    values = values + torch.tensor([1.5, 0.2])
    teacher_next = values[:, None] + 0.05 * torch.randn((2, 5, 6, 2), generator=rng)
    physical_base = values + 0.08
    physical_next = teacher_next + 0.1
    required = torch.tensor([[[False, True, False], [False, True, False], [True, True, True], [False, False, False]]])
    neutral = torch.tensor([[[False, False, False], [False, False, False], [False, False, False], [True, True, False]]])
    bounds = torch.tensor([[[-0.04, 0.04], [1.1, 1.6], [-torch.inf, torch.inf]]]).repeat(2, 1, 1)
    candidate_cost = torch.tensor([[.4, .35, .23, .05, .45], [.3, .2, .13, .07, .01]])
    motion_valid = torch.ones((2, 5), dtype=torch.bool)
    return dict(
        members=members, active=active, free=free, values=values, valid=valid,
        mass=torch.rand((2, 6, 3), generator=rng), shares=shares, shuffle_index=torch.tensor([[1, 0, 2], [1, 2, 0]]),
        motion=motion, motion_valid=motion_valid, family=torch.arange(5).expand(2, -1),
        next_valid=valid[:, None].expand_as(teacher_next),
        teacher_next=teacher_next, teacher_next_valid=valid[:, None].expand_as(teacher_next),
        physical_base=physical_base, physical_base_valid=valid,
        physical_next=physical_next, physical_next_valid=valid[:, None].expand_as(teacher_next),
        operations_train=torch.ones((2, 3), dtype=torch.bool),
        rectangles=torch.tensor([[[1, 2, 3]], [[1, 2, 3]]]), rectangle_valid=torch.ones((2, 1), dtype=torch.bool),
        terms=torch.tensor([[True, True, False], [True, True, False]]),
        guards=torch.tensor([[True, False, False], [True, False, False]]),
        bounds=bounds, closure=torch.ones_like(bounds, dtype=torch.bool), inset=torch.zeros((2, 3)),
        required_rows=required.expand(2, -1, -1), neutral_rows=neutral.expand(2, -1, -1),
        remaining_reads=torch.tensor([4., 2.]), history=torch.zeros((2, 4, 3)), distance_floor=torch.tensor([0., .05]),
        fixed_total=torch.tensor([False, True]), distance=torch.rand((2, 5), generator=rng) * .07,
        tie=torch.full((2,), 0.01), current_cost=candidate_cost[:, 0], current_cost_valid=torch.ones(2, dtype=torch.bool),
        candidate_cost=candidate_cost, candidate_cost_valid=motion_valid, candidate_hit=candidate_cost.lt(.02),
        guard_loss=torch.tensor([[False, False, False, False, True], [False, False, False, False, False]]),
        continuation_cost=candidate_cost * .8, continuation_valid=motion_valid, continuation_reference=torch.tensor([1, 1]),
        scale_menu=torch.tensor([[False, True, True, True, True], [False, True, True, True, True]]),
        wider=torch.tensor([[False, False, False, True, True], [False, False, False, True, True]]),
        gap_motion=motion[:, 2:5], gap_valid=motion_valid[:, 2:5],
        gap_cost=candidate_cost[:, 2:5], gap_cost_valid=motion_valid[:, 2:5],
        completion=torch.tensor([[2, 2, 1, 0, 2], [2, 2, 1, 0, 0]]),
        completion_valid=motion_valid,
    )


def model(configuration, supplied_support=None):
    supplied_support = support() if supplied_support is None else supplied_support
    return MultiregionModel(
        configuration, member_dim=4, spatial_dim=2, channels=2, axes=3,
        support=supplied_support, seed=10, width=16,
    ).to(dtype=supplied_support.positions.dtype)


@pytest.mark.parametrize("configuration", tuple(CONFIGURATIONS))
def test_all_twenty_trainable_stages(configuration):
    learner = model(configuration)
    objective = MultiregionObjective(learner.support, configuration)
    terms = objective(learner, batch())
    assert tuple(terms) == tuple(dict(active_terms(configuration)))
    assert all(value.shape == mask.shape == (2,) for value, mask in terms.values())
    assert all(torch.isfinite(value).all() for value, _ in terms.values())
    total = sum(weight * terms[name][0][terms[name][1]].sum() for name, weight in active_terms(configuration))
    total.backward()
    gradient = sum(parameter.grad.abs().sum() for parameter in learner.parameters() if parameter.grad is not None)
    assert torch.isfinite(gradient) and gradient > 0
    trainable = {name.split(".")[0] for name, p in learner.named_parameters() if p.requires_grad}
    assert trainable == {learner.recipe.stage}
    assert all(p.grad is None for p in learner.parameters() if not p.requires_grad)


def test_native_product_keeps_covariance_and_all_three_finite_terms():
    spatial = support(torch.float64)
    base = torch.tensor([[[1, 0], [1, 1], [1, 7], [4, 1], [1, 2], [1, 3]]], dtype=torch.float64)
    after = base.clone()
    after[:, 2:4] += torch.tensor([[1, 3], [-1, -0.5]])
    valid = torch.ones_like(base, dtype=torch.bool)
    reduction = spatial.reduce(base, valid)
    previous = spatial.operations(base, valid)
    next_operations = spatial.operations(after, valid)
    assert previous.values[0, 1] == 5.5
    assert reduction.values[0, 2, 0] * reduction.values[0, 2, 1] != 5.5
    via_rows = torch.einsum("bhc,ohc->bo", reduction.values, spatial.operation_rows)
    torch.testing.assert_close(previous.values, via_rows)
    total, (velocity, temperature, interaction) = spatial.operation_delta(base, after, valid)
    assert torch.all(torch.stack([velocity[0, 1], temperature[0, 1], interaction[0, 1]]) != 0)
    torch.testing.assert_close(total, next_operations.values - previous.values)
    valid[0, 2, 1] = False
    assert not spatial.operations(after, valid).valid[0, 1]


def test_request_and_teacher_outcomes_cannot_enter_given_action_response():
    learner = model("Direct_Aligned")
    recorded = batch()
    state = learner.encode_state(recorded)
    before = learner.predict(state, recorded["motion"], recorded["next_valid"])
    alternative = dict(
        recorded, bounds=-recorded["bounds"].flip(-1), teacher_next=recorded["teacher_next"] + 500,
        physical_next=recorded["physical_next"] - 500, terms=~recorded["terms"],
    )
    after = learner.predict(learner.encode_state(alternative), recorded["motion"], recorded["next_valid"])
    torch.testing.assert_close(before.physical_next, after.physical_next, atol=0, rtol=0)
    assert torch.count_nonzero(before.teacher_change[:, 0]) == 0
    assert torch.count_nonzero(before.physical_change[:, 0]) == 0


def test_field_only_has_no_access_features_and_reassignment_keeps_mass():
    recorded = batch()
    changed = dict(recorded, mass=torch.zeros_like(recorded["mass"]), shares=recorded["shares"].roll(1, -1))
    for configuration in ("Direct_Fields", "Direct_Mass", "Direct_Aligned"):
        learner = model(configuration)
        state = learner.encode_state(recorded)
        reference = learner.predict(state, recorded["motion"]).teacher_change
        shuffled = learner.predict(learner.encode_state(recorded, intervention="shuffled"), recorded["motion"]).teacher_change
        if configuration != "Direct_Aligned":
            torch.testing.assert_close(reference, shuffled, atol=0, rtol=0)
        else:
            assert (reference - shuffled).abs().max() > 1e-6
        if configuration == "Direct_Fields":
            unread = learner.predict(learner.encode_state(changed), recorded["motion"]).teacher_change
            torch.testing.assert_close(reference, unread, atol=0, rtol=0)


def test_aligned_whole_member_permutation_and_pair_interaction():
    recorded = batch()
    learner = model("Pair_Response_Mass")
    state = learner.encode_state(recorded)
    with_pair = learner.predict(state, recorded["motion"])
    no_pair = learner.predict(state, recorded["motion"], interaction=False)
    torch.testing.assert_close(with_pair.teacher_change[:, 1], no_pair.teacher_change[:, 1], rtol=0, atol=0)
    assert (with_pair.teacher_change[:, 3] - no_pair.teacher_change[:, 3]).abs().max() > 1e-7
    order = torch.tensor([2, 0, 1])
    permuted = dict(recorded)
    for key in ("members", "active", "free"):
        permuted[key] = recorded[key][:, order]
    permuted["shares"] = recorded["shares"][..., order]
    permuted["motion"] = recorded["motion"][..., order, :]
    for configuration in ("Direct_Aligned", "Pair_Response_Mass", "Finite_Relocation_Mass"):
        learner = model(configuration)
        before = learner.predict(learner.encode_state(recorded), recorded["motion"]).physical_next
        after = learner.predict(learner.encode_state(permuted), permuted["motion"]).physical_next
        torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)


def test_finite_residual_keeps_derivative_and_initializes_from_frozen_parent():
    recorded = batch()
    response = model("Direct_Mass")
    proposer = model("Adaptive_Field_Mass").load_parents({"Direct_Mass": response})
    finite = model("Finite_Relocation_Mass").load_parents({"Adaptive_Field_Mass": proposer})
    state = finite.encode_state(recorded)
    baseline = finite.predict(state, recorded["motion"]).physical_change
    reference = response.predict(response.eval().encode_state(recorded), recorded["motion"]).physical_change
    torch.testing.assert_close(reference, baseline, rtol=2e-5, atol=1e-7)
    with torch.no_grad():
        finite.finite.output[-1].bias.fill_(0.1)
        finite.finite.output[-1].bias[finite.channels:] *= 0.5
    derivative = finite.native_jacobian(state)
    small = (recorded["motion"][:, 1:2] * 1e-4).requires_grad_()
    estimated = finite.predict(state, small).physical_change
    directional = torch.einsum("bqcnp,banp->baqc", derivative, small)
    torch.testing.assert_close(estimated, directional, atol=1e-7, rtol=0.001)
    assert (finite.predict(state, recorded["motion"]).physical_change - baseline).abs().max() > 1e-5
    hold = torch.zeros_like(small, requires_grad=True)
    derivative_at_zero = torch.autograd.grad(finite.predict(state, hold).physical_change.sum(), hold)[0]
    torch.testing.assert_close(derivative_at_zero[:, 0], derivative.sum((1, 2)), atol=1e-6, rtol=1e-5)
    assert len(finite.state_dict()) == len(model("Finite_Relocation_Mass").state_dict())
    reconstructed = model("Finite_Relocation_Mass")
    reconstructed.load_state_dict(finite.state_dict())
    torch.testing.assert_close(
        reconstructed.predict(reconstructed.encode_state(recorded), recorded["motion"]).physical_change,
        finite.predict(state, recorded["motion"]).physical_change,
    )


def test_physical_and_legacy_masks_exclude_corrupted_unavailable_targets():
    learner = model("Direct_Mass")
    objective = MultiregionObjective(learner.support, learner.configuration)
    recorded = batch()
    physical_valid = recorded["physical_next_valid"].clone()
    physical_valid[:, 4] = False
    recorded["physical_next_valid"] = physical_valid
    clean = objective(learner, recorded)
    physical_next = recorded["physical_next"].clone()
    physical_next[:, 4] = 1e6
    physical_next[..., 5, 1] = -1e6
    teacher_next = recorded["teacher_next"].clone()
    teacher_next[..., 5, 1] = 1e6
    changed_cost = recorded["candidate_cost"].clone()
    changed_cost[:, 4] = 1000
    corrupted = objective(learner, dict(
        recorded, physical_next=physical_next, teacher_next=teacher_next, candidate_cost=changed_cost,
    ))
    for name in clean:
        for before, after in zip(clean[name], corrupted[name], strict=True):
            torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_neutral_zero_and_row_removal_have_distinct_force_and_curvature():
    records = batch()
    learner = model("Adaptive_Field_Mass")
    state = learner.encode_state(records)
    normal = learner.propose(state, records)
    zero = learner.propose(state, records, neutral="zero")
    removed = learner.propose(state, records, neutral="removed")
    jacobian = learner.proposal_jacobian(state)
    original_matrix, original_rhs = proposal_normal_equations(jacobian, normal.increments, normal.row_weight)
    zero_matrix, zero_rhs = proposal_normal_equations(jacobian, zero.increments, zero.row_weight)
    removed_matrix, removed_rhs = proposal_normal_equations(jacobian, removed.increments, removed.row_weight)
    torch.testing.assert_close(original_matrix, zero_matrix, atol=0, rtol=0)
    torch.testing.assert_close(zero_rhs, removed_rhs, atol=0, rtol=0)
    assert (original_rhs - zero_rhs).abs().max() > 1e-6
    assert (removed_matrix - original_matrix).abs().max() > 1e-6
    torch.testing.assert_close(normal.row_weight.sum((1, 2)), torch.full((2,), 1.25))
    actual = torch.full_like(records["history"], 4.0)
    errors = update_history(records["history"], actual, records["required_rows"])
    torch.testing.assert_close(errors[records["required_rows"]], torch.full_like(errors[records["required_rows"]], 2.7))
    assert errors[~records["required_rows"]].count_nonzero() == 0


def test_empirical_lift_psd_and_exact_direct_least_movement_equivalence():
    dtype = torch.float64
    jacobian = torch.tensor([[1., .5, 0.], [.2, -.5, 2.], [1., .2, .1], [2., 1., 1.]], dtype=dtype)
    operator = torch.tensor([[0., 1., 0., 1.], [0.3, -0.2, 0.4, 0.]], dtype=dtype)
    metric = torch.diag(torch.tensor([2., 1.5, 3.], dtype=dtype))
    required = torch.tensor([.4, -.2], dtype=dtype)
    covariance = jacobian @ torch.linalg.solve(metric, jacobian.T)
    intention, residual = analytic_lift(operator, required, covariance)
    potential = operator @ jacobian
    direct = torch.linalg.solve(metric, potential.T) @ torch.linalg.solve(
        potential @ torch.linalg.solve(metric, potential.T), required,
    )
    spatial = torch.linalg.solve(metric, jacobian.T) @ torch.linalg.pinv(covariance, hermitian=True) @ intention
    torch.testing.assert_close(direct, spatial, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(residual, torch.zeros_like(required), atol=1e-11, rtol=0)
    _, remainder = analytic_lift(operator, required, torch.zeros_like(covariance))
    torch.testing.assert_close(remainder, required, atol=0, rtol=0)
    edits = torch.tensor([[1., 2., -2., 9.], [-1., -2., 2., 9.], [0.5, 7., -1., 9.]], dtype=dtype)
    observed = torch.tensor([[True, True, True, False], [True, True, True, False], [True, False, True, False]])
    empirical = fit_edit_covariance(edits, observed, rank=2)
    torch.testing.assert_close(empirical[3], torch.zeros(4, dtype=dtype))
    assert torch.linalg.eigvalsh(empirical).min() >= -1e-10


def test_scale_class_uses_strict_eligibility_and_inward_margin_only_at_zero_shortfall():
    from honf_inverse_core.assembly.multiregion_objective import _scale_target

    cost = torch.tensor([[0., 0.], [0., 0.], [0., 0.], [.3, .2], [0., 0.]])
    hit = torch.tensor([[True, False], [False, True], [True, True], [False, False], [True, True]])
    margin = torch.tensor([[.1, .2], [.2, .1], [.2, .4], [-.3, -.2], [.2, .2000001]])
    local = torch.tensor([[True, False]]).expand_as(hit)
    gain, target = _scale_target(cost, hit, margin, local, ~local, torch.full((5,), 1e-6))
    assert target.tolist() == [0, 2, 2, 2, 1]
    torch.testing.assert_close(gain, torch.tensor([0., 0., 0., .1, 0.]))
