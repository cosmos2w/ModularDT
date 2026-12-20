"""Checks on the learned action response and the shared residual calculation."""

import torch

from honf_inverse_core.assembly.spatial_response import EditPotential, damped_direction, paired_errors


def test_member_and_query_order_and_masked_gradients():
    torch.manual_seed(10)
    model = EditPotential(2, 1, 1, 4).double()
    data = torch.randn(2, 5, 3, dtype=torch.double, requires_grad=True)
    valid = torch.tensor([[True, True, False, False, False], [True] * 5])
    controls = torch.randn(2, 1, dtype=torch.double)
    sites = torch.randn(2, 6, 2, dtype=torch.double)
    actual = model(data, valid, controls, sites)
    permuted = model(data.flip(1), valid.flip(1), controls, sites.flip(1))
    torch.testing.assert_close(actual, permuted.flip(1))
    gradient = torch.autograd.grad(actual.sum(), data)[0]
    assert not gradient[~valid].any() and gradient[valid].norm() > 0


def test_interaction_cancels_shared_error_but_preserves_location():
    truth = torch.zeros(1, 3, 4, 1)
    predicted = truth.clone()
    predicted[:, 0] = 5
    predicted[:, 1, :2] = 2
    predicted[:, 2, 2:] = 2
    _, _, contrast, interaction = paired_errors(predicted, truth, 2)
    assert contrast.reshape(-1).tolist() == [2., -2.]
    assert interaction.item() == 4
    assert paired_errors(predicted.flip(2), truth, 2)[-1].item() == -4
    assert not paired_errors(predicted, predicted, 2)[-1].any()


def test_regularized_direction_satisfies_normal_equations_even_for_dependent_rows():
    jac = torch.tensor([[[[1., 2.]], [[2., 4.]]]], dtype=torch.float64)
    residual = torch.tensor([[1., -1.]], dtype=torch.float64)
    step = damped_direction(jac, residual, .05).flatten(1)
    matrix = jac.flatten(2)[0]
    error = matrix @ step[0] - residual[0]
    torch.testing.assert_close(matrix.T @ error + .05 * step[0], torch.zeros_like(error))


def test_signed_physical_product_and_shift_are_applied_before_subtraction():
    from honf_inverse_core.assembly.spatial_conditions import SpatialCondition, SpatialRow, SpatialTerm
    from honf_inverse_core.assembly.spatial_response import RequestedChanges
    atoms = (SpatialTerm(7, (0, 4), 1., reference=2.), SpatialTerm(8, (0, 4), -1.))
    row = SpatialRow(atoms, "transport", 2., 2., 4.)
    start = torch.tensor([[1., 3.], [2., 4.]])
    rows = RequestedChanges(SpatialCondition((row,)), [0, 4], start, [7, 8])
    change = torch.tensor([[1., 1.], [0., 0.]])
    assert rows.residual(change).item() == 0.
    assert rows.residual(change.flip(0)).item() == 5.


def test_selection_uses_demand_derivative_and_never_unlocks_a_member():
    from honf_inverse_core.assembly.spatial_response import active_members
    uniform = torch.full((1, 4), .5)
    permitted = torch.tensor([[[True], [True], [True], [False]]])
    jacobian = torch.tensor([[[[1.], [2.], [3.], [10.]], [[3.], [2.], [1.], [10.]]]])
    left = active_members(jacobian, torch.tensor([[1., 0.]]), permitted, uniform)
    right = active_members(jacobian, torch.tensor([[0., 1.]]), permitted, uniform)
    assert left.flatten().tolist() == [False, True, True, False]
    assert right.flatten().tolist() == [True, True, False, False]
