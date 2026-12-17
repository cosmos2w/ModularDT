import numpy as np
import pytest
import torch
from channelthermal.inverse.response_inputs import DIMENSIONS, family_weights

from honf_inverse_core.assembly.response_network import TREATMENTS, SignedResponse, coefficients, contract
from honf_inverse_core.assembly.response_objective import ResponseLoss


def observations():
    torch.manual_seed(33)
    return {
        "members": torch.randn(2, 4, 15),
        "active": torch.tensor([[1, 1, 1, 0]] * 2, dtype=torch.bool),
        "free": torch.ones(2, 4, 3, dtype=torch.bool),
        "positions": torch.rand(2, 6, 2),
        "values": torch.randn(2, 6, 5),
        "valid": torch.ones(2, 6, 5, dtype=torch.bool),
        "relative": torch.rand(2, 6, 4, 2),
        "mass": torch.ones(2, 6, 3),
        "shares": torch.rand(2, 6, 4),
        "shift_index": torch.tensor([[2, 0, 1, 3]] * 2),
    }


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_information_and_permutation(treatment):
    batch = observations()
    batch["valid"][:, 1] = False
    model = SignedResponse(treatment, **DIMENSIONS)
    original = coefficients(model, batch)
    assert (original[:, :, 1] == 0).all() and (original[..., 3, :] == 0).all()
    motion = torch.randn(2, 1, 4, 3)
    response = contract(original, torch.cat([motion, -motion, motion * 0], 1))
    torch.testing.assert_close(response[:, 0], -response[:, 1])
    assert not response[:, 2].any()
    swapped = torch.tensor([2, 0, 1, 3])
    copy = dict(batch)
    for key in ("members", "active", "free"):
        copy[key] = batch[key][:, swapped]
    for key in ("relative", "shares"):
        copy[key] = batch[key][:, :, swapped]
    torch.testing.assert_close(original[..., swapped, :], coefficients(model, copy), atol=2e-6, rtol=2e-5)
    batch["members"][:, 3] = torch.nan
    batch["values"][:, 1] = torch.nan
    batch["shares"][:, 1] = torch.nan
    torch.testing.assert_close(original, coefficients(model, batch))
    shifted = coefficients(model, batch, "shift")
    assert torch.equal(original, shifted) == (treatment != "Aligned_Member_Response")
    if treatment == "Field_Response":
        batch["mass"].fill_(torch.nan)
    if treatment != "Aligned_Member_Response":
        batch["shares"].fill_(torch.nan)
        torch.testing.assert_close(original, coefficients(model, batch))


def test_mixed_cap_and_channel_weights():
    families = np.array(["mixed", "power", "reused_mixed", "reused_mixed", "position"])
    mask = np.ones((5, 4, 3), bool)
    mask[1, :2, 0] = False
    weights = family_weights(mask, families)
    np.testing.assert_allclose(weights.sum((1, 2)), np.array([0.75, 1, 0.125, 0.125, 1]) / 3, atol=5e-8)
    np.testing.assert_allclose(weights[1].sum(0), [1 / 9] * 3)
    assert not weights[~mask].any()


def test_each_continuous_loss_has_finite_gradient():
    batch = observations()
    model = SignedResponse(TREATMENTS[-1], **DIMENSIONS)
    loss = ResponseLoss(np.ones((1, 6, 5)), np.ones(5), np.ones(1))
    batch.update(
        motion=torch.randn(2, 3, 4, 3) * 0.01,
        field_target=torch.randn(2, 3, 6, 5),
        field_weight=torch.ones(2, 3, 6, 5),
        operation_target=torch.randn(2, 3, 1),
        operation_weight=torch.ones(2, 3, 1),
        band_index=torch.zeros(2, dtype=torch.long),
        bounds=torch.tensor([[[-torch.inf, -1], [1, torch.inf]]] * 2),
        target_distance=torch.tensor([[[0.0, 3.0]] * 3] * 2),
        band_available=torch.ones(2, 3, dtype=torch.bool),
    )
    for key in ("field", "operation", "bands"):
        batch[key + "_eligible"] = torch.ones(2, dtype=torch.bool)
    output = loss(model, batch)
    for key in ("field", "operation", "bands"):
        model.zero_grad()
        output[key].sum().backward(retain_graph=True)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.edge[0].weight.grad.abs().sum() > 0


def test_finite_motion_even_term_and_exact_hold():
    batch = observations()
    model = SignedResponse(TREATMENTS[-1], **DIMENSIONS, quadratic=True)
    coeff = coefficients(model, batch)
    edit = 0.03 * torch.rand((2, 1, 4, 3))
    y = contract(coeff, torch.cat((edit, -edit, edit * 0), 1))
    torch.testing.assert_close((y[:, 0] - y[:, 1]) * 0.5, contract(coeff[:, :1], edit)[:, 0])
    torch.testing.assert_close((y[:, 0] + y[:, 1]) * 0.5, contract(coeff[:, 1:], edit.square())[:, 0])
    assert not y[:, 2].any()
    y.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
