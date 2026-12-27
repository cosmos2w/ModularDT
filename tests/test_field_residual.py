from dataclasses import replace

import torch

from honf_inverse_core.assembly.field_residual import ResidualBatch, residual_losses, residual_terms


def group():
    truth = torch.tensor([1., 2., 4.]).view(1, 3, 1, 1).expand(1, 3, 2, 1).clone()
    return ResidualBatch(None, None, .5 * truth, truth, torch.ones_like(truth, dtype=torch.bool),
                         torch.ones(1, 2), torch.tensor([[[.5, .5], [1., -1.]]]), torch.tensor([True]))


def test_residual_origin_scale_and_nonadditivity():
    batch = group()
    exact = residual_losses(.5 * batch.observed, batch)
    assert all(eligible.all() and not value.any() for value, eligible in exact.values())
    correction = torch.zeros_like(batch.observed, requires_grad=True)
    errors = residual_losses(correction, batch)
    assert errors['joint'][0].item() == .125
    assert errors['anchor'][0].item() == (.125 + 1.) / 2
    sum(v.sum() for v, _ in errors.values()).backward()
    assert correction.grad.isfinite().all() and correction.grad.abs().sum() > 0
    terms = residual_terms()
    assert terms['measured_parent'] == 1 / 1.2 and terms['weak_joint'] == .05 / 1.2


def test_unresolved_weak_and_missing_joint_have_no_gradient():
    batch = replace(group(), allowance=torch.full((1, 1), 10.), joint=torch.tensor([False]))
    batch.valid[:, 2] = False
    batch.observed[:, 2] = float('nan')
    correction = torch.zeros_like(batch.observed, requires_grad=True)
    terms = residual_losses(correction, batch)
    assert all(not eligible.any() and not value.any() for value, eligible in terms.values())
    sum(v.sum() for v, _ in terms.values()).backward()
    assert not correction.grad.any()
