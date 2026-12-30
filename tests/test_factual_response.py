"""Controlled physical observations and optimizer behavior without a case reader."""
import copy
from types import SimpleNamespace

import pytest
import torch

from honf_runtime.factual_response import (
    FactualResponsePolicy, apply_bounded_response, attach_factual_response, paired_error_sums, signed_change,
)


def field(name, factor=1.):
    return dict(name=name, weight=1., scale=2. * factor, unit="pressure", resolution_floor=1.e-6 * factor,
                common_mask=[True, False], masses=[.25, 0.],
                references=torch.tensor([[1., float("nan")], [3., 0.]]) * factor,
                predictions=torch.tensor([[[1., 7.], [5., 0.]], [[0., 8.], [2., 1.]]]) * factor)


def test_matched_scene_errors_select_common_mass_before_subtraction():
    pressure = field("pressure")
    pressure.update(weight=3., resolution_floor=5.)
    pred = pressure["predictions"].requires_grad_()
    example = dict(observations=[pressure])
    absolute, change, weight, supported, resolved = paired_error_sums(example, (0, 1))
    # Both views have two equally weighted measurements on a single mass of .25.
    assert (weight, supported, resolved) == (3., 1, 0)
    assert float(absolute.detach()) == pytest.approx(3 * .25 * (0 + 1 + .25 + .25) / 4)
    assert float(change.detach()) == pytest.approx(3 * .25 * (1 + 0) / 2)
    gradient = torch.autograd.grad(absolute + change, pred)[0]
    assert torch.isfinite(gradient).all() and not gradient[..., 1].any()
    # The pre-square gradient carries the sign of the measured response.
    swapped = dict(pressure, predictions=pred.detach().flip(1).requires_grad_(),
                   references=pressure["references"].flip(0))
    other = paired_error_sums(dict(observations=[swapped]), (0, 1))
    torch.testing.assert_close(other[:2], (absolute, change))
    torch.testing.assert_close(torch.autograd.grad(other[0] + other[1], swapped["predictions"])[0], gradient.flip(1))
    identical = dict(pressure, predictions=pred[:, :1].expand(-1, 2, -1),
                     references=pressure["references"][:1].expand(2, -1))
    assert paired_error_sums(dict(observations=[identical]), (0, 1))[1] == 0
    pressure.update(common_mask=[False, False], masses=[0., 0.])
    assert paired_error_sums(example, (0, 1)) == (0, 0, 0, 0, 0)


def test_ragged_change_uses_physical_masses_native_views_and_unit_scaling():
    for factor in (1., 1000.):
        pressure = field("pressure", factor)
        invariant = dict(name="concentration", weight=2., scale=1., unit="mM", resolution_floor=.01,
                         common_mask=[True], masses=[1.], references=[[0.], [0.]],
                         predictions=torch.tensor([[[1.], [3.]], [[1.], [1.]]]))
        record = dict(observations=[pressure, invariant])
        value, count, nonzero = signed_change(record, (0,))
        assert (count, nonzero) == (2, 1)
        assert float(value) == pytest.approx((.25 + 8.) / 3.)
        assert float(signed_change(record, (0, 1))[0]) == pytest.approx(float(value) / 2)
        pressure.update(masses=[0., 0.])
        assert signed_change(dict(observations=[pressure]), (0,)) == (None, 0, 0)
        with pytest.raises(ValueError, match="measured"):
            signed_change(dict(record, source_kind="estimated"), (0,))


def test_detached_gradient_cap_conflict_and_small_gradient():
    policy = FactualResponsePolicy(ramp_epochs=1)
    state = {"active_from": 1, "recent_norm": None}
    parameter = torch.nn.Parameter(torch.ones(2))
    for response, expected in (([0., 30.], [1., .2]), ([-1., 0.], [1., 0.]),
                               ([0., 0.], [1., 0.]), ([0., 1.e-9], [1., 0.])):
        parameter.grad = torch.tensor([1., 0.])
        _, stats, _ = apply_bounded_response((parameter,), parameter @ torch.tensor(response), policy, state, 1)
        torch.testing.assert_close(parameter.grad, torch.tensor(expected))
        assert stats["applied_ratio"] <= .200001


def build_example(count=3):
    examples = [dict(id=str(i), group_id=str(i), source_kind="observed") for i in range(count)]
    binding = SimpleNamespace(deck={"factual_examples": examples}, native_views=(0,), identity_payload=lambda: {})
    provider = SimpleNamespace(factual_binding=lambda **options: binding, identity_payload=lambda: {},
        training_history_columns=lambda: (), loss_metadata=lambda: {})
    def observe(model, record, epoch):
        return {"observations": [field("concentration")]}
    binding.example = observe
    return attach_factual_response(None, provider, {})[1]


def test_no_pair_fallback_no_work_before_activation_and_exact_resume():
    empty = build_example(0)
    assert empty.identity_payload()["factual_response"]["groups"] == 0
    assert not hasattr(empty, "auxiliary_update_terms")
    provider = build_example()
    def draw(p, epoch):
        return list(p.auxiliary_update_terms(None, epoch=epoch, update_count=1, update_index=0))
    for index, score in enumerate([8., 3., 5., 4., 4.], 1):
        provider.scheduled_reconstruction_review(index, score)
        assert not draw(provider, index)
    assert provider.training_state_dict()["factual_response"]["sampler"]["draws"] == 0
    assert draw(provider, 6)
    saved = copy.deepcopy(provider.training_state_dict())
    restored = build_example()
    restored.load_training_state_dict(saved)
    for epoch in range(7, 11):
        assert draw(provider, epoch) and draw(restored, epoch)
        assert provider.training_state_dict() == restored.training_state_dict()
    assert len(set(saved["factual_response"]["sampler"]["order"])) == 3
