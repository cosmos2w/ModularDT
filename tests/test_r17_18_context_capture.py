"""The retained message must be the executed final E←M reduction."""
from dataclasses import fields, replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from honf_forward_core.interaction_reused_member_routing.anchored import AnchoredMemberRoutingCore
from tests.anchored_fixtures import _base_config, _scene


class CaptureModel(AnchoredMemberRoutingCore):
    def _captures_receiver_specific_message(self):
        return True


def double_scene():
    scene = _scene()
    return replace(scene, **{item.name: value.double() for item in fields(scene)
                            if torch.is_tensor(value := getattr(scene, item.name))
                            and value.is_floating_point()})


@pytest.mark.parametrize("backend", ["segment", "dense_weighted"])
def test_final_capture_is_executed_message_and_retains_gradients(backend):
    model = CaptureModel(_base_config(), locator_mode="e_anchor").double().eval()
    model.context_execution_backend = backend
    route = model.context_blocks[-1].em
    # Exercise an actual value bias even though the current recipe disables it.
    old_value = route.value
    route.value = nn.Linear(model.context_dim, model.context_dim, bias=True, dtype=torch.double)
    with torch.no_grad():
        route.value.weight.copy_(old_value.weight)
        route.value.bias.copy_(torch.linspace(-0.4, 0.3, model.context_dim, dtype=torch.double))
    captured = {}
    value_hook = route.value.register_forward_hook(lambda mod, inputs, out: captured.update(value=out))
    output_hook = route.register_forward_hook(lambda mod, inputs, out: captured.update(update=out[0]))
    scene = double_scene()
    measure = scene.environment_measure.clone()
    measure[0, 0] = 0
    measure[1] = 0
    scene = replace(scene, environment_measure=measure)
    prepared = model.prepare(scene)
    value_hook.remove()
    output_hook.remove()
    message = prepared.receiver_specific_message

    assert message.stage_identity == "cycle1/em"
    assert message.output_weight is route.output.weight
    assert message.receiver_ids is scene.environment_ids
    assert message.donor_ids is scene.module_ids
    assert torch.equal(message.receiver_mask, scene.environment_mask & (measure > 0))
    assert message.receiver_present_mask is scene.environment_mask
    # This zero-measure receiver really did receive native contextual values.
    assert message.coefficients[0, 0].count_nonzero() > 0
    assert message.receiver_mean[1].count_nonzero() == 0
    torch.testing.assert_close(message.donor_values.reshape_as(captured["value"]), captured["value"])
    assert message.coefficients[:, :, 1:][1].count_nonzero() == 0  # padded donor IDs
    assert message.coefficients[1, 2:].count_nonzero() == 0  # absent receivers

    physical_weights = torch.where(message.receiver_mask, measure, torch.zeros_like(measure))
    total = physical_weights.sum(-1, keepdim=True)
    physical_weights = physical_weights / torch.where(total > 0, total, torch.ones_like(total))
    torch.testing.assert_close(message.receiver_mean,
                               torch.einsum("be,bejh->bjh", physical_weights, message.coefficients))
    receiver_gradient = torch.autograd.grad(message.receiver_mean.sum(), message.coefficients,
                                            retain_graph=True)[0]
    torch.testing.assert_close(receiver_gradient,
                               physical_weights[:, :, None, None].expand_as(receiver_gradient))

    reduced = torch.einsum("bejh,bjhd->behd", message.coefficients, message.donor_values)
    reduced = reduced.reshape(scene.batch_size, scene.num_environment_tokens, model.context_dim)
    mass = message.coefficients.sum(dim=2).mean(dim=-1, keepdim=True)
    reconstructed = F.linear(reduced, message.output_weight, None) + route.output.bias * mass
    reconstructed = reconstructed * scene.environment_mask[..., None]
    torch.testing.assert_close(reconstructed, captured["update"], rtol=1e-12, atol=1e-12)
    grads = torch.autograd.grad(reconstructed.square().sum() + message.receiver_mean.square().sum(),
                                (message.coefficients, message.donor_values, message.output_weight,
                                 route.value.bias), retain_graph=True)
    assert all(torch.isfinite(grad).all() and grad.abs().sum() > 0 for grad in grads)
    model._validate_prepared_state(prepared)


def test_empty_module_capture_and_in_place_mutation_guard():
    model = CaptureModel(_base_config(), locator_mode="e_anchor").double().eval()
    scene = double_scene()
    empty = replace(scene, **{name: getattr(scene, name)[:, :0] for name in (
        "module_features", "module_coordinates", "module_mask", "module_measure", "module_ids",
        "local_radius", "module_characteristic_lengths")})
    prepared = model.prepare(empty)
    message = prepared.receiver_specific_message
    assert message.coefficients.shape == (2, 4, 0, 4)
    assert message.donor_values.shape == (2, 0, 4, 4)
    assert message.receiver_mean.shape == (2, 0, 4)
    model._validate_prepared_state(prepared)

    prepared = model.prepare(scene)
    with torch.no_grad():
        prepared.receiver_specific_message.receiver_mean.add_(1)
    with pytest.raises(ValueError, match="receiver-specific message tensors changed"):
        model._validate_prepared_state(prepared)


def test_disabled_capture_does_not_change_context_execution():
    torch.manual_seed(1)
    off = AnchoredMemberRoutingCore(_base_config(), locator_mode="e_anchor").double().eval()
    on = CaptureModel(_base_config(), locator_mode="e_anchor").double().eval()
    on.load_state_dict(off.state_dict(), strict=True)
    scene = double_scene()
    original = off.prepare(scene)
    captured = on.prepare(scene)
    assert not hasattr(original, "receiver_specific_message")
    for name in ("module_states", "environment_states", "anchored_applied_EM", "anchored_applied_EE"):
        torch.testing.assert_close(getattr(original, name), getattr(captured, name), rtol=0, atol=0)
    loss_off = original.module_states.square().sum() + original.environment_states.square().sum()
    loss_on = captured.module_states.square().sum() + captured.environment_states.square().sum()
    grads_off = torch.autograd.grad(loss_off, tuple(off.parameters()), allow_unused=True)
    grads_on = torch.autograd.grad(loss_on, tuple(on.parameters()), allow_unused=True)
    for left, right in zip(grads_off, grads_on):
        assert (left is None) == (right is None)
        if left is not None:
            torch.testing.assert_close(left, right, rtol=0, atol=0)
