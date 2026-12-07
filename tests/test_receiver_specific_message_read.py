"""Check the packed receiver message against direct edge-by-edge arithmetic."""
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from honf_forward_core.interaction_reused_member_routing import DetailAnchoredMemberRoutingCore
from test_e_anchored_packed_execution import fixture


def _models(tile_size=4):
    anchored, scene, query = fixture("local_e_cover")
    control = DetailAnchoredMemberRoutingCore(anchored.get_config()["base_model_config"],
                                              query_tile_size=tile_size, retained_mass=.6).double().eval()
    config = {**control.get_config(), "message_reuse": "receiver_specific"}
    method = DetailAnchoredMemberRoutingCore.from_config(config).double().eval()
    assert method.get_config() == config
    assert tuple(method.state_dict()) == tuple(control.state_dict())
    for name, tensor in method.state_dict().items():
        torch.testing.assert_close(tensor, control.state_dict()[name], rtol=0, atol=0)
    return method, control, scene, query


@pytest.mark.parametrize("mode", ["full", "restricted"])
def test_edge_loop_fields_and_live_gradients(mode):
    model, control, scene, query = _models()
    prepared = model.prepare(scene)
    capture = prepared.receiver_specific_message
    output = model.decode(prepared, query, intervention={"read_mode": mode}, return_trace=True)
    trace = output.trace
    beta = trace["anchor_read_member_coefficients_before_coalescing"]
    expected = beta.new_zeros((query.batch_size, query.num_queries, model.context_dim))
    for row in trace["anchor_read_is_module"].nonzero().flatten().tolist():
        read = trace["anchor_read_member_read_index"][row]
        batch, point, _ = trace["anchor_read_indices"][read]
        receiver = trace["anchor_read_E_slots"][read]
        donor = trace["anchor_read_member_index"][row]
        delta = capture.coefficients[batch, receiver, donor] - capture.receiver_mean[batch, donor]
        term = F.linear((delta[:, None] * capture.donor_values[batch, donor]).flatten(), capture.output_weight)
        expected[batch, point] = expected[batch, point] + beta[row] * term
    actual = trace["receiver_specific_message"]
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-13)
    assert actual.abs().max() > 0
    args = (capture.coefficients, capture.donor_values, capture.receiver_mean, capture.output_weight)
    grads = torch.autograd.grad(actual.square().sum(), args, retain_graph=True)
    oracle_grads = torch.autograd.grad(expected.square().sum(), args)
    for grad, oracle in zip(grads, oracle_grads):
        assert grad.abs().max() > 0
        torch.testing.assert_close(grad, oracle, rtol=1e-10, atol=1e-13)
    # A receiver that is never queried still participates through the mean.
    assert grads[0][0, 2:].abs().max() > 0
    historical = control.prepare(scene)
    assert getattr(historical, "receiver_specific_message", None) is None
    ordinary = control.decode(historical, query, intervention={"read_mode": mode})
    disabled = model.decode(prepared, query, intervention={"read_mode": mode, "message_contrast": "off"})
    torch.testing.assert_close(disabled.joint_fields, ordinary.joint_fields, rtol=0, atol=0)


def test_proposal_skips_environment_read_and_ordinary_values(monkeypatch):
    model, _, scene, query = _models(tile_size=2)
    prepared = model.prepare(scene)
    for mode in ("full", "restricted"):
        inputs = model.decode_head_inputs(prepared, query, read_mode=mode)
        decoded = model.decode(prepared, query, intervention={"read_mode": mode})
        torch.testing.assert_close(model.evaluate_head_inputs(inputs), decoded.joint_fields, rtol=0, atol=0)
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                pytest.fail("The proposal read executed an ordinary value, E gate or field head.")

            patch.setattr(model, "_selected_member_values", fail)
            patch.setattr(model.typed_read_gates["E"], "forward", fail)
            patch.setattr(model.member_router.joint_head, "forward", fail)
            geometry = model._pair_geometry

            def module_geometry(scene, query, role, rows):
                assert role == "M"
                return geometry(scene, query, role, rows)

            patch.setattr(model, "_pair_geometry", module_geometry)
            proposal = model.decode_message_only(prepared, query, read_mode=mode)
        torch.testing.assert_close(proposal.message, inputs.receiver_message, rtol=0, atol=0)
        assert proposal.work_counts["query_receiver_message_value_pairs"] > 0
        assert proposal.work_counts["query_unique_union_raw_score_pairs_E"] == 0
        assert proposal.work_counts["query_joint_field_head_rows"] == 0


def test_paired_checkpoint_reads_and_frozen_diagnostics():
    model, _, scene, query = _models(tile_size=2)
    prepared = model.prepare(scene)
    full, restricted, _ = model.decode_paired(prepared, query)
    model.train()
    training = model.prepare(scene)
    replay_full, replay_restricted, _ = model.decode_paired(training, query)
    torch.testing.assert_close(replay_full.joint_fields, full.joint_fields)
    torch.testing.assert_close(replay_restricted.joint_fields, restricted.joint_fields)
    (replay_full.joint_fields.square().mean() + replay_restricted.joint_fields.square().mean()).backward()
    assert training.receiver_specific_message.output_weight.grad.abs().max() > 0
    model.eval()
    native = model.decode_message_only(prepared, query).message
    head_mean = model.decode_message_only(prepared, query, intervention={"message_contrast": "head_mean"}).message
    matched = model.decode_message_only(
        prepared, query, intervention={"message_contrast": "head_mean_norm_matched"}).message
    assert not torch.allclose(native, head_mean)
    torch.testing.assert_close(native.norm(dim=-1), matched.norm(dim=-1))
    with pytest.raises(ValueError, match="executed contextual edge"):
        model.decode(prepared, query, intervention={"access_intervention": {
            "kind": "reassign_member", "source_role": "M", "source_id": 27, "target_id": 34,
        }})
    with pytest.raises(ValueError, match="equal-measure"):
        model.decode_message_only(prepared, query, intervention={
            "message_receiver_permutation": torch.tensor([[1, 0, 2, 3], [0, 1, 2, 3]]),
        })
    equal_scene = replace(scene, environment_measure=scene.environment_mask.double())
    equal_prepared = model.prepare(equal_scene)
    swapped = model.decode_message_only(equal_prepared, query, intervention={
        "message_receiver_permutation": torch.tensor([[1, 0, 2, 3], [0, 1, 2, 3]]),
    }).message
    equal_native = model.decode_message_only(equal_prepared, query).message
    assert not torch.allclose(swapped[0], equal_native[0])
    torch.testing.assert_close(swapped[1], equal_native[1], rtol=0, atol=0)


def test_two_receivers_with_same_total_read_weight_have_distinct_messages():
    model, _, _, _ = _models()
    fp64 = {"dtype": torch.float64}
    coefficients = torch.tensor([[[[.75, .25, .75, .25]], [[.25, .75, .25, .75]]]], **fp64)
    values = torch.ones((1, 1, 4, 4), **fp64)
    capture = SimpleNamespace(coefficients=coefficients, donor_values=values,
                              receiver_mean=coefficients.mean(1), output_weight=torch.eye(16, **fp64),
                              receiver_mask=torch.ones((1, 2), dtype=torch.bool))
    prepared = SimpleNamespace(receiver_specific_message=capture)
    query = SimpleNamespace(batch_size=1, num_queries=2)
    packed = {"is_module": torch.ones(4, dtype=torch.bool), "read_id": torch.arange(4),
              "anchors": torch.tensor([0, 1, 0, 1]), "reads": torch.tensor([
                  [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]),
              "members": torch.zeros(4, dtype=torch.long)}
    indices = torch.tensor([0, 0, 1, 1])
    uq, um, ub = torch.arange(2), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)
    beta = torch.tensor([.75, .25, .25, .75], **fp64)
    assert torch.equal(beta.reshape(2, 2).sum(-1), torch.ones(2, **fp64))
    message, _ = model._read_receiver_message(prepared, query, packed, indices, uq, um, ub, beta, {})
    expected = torch.tensor([.125, -.125, .125, -.125], **fp64).repeat_interleave(4)
    assert torch.equal(message[0], torch.stack((expected, -expected)))
    capture.coefficients = coefficients[:, :1].expand_as(coefficients)
    capture.receiver_mean = coefficients[:, 0]
    constant, _ = model._read_receiver_message(prepared, query, packed, indices, uq, um, ub, beta, {})
    assert not constant.count_nonzero()
    capture.coefficients = coefficients
    capture.receiver_mask[:] = False
    zero_measure, _ = model._read_receiver_message(prepared, query, packed, indices, uq, um, ub, beta, {})
    assert not zero_measure.count_nonzero()


def test_original_id_permutation_and_padding_preserve_read():
    model, _, scene, query = _models()
    module_order = torch.tensor([2, 0, 1])
    receiver_order = torch.tensor([3, 1, 0, 2])
    permuted = {}
    for field in fields(scene):
        value = getattr(scene, field.name)
        if not isinstance(value, torch.Tensor) or value.ndim < 2:
            continue
        if field.name.startswith("module_") or field.name == "local_radius":
            permuted[field.name] = value[:, module_order]
        elif field.name.startswith("environment_"):
            permuted[field.name] = value[:, receiver_order]
    reordered = replace(scene, **permuted)
    remapped = replace(query, anchor_indices=receiver_order.argsort()[query.anchor_indices])
    prepared = model.prepare(scene)
    changed = model.prepare(reordered)
    for mode in ("full", "restricted"):
        first = model.decode_head_inputs(prepared, query, read_mode=mode)
        second = model.decode_head_inputs(changed, remapped, read_mode=mode)
        torch.testing.assert_close(first.receiver_message, second.receiver_message, rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(model.evaluate_head_inputs(first), model.evaluate_head_inputs(second),
                                   rtol=1e-11, atol=1e-13)
