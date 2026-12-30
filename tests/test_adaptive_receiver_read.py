"""Verify the packed prior and the field derivative at both gate settings."""
import pytest
import torch

from honf_forward_core.interaction_reused_member_routing import DetailAnchoredMemberRoutingCore
from test_e_anchored_packed_execution import fixture


def models():
    base, scene, query = fixture("local_e_cover")
    parent = DetailAnchoredMemberRoutingCore(
        base.get_config()["base_model_config"], retained_mass=.75, message_reuse="receiver_specific"
    ).double()
    config = dict(parent.get_config(), adaptive_receiver_read=True)
    model = type(parent).from_config(config).double()
    assert model.get_config() == config
    for name, value in parent.state_dict().items():
        assert torch.equal(model.state_dict()[name], value)
    return parent, model, scene, query


@pytest.mark.parametrize("mode", ["restricted", "full"])
def test_receiver_prior_and_applied_field(mode):
    parent, model, scene, query = models()
    def read(core):
        return core.decode(core.prepare(scene), query, intervention={"read_mode": mode}, return_trace=True)

    initial = read(model)
    assert torch.equal(initial.joint_fields, read(parent).joint_fields)
    initial.joint_fields.square().sum().backward(inputs=tuple(model.parameters()))
    assert model.receiver_gate.grad.abs().max() > 0
    assert not model.receiver_score[0].weight.grad.any()
    with torch.no_grad():
        model.receiver_gate.copy_(torch.tensor([.7, -.6]))
    result = read(model)
    result.joint_fields.square().sum().backward(inputs=tuple(model.parameters()))
    assert model.receiver_score[0].weight.grad.abs().max() > 0
    trace = result.trace
    before, after = trace["anchor_read_original_prior"], trace["anchor_read_access_prior"]
    logits = trace["anchor_read_receiver_logits"]
    group = trace["anchor_read_member_read_index"] * 2 + (~trace["anchor_read_is_module"]).long()
    assert torch.equal(before > 0, after > 0)
    assert logits.abs().max() <= 1
    for key in group.unique():
        mask = group == key
        p = before[mask]
        expected = p * logits[mask].exp()
        torch.testing.assert_close(after[mask], expected * (p.sum() / expected.sum()))
        torch.testing.assert_close((p * logits[mask]).sum(), p.new_zeros(()), atol=1e-13, rtol=0)
    assert not torch.equal(initial.joint_fields, result.joint_fields)
    assert trace["anchor_read_member_coefficients_before_coalescing"].isfinite().all()


def test_permuted_donors_and_empty_role():
    _, model, scene, query = models()
    prepared = model.prepare(scene)
    packed = model._packed_memberships(prepared, query, prepared.e_access_directory.full, {})
    norm = model._routing_features(model._query_states(prepared, query))
    packed["prior"] = packed["prior"].masked_fill(packed["read_id"] == 0, 0)
    with torch.no_grad():
        model.receiver_gate.fill_(.8)

    def read(row):
        group = 2 * row["read_id"] + (~row["is_module"]).long()
        mass = model._segment_sum(row["prior"], group, 2 * len(row["reads"]))
        return model._receiver_prior(prepared, norm, row, group, mass)[0]

    actual = read(packed)
    assert actual.isfinite().all() and not actual[packed["read_id"] == 0].any()
    permuted = dict(packed)
    for key in ("members", "read_id", "prior", "is_module"):
        permuted[key] = packed[key].flip(0)
    torch.testing.assert_close(read(permuted), actual.flip(0))
