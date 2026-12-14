"""Check FP32 training equivalence with repeated anchors and two live read views."""
import pytest
import torch

from honf_forward_core.interaction_reused_member_routing import DetailAnchoredMemberRoutingCore, anchored
from tests.anchored_fixtures import _base_config
from tests.test_r17_11_reader_execution import DEVICE, _fixture_inputs


@pytest.mark.parametrize("ids,size", [([], 0), ([], 8), ([0, 3, 7, 2], 8),
                                     ([6, 3, 6, 4, 0, 3], 7), ([100000, 2, 2], 100001)])
def test_sorted_union_and_inverse(ids, size):
    keys = torch.tensor(ids, dtype=torch.long, device=DEVICE)
    actual = anchored._sorted_union_inverse(keys, size)
    expected = torch.unique(keys, sorted=True, return_inverse=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_training_execution_scope_restores_after_exception():
    assert anchored._training_execution.get() is False
    with pytest.raises(RuntimeError, match="interrupted"):
        with anchored.anchored_training_execution(True):
            with anchored.anchored_training_execution():
                assert anchored._training_execution.get() is False
            assert anchored._training_execution.get() is True
            raise RuntimeError("interrupted")
    assert anchored._training_execution.get() is False


def _update(enabled, view, high_member, retention, plan):
    # Shared fixture includes padded rows, zero weights and FP32 underflow.
    scene, query = _fixture_inputs(high_member)
    config = dict(_base_config(), context_dim=128)
    model = DetailAnchoredMemberRoutingCore(config, query_tile_size=2, retained_mass=.6,
                                           message_reuse="receiver_specific").to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    with (anchored.anchored_training_execution(enabled), anchored.anchored_decoder_execution(retention),
          anchored.anchored_checkpoint_integer_plans(plan)):
        prepared = model.prepare(scene)
        shared = {}
        if view == "paired":
            full, restricted, shared = model.decode_paired(prepared, query)
            outputs = (full, restricted)
        elif view == "restricted_first":
            # Force the second read to request values missing from the first.
            result, shared = model._decode_requests(prepared, query, ("restricted", "full"))
            outputs = (result["restricted"], result["full"])
            assert shared["query_relative_value_pairs_E"] > outputs[0].work_counts["query_anchor_coalesced_value_pairs_E"]
        else:
            outputs = (model.decode(prepared, query, intervention={"read_mode": view}),)
        losses = [(out.joint_fields[..., i] - .07 * (i + 1)).square().mean()
                  for out in outputs for i in range(out.joint_fields.shape[-1])]
    # Checkpoint replay must retain the selected execution after leaving the scope.
    sum((1 + .03 * i) * loss for i, loss in enumerate(losses)).backward()
    optimizer.step()
    assert prepared.receiver_specific_message.output_weight.grad.abs().max() > 0
    return dict(fields=[out.joint_fields.detach() for out in outputs], losses=[loss.detach() for loss in losses],
                work=([out.work_counts for out in outputs], shared),
                input_gradients=(query.coordinates.grad, query.anchor_weights.grad),
                gradients={k: p.grad for k, p in model.named_parameters()},
                displacement={k: p.detach() - before[k] for k, p in model.named_parameters()},
                optimizer=optimizer.state_dict())


@pytest.mark.parametrize("view,high_member,retention,plan", [
    ("paired", True, .5, False), ("paired", False, 0., True), ("restricted_first", False, .5, False),
    ("full", False, 1., False), ("restricted", False, 0., False),
])
def test_detail_training_matches_ordinary_adamw(view, high_member, retention, plan):
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        ordinary = _update(False, view, high_member, retention, plan)
        optimized = _update(True, view, high_member, retention, plan)
        torch.testing.assert_close(optimized, ordinary, rtol=0, atol=0)
    finally:
        torch.set_deterministic_debug_mode(previous)
