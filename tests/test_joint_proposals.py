import os

import numpy as np
import pytest
import torch

from honf_inverse_core.assembly.joint_fit import BatchEngine
from honf_inverse_core.assembly.joint_network import JointFlow, integrate, model_dimensions, project
from honf_inverse_core.assembly.joint_network_decisions import decisions
from honf_inverse_core.assembly.joint_network_inputs import stack_joint_conditions
from honf_inverse_core.assembly.joint_objective import AUXILIARY_TEACHER, clearance_loss, compatible, contributions, weights


def condition(*, seed=0, reversal=False, reassociated=False, nodes=4, edge_repeats=1):
    rng = np.random.default_rng(seed)
    rng_struct = np.random.default_rng(9)
    signed = 0.8 if not reversal else -0.8
    donors = [0, 1] if not reassociated else [1, 0]
    present = np.r_[np.ones(nodes - 1, bool), False]
    free = np.ones((nodes, 2), dtype=bool)
    edges = np.array([[0, 0, 0, donors[0]], [0, 0, 1, donors[1]], [1, 1, 1, nodes]], dtype=np.int64)
    allowed = np.zeros((4, nodes), bool)
    allowed[:2, -1] = True
    allowed[2:, :-1] = True
    return dict(members=rng_struct.normal(size=(nodes, 5)).astype("f"),
                member_query_xy=rng_struct.normal(size=(nodes, 3)).astype("f"),
                valid=np.ones(nodes, bool), present=present, free=free, context=rng.normal(size=4).astype("f"),
                groups=rng.normal(size=(2, 4)).astype("f"), group_xy=rng.normal(size=(2, 3)).astype("f"),
                group_valid=np.array([True, True]), environment_nodes=np.array([[0., 1., 0.], [2., -1., 2.]], "f"),
                environment_donors=np.array([[1., 1.]], "f"), neutral=np.zeros((2, 4), "f"),
                neutral_valid=np.ones(2, bool), edge_index=np.tile(edges, (edge_repeats, 1)),
                edge_terms=np.broadcast_to(np.arange(5, dtype="f"), (3 * edge_repeats, 5)).copy(),
                edge_mass=np.full(3 * edge_repeats, 0.25 / edge_repeats, dtype="f"),
                edge_valid=np.ones(3 * edge_repeats, bool), allowed=allowed,
                jacobian=rng.normal(size=(2, nodes, 2)).astype("f"), residual=np.array([signed, 0.], "f"),
                supported=np.array([True, False]), margins=np.array([[signed, signed + 0.5], [-0.5, 0.5]], "f"),
                source_projector=np.eye(nodes * 2, dtype="f"))


def comparison_batch(items, *, device="cpu", pad=None, edges=None):
    """One fixed-record integration pair per two items; all noise is shared within each pair."""
    nodes = len(items[0]["present"])
    n = len(items)
    final = torch.as_tensor(np.stack([item["present"] for item in items]), device=device)
    active = final[..., None].expand(-1, -1, 2).contiguous()
    projector = torch.diag_embed(active.flatten(1).float())
    direction = torch.ones((n, nodes * 2), device=device)
    direction[:, ::2] = 0.
    direction[:, -2:] = 0.
    unit = direction / direction.norm(dim=-1, keepdim=True)
    projector = projector - unit[..., None] * unit[:, None]
    difference = torch.linspace(0.1, 0.8, nodes * 2, device=device).reshape(1, nodes, 2).expand(n // 2, -1, -1)
    noise = torch.linspace(-0.6, 0.7, nodes * 2, device=device).reshape(1, nodes, 2).expand(n, -1, -1).contiguous()
    return dict(source=stack_joint_conditions(items, device=device, rows=pad, edges=edges),
                scales=torch.ones(2, device=device), final=final, active=active, reference=torch.zeros_like(noise),
                projector=projector, noise=noise, difference=difference, origin=torch.zeros(n // 2, device=device),
                record_valid=torch.ones(n // 2, dtype=torch.bool, device=device),
                batch_inverse=torch.tensor(2. / n, device=device))


def test_first_motion_uses_signed_rows_and_receiver_association():
    torch.manual_seed(14)
    original, reverse, reassociated = condition(), condition(reversal=True), condition(reassociated=True)
    model = JointFlow(**model_dimensions(original, width=16, heads=4))
    batch = comparison_batch([original, reverse, reassociated, reassociated])
    source = batch["source"]
    context = model.encode(source, batch["scales"])
    z, states, velocities = integrate(model, context, batch["final"], batch["active"], batch["reference"],
                                      batch["projector"], batch["noise"], return_trace=True)
    assert states.shape[1] == 9 and velocities.shape[1] == 8
    assert not torch.allclose(context.tokens[0], context.tokens[1])
    assert not torch.allclose(context.row_donors[0], context.row_donors[2])
    assert not torch.allclose(velocities[0, 0], velocities[1, 0])
    assert not torch.allclose(z[0], z[1])
    assert torch.allclose(z, project(batch["projector"], z), atol=3.e-7)
    assert torch.allclose(z[:, :-1, 1].sum(1), torch.zeros(4), atol=3.e-7)


def test_joint_proposal_permutation_padding_and_independent_identity_noise():
    torch.manual_seed(10)
    source = condition()
    model = JointFlow(**model_dimensions(source, width=16, heads=4)).eval()
    batch = comparison_batch([source, source])
    perm = np.array([2, 0, 1, 3])
    order = (perm[:, None] * 2 + np.arange(2)).ravel()
    stack = stack_joint_conditions([source, source], permutations=[perm, perm], rows=4, edges=31)
    with torch.no_grad():
        x = model.encode(batch["source"], batch["scales"])
        y = model.encode(stack, batch["scales"])
        assert torch.allclose(x.tokens[:, perm], y.tokens, atol=5.e-7)
        a = integrate(model, x, batch["final"], batch["active"], batch["reference"], batch["projector"], batch["noise"])
        b = integrate(model, y, batch["final"][:, perm], batch["active"][:, perm], batch["reference"][:, perm],
                      batch["projector"][:, order][:, :, order], batch["noise"][:, perm])
    assert torch.allclose(a[:, perm], b, atol=6.e-7)
    unpermuted = batch["source"]
    with torch.no_grad():
        uniform = dict(hold=torch.zeros(2), inventory=torch.full((2,), 0.9),
                       survivors_members=torch.tensor([[0.1, 0.95, 0.3, 0.5]]).expand(2, -1))
        given, _, _ = decisions(model, x, unpermuted, uniforms=uniform)
        uniform["survivors_members"] = uniform["survivors_members"][:, perm]
        shuffled, _, _ = decisions(model, y, stack, uniforms=uniform)
        keep, _, _ = decisions(model, y, stack, uniforms=uniform, keep_inventory=True)
    assert torch.equal(shuffled["final"], given["final"][:, perm])
    assert torch.equal(keep["final"], unpermuted["present"][:, perm])
    assert torch.equal(keep["active"], keep["final"][..., None] & stack["free"])


def test_weak_likelihood_does_not_train_inventory_choices():
    torch.manual_seed(15)
    item = condition()
    model = JointFlow(**model_dimensions(item, width=16, heads=4))
    batch = comparison_batch([item, item])
    batch.update(event=dict(hold=torch.zeros(2, dtype=torch.long), inventory=torch.zeros(2, dtype=torch.long),
                            survivors=torch.full((2,), 3, dtype=torch.long), final=batch["final"], active=batch["active"]),
                 time=torch.full((2,), 0.4), target=torch.zeros_like(batch["noise"]),
                 origin=torch.tensor([0, AUXILIARY_TEACHER]))
    nll = compatible(model, batch)[0][:, 0]
    assert nll[0] > nll[1] > 0
    nll[1].backward()
    assert all(parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0
               for parameter in model.inventory_head.parameters())
    assert torch.count_nonzero(model.hold.weight.grad) > 0


@pytest.mark.skipif("JOINT_QUALIFICATION_DEVICE" not in os.environ, reason="requires an explicitly selected CUDA device")
@pytest.mark.parametrize("penalize", [False, True])
def test_cuda_graph_matches_eager_updates(penalize):
    device = torch.device(os.environ["JOINT_QUALIFICATION_DEVICE"])
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(11)
    item = condition(nodes=7, edge_repeats=160)
    settings = model_dimensions(item, width=32, heads=4)
    eager_model = JointFlow(**settings).to(device)
    captured_model = JointFlow(**settings).to(device)
    captured_model.load_state_dict(eager_model.state_dict())
    eager = BatchEngine()
    captured = BatchEngine(capture=True)
    eager_optimizer = torch.optim.AdamW(eager_model.parameters(), lr=3.e-4)
    captured_optimizer = torch.optim.AdamW(captured_model.parameters(), lr=3.e-4)
    for ordinal in range(3):
        items = [condition(seed=ordinal, reversal=bool(j % 2), nodes=7, edge_repeats=160) for j in range(4)]
        batch = comparison_batch(items, device=device, pad=4, edges=2200)
        positive = batch.copy()
        positive.update(event=dict(hold=torch.zeros(4, device=device, dtype=torch.long),
                                   inventory=torch.zeros(4, device=device, dtype=torch.long),
                                   survivors=torch.full((4,), 6, device=device, dtype=torch.long),
                                   final=batch["final"], active=batch["active"]),
                        time=torch.full((4,), 0.4, device=device), target=torch.zeros_like(batch["noise"]),
                        origin=torch.zeros(4, device=device, dtype=torch.long),
                        record_valid=torch.tensor([True, True, True, ordinal % 2 == 0], device=device))
        coefficients = weights(True)
        if penalize:
            positive["separation"] = {}
            batch["separation"] = constraints_for(batch)
            coefficients = (*coefficients, .2 / 1.2)
        for engine, model, optimizer in ((eager, eager_model, eager_optimizer), (captured, captured_model, captured_optimizer)):
            engine.begin(tuple(model.parameters()))
            engine.run(model, positive, "positive", coefficients, capture_ready=True)
            engine.run(model, batch, "order", coefficients, capture_ready=True)
            engine.gradients(tuple(model.parameters()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
    assert captured.replayed_batches == 4
    assert all(torch.allclose(left, right, atol=5.e-7) for left, right in zip(eager_model.parameters(), captured_model.parameters()))


def constraints_for(batch):
    n = len(batch["final"])
    xy = batch["noise"]
    return dict(reference=torch.zeros_like(xy), lower=xy.new_tensor([-4., -4.]), upper=xy.new_tensor([4., 4.]),
                spacing=xy.new_tensor(.2), clearance=xy.new_tensor(.1), sites=xy.new_zeros(n, 2, 2),
                required=torch.ones((n, 2), device=xy.device, dtype=torch.bool))


def test_bounded_clearance_uses_live_members_and_required_sites_only():
    x = torch.tensor([[[0., 0.], [.1, 0.], [.1, 0.]]], requires_grad=True)
    live = torch.tensor([[True, True, False]])
    case = constraints_for(dict(noise=x, final=live))
    case["required"].fill_(False)
    loss = clearance_loss(x, torch.ones(2), live, case)
    assert loss.item() == pytest.approx(1 - np.exp(-1))
    loss.backward()
    assert x.grad[0, 0, 0] > 0 and x.grad[0, 1, 0] < 0 and not x.grad[0, 2].any()
    far = x.detach().clone()
    far[0, 1, 0] = .4
    assert clearance_loss(far, torch.ones(2), live, case).item() == 0
    case["required"][0, 0] = True
    case["sites"][0, 0, 0] = .05
    assert clearance_loss(far, torch.ones(2), live, case).item() == pytest.approx(1 - np.exp(-1))


def test_clearance_uses_measured_paired_samples_and_preserves_all_original_terms():
    torch.manual_seed(8)
    item = condition()
    model = JointFlow(**model_dimensions(item, width=16, heads=4))
    batch = comparison_batch([item, condition(reversal=True)] * 3)
    batch["origin"][1] = AUXILIARY_TEACHER
    batch["record_valid"][2] = False
    original = contributions(model, batch, "order")[0]
    batch["separation"] = constraints_for(batch)
    batch["separation"]["spacing"].fill_(1.)
    values, eligible, _ = contributions(model, batch, "order")
    assert torch.equal(original, values[:, :-1])
    assert eligible[:, -1].tolist() == [True, False, False]
    assert 0 < values[0, -1] <= 1 and not values[1:, -1].any()
    values[:, -1].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
