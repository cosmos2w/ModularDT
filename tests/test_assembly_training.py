"""Flow contracts independent of any particular physical dataset."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from honf_inverse_core.assembly.bank import TrainingBank
from honf_inverse_core.assembly.batches import Provider, align_slots
from honf_inverse_core.assembly.network import AssemblyNetwork
from honf_inverse_core.assembly.objective import contributions, losses
from honf_inverse_core.assembly.recording import recording_definitions, validate_definitions
from honf_inverse_core.assembly.sampling import sample
from honf_inverse_core.assembly.training import learning_rate, recipe
from honf_inverse_core.assembly.types import Normalization, Public, Spec


def example():
    torch.manual_seed(107)
    spec = Spec(4, 2, 3, 2, 1, (1, 3), (0.5, 7.0))
    norm = Normalization(
        torch.zeros(2),
        torch.ones(2),
        torch.zeros(2),
        torch.ones(2),
        torch.zeros(9),
        torch.ones(9),
        torch.ones(9, dtype=torch.bool),
    )
    public = Public(
        torch.rand(2, 2, 4),
        torch.ones(2, 2, dtype=torch.bool),
        torch.rand(2, 4, 2),
        torch.rand(2, 4, 1),
        torch.ones(2, 4),
        torch.zeros(2, 1, 2),
        torch.zeros(2, 1, dtype=torch.bool),
        torch.ones(2, 2, dtype=torch.bool),
        torch.full((2,), -1),
        torch.full((2,), -1),
    )
    ids = torch.tensor([[5, -1, -1], [42, 63, 87]])
    honf = torch.zeros(2, 4, 3)
    honf[0, :, 0] = 1
    honf[1] = torch.tensor([0.1, 0.2, 0.7])
    return TrainingBank(
        spec,
        norm,
        public,
        torch.ones(2),
        [[0], [1]],
        torch.arange(2),
        torch.arange(2),
        torch.randn(2, 3, 2),
        ids,
        torch.randn(2, 4, 9),
        torch.ones(2, 4, dtype=torch.bool),
        honf,
        honf.clone(),
        torch.ones(2, 4, 2),
        {},
    )


def test_one_assignment_per_group_preserves_fixed_and_inactive():
    clean = torch.arange(7).float().view(1, 7, 1)
    noise = clean.flip(1)
    free = torch.tensor([[False, True, True, True, True, False, False]])
    group = torch.tensor([[0, 1, 0, 1, 0, 0, 0]])
    assert align_slots(noise, clean, free, group).tolist() == [[0, 3, 4, 1, 2, 5, 6]]


@pytest.mark.parametrize("route", ["Joint_Context_Flow", "Shared_Query_Assembly"])
def test_unknown_choices_empty_support_and_fixed_draw(route):
    bank = example()
    model = AssemblyNetwork(bank.spec, route)
    provider = Provider(bank, 20)
    draws = replace(
        provider.plan(1),
        rows=torch.arange(2),
        requests=torch.arange(2),
        free_count=torch.tensor([True, False]),
        free_control=torch.tensor([False, True]),
        fixed_slot=torch.tensor([-1, 1]),
    )
    batch = provider.batch(draws, "HONF")
    assert (batch.ids[1, 1] == 63) and batch.clamped[1, 1]
    assert torch.equal(batch.members[1, 1], bank.members[1, 1])
    for i, record in enumerate(batch.ids[1]):
        assert torch.equal(batch.assignment[1, :, i], bank.honf[1, :, bank.ids[1] == record].flatten())
    batch = replace(batch, strength=torch.zeros_like(batch.strength), valid=torch.zeros_like(batch.valid))
    raw, diagnostics = losses(model, batch, bank.norm, lambda x, active: x.new_zeros(len(x)))
    assert raw["assignment"] == raw["field"] == 0
    assert raw["neutral"] > 0 and diagnostics["empty_assignments"] == 8
    _, total = contributions(raw, recording_definitions())
    total.backward()
    for head in (model.count_head, model.control_head):
        assert head[-1].weight.grad.norm() > 0
    assert torch.isfinite(total)
    public = replace(batch.public, allowed=torch.tensor([[True, False], [False, True]]))
    generated = sample(model.eval(), public, bank.norm, seed=23, intervene=True)
    assert generated.count.tolist() == [1, 3]
    assert generated.control[0] == 0.5
    assert generated.permutation.tolist() == [[0, 1, 2], [0, 2, 1]]
    assert [f.step for f in generated.frames] == [0, 2, 4, 8]
    for frame in generated.frames:
        assert torch.equal(frame.members[1, 0], bank.norm.decode(bank.members[1, 1]))


def test_saved_order_and_recipe():
    config = recipe("Joint_Context_Flow_HONF", "bank")
    assert learning_rate(config, 20) == 3e-4
    assert learning_rate(config, 1000) == learning_rate(config, 1500) == 3e-5
    saved = recording_definitions()
    different = deepcopy(saved)
    different["terms"] = dict(reversed(different["terms"].items()))
    assert validate_definitions(saved, different) == tuple(saved["training_columns"])
    different["terms"]["field"]["weight"] = 0.7
    with pytest.raises(ValueError, match=r"terms.field.*0.7"):
        validate_definitions(saved, different)
    for name in ("training_columns", "training_loss_order", "training_total_order"):
        changed = deepcopy(saved)
        changed[name] = changed[name][::-1]
        with pytest.raises(ValueError, match="reordered"):
            validate_definitions(saved, changed)
    changed = deepcopy(saved)
    changed["training_columns"][-1] = "new_metric"
    with pytest.raises(ValueError, match="added=.*new_metric.*missing=.*environment_mass"):
        validate_definitions(saved, changed)


def test_noise_prefix_survives_different_sampled_inventories():
    bank = example()
    model = AssemblyNetwork(replace(bank.spec, counts=(2, 12)), "Joint_Context_Flow").eval()
    free = bank.public.select(slice(0, 1))
    initial = []
    model.register_forward_pre_hook(lambda module, args: initial.append(args[3].clone()))
    small, large = [
        sample(model, replace(free, allowed=torch.tensor([choice])), bank.norm, seed=14)
        for choice in ([True, False], [False, True])
    ]
    assert small.count.item() == 2 and large.count.item() == 12
    assert torch.equal(small.frames[0].fields, large.frames[0].fields)
    assert torch.equal(initial[0], initial[8][:, :2])
    # The vectorized sigmoid may round decoded coordinates differently by shape.
    torch.testing.assert_close(small.frames[0].members, large.frames[0].members[:, :2], rtol=0, atol=1e-7)


def test_curriculum_switches_masks_without_resampling_pairs():
    bank = example()
    size = 600
    bank = replace(
        bank,
        requests=[[0, 1]] * size,
        count=torch.ones(size, dtype=torch.long),
        members=bank.members[1:].expand(size, -1, -1),
        ids=bank.ids[1:].expand(size, -1),
        weights=torch.ones(size),
    )
    early, middle, late = [Provider(bank, 20261215).plan(epoch) for epoch in (200, 201, 501)]
    for later in (middle, late):
        assert torch.equal(early.rows, later.rows)
        assert torch.equal(early.requests, later.requests)
    assert not (early.free_count | early.free_control).any()
    assert (middle.free_count | middle.free_control).all()
    assert (middle.free_count & middle.free_control).any()
    assert (late.free_count | ~late.free_control).all()
    assert (late.fixed_slot >= 0).any()
    assert (late.free_count & late.free_control)[late.fixed_slot >= 0].all()
