"""A small third reader with concentration and head, independent of either production adapter."""
import copy
from types import SimpleNamespace

import pytest
import torch

from honf_runtime.factual_response import attach_factual_response
from honf_runtime.protected_response import (
    ProtectedResponsePolicy, bounded_gradients, field_response_schedule, _branch_gradient, _field_plan, _BRANCH_STATS,
)


def test_default_schedule_matches_template_and_custom_horizons():
    import json
    from pathlib import Path

    template = Path(__file__).resolve().parents[1] / "configs/examples/protected_factual_response.json"
    defaults = field_response_schedule()
    assert defaults["total_epochs"] == 2000
    assert defaults["factual_response"]["reconstruction_epochs"] == 500
    assert ProtectedResponsePolicy(**json.loads(template.read_text())["factual_response"]) == ProtectedResponsePolicy()
    changed = field_response_schedule(reconstruction_epochs=25, response_epochs=75, sample_count=8, structural=0)
    assert changed["total_epochs"] == 100 and changed["factual_response"]["sample_count"] == 8
    policy = ProtectedResponsePolicy(**changed["factual_response"])
    assert policy.draw_counts(16) == dict(operating=21, structural=0)
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="response_epochs"):
            field_response_schedule(response_epochs=invalid)


def reader(*, scenes=6, structural=True, operating=True, unit_factor=1.):
    inputs = {str(i): dict(source_partition="train", action_name="pump") for i in range(scenes)}
    pairs = [dict(id=str(i), left=str(i), right=str(i + 1), action_family="pipe" if i % 2 else "pump",
                  source_kind="observed", group_id=str(i)) for i in range(scenes - 1)
             if (structural if i % 2 else operating)]
    observations = []

    def observe(p, pair, epoch):
        observations.append((pair["id"], epoch))
        pressure = torch.stack((p[:1], p[1:]))[None] * unit_factor
        rows = [dict(name="head", predictions=pressure, references=[[0.], [0.]],
                     common_mask=[True], masses=[1.])]
        if pair["action_family"] == "pump":
            rows.append(dict(name="solute", predictions=torch.stack((p[:1], -p[1:]))[None],
                             references=[[1.], [3.]], common_mask=[True], masses=[.5]))
        return dict(observations=rows)

    binding = SimpleNamespace(deck=dict(inputs=inputs, factual_examples=pairs), native_views=(0,),
        structural_families=("pipe",), fields=[dict(name="head", train_std=2. * unit_factor, unit="m"),
                                            dict(name="solute", scale=1., weight=3., unit="mg/L")],
        identity_payload=lambda: {}, example=observe)
    provider = SimpleNamespace(factual_binding=lambda **kwargs: binding, training_history_columns=lambda: (),
        identity_payload=lambda: {}, loss_metadata=lambda: {}, epoch_cases=lambda epoch, seed: range(scenes))
    return provider, binding, observations


def attach(provider, batch=3):
    config = SimpleNamespace(seed=7, effective_cases=batch, total_epochs=2000, gradient_clip=.25)
    return attach_factual_response(None, provider, dict(reconstruction_epochs=500), engine_config=config)[1]


def train(provider, p, optimizer, epoch, index):
    p.grad = torch.tensor([2., -1.])
    losses = {}
    before = p.detach().clone()
    provider.before_optimizer_step(p, optimizer, losses, {}, epoch=epoch, update_index=index)
    norm = torch.nn.utils.clip_grad_norm_([p], .25)
    optimizer.step()
    provider.after_optimizer_step(p, optimizer, norm, epoch=epoch, update_index=index)
    return losses, p.detach() - before


@pytest.mark.parametrize("n,batch,operating,structural", [(600, 48, 24700, 6500), (420, 24, 34200, 9000)])
def test_native_membership_plans_both_exposures(n, batch, operating, structural):
    provider = attach(reader(scenes=n)[0], batch)
    plan = provider.identity_payload()["factual_response"]
    assert plan["branches"]["operating"]["draws"] == operating
    assert plan["branches"]["structural"]["draws"] == structural
    cycle = plan["second_pair_cycle"]
    assert len(cycle) == 15 and cycle.count(None) == 6


def test_boundary_resume_continuous_cycle_actual_clipping_and_adamw():
    provider, _, observations = reader()
    attach(provider)
    p = torch.nn.Parameter(torch.tensor([1., 3.]))
    opt = torch.optim.AdamW([p])
    assert not any(train(provider, p, opt, 500, 0)[0].values())
    assert not observations
    for i in range(7):
        train(provider, p, opt, 501, i)
    saved = copy.deepcopy(provider.training_state_dict())
    resumed, _, replay = reader()
    attach(resumed)
    resumed.load_training_state_dict(saved)
    other = torch.nn.Parameter(p.detach().clone())
    other_opt = torch.optim.AdamW([other])
    other_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
    start = len(observations)
    for i in range(8):
        full = train(provider, p, opt, 502, i)
        part = train(resumed, other, other_opt, 502, i)
        assert full[0] == part[0] and torch.equal(full[1], part[1])
    assert provider.training_state_dict() == resumed.training_state_dict()
    assert replay == observations[start:]
    row = dict(work_counts={})
    provider.completed_training_epoch(p, None, 502, None, row)
    work = row["work_counts"]
    assert work["factual_operating_pairs"] == 19 and work["factual_structural_pairs"] == 5
    assert work["factual_joint"] == 5 and work["factual_clipped"] == 15
    assert work["factual_structural_clipped_norm"] <= work["factual_structural_bounded_norm"]
    assert all("work_counts." + key in provider.training_column_definitions() for key in work)
    saved["factual_response"]["active_updates"] += 1
    with pytest.raises(ValueError, match="draws"):
        resumed.load_training_state_dict(saved)


def test_independent_stream_and_absent_families_do_not_reassign_quota():
    empty = attach(reader(structural=False, operating=False)[0])
    assert not hasattr(empty, "before_optimizer_step")
    sequences = []
    for allow in (False, True):
        provider, _, observations = reader(structural=allow)
        attach(provider)
        p = torch.nn.Parameter(torch.tensor([1., 3.]))
        opt = torch.optim.AdamW([p])
        for i in range(30):
            train(provider, p, opt, 501 + i // 13, i % 13)
        sequences.append([x for x in observations if int(x[0]) % 2 == 0])
    assert sequences[0] == sequences[1] and len(sequences[0]) == 38


def matched_reader(objective, *, local=None):
    provider, binding, observations = reader(scenes=7)
    if local:
        binding.local_families = ("relocation",)
        for parent in (0, 3):
            for offset in (1, 2, 3):
                binding.deck["factual_examples"].append(dict(
                    id=f"move_{parent}_{offset}", left=str(parent), right=str(parent + offset),
                    action_family="relocation", source_kind="observed", group_id=str(parent)))
    config = SimpleNamespace(seed=7, effective_cases=3, total_epochs=520, gradient_clip=.25)
    settings = dict(reconstruction_epochs=500, structural_objective=objective, local_objective=local)
    attach_factual_response(None, provider, settings, engine_config=config)
    return provider, observations


@pytest.mark.parametrize("objective", ["unused", "paired_fields", "paired_fields_and_change"])
def test_matched_historical_and_balanced_local_streams_survive_partial_batches_and_resume(objective):
    local = "paired_fields_and_change"
    provider, observations = matched_reader(objective, local=local)
    summary = provider.identity_payload()["factual_response"]
    assert summary["updates_per_epoch"] == 3
    assert summary["branches"]["local"]["draws"] == 12
    assert summary["branches"]["structural"]["draws"] == (0 if objective == "unused" else 20)
    parameter = torch.nn.Parameter(torch.tensor([1., 3.]))
    optimizer = torch.optim.AdamW([parameter])
    for index in range(7):
        train(provider, parameter, optimizer, 501 + index // 3, index % 3)
    prefix = len(observations)
    saved = copy.deepcopy(provider.training_state_dict())
    assert saved["factual_response"]["samplers"]["local"]["draws"] == 1
    resumed, replay = matched_reader(objective, local=local)
    resumed.load_training_state_dict(saved)
    other = torch.nn.Parameter(parameter.detach().clone())
    other_opt = torch.optim.AdamW([other])
    other_opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for index in range(7, 60):
        full = train(provider, parameter, optimizer, 501 + index // 3, index % 3)
        part = train(resumed, other, other_opt, 501 + index // 3, index % 3)
        assert full[0] == part[0] and torch.equal(full[1], part[1])
    assert observations[prefix:] == replay
    assert resumed.training_state_dict() == provider.training_state_dict()
    children = [key for key, _ in observations if key.startswith("move_")]
    assert len(children) == 12
    assert all(len(set(children[j:j+6])) == 6 for j in (0, 6))
    assert all(children[j].split("_")[1] != children[j+1].split("_")[1] for j in range(0, 12, 2))
    row = dict(work_counts={})
    provider.completed_training_epoch(parameter, None, 520, None, row)
    work = row["work_counts"]
    assert work["factual_structural_mixtures"] == (0 if objective == "unused" else 4)
    assert work["factual_local_pairs"] == 12 and work["factual_operating_pairs"] == 76
    if objective != "unused":
        assert work["factual_structural_pairs"] == 20
    pristine, expected = matched_reader("paired_fields")
    fresh = torch.nn.Parameter(torch.tensor([1., 3.]))
    fresh_opt = torch.optim.AdamW([fresh])
    for index in range(60):
        train(pristine, fresh, fresh_opt, 501 + index // 3, index % 3)
    assert [r for r in observations if r[0].isdigit()] == [
        r for r in expected if objective != "unused" or int(r[0]) % 2 == 0]


def test_normalize_by_supported_field_weight_without_doubling_or_changing_units():
    results = []
    for count, factor in ((1, 1.), (2, 1.), (1, 1000.)):
        _, binding, _ = reader(unit_factor=factor)
        p = torch.nn.Parameter(torch.tensor([1., 3.]))
        stats = dict.fromkeys(_BRANCH_STATS, 0.)
        gradient, mean = _branch_gradient(p, binding, [binding.deck["factual_examples"][0]] * count,
                                          (p,), _field_plan(binding), 501, stats)
        assert stats["valid_weight"] == 4 * count
        assert stats["supported"] == 2 * count and stats["resolved"] == count
        assert mean == pytest.approx((1 + 3 * .5 * 36) / 4)
        results.append(gradient)
    for value in results[1:]:
        torch.testing.assert_close(value, results[0])


def test_cap_alignment_and_opposition():
    policy = ProtectedResponsePolicy(reconstruction_epochs=500)
    native = torch.tensor([1., 0.])
    for structural in ([0., 30.], [0., -30.], [1., 10.], [-1., 0.]):
        raw = dict(operating=torch.tensor([0., 1.]), structural=torch.tensor(structural))
        change, coeff, norms, _, alignment = bounded_gradients(native, raw, dict.fromkeys(raw), policy, 540)
        assert coeff["structural"] * norms["structural"] <= coeff["operating"] + 1e-7
        assert change.norm() <= .200001
        if alignment == -1:
            assert coeff["structural"] == 0
        first, *_ = bounded_gradients(native, raw, dict.fromkeys(raw), policy, 501)
        torch.testing.assert_close(first * 40, change)


def test_reject_non_train_unmeasured_and_bad_scale():
    for key in ("source_partition", "source_kind", "train_std"):
        provider, binding, _ = reader()
        if key == "source_partition":
            binding.deck["inputs"]["2"][key] = "valid"
        elif key == "source_kind":
            binding.deck["factual_examples"][0][key] = "estimated"
        else:
            binding.fields[0][key] = 0.
        with pytest.raises(ValueError):
            attach(provider)


def test_reject_inactive_field_plan_and_invalid_units_before_training():
    provider, binding, _ = reader()
    binding.fields[0]["unit"] = 12
    with pytest.raises(ValueError, match="unit"):
        attach(provider)
    binding.fields[0]["unit"] = "m"
    for field in binding.fields:
        field["weight"] = 0
    with pytest.raises(ValueError, match="positive weight"):
        attach(provider)



def test_automatically_fit_valid_native_mass_and_reject_mixed_units_and_constant_scales():
    from honf_runtime.protected_response import train_field_scales

    provider, binding, _ = reader()
    binding.fields[0].pop("train_std")
    block = dict(name="head", unit="m", source_partition="train", values=[10., float("nan")], masses=[3., 0.])
    other = dict(block, values=[14.], masses=[1.])
    binding.train_observations = lambda: iter((block, other))
    spec = attach(provider).identity_payload()["factual_response"]["fields"]["head"]
    assert spec["source"] == "native_train_observations" and spec["scale"] == pytest.approx(3 ** .5)
    with pytest.raises(ValueError, match="units"):
        train_field_scales([block, dict(other, unit="cm")])
    with pytest.raises(ValueError, match="TRAIN"):
        train_field_scales([dict(block, source_partition="valid")])
    binding.train_observations = lambda: iter((block,))
    with pytest.raises(ValueError, match="scale"):
        _field_plan(binding)


def test_new_reader_uses_public_entry_and_shared_template(tmp_path, capsys):
    import importlib.util
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_entry", root / "tools/relation_anchored_train.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    template = json.loads((root / "configs/examples/protected_factual_response.json").read_text())
    recipe = dict(template, dataset="water_network", seed=7, architecture="native",
                  effective_batch_size=3, microbatch_size=1, total_epochs=2000)
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))

    def native_reader(config, *, device, resume_payload):
        scientific = {key: value for key, value in recipe.items() if key != "field_runtime"}
        assert device == "cpu" and config == scientific and resume_payload is None
        provider, _, _ = reader()
        provider.identity_payload = lambda: dict(dataset=config["dataset"], train_ids=list(range(6)))
        provider.epoch_cases = lambda epoch, seed: range(6)
        provider.optimizer_groups = lambda *args: [SimpleNamespace(name="native")]
        return torch.nn.Linear(2, 1), provider

    entry.main(["inspect", "--recipe", str(path)], factual_readers={"water_network": native_reader})
    plan = json.loads(capsys.readouterr().out)["provider"]["factual_response"]
    assert plan["response_epochs"] == 1500
    assert plan["branches"]["operating"]["draws"] == 3800
    assert plan["branches"]["structural"]["draws"] == 1000
    assert set(plan["fields"]) == {"head", "solute"}


def test_new_reader_declares_changes_and_alignment_without_a_pair_list():
    provider, binding, _ = reader()
    provider.epoch_cases = lambda epoch, seed: range(4)
    rows = [(1, 20), (1, 40), (2, 20), (2, 40)]
    binding.deck = dict(inputs={str(i): dict(source_partition="train",
        conditions=dict(valve=valve, piping=piping, frame="laboratory")) for i, (piping, valve) in enumerate(rows)},
        changes=dict(operating=["valve"], structural=["piping"]))
    plan = attach(provider).identity_payload()["factual_response"]
    for branch in ("operating", "structural"):
        assert plan["branches"][branch]["pairs"] == 2
        assert plan["branches"][branch]["scenes"] == 4
    from honf_runtime.protected_response import declared_train_pairs
    pairs = declared_train_pairs(**binding.deck)
    assert [[p["left"], p["right"]] for p in pairs] == [["0", "1"], ["2", "3"], ["0", "2"], ["1", "3"]]
    assert all("frame" in pair["held_inputs"] for pair in pairs)
    with pytest.raises(ValueError, match="conditions"):
        declared_train_pairs(binding.deck["inputs"], {"structural": ["typo"]})
    with pytest.raises(ValueError, match="distinct"):
        declared_train_pairs(binding.deck["inputs"], {"operating": ["valve"], "structural": ["valve"]})


def test_explicit_pairs_check_full_native_inventory_before_normalization():
    provider, binding, _ = reader()
    # The missing scene need not participate in any pair. Omitting it would
    # silently change the planned number of native updates per epoch.
    provider.epoch_cases = lambda epoch, seed: range(7)
    with pytest.raises(ValueError, match="TRAIN membership"):
        attach(provider)
    binding.deck["inputs"]["unpaired"] = dict(native_key=6, source_partition="train")
    assert attach(provider).identity_payload()["factual_response"]["updates_per_epoch"] == 3

    provider, binding, _ = reader()
    binding.deck["inputs"]["5"]["native_key"] = "unknown"
    with pytest.raises(ValueError, match="TRAIN membership"):
        attach(provider)


def test_auto_pairing_checks_native_membership_and_missing_conditions_before_loading_fields():
    provider, binding, _ = reader()
    provider.epoch_cases = lambda epoch, seed: ["scene_1", "scene_2"]
    inputs = {"measured": dict(source_partition="train", native_key="scene_1", conditions=dict(pressure=1)),
              "other": dict(source_partition="train", native_key="validation", conditions=dict(pressure=2))}
    binding.deck = dict(inputs=inputs, changes=dict(operating=["pressure"]))
    with pytest.raises(ValueError, match="TRAIN membership"):
        attach(provider)
    inputs["other"].update(native_key="scene_2", conditions=dict(pressure=None))
    with pytest.raises(ValueError, match="conditions"):
        attach(provider)
    inputs["other"]["conditions"]["pressure"] = 2
    binding.native_views = (0, 0)
    with pytest.raises(ValueError, match="view"):
        attach(provider)
    binding.native_views = (0,)
    assert attach(provider).identity_payload()["factual_response"]["pairs"] == 1
