"""Operator legality, exposure, constrained sampling and restart tests."""

import numpy as np
import pytest
import torch

from channelthermal.inverse.inventory_encoding import occupancy_patterns, resource_masks
from honf_inverse_core.assembly.inventory_sampling import PacketSampler
from honf_inverse_core.assembly.inventory_fit import definitions
from honf_inverse_core.assembly.local_training import _definition_diff
from test_inventory_flow import example_source, fixture
from honf_inverse_core.assembly.inventory_decisions import decisions, power_support


def test_socket_equal_power_and_order():
    source = example_source()
    source["locked_survival"] = [False] * 6
    source["socket_sites"] = [row[:2] for row in source["members"]] + [[8., 4.]]
    source["source_occupancy"] = list(range(6))
    order, patterns, valid = occupancy_patterns(source)
    assert order == list(range(7))
    assert valid.sum() == 29 and len(np.unique(patterns, axis=0)) == 29
    assert sorted(patterns.sum(1).tolist()) == [5] * 21 + [6] * 7 + [7]


def test_impossible_inventory_gaps_and_single_funding():
    source = example_source()
    source["allowed_counts"] = [5, 6, 8]
    allowed = resource_masks(source)
    assert not allowed[1].any()
    assert not allowed[:, 0].any()
    assert allowed[2, 1:6].all()
    _, inputs, model, _ = fixture(2)
    final = inputs["present"].clone()
    final[0, -1] = True
    support = power_support(model.subsets, inputs, final, torch.ones(2, dtype=torch.bool))
    assert not support[0, 0] and support[0, 1]
    assert support[1, 0] and not support[1, 1]
    inputs["free"][:, :, 2] = False
    assert not power_support(model.subsets, inputs, final, torch.ones(2, dtype=torch.bool))[0].any()


def test_set_scores_use_environment_without_module_path():
    _, inputs, model, _ = fixture(3)
    inputs["routes"].zero_()
    before = model.encode(inputs)
    inputs["environment"][..., 1:4] = 0
    after = model.encode(inputs)
    assert (before.pooled - after.pooled).abs().max().item() > 1e-4


def test_forced_hold_has_no_vacuous_likelihood_or_flow():
    _, inputs, model, draws = fixture()
    inputs["allowed"].zero_()
    event, terms, _ = decisions(model, model.encode(inputs), inputs, uniforms=draws)
    assert event["hold"].all() and not event["active"].any()
    assert all(not likelihood.any() and not eligible.any() for likelihood, eligible in terms.values())


def test_sampler_repeats_conditions_with_independent_answers_and_exact_resumption():
    info = dict(family="root", start="continuous", primary=True, joint=True, several=True,
                rare=False, multiple=True, preservation=False)
    def sampler():
        return PacketSampler([info, dict(info, primary=False)], [[[0], [1, 2, 3]], [[4]]], seed=1, split=0)
    first = sampler()
    first.draw(np.array([0]), 13)
    second = sampler()
    second.load_state_dict(first.state_dict())
    expected = first.draw(np.array([0]), 13)
    actual = second.draw(np.array([0]), 13)
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])
    assert len(set(actual["answer"])) > 1
    assert sum(actual["answer"] == 4) == 1
    assert len(np.unique(actual["noise"], axis=0)) == 8
    for i, a in enumerate(actual["answer"]):
        assert actual["probability"][i] == pytest.approx(1. if a == 4 else .5 if a == 0 else 1 / 6)


def test_recording_diff_names_semantics_and_order():
    saved = definitions()
    changed = definitions()
    cols = changed["training_columns"]
    cols[0], cols[1] = cols[1], cols[0]
    cols[1]["unit"] = "iteration"
    cols.pop()
    cols.append(dict(name="auxiliary", unit="nat", dtype="float", meaning="test"))
    changes = _definition_diff(saved, changed)["training_columns"]
    assert changes["reordered"] and "epoch" in changes["changed"]
    assert changes["missing"] == ["paying_members"] and changes["added"] == ["auxiliary"]


def test_bounded_inventory_respects_source_capacity_after_birth():
    from channelthermal.inverse.inventory_geometry import realize
    source = example_source()
    before = np.array(source["members"])
    proposed = np.vstack((before, [8., 4., 1.87]))
    change = np.ones((7, 3), dtype=bool)
    options = dict(fixed_total=None, power_bounds=[6., 9.], locked=source["locked_axes"],
                   must_keep=source["locked_survival"], allowed_counts=[5, 6, 7], birth_id="new")
    result = realize(before, source["member_ids"], [True] * 6, change, proposed, **options)
    assert result["legal"] and not result["raw_legal"]
    assert result["members"][:, 2].sum() == pytest.approx(9.)
    # Restricting correction to the new disk makes this excess irreparable.
    change[:6] = False
    assert not realize(before, source["member_ids"], [True] * 6, change, proposed, **options)["legal"]


def test_forward_scales_exclude_inventory_and_self_pairs():
    from channelthermal.inverse.inventory_groups import forward_train_scales
    from channelthermal.inverse.inventory_packets import OPERATION_NAMES
    sources = [dict(source_id=key, members=[0, 0]) for key in ("first", "second")]
    edits = [dict(source_id=key, final_count=count, origin=origin) for key, count, origin in (
        ("first", 2, "hold"), ("first", 3, "weak_layout_pair"), ("first", 2, "weak_layout_pair"),
        ("first", 2, "weak_layout_pair"), ("second", 2, "weak_layout_pair"))]
    changes = np.repeat(np.array([[0., 99., 1., 3., 6.]]).T, len(OPERATION_NAMES), axis=1)
    scales, _ = forward_train_scales((sources, edits, changes))
    assert all(x == 4. for x in scales.values())
