"""Conservation, matched noise and interval steps through the joint sampler."""

from types import SimpleNamespace

import numpy as np
import torch

from honf_inverse_core.assembly.response_solver import interval_step

from channelthermal.inverse.inventory_encoding import SLOTS, SourceSnapshot
from channelthermal.inverse.inventory_geometry import POWER_ATOL
from channelthermal.inverse.joint_controls import LINEAR
from channelthermal.inverse.joint_service import JointGenerator, matched_inputs
from channelthermal.inverse.spatial_conditions import compile_condition, linear_row
from channelthermal.inverse.spatial_service import next_source


def _source():
    members = [[2., 1.4, 1.2], [4., 1.4, 1.2], [8., 1.4, 1.2], [2., 4.5, 1.2], [8., 4.5, 1.4]]
    total = sum(member[2] for member in members)
    return dict(source_id="test_fixed_heat", family_id="test_fixed_heat", members=members, reynolds=70.,
                member_ids=[f"member_{i}" for i in range(len(members))], allowed_counts=[4, 5, 6, 7],
                power_mode="fixed", power_bounds=[total, total], locked_survival=[True, False, False, False, False],
                locked_axes=[[True, True, True], *([[False, False, False]] * 4)])


def _snapshot(source):
    field = SimpleNamespace(members=np.asarray(source["members"]), member_ids=source["member_ids"])
    return SourceSnapshot(source, SimpleNamespace(field=field))


class _Response:
    low = torch.tensor([.15])
    high = torch.tensor([.45])
    supported = torch.tensor([True])

    def evaluate(self, values, final):
        # Power and position changes both influence this diagnostic temperature reading.
        h = (values[:, 1, 2] - 1.2)[:, None] + (values[:, 1, :1] - 4.) * .1
        jac = values.new_zeros((len(values), 1, SLOTS, 3))
        jac[:, 0, 1, [0, 2]] = values.new_tensor([.1, 1])
        return h, jac


def _generator():
    guidance = SimpleNamespace(model=object(), seed=0, device="cpu")
    generator = JointGenerator(None, {"coordinate_scales": [1.2, .75, .55]}, LINEAR, 0, 1000, guidance)
    generator.encoder = lambda snapshot: SimpleNamespace(prepared=SimpleNamespace(routes=None),
                                                          response=lambda condition: _Response())
    return generator


def test_joint_interval_respects_other_rows_and_the_tangent_trust_box():
    values = np.zeros(2)
    jacobian = np.ones((2, 1))
    limits = np.array([[1., -.1], [np.inf, .1]])
    step = interval_step(values, jacobian, *limits, np.eye(1))
    # The guard starts satisfied and enters the objective after the trial crosses .1.
    np.testing.assert_allclose(step.motion, [1.1 / 2.025], atol=1e-8)
    satisfied = interval_step([1.1, 0.], jacobian, *limits, np.eye(1))
    np.testing.assert_array_equal(satisfied.motion, [0.])
    opposing = interval_step(values, jacobian, [1., -np.inf], [np.inf, -1.], np.eye(1))
    np.testing.assert_array_equal(opposing.motion, [0.])
    basis = np.array([[.8], [-.6]])
    saturated = interval_step([0.], np.array([[1., -1.]]), [10.], [np.inf], basis)
    np.testing.assert_allclose(saturated.motion, [.55, -.4125], atol=1e-8)
    blocked = interval_step([0.], np.ones((1, 2)), [1.], [np.inf], np.zeros((2, 0)))
    np.testing.assert_array_equal(blocked.motion, [0., 0.])


def test_global_slot_and_noise_survive_batching_and_member_permutation():
    source = _source()
    seed = [20261220, 4, 1]
    full, motion = matched_inputs(source, seed, 8, 0, "cpu")
    split, tail = matched_inputs(source, seed, 2, 4, "cpu")
    for name in full:
        torch.testing.assert_close(split[name], full[name][4:6], rtol=0, atol=0)
    torch.testing.assert_close(tail, motion[4:6], rtol=0, atol=0)
    order = [2, 1, 4, 3, 0]
    reordered = {**source, "member_ids": [source["member_ids"][i] for i in order]}
    permuted, replay = matched_inputs(reordered, seed, 2, 4, "cpu")
    torch.testing.assert_close(replay[:, :5], tail[:, order], rtol=0, atol=0)
    torch.testing.assert_close(permuted["survivors_members"][:, :5], split["survivors_members"][:, order],
                               rtol=0, atol=0)


def test_initial_and_corrected_records_are_separate_and_preserve_fixed_total():
    source = _source()
    generator = _generator()
    condition = compile_condition([linear_row([0], 4, low=.15, high=.45)])
    batch = generator.draw(_snapshot(source), condition, seed=[0, 12], count=4, trace=True, keep_inventory=True)
    first_only = generator.draw(_snapshot(source), condition, seed=[0, 12], count=4, trace=True,
                                keep_inventory=True, correct=False)
    assert all(a["initial"] == b["initial"] for a, b in zip(batch["draws"], first_only["draws"], strict=True))
    assert any(draw["initial"]["members"] != draw["corrected"]["members"] for draw in batch["draws"])
    for draw in batch["draws"]:
        assert draw["response_evaluations"] <= 8
        for stage in ("initial", "corrected", "realized"):
            members = draw[stage]["members"]
            assert members[0] == source["members"][0]
            assert abs(np.asarray(members)[:, 2].sum() - source["power_bounds"][0]) <= POWER_ATOL
        if draw["corrected"]["legal"]:
            assert draw["corrected"]["physical_id"] == draw["realized"]["physical_id"]
            assert draw["corrected"]["members"] == draw["realized"]["members"]


def test_birth_funding_survivor_lock_and_conserved_count_rejection():
    source = _source()
    generator = _generator()
    condition = compile_condition([linear_row([0], 4, low=.15, high=.45)])
    final = np.r_[np.arange(SLOTS - 1) < len(source["members"]), True]
    axes = np.broadcast_to(final[:, None], (SLOTS, 3)).copy()
    axes[0] = False
    for slot in (0, 4):
        batch = generator.draw(_snapshot(source), condition, seed=[29], count=1, trace=True,
                               slot_offset=slot, supplied=dict(final=final, active=axes))
        draw, = batch["draws"]
        assert draw["births"] == [f"joint_birth_{slot}"]
        assert abs(draw["initial"]["power_total"] - source["power_bounds"][0]) <= POWER_ATOL
        assert draw["initial"]["members"][0] == source["members"][0]
        if draw["legal"]:
            child = next_source(source, draw, draw["physical_id"])
            assert child["power_bounds"] == source["power_bounds"]
            assert child["allowed_counts"] == source["allowed_counts"]
            assert child["locked_axes"][0] == [True, True, True]
    locked = final.copy()
    locked[0] = False
    draw, = generator.draw(_snapshot(source), condition, seed=[29], count=1,
                           supplied=dict(final=locked, active=axes))["draws"]
    assert draw["correction_status"] == "invalid_proposal" and not draw["initial"]["legal"]
    impossible = final.copy()
    impossible[-1] = impossible[1] = False
    draw, = generator.draw(_snapshot(source), condition, seed=[29], count=1,
                           supplied=dict(final=impossible, active=axes & impossible[:, None]))["draws"]
    assert draw["correction_status"] == "invalid_proposal" and not draw["realized"]["legal"]
