"""Input selection, exact stage identities, cross-scoring and interrupted attempts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse import inventory_solver
from channelthermal.inverse.inventory_solver import SolveInput, physical_identity
from channelthermal.inverse.joint_panels import PAIRS, fresh_inputs, goal, paired_seed
from channelthermal.inverse.joint_verification import _results, checked_input
from channelthermal.inverse.spatial_conditions import XY


def test_independent_supports_and_unchanged_randomness():
    full, selected = fresh_inputs(set())
    assert len(full) == 300 and len(selected) == 30
    assert len(set(r["source"]["physical_id"] for r in selected)) == 30
    scales = dict(operations={"flow": .6}, families={"temperature|mean|8x8": 2., "velocity|mean|8x8": .25})
    for entry in selected:
        if not entry["support"]["sites"]:
            continue
        left, right = entry["support"]["sites"]
        assert len(set(left + right)) == 128
        for family in PAIRS:
            forward, reverse = [goal(family, i, entry["support"], scales) for i in range(2)]
            assert forward.physical.required_sites == reverse.physical.required_sites
    assert paired_seed(0, "mixed_fields", 2) == paired_seed(0, "voluntary_inventory", 2)


def test_native_cross_scoring_and_legal_stage_identity():
    _, entries = fresh_inputs(set())
    entry = next(e for e in entries if e["support"]["sites"] and not any(e["source"]["locked_survival"]))
    source = entry["source"]
    x = np.array(source["members"])
    members = x.copy()
    members[0, 0] += 1.e-7
    key = physical_identity(members, source["reynolds"])
    zero = np.zeros((len(XY), 5))
    left, right = entry["support"]["sites"]
    field = zero.copy()
    field[list(left), 4] = 2.
    field[list(right), 0] = -.25
    native = {"cases": {}}
    for layout, label, values in ((x, source["physical_id"], zero), (members, key, field)):
        group = dict(members=layout, field=values.reshape(64, 128, 5), module_id=np.full((64, 128), -1))
        class Case(dict):
            attrs = dict(reynolds=source["reynolds"])
        native["cases"][label] = Case(group)
    scales = dict(operations={"flow": .6}, families={"temperature|mean|8x8": 2., "velocity|mean|8x8": .25})
    valid = dict(legal=True, members=members, member_ids=source["member_ids"], physical_id=key)
    checked_input(source, valid, True, left + right)
    with pytest.raises(ValueError, match="identity"):
        checked_input(source, dict(valid, physical_id="different"), False, left + right)
    draws = [dict(index=i, initial=valid, corrected=valid, realized=valid) for i in range(2)]
    request = dict(panel="mixed_fields", strategy=None, orientation=0, rounds=[dict(draws=draws)])
    scores = _results(request, entry, scales, native)
    assert [s["solver_call"] for s in scores] == [True] * 3 + [False] * 3
    assert all(s["passed"] and not s["cross"] for s in scores)
    opposite = _results(dict(request, orientation=1), entry, scales, native)
    assert all(not s["passed"] and s["cross"] for s in opposite)
    del native["cases"][key]
    assert all(s["reason"] == "unverified" for s in _results(request, entry, scales, native))


def test_interrupted_submission_keeps_cost_and_no_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(inventory_solver, "_NativeSolver", lambda _: SimpleNamespace(settings="fixture"))
    parity = tmp_path / "parity.json"
    parity.write_text(json.dumps(dict(settings="fixture", status="converged", step=9900)))
    job = SolveInput(np.array([[2., 2., 1.1], [4., 3., 1.2]]), 90.)
    path = tmp_path / "attempts.jsonl"
    path.write_text(json.dumps(dict(physical_id=job.physical_id, event="submitted", attempt=1)) + "\n")
    result = inventory_solver.solve_layouts([job, job], tmp_path, demo=None, parity=parity, workers=1,
                                             max_new_attempts=1)
    assert result["unverified"] == [job.physical_id]
    assert result["attempts_submitted"] == 1 and result["attempts_completed"] == 0
    assert len(path.read_text().splitlines()) == 1
