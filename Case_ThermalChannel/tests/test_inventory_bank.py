import numpy as np
import pytest

from channelthermal.inverse import multiregion_operations as native
from channelthermal.inverse.inventory_bank import edit_record, physical_key, source_record
from channelthermal.inverse.inventory_groups import SourceAnswers
from channelthermal.inverse.inventory_packets import (
    OPERATIONS, OPERATION_INDEX, check_packet, compatible, evaluate, request_row, reverse_row,
)


def test_inventory_products_require_both_valid_factors_and_exact_independent_state_values():
    source = np.ones((len(native.CELLS), 5))
    child = source.copy()
    child[native.SECTION[32:], 0] = 1.6
    child[native.SECTION[32:], 4] = 0.6
    valid = np.ones_like(source, dtype=bool)
    change = evaluate(child, valid) - evaluate(source, valid)
    expected = 32 * native.DY * (1.6 * 0.6 - 1)
    assert change[OPERATION_INDEX["transport"]] == pytest.approx(expected)
    assert change[OPERATION_INDEX["split"]] == pytest.approx(expected)
    valid[native.SECTION[32], 4] = False
    assert np.isnan(evaluate(child, valid)[OPERATION_INDEX["split"]])
    assert OPERATIONS["split"].signed_weights()[native.SECTION[32]] == native.DY
    assert OPERATIONS["split"].signed_weights()[native.SECTION[0]] == -native.DY
    assert not any(np.any(operation.required & ~native.TARGET_MASK) for operation in OPERATIONS.values())


def test_inventory_refuses_algebraically_equivalent_held_compositions_and_reverses_boundaries():
    pressure = request_row("pressure_drop", 1.0, None, 0.2, kind="guard")
    top = request_row("upper_transport", 0.5, 0.25, 0.75)
    bottom = request_row("lower_transport", 0.5, -0.75, -0.25)
    with pytest.raises(ValueError, match="rank-two transport"):
        check_packet([pressure, top, bottom], fitting=True)
    check_packet([pressure, top], fitting=True)
    check_packet([pressure, top, bottom], fitting=False)
    right = request_row("split", 0.5, 0.25, None, low_closed=False)
    left = reverse_row(right)
    assert left["low"] is None and left["high"] == -0.25 and left["high_closed"] is False
    change = np.zeros((3, len(OPERATIONS)))
    change[:, OPERATION_INDEX["split"]] = [-0.25, -0.26, np.nan]
    assert compatible([left], change).tolist() == [False, True, False]


def _source():
    members = [[2.0 * i, 2.0, 1.44] for i in range(1, 6)]
    state = {"root_id": "example_root", "state_id": "example_start", "reynolds": 90., "role": "fit_continuous",
             "depth": 0, "members": members, "member_ids": list(range(5)), "free": [[True] * 3 for _ in members]}
    return source_record(state, state["state_id"], set(), "fixed", permissions={
        "allowed_counts": [5, 6, 7], "survival_lock": [True, False, False, False, False],
        "immutable_axes": [[True, False, True], *([[False] * 3] * 4)],
    })


def test_birth_siblings_share_discrete_record_without_sharing_birth_member_id():
    source = _source()
    edits = []
    for i, x in enumerate((2., 9.)):
        child = {"root_id": source["family_id"], "state_id": f"measured_birth_{i}", "reynolds": 90.,
                 "member_ids": [*source["member_ids"], f"installed_disk_{i}"],
                 "members": [[2., 2., 1.44], *[[2. * j, 2., 1.14] for j in range(2, 6)], [x, 4., 1.2]]}
        edits.append(edit_record(source, child, child["state_id"], "observed", ("archive", "base"), ("archive", str(i))))
    assert physical_key(90., edits[0]["members"]) != physical_key(90., edits[1]["members"])
    changes = np.zeros((2, len(OPERATIONS)))
    changes[:, OPERATION_INDEX["split"]] = [1.0, 1.1]
    rows = [request_row("split", 1.0, 0.5, 1.5), request_row("flow", 1.0, -0.25, 0.25, kind="guard")]
    table = SourceAnswers(source, [0, 1], edits, changes)
    answers = table.check(rows)
    evidence = table.opportunity(answers)
    assert answers == [0, 1]
    assert evidence["separated"] and evidence["same_record"] and not evidence["different_class"]
    assert evidence["fixed_record"]["birth_count"] == 1
    assert evidence["fixed_record"]["survivor_ids"] == source["member_ids"]
    assert "birth_ids" not in evidence["fixed_record"]
    child["members"][0][0] += 0.1
    with pytest.raises(ValueError, match="locked_axis"):
        edit_record(source, child, "bad", "observed", None, None)
