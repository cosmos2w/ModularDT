from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from channelthermal.inverse.redesign_bank import _load_physical, proposal_site_mask
from channelthermal.inverse.redesign_bank_arrays import take_npz_rows
from channelthermal.inverse.redesign_bank_plan import DevelopmentPlanner, input_key, stratified_sample
from channelthermal.inverse.transport_geometry import MEMBER_RANGE


def test_proposal_sites_use_geometry_and_break_ties_by_public_id():
    positions = np.array([[0., 0.], [2., 0.], [4., 0.], [6., 0.], [8., 0.], [10., 0.], [12., 0.],
                          [0., 6.], [12., 6.], [6., 6.], [6., 3.]])
    required = [3]
    assert np.flatnonzero(proposal_site_mask(required, positions, "required")).tolist() == required
    plus_eight = proposal_site_mask(required, positions)
    assert plus_eight.sum() == 9
    assert plus_eight[[3, 7, 8]].all()
    assert proposal_site_mask(required, positions, "all").all()
    with pytest.raises(ValueError):
        proposal_site_mask([99], positions)


def test_selected_original_array_rows_keep_order_and_precision(tmp_path):
    table = np.arange(30, dtype=np.float64).reshape(10, 3) / 7
    path = tmp_path / "original.npz"
    np.savez_compressed(path, values=table, flags=table > 0)
    wanted = [8, 0, 4, 5, 4, 1]
    rows = take_npz_rows(path, ("values", "flags"), wanted)
    np.testing.assert_array_equal(rows["values"], table[wanted])
    np.testing.assert_array_equal(rows["flags"], table[wanted] > 0)
    with pytest.raises(ValueError, match="out of range"):
        take_npz_rows(path, ("values",), [10])


def test_development_actions_hold_feasibility_and_exact_rectangles():
    positions = np.column_stack((np.full(32, 0.5), np.linspace(0.5, 5.5, 32)))
    source = np.array([[2.5, 2.0, 1.1], [4.5, 3.8, 1.4], [7.0, 2.1, 1.1], [9.4, 3.7, 1.3]])
    root = {"base_id": "protected_source", "population": "fit_protected", "count": len(source), "reynolds": 100.,
            "members": source.tolist(), "member_ids": ["left", "center_left", "center_right", "right"],
            "free": np.ones_like(source, dtype=bool).tolist(), "required_queries": ["q15", "q23"],
            "geometry_group": None, "source_row": None, "seed": 42, "geometry": {}}
    planner = DevelopmentPlanner(SimpleNamespace(positions=positions), set(), max_edited=40, max_physical=30)
    planner.begin(root, "learning")
    direction = np.zeros_like(source)
    direction[0, 0] = 1.
    planner.root_menu(successors=True, directions=[direction])
    assert planner.charge["edited"] <= 40
    assert planner.mixed[root["base_id"]]
    assert len(planner.successors) <= 4
    assert all(len(actions) <= 2 for actions in planner.successors.values())
    assert all(case["root_id"] == root["base_id"] and case["role"] == "learning" for case in planner.cases.values())
    for action in planner.actions.values():
        if action["child_id"] is None:
            assert action["attempts"]
            continue
        base = np.asarray(planner.states[action["base_id"]]["members"])
        child = np.asarray(planner.states[action["child_id"]]["members"])
        np.testing.assert_array_equal(action["motion"], (child - base) / MEMBER_RANGE)
        assert not planner.geometry.check(child)[1]
    for pair in planner.mixed[root["base_id"]]:
        first, second, joint = [np.asarray(planner.actions[key]["motion"]) for key in pair]
        np.testing.assert_allclose(first + second, joint, atol=1e-12, rtol=0)
    assert input_key(100., source, unordered=True) == input_key(100., source[::-1], unordered=True)
    assert input_key(100., source) != input_key(100., source[::-1])
    assert input_key(99., source) != input_key(100., source)


def test_roles_and_calibration_references_remain_isolated(tmp_path):
    roots = [{"base_id": f"protected_{i:03}", "count": 2 + i % 10, "reynolds": float(20 + i % 17 * 10),
              "required_rows": ((13, 4), (21, 4))} for i in range(369)]
    calibration = stratified_sample(roots, 74, "calibration")
    assert len(set(calibration)) == 74
    assert set(calibration) == set(stratified_sample(roots[::-1], 74, "calibration"))
    learning_root = next(item["base_id"] for item in roots if item["base_id"] not in calibration)
    records = [{"id": "physical_learning", "role": "learning", "root_id": learning_root, "re": 100.,
                "members": [[4., 2., 1.2], [7., 2., 1.2]]},
               {"id": "physical_calibration", "role": "calibration", "root_id": calibration[0], "re": 120.,
                "members": [[4., 3., 1.2], [7., 3., 1.2]]}]
    locations = np.zeros((32, 2))
    plan = {"terminal_ids": ["protected_terminal"], "cases": records, "positions": locations,
            "cell_indices": np.arange(32)}
    cache = tmp_path / "physical.h5"
    with h5py.File(cache, "w") as handle:
        handle.create_dataset("positions", data=locations)
        handle.create_dataset("query_cell_indices", data=plan["cell_indices"])
        for item in records:
            case = handle.create_group(f"cases/{item['id']}")
            case.attrs["reynolds"] = item["re"]
            case["members"] = item["members"]
            case["query_fields"] = np.ones((32, 5), np.float32)
            case["query_fluid"] = np.arange(32) != 6
    training, counts = _load_physical(cache, plan, False)
    assert set(training) == {"physical_learning"}
    assert counts == {"learning_measured": 1, "calibration_not_opened": 1}
    solver = training["physical_learning"]
    assert not solver.valid[6].any()
    assert not solver.valid[[12, 20], 0].any()
    assert not solver.valid[[14, 22], 4].any()
    both, _ = _load_physical(cache, plan, True)
    assert set(both) == {item["id"] for item in records}
