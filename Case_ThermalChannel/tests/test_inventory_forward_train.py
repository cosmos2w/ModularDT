import json

import h5py
import numpy as np
import pytest

from channelthermal.inverse import multiregion_operations as native
from channelthermal.inverse.inventory_bank import read_rows, write_rows
from channelthermal.inverse.inventory_forward_train import (
    NativeLayout, _record, _source, factual_train_membership, global_controls, native_pair_candidates, read_native_observations,
)
from channelthermal.inverse.inventory_packets import request_row
from channelthermal.inverse.inventory_solver import physical_identity
from channelthermal.inverse.inventory_verification import _native, submit


def configuration(re=90.0, total=None, local_size=32):
    return {"domain": {"nx": 128, "ny": 64}, "flow": {"re": re, "dt": .01},
            "thermal": {"solid_alpha": .01, "max_solve_time": total, "max_steps": total},
            "local_module": {"local_grid_size": local_size}, "runtime": {"converged": True}}


def layout(name, count, power, *, re=90.0, local_size=32, deadline=None):
    members = np.column_stack((np.arange(1, count + 1) * 2., np.full(count, 2.), np.full(count, power / count)))
    return NativeLayout(name, re, members, global_controls(configuration(re, deadline, local_size)))


def test_native_weak_cross_count_pairs_require_mutual_budget_and_common_global_controls():
    first = layout("native_start", 3, 4.2)
    close = layout("native_close", 4, 4.4, local_size=64, deadline=400.)
    excessive = layout("native_excess", 4, 4.8)
    distant_budget = layout("native_distant", 4, 4.5)
    lower = layout("native_lower", 3, 4.0)
    other_re = layout("native_other_Re", 4, 4.4, re=70.)
    same_count = layout("native_same_count", 3, 3.1)
    assert list(native_pair_candidates([first, close])) == [(first, close)]
    assert list(native_pair_candidates([first, excessive])) == []
    assert list(native_pair_candidates([lower, distant_budget])) == []
    assert list(native_pair_candidates([first, other_re])) == []
    assert list(native_pair_candidates([first, same_count])) == [(first, same_count)]


def test_native_weak_records_keep_archive_order_and_inverse_correspondence():
    first = layout("native_start", 3, 4.2)
    target = layout("native_target", 4, 4.4)
    target.members[:] = target.members[[3, 1, 2, 0]]
    sources = {row.case_id: _source(row, False) for row in (first, target)}
    added = _record("native.h5", sources, first, target, [0, 1, 2], [3, 1, 2], origin="weak_layout_pair")
    removed = _record("native.h5", sources, target, first, [3, 1, 2], [0, 1, 2], origin="weak_layout_pair")
    assert added["members"] == target.members.tolist()
    assert added["survivor_map"] == [3, 1, 2]
    assert removed["survivor_map"] == [-1, 1, 2, 0]
    assert added["mechanism"] == "net_increase" and removed["mechanism"] == "net_decrease"
    assert added["source_reference"] == ("native.h5", "native_start")
    assert added["child_reference"] == ("native.h5", "native_target")
    assert added["origin"] == "weak_layout_pair"


def test_factual_membership_excludes_other_historical_roles(tmp_path):
    targets = [f"{i:04d}" for i in range(1, 352)]
    bank = tmp_path / "bank"
    bank.mkdir()
    factual = [{"base_id": key, "partition": "FIT", "population": "fit_factual"} for key in targets]
    other = [{"base_id": "other", "partition": "FIT", "population": "fit_protected"},
             {"base_id": "validation", "partition": "DEV", "population": "fit_factual"}]
    (bank / "base_attempts.jsonl").write_text("\n".join(map(json.dumps, factual + other)))
    (bank / "bank.json").write_text(json.dumps({"fit_diagnostic_ids": targets[:35]}))
    assert factual_train_membership(tmp_path) == (targets, targets[:35])


def test_native_observation_uses_material_mask_and_original_FP64_geometry(tmp_path):
    path = tmp_path / "native.h5"
    with h5py.File(path, "w") as archive:
        case = archive.create_group("cases/0001")
        case.attrs.update(split="train", target_mode="converged_final", converged=True, packed_unconverged=False)
        config = configuration()
        config["layout"] = {"centers": [[3.123456789, 3.]], "heat_powers": [1.123456789], "num_modules": 1}
        case["case_config_json"] = json.dumps(config)
        field = np.ones((64, 128, 5), dtype=np.float32)
        solid = np.zeros((64, 128), dtype=np.uint8)
        solid.ravel()[native.CELLS[0]] = 1
        case["steady_field"], case["module_mask"] = field, solid
        xx, yy = np.meshgrid((np.arange(128) + .5) * native.DY, (np.arange(64) + .5) * native.DY)
        case["x_grid"], case["y_grid"] = xx, yy
        observed, valid, members, re = read_native_observations(archive, "0001")
        assert observed.shape == valid.shape == native.TARGET_MASK.shape
        assert not valid[0].any()
        assert members.tolist() == [[3.123456789, 3., 1.123456789]] and re == 90.
        case.attrs["split"] = "test"
        with pytest.raises(ValueError, match="not qualified"):
            read_native_observations(archive, "0001")


def test_verifier_joins_a_packed_native_train_hold_without_dispatch(tmp_path, monkeypatch):
    packed = tmp_path / "packed_dataset.h5"
    layout_row = layout("0001", 3, 4.2)
    xx, yy = np.meshgrid((np.arange(128) + .5) * native.DY, (np.arange(64) + .5) * native.DY)
    with h5py.File(packed, "w") as archive:
        group = archive.create_group("cases/0001")
        group.attrs.update(split="train", target_mode="converged_final", converged=True, packed_unconverged=False)
        config = configuration()
        config["runtime"].update(converged_step=9900, final_step=9900, final_time=99.)
        config["layout"] = {"centers": layout_row.members[:, :2].tolist(), "heat_powers": layout_row.members[:, 2].tolist(),
                            "num_modules": layout_row.count}
        group["case_config_json"] = json.dumps(config)
        group["steady_field"] = np.ones((64, 128, 5), np.float32)
        group["module_mask"] = np.zeros((64, 128), np.uint8)
        group["x_grid"], group["y_grid"] = xx, yy
    with pytest.raises(ValueError, match="literal four-digit"):
        _native((packed, "train_0001"))

    source = _source(layout_row, True)
    reference = [str(packed), "0001"]
    group = tmp_path / "bank/forward_train"
    write_rows(group / "sources.jsonl", [source])
    write_rows(group / "edits.jsonl", [{"source_id": source["source_id"], "source_reference": reference,
                                      "child_reference": reference, "members": source["members"]}])
    draw = {"legal": True, "kind": "hold", "member_ids": source["member_ids"], "members": source["members"],
            "physical_id": physical_identity(source["members"], source["reynolds"])}
    proposal = {"panel": "forward_train", "source_id": source["source_id"], "family_id": source["family_id"],
                "rows": [request_row("flow", 1., 0., 0., kind="guard")], "draws": [draw]}
    write_rows(tmp_path / "proposals.jsonl", [proposal])
    monkeypatch.setattr("channelthermal.inverse.inventory_verification.solve_layouts",
                        lambda *args, **kwargs: pytest.fail("Native hold must reuse its packed source"))
    result = submit(tmp_path / "proposals.jsonl", tmp_path / "bank", tmp_path / "verification", demo=tmp_path,
                    parity=tmp_path / "unused_parity.json", max_new_attempts=0)
    row = read_rows(tmp_path / "verification/scored.jsonl")[0]["draws"][0]
    assert result["simulation"] is None and result["passing_draws"] == 1
    assert row["physical_hold"] and row["solver"]["source_format"] == "native_forward_train"
    assert row["solver"]["case_id"] == "0001" and row["solver"]["step"] == 9900
