import json
from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse import inventory_verification as verifier
from channelthermal.inverse.inventory_packets import OPERATIONS, request_row
from channelthermal.inverse.inventory_solver import physical_identity
from channelthermal.inverse.multiregion_operations import DY, OUTLET, SECTION, TARGET_MASK


def _fields():
    source = np.zeros(TARGET_MASK.shape)
    source[:, 0] = 1.
    source[:, 4] = 1.
    return source, np.ones_like(source, dtype=bool)


def test_joint_physical_rows_preserve_open_bounds_and_missing_factors():
    source, valid = _fields()
    child = source.copy()
    child[OUTLET[32:], 4] = 2.
    child[OUTLET[:32], 0] = .5
    # Test an exact interval end in the saved FP64 reduction, without an implicit tolerance.
    upper = OPERATIONS["upper_temperature"]
    lower = OPERATIONS["lower_velocity"]
    upper_boundary = float(upper.values(child, valid) - upper.values(source, valid))
    lower_boundary = float(lower.values(child, valid) - lower.values(source, valid))
    rows = [
        request_row("upper_temperature", 1., upper_boundary, 2., low_closed=False),
        request_row("lower_velocity", 1., -.75, lower_boundary),
        request_row("pressure_drop", 1., None, 0., kind="guard"),
    ]
    result = verifier.field_scores(rows, source, valid, child, valid)
    assert not result["pass"]
    assert result["physical_changes"] == pytest.approx({"upper_temperature": 1., "lower_velocity": -.5, "pressure_drop": 0.})
    assert result["physical_margins"]["upper_temperature"]["margin"] == 0.
    assert not result["physical_margins"]["upper_temperature"]["pass"]
    assert result["physical_margins"]["lower_velocity"]["pass"]
    assert result["physical_margins"]["pressure_drop"]["pass"]

    child_invalid = valid.copy()
    child_invalid[SECTION[0], 4] = False
    rows = [request_row("transport", 1., None, 10., kind="guard")]
    result = verifier.field_scores(rows, source, valid, child, child_invalid)
    assert not result["pass"] and result["physical_changes"]["transport"] is None
    assert not result["physical_margins"]["transport"]["child_valid"]
    assert result["transport_covariance"]["lower"]["change"] is None


def test_transport_reports_covariance_change_by_half():
    source, valid = _fields()
    child = source.copy()
    child[SECTION[32:48], 0] = 2.
    child[SECTION[32:48], 4] = 3.
    child[SECTION[48:], 0] = 0.
    child[SECTION[48:], 4] = -1.
    measure = 32 * DY
    rows = [request_row("split", measure, 1.9 * measure, 2.1 * measure)]
    result = verifier.field_scores(rows, source, valid, child, valid)
    assert result["pass"] and result["physical_changes"]["split"] == pytest.approx(2 * measure)
    assert result["transport_covariance"]["lower"]["change"] == 0.
    assert result["transport_covariance"]["upper"]["change"] == 2.
    assert result["transport_covariance"]["upper"]["line_integral_change"] == 2 * measure


def test_sealed_finite_ledger_reuses_all_layouts_including_reordered_patterns(tmp_path, monkeypatch):
    path = tmp_path / "bank" / "finite_panel"
    sites = np.array([[2., 2.], [4., 2.], [6., 2.], [8., 2.], [10., 2.], [4., 4.], [8., 4.]])
    total, re = 7.2, 90.
    start_members = np.column_stack((sites[:6], np.full(6, total / 6.)))
    members = np.column_stack((sites, np.full(7, total / 7.)))
    member_ids = [f"incumbent_{i}" for i in range(6)]
    source = {
        "source_id": "source", "family_id": "source_family", "role": "finite_panel",
        "members": start_members.tolist(), "member_ids": member_ids, "reynolds": re,
        "power_mode": "socket", "power_bounds": [total, total], "allowed_counts": [5, 6, 7],
        "locked_survival": [False] * 6, "locked_axes": [[False] * 3] * 6,
        "socket_sites": sites.tolist(), "source_occupancy": list(range(6)),
    }
    path.mkdir(parents=True)
    verifier.write_rows(path / "sources.jsonl", [source])
    archive = tmp_path / "construction.h5"
    verifier.write_rows(path / "private/edits.jsonl", [
        {
            "source_id": "source", "source_reference": [str(archive), "source_case"],
            "child_reference": [str(archive), "finite_edit"], "members": members.tolist(),
        },
    ])
    before, valid = _fields()
    after = before.copy()
    after[OUTLET[32:], 4] = 2.
    monkeypatch.setattr(
        verifier, "_native", lambda ref: (
            (before, valid, start_members, re, {"archive": str(archive), "case_id": "source_case"})
            if ref[1] == "source_case" else (after, valid, members, re, {"archive": str(archive), "case_id": "finite_edit"})
        ),
    )
    monkeypatch.setattr(verifier, "solve_layouts", lambda *a, **k: pytest.fail("A finite table must reuse verified outcomes"))

    reordered = np.r_[1:6, 0, 6]
    reordered_members = members[reordered]
    draw = {
        "legal": True, "raw_legal": True, "members": reordered_members.tolist(), "kind": "net_increase",
        "physical_id": physical_identity(reordered_members, re), "occupancy": reordered.tolist(),
        "member_ids": np.array([*member_ids, "new_disk"])[reordered].tolist(), "index": 0,
    }
    held = {
        "legal": True, "members": start_members.tolist(), "kind": "hold", "member_ids": member_ids,
        "physical_id": physical_identity(start_members, re), "occupancy": list(range(6)), "index": 2,
    }
    original = {
        "source_id": "source", "family_id": "source_family", "panel": "finite_panel", "packet_id": "upper_temperature",
        "rows": [request_row("upper_temperature", 1., .75, 1.25)], "raw_metadata": {"seed": 36},
        "draws": [draw, {"legal": False, "reason": "collision", "raw_members": [[0, 0, 0]], "index": 1}, held, {**draw, "index": 3}],
    }
    preservation = {
        **original, "packet_id": "pressure_preservation", "draws": [held],
        "rows": [request_row("pressure_drop", 1., 0., 0., kind="guard")],
    }
    unsupported = {
        **preservation, "packet_id": "unknown_operation", "rows": [{"op": "unknown"}],
    }
    proposals, output = tmp_path / "proposals.jsonl", tmp_path / "verified"
    verifier.write_rows(proposals, [original, preservation, unsupported])
    parity = tmp_path / "parity.json"
    parity.write_text(json.dumps({"status": "converged", "step": 9900, "settings": "matching"}))
    table = SimpleNamespace(attrs={"settings": "old"})
    monkeypatch.setattr(verifier, "_open_archive", lambda path: table)
    with pytest.raises(ValueError, match="different solver recipes"):
        verifier.submit(proposals, tmp_path / "bank", output, demo=tmp_path, parity=parity, max_new_attempts=0)
    table.attrs["settings"] = "matching"
    result = verifier.submit(proposals, tmp_path / "bank", output, demo=tmp_path, parity=parity, max_new_attempts=0)
    assert result["simulation"] is None and result["draws"] == 6 and result["passing_draws"] == 3
    joined = [json.loads(line) for line in (output / "scored.jsonl").read_text().splitlines()]
    assert joined[0]["raw_metadata"] == original["raw_metadata"]
    assert [item["verification_status"] for item in joined[0]["draws"]] == ["passed", "rejected_proposal", "held", "passed"]
    assert joined[0]["draws"][0]["solver"]["reordered_members"]
    assert joined[0]["draws"][0]["solver"]["serialized_members"] == members.tolist()
    assert joined[0]["draws"][1]["raw_members"] == [[0, 0, 0]]
    assert joined[1]["draws"][0]["pass"] and not joined[2]["draws"][0]["pass"]
    assert joined[2]["draws"][0]["verification_status"] == "unsupported_packet"
    verifier.write_rows(proposals, [original])
    with pytest.raises(ValueError, match="ledger differs"):
        verifier.submit(proposals, tmp_path / "bank", output, demo=tmp_path, parity=tmp_path, max_new_attempts=0)


def test_overlapping_source_requires_identical_archive_fields_and_controls(monkeypatch):
    source = {"reynolds": 70., "members": [[3., 4., 1.]], "family_id": "shared_root"}
    records = {key: SimpleNamespace(attrs={"reynolds": 70., "root_id": "shared_root"})
               for key in ("original", "recomputed")}
    monkeypatch.setattr(verifier, "_open_archive", lambda path: {"cases": records})
    values = {key: (np.zeros((2, 5)), np.array([-1, 0]), np.array(source["members"])) for key in records}
    monkeypatch.setattr(verifier, "read_physical", lambda ref, archive: values[ref[1]])
    refs = (("earlier", "original"), ("later", "recomputed"))
    assert verifier._same_source(source, *refs)
    values["recomputed"][0][0, 4] = 1.e-9
    assert not verifier._same_source(source, *refs)
    values["recomputed"][0][0, 4] = 0.
    values["recomputed"][1][0] = 0
    assert not verifier._same_source(source, *refs)
    records["recomputed"].attrs["reynolds"] = 90.
    with pytest.raises(ValueError, match="controls"):
        verifier._same_source(source, *refs)
