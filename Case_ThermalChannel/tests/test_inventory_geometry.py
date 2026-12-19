import json

import numpy as np
import pytest

from channelthermal.inverse.inventory_geometry import (
    MAX_REPAIR,
    RANGE,
    project_power,
    realize,
    separation,
    static_failures,
)


SOURCE = np.array([[2., 2., 1.08], [4., 2., 1.12], [6., 2., 1.23], [8., 2., 1.25], [10., 2., 1.35], [4., 4., 1.17]])
IDS = tuple(f"incumbent_{index}" for index in range(len(SOURCE)))
TOTAL = 7.2


def execute(proposal, active, *, keep=None, locked=None, must_keep=None, required_xy=(), birth_id=None):
    keep = np.ones(len(IDS), bool) if keep is None else keep
    locked = np.zeros_like(SOURCE, bool) if locked is None else locked
    must_keep = np.zeros(len(IDS), bool) if must_keep is None else must_keep
    return realize(
        SOURCE, IDS, keep, active, proposal, fixed_total=TOTAL, required_xy=required_xy,
        locked=locked, must_keep=must_keep, allowed_counts=(5, 6, 7), birth_id=birth_id,
    )


def test_bounded_exact_power_and_single_funding_survivor():
    powers = project_power([.25, 3., 1.2], 3.62)
    np.testing.assert_allclose(powers, [.5, 2., 1.12], rtol=0., atol=1e-14)
    assert abs(powers.sum() - 3.62) < 1e-14
    assert project_power([1.], 1.6)[0] == 1.6
    with pytest.raises(ValueError, match="capacity"):
        project_power([1.], 2.1)


def test_birth_and_deletion_use_real_members_and_copy_inactive_axes():
    birth = np.vstack((SOURCE, [8., 4., 1.]))
    active = np.zeros_like(birth, bool)
    active[-1] = True
    active[:4, 2] = True
    birth[:4, 2] = project_power(birth[:4, 2], TOTAL - birth[4:, 2].sum())
    birth[:4, 0] += 0.25
    born = execute(birth, active, birth_id="new_disk")
    assert born["legal"] and born["raw_legal"] and born["member_ids"] == (*IDS, "new_disk")
    np.testing.assert_array_equal(born["members"][:6, :2], SOURCE[:, :2])
    wire = np.asarray(json.loads(json.dumps(born["members"].tolist())))
    assert static_failures(wire, fixed_total=TOTAL) == ()
    keep = np.ones(len(SOURCE), bool)
    keep[3] = False
    dropped = SOURCE.copy()
    dropped[keep, 2] = project_power(dropped[keep, 2], TOTAL)
    deleted = execute(dropped, np.ones_like(SOURCE, bool), keep=keep)
    assert deleted["legal"] and IDS[3] not in deleted["member_ids"]
    denied = execute(dropped, np.ones_like(SOURCE, bool), keep=keep, must_keep=~keep)
    assert denied["reason"] == "locked_deletion" and denied["members"] is None


def test_bounded_repair_keeps_inactive_positions_and_reports_large_collision():
    proposal = SOURCE.copy()
    active = np.zeros_like(SOURCE, bool)
    active[0, 0] = True
    proposal[0, 0] = 2.95
    correction = execute(proposal, active)
    assert correction["legal"] and not correction["raw_legal"]
    assert correction["iterations"] <= 60 and 0. < correction["correction"] < MAX_REPAIR
    assert correction["raw_failures"] == ("disk_clearance",)
    np.testing.assert_array_equal(correction["members"][~active], SOURCE[~active])
    assert static_failures(correction["members"], fixed_total=TOTAL) == ()
    proposal[0, 0] = 3.6
    rejected = execute(proposal, active)
    assert not rejected["legal"] and rejected["raw_members"][0, 0] == 3.6


def test_required_support_survives_repair_and_cannot_be_dropped():
    active = np.zeros_like(SOURCE, bool)
    proposal = SOURCE.copy()
    active[0, 1] = True
    proposal[0, 1] = 2.3
    required = [[2., 2.72]]
    record = execute(proposal, active, required_xy=required)
    assert record["legal"] and record["raw_failures"] == ("required_fluid",)
    assert 2.72 - record["members"][0, 1] >= .45001
    rejected = execute(proposal, active, required_xy=[[2., 2.3]])
    assert not rejected["legal"]
    locked = execute(proposal, active, locked=active)
    assert locked["reason"] == "locked_activity"


def test_distance_is_unordered_and_reports_count_and_property_contributions():
    extended = np.vstack((SOURCE, [8., 4., 1.]))
    measurement = separation(SOURCE, extended, left_ids=IDS, right_ids=(*IDS, "new_disk"))
    assert measurement["distance"] == pytest.approx(.25 / np.sqrt(14))
    assert measurement["unmatched_sq"] == pytest.approx(.25**2 / 14)
    assert measurement["births"] == 1 and measurement["deaths"] == 0
    assert measurement["position_sq"] == measurement["power_sq"] == 0.
    assert separation(SOURCE, SOURCE[::-1])["duplicate"]
    transfer = SOURCE.copy()
    transfer[:2, 2] += [.17, -.17]
    motion = separation(SOURCE, transfer)
    assert motion["distance"] > 0 and motion["spatial"] == motion["r7_position"] == 0.
    assert motion["power_sq"] + motion["position_sq"] + motion["unmatched_sq"] == pytest.approx(motion["distance"]**2)
    assert motion["distance"] == pytest.approx(np.sqrt(2 * (.17 / RANGE[-1])**2 / len(SOURCE)))
