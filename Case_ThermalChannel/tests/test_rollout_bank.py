import numpy as np
from channelthermal.inverse.local_assembly import ThermalLocalRequest
from channelthermal.inverse.response_bank import FIELD_LABEL_MASK
from channelthermal.inverse.rollout_bank_collect import _match_response, _merge_continuation, _plan_probes
from channelthermal.inverse.transport_geometry import TransportGeometry


def test_signed_matched_probe_families_respect_the_command_and_native_geometry():
    geometry = TransportGeometry(ThermalLocalRequest(2, 100.0, ()), {})
    current = np.array([[4.0, 2.0, 1.25], [8.0, 4.0, 1.25]])
    menus = [
        {"base_id": "fit_protected_example", "state": {"members": members.tolist()}, "candidates": []}
        for members in (current, current + [[0.1, 0.0, 0.05], [0.0, 0.1, -0.05]])
    ]
    _plan_probes(menus, geometry, np.random.default_rng(17), matched=True)
    left, right = (menu["candidates"] for menu in menus)
    assert len(left) == len(right) == 32
    assert sum(probe["validation"] for probe in left) == 8
    for root, visited in zip(left, right, strict=True):
        assert root["probe_pair_id"] == visited["probe_pair_id"]
        assert np.isclose(root["accepted_radius"], visited["accepted_radius"], atol=2e-8)
        assert root["sign"] == visited["sign"] in (-1, 1)
        for menu, probe in zip(menus, (root, visited), strict=True):
            members = np.asarray(probe["members"])
            assert not geometry.check(members)[1]
            change = members - np.asarray(menu["state"]["members"])
            if probe["family"] == "position":
                assert np.count_nonzero(change[:, :2]) == 1 and not np.any(change[:, 2])
            elif probe["family"] == "power":
                assert not np.any(change[:, :2]) and np.count_nonzero(change[:, 2]) == 1
            elif probe["family"] == "exchange":
                assert not np.any(change[:, :2]) and np.count_nonzero(change[:, 2]) == 2
                assert abs(change[:, 2].sum()) < 1e-12


def test_response_overlap_intersects_masks_and_excludes_zero_moves():
    fields = np.ones(FIELD_LABEL_MASK.shape).tolist()
    left = np.ones(FIELD_LABEL_MASK.shape, dtype=bool)
    right = np.ones_like(left)
    left[0, 0], right[1, 1] = False, False
    entries = []
    for split, mask in (("root", left), ("visited", right)):
        state = {"fields": fields, "valid": np.ones_like(left).tolist()}
        menu = {"count": 2, "response_group": split, "state": state}
        probe = {
            "fields": fields,
            "valid": mask.tolist(),
            "status": "measured",
            "validation": False,
            "accepted_radius": 0.015,
            "candidate_id": split,
            "family": "position",
            "kind": "probe_half",
            "sign": 1,
        }
        entries.append((menu, probe))
    zero = [(menu, dict(row, accepted_radius=0.0)) for menu, row in entries]
    strata, unmatched = _match_response({"position": entries, "hold": zero})
    assert sum(strata.values()) == 2
    assert [row["reason"] for row in unmatched] == ["zero_realized_move"]
    for _, row in entries:
        assert row["matched"]
        assert np.array_equal(row["response_valid"], FIELD_LABEL_MASK & left & right)


def test_duplicate_continuation_uses_fastest_observed_success():
    original = {"near": {"hit": False, "remaining": None}, "far": {"hit": True, "remaining": 2}}
    evidence = {"near": {"hit": True, "remaining": 3}, "far": {"hit": True, "remaining": 4}}
    _merge_continuation(original, evidence)
    assert original == {"near": {"hit": True, "remaining": 3}, "far": {"hit": True, "remaining": 2}}
