"""The measured budget uses complete independent attempts, and response uses the old proposal."""

from types import SimpleNamespace

import numpy as np
import pytest
from channelthermal.inverse.transport_service import service_profiles, stage_response


def test_time_matching_has_no_free_part_of_an_attempt():
    panels = SimpleNamespace(
        magnitude_pairs=[{"near": "near", "far": "far"}],
        pairs=[],
        primary_ids=("broad",),
        broad_ids=("broad",),
        joint_ids=(),
        small_ids=("broad",),
    )
    records = []
    for key in ("near", "far", "broad"):
        for method, configuration in (("transport", "Current_Policy"), ("matched_direct", "Independent_Proposals")):
            independent = method == "matched_direct"
            draws = (5 if independent else 1) * (4 if key == "broad" else 1)
            for draw in range(draws):
                records.append(
                    {
                        "configuration": configuration,
                        "method": method,
                        "request_id": key,
                        "epoch": 1000,
                        "family": "broad" if key == "broad" else "magnitude",
                        "draw": draw,
                        "success": draw == 3,
                        "terminal_members": [[2, 2, 1], [4, 4, 1.2]],
                        "calls": 1 if independent else 5,
                        "elapsed_seconds": 0.25 if independent else 0.9,
                    }
                )
    records.extend(
        [
            dict(row, operational=True, elapsed_seconds=0.55, calls=2)
            for row in records
            if row["method"] == "transport" and row["draw"] == 0
        ]
    )
    result = service_profiles(panels, records)
    operational = "Current_Policy/transport/operational"
    assert set(result[operational]) == {"small", "magnitude"}
    assert result[operational]["magnitude"]["by_attempt"][0]["reads"] == 4
    direct = result["Independent_Proposals/matched_direct"]
    assert direct["magnitude"]["within_policy_time"][operational]["attempts"] == 4
    assert operational not in direct["alternatives"]["within_policy_time"]
    fixed = result["Independent_Proposals/matched_direct"]["magnitude"]
    assert fixed["by_attempt"][-1]["complete_pairs"] == 1
    matched = fixed["within_policy_time"]["Current_Policy/transport"]
    assert matched["attempts"] == 6 and matched["complete_pairs"] == 0
    assert matched["seconds"] == 1.5


def test_old_field_proposal_at_same_coordinates():
    term = {
        "channel": "temperature",
        "reducer": "difference",
        "supports": [{"name": "q00"}, {"name": "q01"}],
        "lower": 0.5,
        "upper": None,
    }
    states = []
    for stage, values in enumerate(((4.0, 5.0), (5.0, 4.0))):
        states.append(
            {
                "fields": [[0.0, 0.0, 0.0, 0.0, v] for v in values],
                "stage": stage,
                "success": bool(stage),
                "terms": [
                    {
                        "value": values[0] - values[1],
                        "scale": 3.0,
                        "met": bool(stage),
                        "correction": 1.5 if not stage else 0.0,
                    }
                ],
                "measurable": True,
            }
        )
    row = {
        "request_id": "contrast",
        "request": {"terms": [term], "query_support": {"representative_area": 1.0}},
        "success": True,
        "trajectory": {"states": states, "actions": [{"correction": 0.01}]},
    }
    (result,) = stage_response([row], [1.0] * 5)
    assert result["before"] == pytest.approx(0.75 * np.sqrt(2))
    assert result["after"] == pytest.approx(0.25 * np.sqrt(2))
    assert result["terms"][0]["ratio"] == pytest.approx(4 / 3)
    assert result["terms"][0]["proposed_violation"] == 0


def test_two_successes_can_be_distinct_even_when_neither_is_far_from_the_first():
    from channelthermal.inverse.transport_service import _distinct

    rows = [
        {"draw": draw, "terminal_members": [[2, 2, power], [4, 4, power]], "success": True}
        for draw, power in enumerate([1.2, 1.14, 1.26])
    ]
    assert _distinct(rows) == (1, True)
