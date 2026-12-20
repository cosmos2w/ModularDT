"""Assessment inputs keep autonomous samples separate from privileged diagnostics."""

import numpy as np

from channelthermal.inverse.inventory_assessment import ROUTED, _assays, _seeds
from channelthermal.inverse.inventory_encoding import SLOTS
from channelthermal.inverse.inventory_service import _random_inputs


def test_matched_opposite_noise_and_distinct_experiment_seeds():
    positive = _seeds("familiar_probe", 4, "opposed_positive", 0)
    negative = _seeds("familiar_probe", 4, "opposed_negative", 0)
    assert positive == negative
    assert positive != _seeds("fresh_continuous", 4, "opposed_positive", 0)
    assert positive != _seeds("familiar_probe", 4, "shared_multi_answer", 0)
    assert positive != _seeds("familiar_probe", 4, "opposed_positive", 1)
    _, normal = _random_inputs(positive, 8, "cpu", False)
    _, privileged = _random_inputs(positive, 9, "cpu", True)
    assert normal.equal(privileged[:8])
    assert not privileged[-1].any()
    assert normal.unique(dim=0).size(0) == 8


def test_conditional_record_is_separate_and_does_not_copy_continuous_values():
    class Snapshot:
        source = dict(members=[[1., 1., 1.], [3., 3., 1.]], member_ids=["first", "second"])

    packet = dict(stratum="shared_multi_answer", packet_id="known")
    diagnostic = {"known": dict(survivor_ids=["first"], active_axes=[[True, False, True], [False] * 3],
                                birth_count=1, final_count=2)}
    cases = dict(_assays("assessment", ROUTED, 0, "fresh_continuous", 1, Snapshot(), packet, diagnostic))
    assert cases["autonomous"] == {"trace": True}
    assert all("supplied" not in opts for key, opts in cases.items() if key != "fixed_record")
    assert cases["keep_inventory"] == {"keep_inventory": True, "trace": True}
    selected = cases["fixed_record"]
    assert selected["count"] == 9 and selected["zero_last"]
    supplied = selected["supplied"]
    assert set(supplied) == {"final", "active"}
    assert list(np.flatnonzero(supplied["final"])) == [0, SLOTS - 1]
    assert np.array_equal(supplied["active"][:2], diagnostic["known"]["active_axes"])
    assert supplied["active"][-1].all()
    assert len(cases) == 6
    control = list(_assays("assessment", "Geometry_Field_Flow", 0, "fresh_continuous", 1, Snapshot(), packet, diagnostic))
    assert control == [("autonomous", {"trace": True})]


def test_historical_evaluation_preserves_an_eight_draw_group_without_privilege():
    packet = dict(stratum="opposed_positive", packet_id="historical")
    cases = list(_assays("historical_panel", ROUTED, 0, "monitor", 2, None, packet, {}))
    assert cases == [("autonomous", {})]
    assert _seeds("monitor", 0, "opposed_positive", 0) != _seeds("fit_diagnostic", 0, "opposed_positive", 0)
