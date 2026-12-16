"""Check paired summaries and diversity against saved-format assessment fixtures."""

import gzip
import json

import numpy as np
import pytest
from channelthermal.inverse.transport_metrics import (
    _cluster_intervals,
    compare_assessment,
    load_assessment_records,
    summarize_assessment,
)
from channelthermal.inverse.transport_panels import prepare_panels
from test_transport_data import data as data  # noqa: PLC0414 - shared pytest fixture


@pytest.fixture(scope="module")
def panels(data):
    return prepare_panels(data)


def _measurement(request, values):
    terms = []
    for term, value in zip(request.terms, values, strict=True):
        lower = np.inf if term.lower is None or value is None else value - term.lower
        upper = np.inf if term.upper is None or value is None else term.upper - value
        margin = min(lower, upper)
        passed = (
            value is not None
            and margin >= 0
            and not (lower == 0 and not term.lower_closed or upper == 0 and not term.upper_closed)
        )
        terms.append(
            {"value": value, "met": passed, "normalized_violation": None if value is None else max(-margin, 0.0)}
        )
    measurable = all(value is not None for value in values)
    return {
        "terms": terms,
        "success": all(term["met"] for term in terms),
        "measurable": measurable,
        "worst_normalized_miss": max(term["normalized_violation"] for term in terms) if measurable else None,
    }


def _interior(term):
    if term.lower is None:
        return term.upper - 1.0
    if term.upper is None:
        return term.lower + 1.0
    return (term.lower + term.upper) / 2.0


def _row(item, family, method, model, values=None, *, epoch=1000, draw=0, members=None):
    measurement = _measurement(
        item.request, values if values is not None else [_interior(term) for term in item.request.terms]
    )
    return {
        "epoch": epoch,
        "family": family,
        "method": method,
        "configuration": model,
        "draw": draw,
        "request_id": item.request_id,
        "request": item.request.to_record(),
        "seed_entropy": item.seed_for(draw),
        "measurement": measurement,
        "success": measurement["success"],
        "calls": 1,
        "elapsed_seconds": 0.01,
        "terminal_members": members,
    }


def test_terminal_and_visited_magnitude_results_keep_failed_and_missing_pairs(panels):
    pair = panels.magnitude_pairs[0]
    near, far = (panels.requests[pair[side]] for side in ("near", "far"))
    rows = [
        _row(near, "magnitude", "transport", "Refreshed_Field_Transport"),
        _row(far, "magnitude", "transport", "Refreshed_Field_Transport", [_interior(near.request.terms[0])]),
        _row(near, "magnitude", "historical_direct", "Residual_Field_Assembly"),
        _row(far, "magnitude", "historical_direct", "Residual_Field_Assembly", [None]),
    ]
    rows[1]["trajectory"] = {
        "start": {"members": None},
        "states": [
            {**_measurement(far.request, [_interior(far.request.terms[0])]), "stage": 0, "members": [[2, 2, 1.2]]},
            {**rows[1]["measurement"], "stage": 4, "members": [[2.1, 2, 1.2]]},
        ],
    }
    rows[1]["first_observable_passing_stage"] = 0
    summary = summarize_assessment(panels, rows, 1000)
    candidate = "Refreshed_Field_Transport/transport"
    baseline = "Residual_Field_Assembly/historical_direct"
    found = summary["methods"][candidate]["budgets"]
    terminal = found["terminal_first"]["magnitude"]["pairs"]
    earlier = found["visited_first"]["magnitude"]["pairs"]
    assert terminal["scheduled_pairs"] == 66 and terminal["complete_pairs"] == 1
    assert terminal["both_passed"] == 0 and earlier["both_passed"] == 1
    assert terminal["details"][0]["far"]["inside_other_interval"]
    assert terminal["details"][0]["signed_shift"] == pytest.approx(0.0)
    assert found["terminal_first"]["magnitude"]["passes_lost"] == 1
    comparison = compare_assessment(
        summary, candidate, baseline, budget="visited_first", reference_budget="terminal_first"
    )
    assert comparison["scheduled_units"] == 66 and comparison["units_missing_a_complete_record"] == 65
    assert comparison["gains"] == 1 and comparison["losses"] == 0
    assert comparison["cluster_bootstrap"]["replicates"] == 2000
    assert comparison["cluster_bootstrap"]["request_weighted_rate_difference"] == 1
    assert comparison["cluster_bootstrap"]["geometry_weighted_95_percentile_interval"] == [1, 1]


def test_ensemble_distinctness_uses_complete_records_and_draw_order(panels, data):
    public = panels.validation[0]
    state = data.dev_by_id[panels.metadata[public.request_id]["source_id"]]
    physical = state.members.copy()
    near = physical.copy()
    near[0, 2] += 0.01
    changed = physical.copy()
    changed[0, 2] += 0.12 * np.sqrt(len(physical))
    rows = [
        _row(public, "broad", "transport", "Refreshed_Member_Transport", draw=draw, members=members.tolist())
        for draw, members in enumerate((physical, physical[::-1], near, changed))
    ]
    result = summarize_assessment(panels, rows, 1000, data=data)
    ensemble = result["methods"]["Refreshed_Member_Transport/transport"]["ensembles"]["four_draws"]
    assert ensemble["scheduled_attempts"] == 156 and ensemble["recorded_attempts"] == 4
    assert ensemble["any_success"] == 1 and ensemble["successful_attempts"] == 4
    assert ensemble["details"][0]["distinct_draws"] == {"exact": [0, 2, 3], "1pct": [0, 3], "5pct": [0, 3]}
    assert ensemble["details"][0]["pair_distances"][0]["state_exact"]
    assert ensemble["fit_and_source_proximity"]["computed"] == 4


def test_joint_breakage_and_independent_five_draw_selection(panels):
    key = panels.joint_ids[0]
    joint = panels.requests[key]
    single_u, single_t = panels.joint_counterparts(key)
    joint_values = [_interior(term) if term.channel == "u" else None for term in joint.request.terms]
    compound_rows = [_row(joint, "joint", "transport", "Refreshed_Member_Transport", joint_values)]
    for item in (single_u, single_t):
        compound_rows.append(
            dict(_row(item, "joint_single", "transport", "Refreshed_Member_Transport"), related_request_id=key)
        )
    public = panels.validation[0]
    direct_rows = [
        _row(public, "broad", "matched_direct", "Residual_Field_Assembly", None if draw == 1 else [None], draw=draw)
        for draw in range(5)
    ]
    report = summarize_assessment(panels, [*compound_rows, *direct_rows], 1000)
    member = report["methods"]["Refreshed_Member_Transport/transport"]
    assert member["joint_counterparts"]["channels"]["temperature"]["broken"] == 1
    assert member["joint_counterparts"]["channels"]["u"]["broken"] == 0
    direct = report["methods"]["Residual_Field_Assembly/matched_direct"]["budgets"]
    assert direct["terminal_first"]["primary"]["hits"] == 0
    assert direct["five_read_allowance"]["primary"]["hits"] == 1
    affected = next(
        row for row in direct["five_read_allowance"]["primary"]["details"] if row["unit_id"] == public.request_id
    )
    assert affected["selected_draw"] == 1 and affected["native_calls"] == 5


def test_early_review_and_loading_duplicate_records(panels, tmp_path):
    outcome = _row(panels.validation[0], "broad", "transport", "Initial_Field_Transport", epoch=100)
    compressed = tmp_path / "rows.jsonl.gz"
    with gzip.open(compressed, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(outcome) + "\n")
    report = summarize_assessment(panels, load_assessment_records(compressed), 100)
    result = report["methods"]["Initial_Field_Transport/transport"]["budgets"]["terminal_first"]
    assert result["primary"]["scheduled_requests"] == 39
    assert result["primary"]["hits"] == 1 and "magnitude" not in result
    with pytest.raises(ValueError, match="Duplicate assessment result"):
        summarize_assessment(panels, [outcome, outcome], 100)


def test_operational_summary_uses_only_scheduled_directions(panels):
    rows = [
        dict(_row(panels.requests[key], "broad", "transport", "Initial_Field_Transport"), operational=True)
        for key in panels.small_ids
    ]
    method = summarize_assessment(panels, rows, 1000)["methods"]["Initial_Field_Transport/transport/operational"]
    budget = method["budgets"]["terminal_first"]
    assert set(budget) == {"broad", "primary", "magnitude"}
    assert budget["primary"]["scheduled_requests"] == budget["primary"]["hits"] == 39
    assert budget["magnitude"]["scheduled_requests"] == 132
    assert "ensembles" not in method


def test_equal_geometry_means_keep_linked_owners_together_in_bootstrap():
    rows = [
        {"cluster": "0138", "held_groups": ("0138", "0140"), "candidate_passed": True, "reference_passed": False},
        {"cluster": "0138", "held_groups": ("0138",), "candidate_passed": False, "reference_passed": True},
        {"cluster": "0048", "held_groups": ("0048",), "candidate_passed": False, "reference_passed": False},
    ]
    result = _cluster_intervals(rows)
    assert result["clusters"] == 2 and result["weighting_units"] == 3
    assert result["request_weighted_rate_difference"] == 0
    assert result["geometry_weighted_rate_difference"] == pytest.approx(1 / 3)
    assert result["geometry_weighted_95_percentile_interval"] == pytest.approx([0, 0.5])
