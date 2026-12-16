import json
from math import inf

import pytest

from channelthermal.inverse.constrained_metrics import sign_summary, summarize_comparisons


BALANCED = "Balanced_Field_Assembly"
RESIDUAL = "Residual_Field_Assembly"
LEGAL = "Legal_Start"


def _meta(stencil=0, *, family="contrast", primary=False, small=False, geometry=(), fit=(), level=None):
    return {
        "family": family,
        "primary": primary,
        "small_panel": small,
        "stencil": stencil,
        "count": 2,
        "re": 90,
        "held_groups": list(geometry),
        "fit_answers": list(fit),
        "answer_groups": list(fit),
        "compatible_groups": ["fit_geometry_1", "fit_geometry_2"],
        "closest_violation": 0.0 if fit else 0.75,
        "missing_or_unscaled": 1,
        "level": level,
    }


def _score(value, *, lower=None, upper=None, seed=101, members=None, open_lower=False, unscaled=False):
    valid = value is not None
    lower_margin = value - lower if valid and lower is not None else inf
    upper_margin = upper - value if valid and upper is not None else inf
    margin = min(lower_margin, upper_margin) if valid else None
    boundary_failure = valid and open_lower and lower == value
    violation = max(0.0, -margin) if valid else None
    return {
        "request": {
            "terms": [
                {
                    "channel": "temperature",
                    "lower": lower,
                    "upper": upper,
                    "lower_closed": not open_lower,
                    "upper_closed": True,
                    "supports": [{"name": "q13"}, {"name": "q21"}],
                }
            ],
            "query_support": {"channel_units": {"temperature": "dataset temperature"}},
        },
        "seed_entropy": [seed],
        "base_members_encoded": [[0.0] * 3] * 2,
        "base_fields_encoded": [[2.0]],
        "valid_geometry": valid,
        "measurable": valid,
        "success": valid and margin >= 0 and not boundary_failure,
        "first_failure": (
            None
            if margin is not None and margin >= 0 and not boundary_failure
            else "native_requirement"
            if valid
            else "structure"
        ),
        "terms": [
            {
                "value": value,
                "margin": margin,
                "native_violation": violation,
                "normalized_violation": None if unscaled else violation,
                "zero_iqr": unscaled,
                "open_boundary_failure": boundary_failure,
            }
        ],
        "members": members if members is not None else [[2.0, 1.5, 1.1], [3.5, 4.1, 1.1]],
        "work": {"forwards": 1} if valid else {},
    }


@pytest.fixture
def comparison():
    panel = {
        "requests": {
            "first_low": _meta(primary=True, small=True, geometry=("held_geometry_1",)),
            "first_high": _meta(fit=("fit_geometry_1",)),
            "second_low": _meta(stencil=2, primary=True, geometry=("held_geometry_2",)),
            "second_high": _meta(stencil=2, primary=True, geometry=("held_geometry_2", "held_geometry_3")),
            "original_near": _meta(family="magnitude", fit=("fit_geometry_2",), level=-1),
            "original_far": _meta(family="magnitude", level=-2),
            "reserved_near": _meta(stencil=7, family="reserved", fit=("fit_geometry_1",), level=1),
            "reserved_far": _meta(stencil=7, family="reserved", level=2),
            "nested_loose": _meta(family="nested", fit=("fit_geometry_2",), level=20),
            "nested_strict": _meta(family="nested", level=100),
        },
        "pairs": [
            {"stencil": 0, "low": "first_low", "high": "first_high"},
            {"stencil": 2, "low": "second_low", "high": "second_high"},
        ],
        "magnitudes": [
            {"stencil": 0, "family": "magnitude", "sign": -1, "near": "original_near", "far": "original_far"},
            {"stencil": 7, "family": "reserved", "sign": 1, "near": "reserved_near", "far": "reserved_far"},
        ],
        "curves": [{"stencil": 0, "sign": -1, "keys": ["nested_loose", "nested_strict"]}],
    }
    records = {}

    def add(id, **data):
        records[(RESIDUAL, "protected", id, 0)] = _score(**data)

    add("first_low", value=-0.5, upper=-1.0)
    add("first_high", value=2.5, lower=1.0)
    add("second_low", value=None, upper=-1.0, seed=102)
    add("second_high", value=1.0, lower=1.0, open_lower=True, unscaled=True, seed=102)
    add("original_near", value=-1.5, lower=-2.0, upper=-1.0, seed=103)
    add("original_far", value=-3.5, lower=-4.0, upper=-3.0, seed=103)
    add("reserved_near", value=1.5, lower=1.0, upper=2.0, seed=104)
    add("reserved_far", value=1.5, lower=3.0, upper=4.0, seed=104)
    add("nested_loose", value=-2.5, upper=-0.5, seed=105)
    add("nested_strict", value=-2.5, upper=-2.5, seed=105)

    # An exact duplicate after matching columns and a distinct success separated
    # by between 1% and 5% of the full position ranges.
    left = [[2.0, 1.5, 1.1], [3.5, 4.1, 1.1]]
    moved = [[2.6, 1.5, 1.1], [3.5, 4.1, 1.1]]
    for index, members in enumerate((left, left[::-1], moved), 1):
        row = _score(-2.0, upper=-1.0, seed=101 + index, members=members)
        row["fit_proximity"] = {
            "nearest_joint": {"case_id": "fit_state", "position_rms": 0.02, "attribute_rms": 0.01},
            "exact_state_case_ids": ["fit_state"] if index == 1 else [],
            "exact_layout_case_ids": ["fit_state"] if index < 3 else [],
        }
        records[(RESIDUAL, "protected", "first_low", index)] = row

    for key, value, sides, seed in (
        ("first_low", -2.0, {"upper": -1.0}, 101),
        ("first_high", -2.0, {"lower": 1.0}, 101),
        ("second_low", 2.0, {"upper": -1.0}, 102),
        ("second_high", 2.0, {"lower": 1.0}, 102),
    ):
        records[(LEGAL, "legal_start", key, 0)] = _score(value, seed=seed, **sides)
        records[(LEGAL, "legal_start", key, 1)] = _score(-value, seed=seed + 1, **sides)
        records[("Frozen_Assembly", "protected", key, 0)] = _score(-value, seed=seed, **sides)
        records[(BALANCED, "protected", key, 0)] = _score(value, seed=seed, **sides)

    unavailable = {"status": "source_unavailable", "first_failure": "source_unavailable"}
    records[(RESIDUAL, "field_revision", "first_low", 0)] = unavailable
    records[(RESIDUAL, "member_revision", "first_low", 0)] = unavailable
    records[(RESIDUAL, "field_revision", "first_high", 0)] = _score(0.75, lower=1.0)
    records[(RESIDUAL, "member_revision", "first_high", 0)] = _score(1.1, lower=1.0)
    records[(RESIDUAL, "field_revision", "second_low", 0)] = _score(-2.0, upper=-1.0, seed=102)
    records[(RESIDUAL, "member_revision", "second_low", 0)] = _score(-0.5, upper=-1.0, seed=102)
    records[(RESIDUAL, "field_revision", "second_high", 0)] = _score(2.0, lower=1.0, seed=102)
    records[(RESIDUAL, "member_revision", "second_high", 0)] = _score(2.0, lower=1.0, seed=102)
    return panel, records


def test_sign_span_does_not_imply_both_demands_passed(comparison):
    panel, records = comparison
    sign = sign_summary(panel, records, RESIDUAL, "protected")
    assert sign["expected_pairs"] == 2 and sign["both_measurable"] == 1
    assert sign["positive_shifts"] == sign["required_span_reached"] == sign["one_or_both_passed"] == 1
    assert sign["both_passed"] == 0
    assert sign["span_ratio"]["median"] == 1.5
    assert sign["pairs"][0]["matched_start"] is True
    assert sign["pairs"][1]["high"]["open_boundary_failure"] is True
    assert sign["pairs"][1]["high"]["distance_to_interval"] == 0.0

    records[(RESIDUAL, "protected", "first_high", 0)]["base_fields_encoded"] = [[5.0]]
    with pytest.raises(ValueError, match="base_fields_encoded"):
        sign_summary(panel, records, RESIDUAL, "protected")


def test_magnitude_threshold_and_distinct_ensembles(comparison):
    panel, records = comparison
    summary = summarize_comparisons(panel, records)
    json.dumps(summary, allow_nan=False)
    direct = summary["direct"][RESIDUAL]
    original, reserved = (direct["magnitude"][key] for key in ("original", "reserved"))
    assert original["both_passed"] == original["toward_far_interval"] == original["toward_near_interval"] == 1
    assert original["pairs"][0]["attained_magnitude_change"] == 2.0
    assert original["by_fit_answers"]["near_has_fit_answer"]["expected_pairs"] == 1
    assert reserved["both_passed"] == reserved["positive_shifts"] == 0
    assert reserved["pairs"][0]["far"]["distance_to_interval"] == 1.5
    curves = direct["thresholds"]
    assert curves["all_passed_curves"] == curves["constant_attainment_complete_curves"] == 1
    assert curves["by_threshold_percent"]["20"]["with_fit_answer"] == 1
    assert curves["by_threshold_percent"]["100"]["with_fit_answer"] == 0
    assert curves["curve_details"][0]["levels"][0]["distance_to_bound"] == 2.0

    ensemble = direct["ensemble"]
    assert ensemble["attempts"] == 4 and ensemble["legal_fraction"] == 1.0
    assert ensemble["first_draw_success"] == 0 and ensemble["any_of_four_success"] == 1
    assert ensemble["requests_with_two_or_more_successes"] == ensemble["requests_with_two_distinct_exact"] == 1
    assert ensemble["requests_with_two_distinct_at_1pct"] == 1 and ensemble["requests_with_two_distinct_at_5pct"] == 0
    assert ensemble["exact_successful_pair_copies"] == ensemble["successful_exact_fit_state_copies"] == 1
    assert ensemble["successful_exact_fit_layout_copies"] == 2
    assert ensemble["native_replays"] == 4 and ensemble["replays_per_request_with_success"] == 4


def test_guidance_retains_failures_and_counts_flips_on_the_matched_panels(comparison):
    panel, records = comparison
    summary = summarize_comparisons(panel, records)
    direct = summary["direct"][RESIDUAL]["paired"]["versus_legal_start"]
    assert direct["attempts"] == 3 and direct["lost"] == 2 and direct["gained"] == 0
    assert direct["both_measurable"] == 2 and direct["normalized_violation_intersection"]["count"] == 1
    assert direct["paired_held_geometry_resampling"]["geometries"] == 2
    assert direct["paired_held_geometry_resampling"]["request_weighted_95_percentile_interval"] == [-1.0, 0.0]
    assert direct["without_unique_held_geometry_by_condition"]["modules_2_reynolds_90_stencil_2"]["lost"] == 1

    guidance = summary["guidance"]
    field = guidance["revisions"]["field_revision"]
    assert field["standalone"]["attempts"] == 4 and field["standalone"]["hits"] == 2
    assert field["failures"]["source_unavailable"] == 1
    assert field["successful_starts_retained"] == field["successful_starts_lost"] == 1
    assert field["start_failures_converted"] == 1
    assert field["union"]["hits"] == 3 and field["sign"]["both_passed"] == 1
    assert guidance["member_versus_field"]["gained"] == guidance["member_versus_field"]["lost"] == 1
    primary = guidance["equal_budget_primary"]
    assert primary["policies"]["two_independent_legal_starts"]["hits"] == 3
    assert primary["paired"]["original_and_field_revision"]["two_independent_legal_starts"]["lost"] == 0
    assert primary["member_union_versus_field_union"]["lost"] == 1
