"""Check service accounting using saved synthetic response receipts only."""

import gzip
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from channelthermal.inverse import response_inference
from channelthermal.inverse.response_service import summarize_services
from channelthermal.inverse.response_service_accounting import pay_attempts, prefix_difference

BALANCED = "Balanced_Field_Assembly"
FIELD = "Field_Response"
MASS = "Read_Mass_Response"
ALIGNED = "Aligned_Member_Response"
ROOT = [[3.0, 2.0, 1.1], [8.0, 4.0, 1.2]]


def _term(lower, upper, channel="T"):
    return SimpleNamespace(lower=lower, upper=upper, lower_closed=True, upper_closed=False, channel=channel)


def _panels():
    terms = {
        "near": (_term(1, 2),),
        "far": (_term(3, 4),),
        "withheld_near": (_term(1, 2),),
        "withheld_far": (_term(3, 4),),
        "negative": (_term(None, -1),),
        "positive": (_term(1, None),),
        "joint": (_term(1, None, "u"), _term(1, None)),
        "only_velocity": (_term(1, None, "u"),),
        "only_temperature": (_term(1, None),),
    }
    requests = {
        key: SimpleNamespace(
            request_id=key,
            seed=(20261220, 0),
            seed_for=lambda draw: (20261220, draw),
            request=SimpleNamespace(terms=value, count=2, re=20),
        )
        for key, value in terms.items()
    }
    metadata = {key: {"geometry_group": "owner", "held_groups": ["owner"], "fit_answers": []} for key in requests}
    metadata["near"]["fit_answers"] = ["factual_fit"]

    def pair(near, far):
        return {"near": near, "far": far, "cluster": "owner", "held_groups": ["owner"], "stencil": 0, "sign": 1}

    return SimpleNamespace(
        requests=requests,
        metadata=metadata,
        magnitude_pairs=(pair("near", "far"),),
        reserved_pairs=(pair("withheld_near", "withheld_far"),),
        pairs=({"low": "negative", "high": "positive", "cluster": "owner", "held_groups": ["owner"], "stencil": 0},),
        broad_ids=("negative", "positive"),
        primary_ids=("positive",),
        small_ids=("positive",),
        joint_ids=("joint",),
        joint_counterparts=lambda key: (requests["only_velocity"], requests["only_temperature"]),
    )


def _measurement(value, lower, upper):
    margin = min(value - lower if lower is not None else 1e3, upper - value if upper is not None else 1e3)
    met = (lower is None or value >= lower) and (upper is None or value < upper)
    return {"value": value, "scale": 2.0, "margin": margin, "met": met}


def _row(
    panels, treatment, method, family, key, *, value, draw=0, seed=0, calls=1, seconds=0.4, layout=None, related=None
):
    terms = panels.requests[key].request.terms
    values = (value,) if len(terms) == 1 else value
    measured = [_measurement(v, term.lower, term.upper) for v, term in zip(values, terms, strict=True)]
    success = all(score["met"] for score in measured)
    initial = [_measurement(0.0, term.lower, term.upper) for term in terms]
    terminal = ROOT if layout is None else layout
    measurement = {
        "success": success,
        "terms": measured,
        "measurable": True,
        "worst_normalized_miss": max(max(0.0, -score["margin"] / 2) for score in measured),
    }
    return {
        "treatment": treatment,
        "seed": seed,
        "draw": draw,
        "method": method,
        "family": family,
        "request_id": key,
        "related_request_id": related,
        "calls": calls,
        "seconds": seconds,
        "root_seconds": 0.2,
        "executed_calls": calls,
        "executed_seconds": seconds,
        "success": success,
        "failure": None,
        "initial_pass": False,
        "standalone_timing": True,
        "start": {"members": ROOT, "failure": None, "status": "accepted"},
        "member_ids": ["member_1", "member_2"],
        "terminal_members": terminal,
        "measurement": measurement,
        "actions": [],
        "states": [
            {
                "members": ROOT,
                "calls": 1,
                "seconds": 0.2,
                "measurement": {
                    "success": False,
                    "terms": initial,
                    "measurable": True,
                    "worst_normalized_miss": 1.0,
                },
            },
            *(
                {"members": terminal, "calls": 1, "seconds": seconds, "measurement": measurement}
                for _ in range(calls - 1)
            ),
        ],
    }


def test_charge_shared_root_and_only_returned_attempts_before_the_deadline():
    first = {
        "draw": 0,
        "calls": 4,
        "seconds": 1.2,
        "success": False,
        "terminal_members": ROOT,
        "standalone_timing": True,
    }
    second = {
        "draw": 1,
        "calls": 5,
        "seconds": 1.3,
        "success": True,
        "terminal_members": ROOT,
        "root_calls": 1,
        "root_seconds": 0.2,
        "standalone_timing": True,
    }
    _, deadline = pay_attempts([first, second], share_root=True, deadline=2.2)
    assert deadline["completed_attempts"] == 1 and not deadline["hit"]
    _, paid = pay_attempts([first, second], share_root=True, stop_on_pass=True)
    assert paid["reads_to_first_hit"] == 8 and paid["seconds_to_first_hit"] == pytest.approx(2.3)


def test_response_services_report_exact_pairs_prefixes_and_standalone_costs(tmp_path):
    panels = _panels()
    rows = []
    independent = {}
    for key in ("near", "far"):
        for draw in range(9):
            value = 1.5 if key == "near" and draw == 1 else 3.5 if key == "far" and draw == 4 else 0.0
            row = _row(panels, BALANCED, "independent", "magnitude", key, value=value, draw=draw)
            independent[key, draw] = row
            rows.append(row)
    for draw in range(20):
        value = 1.5 if draw in (1, 3) else 0.0
        layout = [[3.0 + draw % 4, 2.0, 1.1], [8.0, 4.0, 1.2]]
        rows.append(_row(panels, BALANCED, "independent", "broad", "positive", value=value, draw=draw, layout=layout))
    for fit in (FIELD, MASS, ALIGNED):
        for seed in (0, 1):
            for key, value in (
                ("near", 1.5 if fit != MASS or seed == 1 else 0.0),
                ("far", 3.5 if fit == ALIGNED or fit == FIELD and seed == 1 else 0.0),
            ):
                main = _row(panels, fit, "primary", "magnitude", key, value=value, seed=seed, calls=5, seconds=0.7)
                rows.append(main)
            if seed == 0 and fit != MASS:
                for key in ("near", "far"):
                    value = 1.5 if key == "near" else 3.5 if fit == ALIGNED else 2.5
                    calls = 4 if key == "near" else 5
                    repair = _row(panels, fit, "repair", "magnitude", key, value=value, calls=calls, seconds=2.1)
                    prefix = [independent[key, draw] for draw in range(4)]
                    fifth = {"actions": [], "calls": 1, "states": repair["states"][-1:]}
                    repair.update(
                        prefix=prefix,
                        repair=None if key == "near" else fifth,
                        initial_pass=key == "near",
                        first_pass_seconds=0.8,
                        selected=1 if key == "near" else 0,
                    )
                    rows.append(repair)
    rows.extend(
        [
            _row(panels, FIELD, "second_path", "magnitude", "near", value=1.5, draw=1, calls=5, seconds=1.0),
            _row(panels, FIELD, "second_path", "magnitude", "far", value=3.5, draw=1, calls=5, seconds=1.0),
            _row(panels, FIELD, "extended", "magnitude", "near", value=1.5, calls=5, seconds=0.7),
            _row(panels, FIELD, "extended", "magnitude", "far", value=3.5, calls=9, seconds=1.5),
            _row(panels, FIELD, "primary", "reserved", "withheld_near", value=1.5),
            _row(panels, FIELD, "primary", "reserved", "withheld_far", value=3.5),
            _row(panels, FIELD, "primary", "joint", "joint", value=(1.5, 0.5)),
            _row(panels, FIELD, "counterpart", "counterpart", "only_velocity", value=1.5, related="joint"),
            _row(panels, FIELD, "counterpart", "counterpart", "only_temperature", value=1.5, related="joint"),
        ]
    )
    for draw in range(4):
        layout = [[3.0 + draw, 2.0, 1.2], [8.0, 4.0, 1.2]]
        rows.append(
            _row(
                panels, FIELD, "primary", "broad", "positive", value=1.5, draw=draw, calls=2, seconds=0.5, layout=layout
            )
        )
        if draw:
            rows.append(
                _row(
                    panels,
                    FIELD,
                    "fixed_mode",
                    "broad",
                    "positive",
                    value=1.5,
                    draw=draw,
                    calls=2,
                    seconds=0.5,
                    layout=layout,
                )
            )
            rows[-1]["actions"] = [{"audit": {"mode": {"solve": {"scaled_response_leakage": 1e-12}}}}]
    rows.append(_row(panels, FIELD, "zero_mode", "broad", "positive", value=1.5))

    archive = tmp_path / BALANCED
    archive.mkdir()
    with gzip.open(archive / "shard_00.jsonl.gz", "wt") as stream:
        for (request, draw), row in independent.items():
            if draw < 5:
                saved = dict(
                    row,
                    epoch=1000,
                    method="matched_direct",
                    seed_entropy=[20261220, draw],
                    direct={"start": row["start"]},
                    elapsed_seconds=77.0,
                )
                print(json.dumps(saved), file=stream)
    summary = summarize_services(rows, SimpleNamespace(fit_by_condition={}), panels, tmp_path)
    json.dumps(summary, allow_nan=False)
    field = f"{FIELD}/seed_0"
    aligned = f"{ALIGNED}/seed_0"
    balanced = f"{BALANCED}/seed_0/independent"
    assert summary["methods"][f"{field}/primary"]["magnitude"]["pairs"]["both_passed"] == 0
    assert summary["methods"][f"{field}/hold"]["magnitude"]["hits"] == 0
    assert summary["methods"][f"{field}/fork"]["magnitude"]["native_calls"] == 18
    assert summary["methods"][f"{field}/fork"]["magnitude"]["geometrically_accepted_observations"] == 18
    assert summary["methods"][f"{field}/fork"]["magnitude"]["pairs"]["both_passed"] == 1
    assert summary["methods"][f"{field}/repair"]["magnitude"]["geometrically_accepted_observations"] == 9
    assert summary["methods"][f"{field}/primary"]["reserved"]["pairs"]["both_passed"] == 1
    assert summary["comparisons"][f"{field}/extended"][f"{balanced}/nine_attempts"]["magnitude_pairs"]["ties"] == 1
    assert summary["paired_seed_comparisons"][f"{ALIGNED}/{MASS}"]["gains"] == 2
    assert summary["paired_seed_comparisons"][f"{ALIGNED}/{MASS}"]["intervals"]["clusters"] == 1
    timing = summary["timing"][f"{aligned}/primary"]
    assert timing["standalone_timing"] and timing["reference_at_deadline"]["complete_pairs"] == 0
    assert timing["reference"]["complete_pairs"] == 1
    repair = summary["repair"][f"{field}/repair"]
    assert repair["prefix_vs_matched_independent"]["equivalent"]
    assert repair["prefix_vs_saved_round4"]["equivalent"]
    assert repair["pairs"]["losses"] == 1 and repair["prefix_selection_mismatches"] == 0
    assert repair["fifth_verifications"] == 1
    assert repair["deadlines"]["candidate"]["reads"] == 7
    assert summary["repair"][f"{aligned}/repair"]["common_rescues"] == 1
    assert summary["historical_controls"]["historical_timing_used"] is False
    assert summary["historical_controls"]["panels"][BALANCED]["magnitude"]["pairs"]["both_passed"] == 1
    assert summary["joint_counterparts"][f"{field}/counterpart"]["channels"]["T"]["broken"] == 1
    assert summary["ensembles"][f"{field}/fixed_mode"]["declared_budget"]["two_distinct_successes"]["5pct"] == 1
    assert summary["fixed_source_modes"][f"{field}/fixed_mode"]["same_source"] == 4
    modes = summary["fixed_source_modes"][f"{field}/fixed_mode"]["details"]
    assert [row["first_move_scaled_predicted_leakage"] for row in modes[1:]] == [1e-12] * 3
    alternatives = summary["alternative_timing"][f"{field}/fixed_mode"]
    assert alternatives["candidate"]["two_distinct"] == alternatives["reference"]["two_distinct"] == 1
    assert alternatives["reference_at_deadline"]["two_distinct"] == 0
    assert alternatives["candidate"]["reads"] == 5


def test_response_prefix_flags_physical_or_native_label_disagreements():
    baseline = _row(_panels(), BALANCED, "independent", "magnitude", "near", value=1.5)
    changed = deepcopy(baseline)
    changed["measurement"]["terms"][0]["met"] = False
    changed["terminal_members"][0][0] += 0.01
    audit = prefix_difference(changed, baseline)
    assert audit["issues"] == ["protected_source", "decoded_layout", "exact_pass"]


@pytest.mark.parametrize("fifth_calls", (0, 1))
def test_repair_records_nested_failure_and_spent_verification(monkeypatch, fifth_calls):
    sensed = SimpleNamespace(
        measurement=SimpleNamespace(measurable=True, success=False, worst_normalized_miss=1.0), record={"calls": 1}
    )
    prefix = {"calls": 1, "seconds": 0.4, "success": False}
    public = SimpleNamespace(stream_seeds=lambda draw: (draw, draw, draw, draw))
    model = SimpleNamespace(observations=None, capture=False)

    def direct_attempt(*args, **kwargs):
        return None, sensed, prefix

    def response_draw(*args, **kwargs):
        return {
            "calls": 1 + fifth_calls, "states": [{}] * (1 + fifth_calls), "success": False,
            "terminal_members": None, "measurement": {"success": False},
            "failure": "unavailable_measurement" if fifth_calls else "primary_solver_failed",
        }

    monkeypatch.setattr(response_inference, "direct_attempt", direct_attempt)
    monkeypatch.setattr(response_inference, "response_draw", response_draw)
    result = response_inference.repair_service(None, model, None, public)
    assert result["failure"] == result["repair"]["failure"]
    assert result["fifth_verification_spent"] is bool(fifth_calls)
    assert result["calls"] == 4 + fifth_calls
    assert result["selected"] == 0


def test_saved_nested_failure_and_stale_joint_marginals():
    panels = _panels()
    prefix = [_row(panels, BALANCED, "independent", "magnitude", "near", value=0.0, draw=draw) for draw in range(5)]
    repair = _row(panels, FIELD, "repair", "magnitude", "near", value=0.0, calls=4)
    repair.update(prefix=prefix[:4], selected=0, terminal_members=None,
                  repair={"calls": 0, "actions": [], "states": [], "failure": "primary_solver_failed"})
    compound = _row(panels, FIELD, "primary", "joint", "joint", value=(1.5, 0.0))
    compound.update(failure="primary_solver_failed", terminal_members=None)
    singles = [
        _row(panels, FIELD, "counterpart", "counterpart", "only_velocity", value=0.0, related="joint"),
        _row(panels, FIELD, "counterpart", "counterpart", "only_temperature", value=1.5, related="joint"),
    ]
    summary = summarize_services([repair, *prefix, compound, *singles], None, panels, None)
    field = f"{FIELD}/seed_0"
    repair_view = summary["methods"][f"{field}/repair"]["magnitude"]
    assert repair_view["failed_attempts"] == 1
    assert repair_view["geometrically_accepted_observations"] == 4
    assert summary["repair"][f"{field}/repair"]["fifth_verifications"] == 0
    assert summary["repair"][f"{field}/repair"]["directions"][0]["failure"] == "primary_solver_failed"
    comparison = summary["joint_counterparts"][f"{field}/counterpart"]
    assert comparison["channels"]["u"]["rescued"] == 0
    assert comparison["channels"]["T"]["broken"] == 0
    assert comparison["channels"]["T"]["single_passes"] == 1
    assert comparison["details"][0]["recorded"] and not comparison["details"][0]["terminal_measurable"]
    assert comparison["details"][0]["failure"] == "primary_solver_failed"


def test_link_owners_through_a_shared_start_without_changing_geometry_weights():
    from channelthermal.inverse.response_service import _source_groups

    panels = _panels()
    panels.metadata["withheld_near"] = {"held_groups": ["second"]}
    panels.metadata["withheld_far"] = {"held_groups": ["second"]}
    panels.requests["only_velocity"].seed = (20261221, 0)
    panels.metadata["only_velocity"] = {"held_groups": ["second"]}
    panels.requests["only_temperature"].seed = (20261222, 0)
    panels.metadata["only_temperature"] = {"held_groups": ["third"]}
    keys = ("near", "withheld_near", "withheld_far", "only_velocity", "only_temperature")
    groups = _source_groups(panels, keys, (), ())
    assert groups["near"] == ("owner", ("owner",))
    assert groups["withheld_near"] == groups["only_velocity"] == ("owner", ("second",))
    assert groups["only_temperature"] == ("third", ("third",))
