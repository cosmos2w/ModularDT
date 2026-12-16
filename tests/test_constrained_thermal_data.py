"""Public intervals, measured source pairing and recoverable Thermal visits."""

import csv
import io
import json
from collections import Counter

import numpy as np
import pytest
import torch
from channelthermal.inverse.constrained_data import ConstrainedProvider
from channelthermal.inverse.constrained_requests import compile_demand, contrast_request
from channelthermal.inverse.local_assembly import FIELD_CHANNELS, SUPPORT_REDUCTIONS, ThermalLocalRequest, ThermalTerm
from test_local_assembly_thermal import GENERATED, ROUND_1, SUPPORT
from test_local_assembly_thermal import compiler as compiler

ROUND_3 = GENERATED / "2026-12-16_Round-3_Constrained_Field_Assembly__query-guided-self-assembly"


def test_native_bands_and_exact_demand_use_public_term_order(compiler):
    negative = contrast_request(4, 90, 0, -2, threshold=1.0, edges=(2.0, 3.0)).terms[0]
    positive = contrast_request(4, 90, 0, 2, threshold=1.0, edges=(2.0, 3.0)).terms[0]
    assert (negative.lower, negative.upper, negative.lower_closed, negative.upper_closed) == (-3, -2, False, True)
    assert (positive.lower, positive.upper, positive.lower_closed, positive.upper_closed) == (2, 3, True, False)
    exact = ThermalTerm("point", "p", (negative.supports[0],), value=4.0, tolerance=0.125)
    peak = ThermalTerm(*SUPPORT_REDUCTIONS["material_peak_T"], upper=10.0)
    request = ThermalLocalRequest(4, 90, (peak, exact, negative))
    normalization = {
        "demand": {
            "point_iqr": np.full((32, 5), 3.0).tolist(),
            "difference_iqr": np.full((32, 32, 5), 2.0).tolist(),
        }
    }
    parsed = compiler.parse(request.to_record())
    public = compiler.compile([request])
    demand = compile_demand(compiler, [request], normalization)
    exact_row, contrast_row, peak_row = (parsed.terms.index(term) for term in (exact, negative, peak))
    assert public.observed[0, 13, FIELD_CHANNELS.index("p")]
    assert demand.channel[0, exact_row] == FIELD_CHANNELS.index("p")
    assert demand.bounds[0, exact_row].tolist() == [3.875, 4.125]
    assert demand.exact[0, exact_row] and demand.scale[0, exact_row] == 0.125
    assert demand.closed[0, contrast_row].tolist() == [False, True]
    assert demand.scale[0, contrast_row] == 2.0
    assert public.global_terms[0, peak_row] and not demand.local[0, peak_row]


@pytest.fixture(scope="module")
def provider():
    if not ROUND_1.is_dir() or not SUPPORT.is_dir():
        pytest.skip("The saved Thermal preparation bank is a local artifact")
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield ConstrainedProvider(ROUND_1, SUPPORT)
    finally:
        torch.set_num_threads(previous)


def test_factual_band_memberships_match_the_audit(provider):
    if not (ROUND_3 / "support").is_dir():
        pytest.skip("The archived numerical-demand support audit is a local artifact")
    with (ROUND_3 / "support" / "fit_supported_bands.csv").open(newline="") as stream:
        expected = {
            tuple(int(row[name]) for name in ("stencil", "count", "re", "signed_level")): set(row["fit_ids"].split())
            for row in csv.DictReader(stream)
            if int(row["stencil"]) < 6
        }
    magnitude = [view for view in provider._views if view.family == "magnitude"]
    actual = {
        (view.stencil, view.request.count, view.request.re, view.level): {
            provider.fit_ids[index] for rows in provider._answers[view.request].values() for index in rows
        }
        for view in magnitude
    }
    assert actual == expected
    broad_keys = {view.request for view in provider._views if view.family == "broad"}
    magnitude_keys = {view.request for view in magnitude}
    assert (len(broad_keys), len(magnitude_keys), len(broad_keys & magnitude_keys)) == (1114, 1490, 241)
    assert all(view.stencil < 6 for view in provider._views)
    assert len(provider.validation(20261221).time) == 39


def test_explicit_request_state_pairing_keeps_the_source_unchanged(provider):
    view = next(
        view for view in provider._sources if view.family == "broad" and len(provider._answers[view.request]) > 1
    )
    request = view.request
    source = provider.fit_states[provider._sources[view][0]]
    targets = [provider.fit_ids[rows[0]] for rows in provider._answers[request].values()]
    target_id = next(case_id for case_id in targets if provider.states_by_id[case_id].group != source.group)
    first = provider.batch([request], [targets[0]])
    second = provider.batch([request], [targets[1]])
    assert torch.equal(first.initial.members, second.initial.members)
    assert torch.equal(first.initial.fields, second.initial.fields)
    assert not torch.equal(first.target_members, second.target_members)
    assert not first.source.valid.any()
    term = request.terms[0]
    query = provider.compiler.query_ids.index(term.supports[0].name)
    field = FIELD_CHANNELS.index(term.channel)
    desired = float(provider.states_by_id[target_id].fields[query, field])
    observed = ThermalTerm("point", term.channel, (term.supports[0],), value=desired, tolerance=1e-4)
    request = ThermalLocalRequest(request.count, request.re, (observed, term))
    inputs = dict(source_ids=[source.case_id])
    masked = provider.batch([request], [target_id], prior=[False], **inputs)
    unmasked = provider.batch([request], [target_id], prior=[True], **inputs)
    assert torch.equal(masked.initial.fields, unmasked.initial.fields)
    assert torch.equal(masked.source.members, unmasked.source.members)
    assert torch.equal(masked.source.fields, unmasked.source.fields)
    assert torch.equal(masked.source.valid, unmasked.source.valid)
    assert not masked.source.strength.any() and not masked.source.shares.any()
    assert unmasked.source.strength.any() and unmasked.source.shares.any()
    assert unmasked.initial.fields[0, query, field] == unmasked.public.values[0, query, field]
    assert (
        unmasked.source.fields[0, query, field] == provider._fit.fields[provider._fit_row[source.case_id], query, field]
    )
    applied = np.zeros((32, source.count), dtype=np.float64)
    source_column = {member_id: index for index, member_id in enumerate(source.member_ids)}
    archive = ROUND_1 / "teacher" / "train_targets" / f"{source.case_id}.npz"
    with np.load(archive, allow_pickle=False) as reads:
        query_rows = [provider.compiler.query_ids.index(query_id) for query_id in reads["public_query_ids"]]
        for query_row, member_id, coefficient in zip(
            reads["query_index_M"],
            reads["original_id_M"],
            reads["coefficient_M"],
            strict=True,
        ):
            applied[query_rows[query_row], source_column[member_id]] += coefficient
    applied[~source.valid.any(axis=1)] = 0.0
    recovered = unmasked.source.shares[0, :, : source.count] * unmasked.source.strength[0, :, None]
    np.testing.assert_allclose(recovered.numpy(), applied, rtol=1e-7, atol=1e-8)
    with pytest.raises(ValueError, match="distinct layout"):
        provider.batch([request], [target_id], source_ids=[target_id], prior=[True])


def test_epoch_sampling_weights_masks_and_resume(provider):
    first = provider.epoch(1)
    visits = provider.visit_records()
    assert Counter(visit["stream"] for visit in visits) == {
        "scene": 351,
        "direct": 175,
        "opposite_sign": 88,
        "wrong_magnitude": 88,
    }
    scene_visits = Counter(visit["target_id"] for visit in visits if visit["stream"] == "scene")
    assert scene_visits == dict.fromkeys(provider.fit_ids, 1)
    assert Counter(visit["family"] for visit in visits if visit["stream"] == "direct") == {"broad": 88, "magnitude": 87}
    assert first.state_weight.sum().item() == pytest.approx(702.0)
    for stream in ("opposite_sign", "wrong_magnitude"):
        assert Counter(visit["prior"] for visit in visits if visit["stream"] == stream) == {False: 44, True: 44}
    for row, visit in enumerate(visits):
        assert first.source.prior[row].item() == visit["prior"]
        if visit["source_id"] is None:
            assert not first.source.revision[row]
            continue
        source = provider.states_by_id[visit["source_id"]]
        target = provider.states_by_id[visit["target_id"]]
        assert source.group != target.group
        request = visit["request"]
        [current] = provider.compiler.score_terms(request, source.fields, source.valid, source.reductions)
        [desired] = provider.compiler.score_terms(request, target.fields, target.valid, target.reductions)
        assert current["value"] is not None and not current["met"] and desired["met"]
        assert (current["value"] * desired["value"] > 0) == (visit["stream"] == "wrong_magnitude")
    json.dumps(provider.audit(), allow_nan=False)
    buffer = io.BytesIO()
    torch.save(provider.state_dict(), buffer)
    buffer.seek(0)
    uninterrupted = provider.epoch(2)
    restored = ConstrainedProvider(ROUND_1, SUPPORT)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    resumed = restored.epoch(2)
    assert restored.visit_records() == provider.visit_records()
    assert restored.state_dict() == provider.state_dict()
    for name in ("time", "target_members", "target_fields", "state_weight", "field_valid", "original_member_ids"):
        assert torch.equal(getattr(uninterrupted, name), getattr(resumed, name))
    assert torch.equal(uninterrupted.initial.members, resumed.initial.members)
    assert torch.equal(uninterrupted.initial.fields, resumed.initial.fields)
    assert torch.equal(uninterrupted.source.shares, resumed.source.shares)
    assert {visit.view.family for visit in restored._visits_for_epoch(500) if visit.stream == "scene"} == {
        "broad",
        "magnitude",
        "point_band",
    }
    assert {visit.view.family for visit in restored._visits_for_epoch(501) if visit.stream == "scene"} == {
        "broad",
        "magnitude",
        "point_band",
        "one_value",
        "four_values",
        "aggregate",
    }
