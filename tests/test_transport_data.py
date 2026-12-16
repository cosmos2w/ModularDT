"""Measured Round-4 membership, paired randomness and private local recovery."""

from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
from typing import ClassVar

import numpy as np
import pytest
from channelthermal.inverse.local_assembly_assessment import read_records
from channelthermal.inverse.transport_data import TransportData
from channelthermal.inverse.transport_geometry import MEMBER_RANGE
from channelthermal.inverse.transport_neighbors import FIRST_ACTION_FRACTION, prepare_local_neighbors
from channelthermal.inverse.transport_panels import prepare_panels
from channelthermal.inverse.transport_reader import TRANSPORT_TEACHER_RUN, TransportObservation
from test_local_assembly_thermal import GENERATED, ROUND_1, SUPPORT


@pytest.fixture(scope="module")
def data():
    round3 = GENERATED / "2026-12-16_Round-3_Constrained_Field_Assembly__query-guided-self-assembly"
    if not (round3 / "support" / "fit_supported_bands.csv").is_file():
        pytest.skip("The measured Round-4 preparation needs the local Thermal fixtures")
    return TransportData(ROUND_1, SUPPORT, round3)


def test_fit_join_and_geometry_weights(data):
    assert len(data.fit_states) == 351 and len(data.dev_states) == 39
    assert not {state.group for state in data.fit_states} & {state.group for state in data.dev_states}
    drawn = np.sort(np.random.default_rng(20261224).choice(len(data.fit_states), 35, replace=False))
    assert data.diagnostic_states == tuple(data.fit_states[i] for i in drawn)
    assert data.audit["distinct_single_term_keys"] == 2363
    assert data.audit["same_sign_disjoint_fit_pairs"] == 410
    assert data.audit["joint_fit_states"] == 275
    assert data.normalization["kernel"]["outer_positive_distances"] == 8
    entry = next(row for row in data.fit_requests["broad"] if len(row.groups) > 1)
    # Verify the unequal-state case even when each actual geometry has one state at this control.
    subset = copy(data)
    geometry, ids = entry.groups[0]
    duplicate = replace(data.fit_by_id[ids[0]], case_id="same_geometry_state")
    entry = replace(entry, groups=((geometry, (*ids, duplicate.case_id)), *entry.groups[1:]))
    subset.fit_by_id = {**data.fit_by_id, duplicate.case_id: duplicate}
    subset._requests_by_spec = {entry.request: entry}
    records, weights, group_count = subset.reference(entry.request)
    at = 0
    for _, ids in entry.groups:
        assert weights[at : at + len(ids)].sum() == pytest.approx(1.0 / group_count)
        for record, case_id in zip(records[at : at + len(ids)], ids, strict=True):
            np.testing.assert_array_equal(record, subset.fit_by_id[case_id].members)
        at += len(ids)


@pytest.mark.parametrize(
    ("epoch", "size", "quotas", "count_pairs"),
    (
        (1, 32, (24, 8, 0), 2),
        (101, 32, (10, 18, 4), 4),
        (501, 32, (8, 16, 8), 4),
        (1, 16, (12, 4, 0), 1),
        (101, 16, (5, 9, 2), 2),
        (501, 16, (4, 8, 4), 2),
    ),
)
def test_curriculum_pairs_keep_common_source_in_the_same_batch(data, epoch, size, quotas, count_pairs):
    batches = data.sample_epoch(epoch, np.random.default_rng(23), groups_per_epoch=size)
    assert batches == data.sample_epoch(epoch, np.random.default_rng(23), groups_per_epoch=size)
    families, paired = Counter(), 0
    for batch in batches:
        assert len(batch) == size // 4
        collocated = defaultdict(list)
        for group in batch:
            families[group.family] += 1
            assert group.source_seeds[0] != group.source_seeds[1] and group.mode_seeds[0] != group.mode_seeds[1]
            assert all(
                tuple(support.name for support in term.supports) not in (("q12", "q20"), ("q14", "q22"))
                for term in group.request.terms
            )
            if group.pair_id:
                collocated[group.pair_id].append(group)
        for near, far in collocated.values():
            assert near.band == "near" and far.band == "far"
            assert near.source_seeds == far.source_seeds and near.mode_seeds == far.mode_seeds
            assert near.solver_seeds == far.solver_seeds and set(near.action_seeds).isdisjoint(far.action_seeds)
            assert data.fit_answers(near.request) and data.fit_answers(far.request)
            assert {state.case_id for state in data.fit_answers(near.request)}.isdisjoint(
                state.case_id for state in data.fit_answers(far.request)
            )
            paired += 1
    assert tuple(families[family] for family in ("broad", "magnitude", "joint")) == quotas
    assert paired == count_pairs


def test_assessment_preserves_seeds_and_only_joint_measured_answers(data, tmp_path):
    panel = prepare_panels(data, tmp_path)
    assert len(panel.broad_ids) == 211 and len(panel.reserved_pairs) == 32
    assert len(panel.magnitude_pairs) == 66 and len(panel.count_choices) == 34
    assert {panel.metadata[row.request_id]["source_id"] for row in panel.validation} == set(data.dev_ids)
    for row in read_records(tmp_path / "public_requests.jsonl"):
        assert set(row) == {"request_id", "request", "seed_entropy"}
    for key in panel.joint_ids:
        joint = panel.requests[key]
        left, right = panel.joint_counterparts(key)
        assert left.stream_seeds(2) == right.stream_seeds(2) == joint.stream_seeds(2)
        left_ids = {state.case_id for state in data.fit_answers(left.request)}
        right_ids = {state.case_id for state in data.fit_answers(right.request)}
        assert set(panel.metadata[key]["fit_answers"]) == left_ids & right_ids
    for choice in panel.count_choices:
        assert sum(choice.weights) == pytest.approx(1.0)
        for draw in range(4):
            uniform, first = choice.draw(draw, empirical=False)
            empirical, second = choice.draw(draw, empirical=True)
            assert first == second
            for row in (uniform, empirical):
                count = row.request.count
                assert count in choice.counts and row.request.budget == (count, 1.5 * count)
                assert data.compiler.parse(row.request.to_record()) == row.request
            if uniform.request.count == empirical.request.count:
                assert uniform.stream_seeds(draw) == empirical.stream_seeds(draw)


def test_local_observations_are_reopened_with_original_ids_and_rotated(data, tmp_path):
    # Exercise the storage path with two real FIT parents and a cheap deterministic reader fixture.
    subset = copy(data)
    first = subset.fit_states[0]
    second = next(state for state in subset.fit_states if state.count != first.count)
    subset.fit_states = (first, second)
    subset.fit_by_id = {state.case_id: state for state in subset.fit_states}
    subset.fit_ids = tuple(subset.fit_by_id)

    class Reader:
        identity: ClassVar = {
            "run": TRANSPORT_TEACHER_RUN,
            "epoch": 5000,
            "weights": "averaged",
            "averaging_contributions": 4001,
        }
        calls = 0

        def read_batch(self, members, re, *, member_ids, case_keys, organization):
            output = []
            for layout, ids, key in zip(members, member_ids, case_keys, strict=True):
                query_count = len(subset.compiler.query_ids)
                mass = np.broadcast_to(layout[:, 2] / layout[:, 2].sum(), (query_count, len(ids)))
                fields = np.zeros((query_count, 5), dtype=np.float32)
                fields[15, 4] = float(layout[0, 2]) + 30.0
                valid = np.full(fields.shape, True)
                if first.case_id in key:
                    valid[15] = False
                output.append(
                    TransportObservation(
                        fields,
                        valid,
                        valid.any(-1),
                        valid.any(-1),
                        layout,
                        tuple(int(i) for i in ids),
                        subset.compiler.query_ids,
                        subset.compiler.cell_indices,
                        subset.compiler.positions,
                        self.identity,
                        {},
                        {"native_field_calls": 1},
                        shares=mass,
                        module_mass=mass.sum(-1),
                        environment_mass=np.zeros(query_count),
                        organization_available=valid.any(-1),
                        module_coefficients=mass,
                        environment_coefficients=np.zeros((query_count, 1)),
                        environment_ids=np.array([0]),
                    )
                )
            self.last_batch_timing = {}
            self.last_batch_work = {"native_field_calls": len(output)}
            self.calls += len(output)
            return output

    reader = Reader()
    audit = prepare_local_neighbors(subset, reader, tmp_path, batch_size=3)
    assert audit["attempts"] == 16
    assert audit["teacher_batch_work"]["native_field_calls"] == reader.calls == 16
    prepare_local_neighbors(subset, reader, tmp_path, batch_size=3)
    assert reader.calls == 16
    power_visits = []
    for epoch in range(1, 5):
        missing, visit = sorted(subset.local_epoch(epoch, np.random.default_rng(7)), key=lambda item: item.state_id)
        assert missing.state_id == first.case_id and missing.observation is None and missing.weight == 0
        assert visit.state_id == second.case_id and visit.power_only and visit.weight == 1
        assert visit.observation.member_ids == tuple(second.member_ids)
        np.testing.assert_array_equal(visit.members[:, :2], second.members[:, :2])
        assert visit.observation.fields[15, 4] == np.float32(visit.members[0, 2] + 30)
        np.testing.assert_allclose(
            visit.target, (second.members - visit.members) / (FIRST_ACTION_FRACTION * MEMBER_RANGE)
        )
        power_visits.append(visit.neighbor_id)
    assert len(set(power_visits)) == 4
