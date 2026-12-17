"""Exercise the actual response bank writer and reader on a deterministic CPU fixture."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from channelthermal.inverse.constrained_requests import contrast_request
from channelthermal.inverse.local_assembly import (
    QUERY_IDS,
    ThermalLocalCompiler,
    ThermalLocalRequest,
    ThermalLocalScales,
)
from channelthermal.inverse.response_bank import FIELD_LABEL_MASK, ResponseBank, response_labels
from channelthermal.inverse.response_bank_diagnostics import compare_batch_dense
from channelthermal.inverse.response_bank_prepare import prepare_response_bank
from channelthermal.inverse.response_bank_probes import factual_base, plan_probe_bases, plan_probes
from channelthermal.inverse.transport_data import FitRequest
from channelthermal.inverse.transport_panels import AssessmentRequest
from channelthermal.inverse.transport_reader import TransportObservation


class FixtureCompiler(ThermalLocalCompiler):
    def __init__(self):
        self.positions = np.column_stack((np.linspace(0.25, 11.75, 32), np.full(32, 3.5)))
        self.positions[0] = [2.48, 2.0]
        self.query_ids = QUERY_IDS
        self.cell_indices = np.arange(32)
        self.scales = ThermalLocalScales((0.0,) * 5, (1.0,) * 5)


class FixtureReader:
    def __init__(self, compiler):
        self.identity = {"run": "Thermal_response_fixture"}
        self.compiler = compiler
        self.reads = 0
        self.dense_error = 0.0

    def _observe(self, members, ids, organization):
        distance = np.linalg.norm(self.compiler.positions[:, None] - members[None, :, :2], axis=-1)
        fluid = (distance > 0.45).all(axis=-1)
        weights = 1 / (1 + distance)
        fields = (weights @ members[:, 2])[:, None] * np.arange(1, 6)
        valid = np.broadcast_to(fluid[:, None], fields.shape)
        observation = TransportObservation(
            fields,
            valid,
            fluid,
            fluid,
            members,
            tuple(ids),
            QUERY_IDS,
            self.compiler.cell_indices,
            self.compiler.positions,
            self.identity,
            {},
            {"native_field_calls": 1},
        )
        if organization:
            shares = np.where(fluid[:, None], weights / weights.sum(axis=1, keepdims=True), 0.0)
            module = 0.6 * shares
            environment = 0.4 * fluid[:, None]
            observation = replace(
                observation,
                shares=shares,
                module_mass=module.sum(axis=1),
                environment_mass=environment[:, 0],
                organization_available=fluid,
                module_coefficients=module,
                environment_coefficients=environment,
                environment_ids=np.array([0]),
            )
        return observation

    def read_batch(self, members, reynolds, *, member_ids, case_keys, organization):
        self.reads += len(members)
        self.last_batch_work = {"native_field_calls": len(members), "native_dispatches": 1}
        self.last_batch_timing = {}
        return [self._observe(row, ids, organization) for row, ids in zip(members, member_ids, strict=True)]

    def read_dense(self, members, reynolds, *, member_ids, case_key, organization):
        observation = self._observe(members, member_ids, organization)
        if self.dense_error:
            observation = replace(observation, fields=observation.fields + self.dense_error)
        return observation, {"work": {"native_field_calls": 1}}, None


@pytest.fixture
def thermal_probes():
    compiler = FixtureCompiler()
    members = np.array([[2.0, 2.0, 1.5], [7.0, 2.0, 0.5]])
    factual_fit = SimpleNamespace(
        case_id="measured_fit", count=2, re=150.0, source_row=3, group="fit_shape", members=members, member_ids=(9, 2)
    )
    factual_dev = SimpleNamespace(
        **{**vars(factual_fit), "case_id": "measured_dev", "source_row": 7, "group": "dev_shape"}
    )
    near = contrast_request(2, 150.0, 0, 1, threshold=0.01, edges=(0.1, 0.5))
    far = contrast_request(2, 150.0, 0, 3, threshold=0.01, edges=(0.1, 0.5))
    fit_requests = tuple(
        FitRequest(f"fit_{name}", request, "magnitude", (0,), (level,), ())
        for name, request, level in (("near", near, 1), ("far", far, 3))
    )
    data = SimpleNamespace(
        compiler=compiler,
        fit_states=(factual_fit,),
        dev_states=(factual_dev,),
        diagnostic_states=(factual_fit,),
        fit_requests={"magnitude": fit_requests},
        magnitude_pairs=(fit_requests,),
        normalization={
            "physical": compiler.scales.to_record(),
            "demand": {"difference_iqr": np.ones((32, 32, 5)).tolist()},
        },
    )
    velocity = contrast_request(2, 150.0, 2, 1, threshold=0.01)
    temperature = contrast_request(2, 150.0, 3, 1, threshold=0.01)
    joint = ThermalLocalRequest(2, 150.0, (*velocity.terms, *temperature.terms))
    raw = {
        "dev_factual": (near, (16, 2, 150, 0)),
        "dev_near": (near, (17, 2, 150, 0)),
        "dev_far": (far, (17, 2, 150, 0)),
        "dev_joint_first": (joint, (18, 2, 150, 0)),
        "dev_joint_second": (joint, (18, 2, 150, 0)),
        "dev_u": (velocity, (18, 2, 150, 0)),
        "dev_temperature": (temperature, (18, 2, 150, 0)),
    }
    panels = SimpleNamespace(
        requests={key: AssessmentRequest(key, request, seed) for key, (request, seed) in raw.items()},
        small_ids=("dev_factual",),
        metadata={
            "dev_factual": {"source_id": factual_dev.case_id},
            "dev_joint_first": {"counterparts": ["dev_u", "dev_temperature"]},
            "dev_joint_second": {"counterparts": ["dev_u", "dev_temperature"]},
        },
        magnitude_pairs=({"near": "dev_near", "far": "dev_far", "family": "magnitude"},),
        joint_ids=("dev_joint_first", "dev_joint_second"),
    )
    return data, panels, FixtureReader(compiler)


def test_single_power_does_not_redistribute_and_exchange_preserves_sum(thermal_probes):
    data, _, _ = thermal_probes
    state = data.fit_states[0]
    base = factual_base(state, "FIT")
    geometry = base.geometry(data.compiler)
    first = list(plan_probes(base, geometry, state.members))
    assert Counter(probe.family for probe in first) == {"position": 16, "power": 8, "exchange": 4, "mixed": 4}
    primary_power = [probe for probe in first if probe.family == "power" and probe.member_ids == (9,)]
    for probe in primary_power:
        if probe.sign < 0:
            assert probe.movement.failure == "blocked_ray"
        else:
            np.testing.assert_array_equal(probe.movement.accepted_increment[1], np.zeros(3))
            np.testing.assert_array_equal(probe.movement.accepted_increment[0, :2], np.zeros(2))
    for probe in (probe for probe in first if probe.family == "exchange" and probe.movement.members is not None):
        np.testing.assert_array_equal(probe.movement.members[:, :2], state.members[:, :2])
        assert probe.movement.members[:, 2].sum() == pytest.approx(state.members[:, 2].sum(), abs=1e-14)
    second = list(plan_probes(base, geometry, state.members))
    assert [probe.edit_id for probe in first] == [probe.edit_id for probe in second]
    for before, after in zip(first, second, strict=True):
        np.testing.assert_array_equal(before.full_command, after.full_command)


def test_changed_ownership_and_reserved_labels_are_masked(thermal_probes):
    data, _, reader = thermal_probes
    state = data.fit_states[0]
    parent = reader._observe(state.members, state.member_ids, organization=False)
    moved = state.members.copy()
    moved[0, 0] += 0.06
    child = reader._observe(moved, state.member_ids, organization=False)
    delta, mask, ops, ops_mask = response_labels(parent, child)
    assert parent.fluid[0] and not child.fluid[0]
    assert not mask[0].any() and not delta[0].any()
    assert not mask[~FIELD_LABEL_MASK].any()
    np.testing.assert_array_equal(np.argwhere(~FIELD_LABEL_MASK), [[12, 0], [14, 4], [20, 0], [22, 4]])
    assert ops_mask.all() and np.abs(ops).sum() > 0


def test_bank_reopens_shared_menus_and_saved_incidence(thermal_probes, tmp_path):
    data, panels, reader = thermal_probes
    plan = plan_probe_bases(data, panels)
    assert len(plan.bases) == 5
    assert {row["base_id"] for row in plan.dev_joints} == {"dev_joint_001"}
    out = tmp_path / "thermal_probes"
    result = prepare_response_bank(data, panels, reader, out, batch_size=4, progress=False)
    bank = ResponseBank.load(out)
    assert result["work"]["submitted_scenes"] == reader.reads
    assert len(bank.bases) == 5 and len(bank.dev_joints) == 2
    assert bank.fit_diagnostic_ids == ("measured_fit",)
    base = bank.base_by_id["measured_fit"]
    assert base.member_ids == (9, 2)
    assert base.shares.shape == (32, 2)
    assert base.controls["re"] == 150
    assert np.isfinite(base.fields[~FIELD_LABEL_MASK]).all()
    assert sum(edit.family == "hold" for edit in bank.edits_by_base["dev_joint_001"]) == 1
    assert any(row["status"] == "geometry_failed" for row in bank.edit_attempts)
    for edit in bank.edits:
        assert np.isnan(edit.fields[~FIELD_LABEL_MASK]).all()
        assert not edit.label_valid[~FIELD_LABEL_MASK].any()
        assert not edit.field_delta[~edit.label_valid].any()
    with pytest.raises(FileExistsError):
        prepare_response_bank(data, panels, reader, out, progress=False)


def test_sparse_dense_parity_compares_values_and_finite_changes(thermal_probes):
    data, _, reader = thermal_probes
    result = compare_batch_dense(data, reader, progress=False)
    assert result["passed"]
    assert result["read_counts"]["dense_attempts"] == 5
    assert result["maximum_errors"]["scaled_operation_change_error"] == 0.0
    assert result["maximum_errors"]["scaled_gain_error"] == 0.0
    reader.dense_error = 0.002
    flawed = compare_batch_dense(data, reader, progress=False)
    assert not flawed["passed"]
    assert flawed["maximum_errors"]["scaled_field_error"] == pytest.approx(0.002)
