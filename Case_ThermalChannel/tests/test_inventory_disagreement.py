"""First-legal selection and frozen field replay use the sealed geometric draw."""

from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.inventory_disagreement import FirstLegal, _first_legal, _join_case, _read_children
from channelthermal.inverse.inventory_packets import OPERATIONS, request_row
from channelthermal.inverse.multiregion_operations import CELLS


def _draw(index, legal, status):
    return dict(index=index, legal=legal, verification_status=status)


def _fixture(status="physical_rejection"):
    field_request = request_row("upper_pair", 1.0, .5, 1.0, high_closed=False)
    packet = dict(panel="fresh_continuous", stratum="opposed_positive", packet_id="request", source_id="source",
                  family_id="family", configuration="Routed_Field_Flow", model_seed=0, epoch=1000,
                  rows=[field_request])
    source = dict(members=[[2., 2., 1.2], [4., 3., 1.2]], reynolds=90, capture_id="source")
    draw = dict(index=1, members=[[2., 2., 1.3], [4., 3., 1.1]], member_ids=["first", "second"], kind="power_only",
                physical_id="ordered_child", verification_status=status, physical_hold=False,
                physical_changes={}, physical_margins={}, solver=None, **{"pass": status == "passed"})
    return FirstLegal(packet, source, draw)


def test_first_legal_does_not_select_a_later_field_pass_or_skip_solver_timeout():
    draws = [_draw(i, False, "rejected_proposal") for i in range(8)]
    assert _first_legal(draws) is None
    draws[1], draws[2], draws[3] = (_draw(1, True, "invalid_serialized_edit"), _draw(2, True, "unverified_solver"),
                                   _draw(3, True, "passed"))
    assert _first_legal(draws) == draws[2]


def test_paired_teacher_score_uses_exact_open_bound_and_keeps_unresolved_physics():
    field = np.zeros((len(CELLS), 5))
    valid = np.ones_like(field, bool)
    child = field.copy()
    operator = OPERATIONS["upper_pair"]
    support = operator.support[operator.weights > 0]
    child[support, 4] = 1.0
    source = SimpleNamespace(fields=field, valid=valid)
    scored = _join_case(_fixture(status="passed"), source, (child, valid))
    assert scored["disposition"] == "teacher_fail_physical_pass"
    margin = scored["teacher_field_test"]["physical_margins"]["upper_pair"]
    assert margin["upper"] == 0.0 and not margin["pass"]
    child[support, 4] = .75
    scored = _join_case(_fixture(status="unverified_solver"), source, (child, valid))
    assert scored["teacher_field_test"]["pass"] and scored["physical_field_pass"] is None
    assert scored["disposition"] == "unresolved_physical"


def test_saved_child_fields_avoid_new_charges_and_reject_a_different_child(tmp_path):
    case = _fixture()
    counter = SimpleNamespace(dense_attempts=0)

    def read(keys, members, reynolds, member_ids, *, organization):
        assert not organization and reynolds == [90]
        counter.dense_attempts += len(keys)
        return [SimpleNamespace(fields=np.zeros((len(CELLS), 5)), valid=np.ones((len(CELLS), 5), bool),
                                member_ids=tuple(member_ids[0]), members=members[0])]

    fake = SimpleNamespace(counter=counter, read=read,
                           native=SimpleNamespace(last_batch_work={"native_fluid_queries": 8192}, last_batch_timing={}))
    paths = _read_children([case], tmp_path, fake, 1)
    assert len(paths) == 1 and counter.dense_attempts == 1
    assert _read_children([case], tmp_path, fake, 2) == paths
    assert counter.dense_attempts == 1
    changed = FirstLegal(case.packet, case.source, dict(case.draw, physical_id="other_child"))
    with pytest.raises(ValueError, match="different ordered set"):
        _read_children([changed], tmp_path, fake, 1)


def test_missing_support_does_not_become_an_observed_failure():
    field = np.zeros((len(CELLS), 5))
    valid = np.ones_like(field, bool)
    source = SimpleNamespace(fields=field, valid=valid)
    scored = _join_case(_fixture(status="unsupported_support"), source, (field, valid))
    assert scored["physical_field_pass"] is None
    assert scored["disposition"] == "unsupported_physical"
    unsupported = valid.copy()
    unsupported[OPERATIONS["upper_pair"].support, 4] = False
    scored = _join_case(_fixture(status="passed"), source, (field, unsupported))
    assert scored["physical_field_pass"] and scored["disposition"] == "unsupported_teacher"
