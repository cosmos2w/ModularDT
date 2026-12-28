"""Exercise native scope, ordering, support and quota with a nonpredictive reader."""

from dataclasses import dataclass
import json
from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.field_honf_query import ThermalHONFQuery
from channelthermal.inverse.rollout_service_assessment import ReadQuotaReached
from channelthermal.inverse.spatial_reader import PERMITTED, POSITIONS, SITES, visible_observation


@dataclass
class Field:
    fields: np.ndarray
    members: np.ndarray
    cell_indices: np.ndarray
    valid: np.ndarray
    work: dict
    module_mass: np.ndarray
    shares: np.ndarray
    organization_available: np.ndarray | None = None


@dataclass
class Observation:
    field: Field


class MockNative:
    identity = {"epoch": 5000}

    def __init__(self):
        self.compiler = SimpleNamespace(cell_indices=SITES, positions=POSITIONS)
        self._public_coordinates = self._public_cells = self._capture_targets = "original"
        self.dispatch = []

    def _sync(self):
        pass

    def _design_config(self, row, control):
        assert row.shape[1] == 3 and control == 20

    def read_batch(self, members, reynolds, *, member_ids, case_keys, organization, native_grid):
        cells = self.compiler.cell_indices
        if not native_grid:
            assert not any(hasattr(self, name) for name in ("_public_coordinates", "_public_cells", "_capture_targets"))
            np.testing.assert_array_equal(POSITIONS[cells], self.compiler.positions)
        self.dispatch.append((tuple(cells), case_keys, member_ids, organization))
        self.last_batch_timing = {"native_prepare": .5}
        self.last_batch_work = dict(native_field_calls=len(case_keys), native_fluid_queries=len(cells)*len(case_keys),
                                    native_union_rows=len(cells)*len(case_keys), additional_reader_calls=0)
        output = []
        for row in members:
            values = cells[:, None] + np.arange(5) + row[:, 2].sum()
            valid = np.ones_like(values, bool)
            valid[cells == 26, 0] = False
            output.append(Field(values, row, cells, valid, dict(native_union_rows=len(cells)),
                                np.ones(len(cells)), np.ones((len(cells), len(row)))))
        return output


class MockPublic:
    def __init__(self):
        self.native = MockNative()
        self.counter = None

    def read(self, keys, members, reynolds, member_ids):
        self.counter._charge(keys, "batched_dense")
        raw = self.native.read_batch(members, reynolds, member_ids=member_ids, case_keys=keys,
                                     organization=True, native_grid=True)
        return [(visible_observation(Observation(field)), None, None) for field in raw]


def test_ordered_union_full_dense_and_mask_parity(tmp_path):
    public = MockPublic()
    path = tmp_path / "reads.jsonl"
    sites = np.array([8001, 71, 3100, 26, 71, 4700])
    members = np.array([[*POSITIONS[3100], 1.], [*POSITIONS[2800], 1.]])
    rows = [members, members[::-1], members * [1., 1., 1.2]]
    labels = [["warm", "cold"], ["cold", "warm"], ["warm", "cold"]]
    args = (["first", "permuted", "changed"], rows, [20]*3, labels, sites)
    results = []
    for mode in ("full", "dense", "on_demand"):
        query = ThermalHONFQuery(public, mode=mode, batch_size=2, ledger=path, quota=9)
        result = query.read(*args)
        results.append(result)
        np.testing.assert_array_equal(result.sites, sites)
        np.testing.assert_array_equal(result.positions, POSITIONS[sites])
        expected = PERMITTED[sites].copy()
        expected[sites == 3100] = False
        expected[sites == 26, 0] = False
        for layout, valid in zip(rows, result.valid, strict=True):
            np.testing.assert_array_equal(valid, expected)
        np.testing.assert_array_equal(result.fields[0], result.fields[1])
        assert not np.array_equal(result.fields[2], result.fields[0])
        assert not result.fields[~result.valid].any()
        assert result.supports(expected).all()
        expected[2, 0] = True
        assert not result.supports(expected).any()
        assert [row["task"] for row in result.receipts] == args[0]
        assert result.work["native_field_calls"] == 3
        assert result.timing["native_prepare"] == 1.
        assert public.counter is None and public.native._capture_targets == "original"
        assert public.native.compiler.cell_indices is SITES
    np.testing.assert_array_equal(results[0].fields, results[1].fields)
    np.testing.assert_array_equal(results[1].fields, results[2].fields)
    assert public.native.dispatch[-1][0] == tuple(dict.fromkeys(sites))
    assert public.native.dispatch[0][-1] and not public.native.dispatch[2][-1]
    assert results[-1].work["native_fluid_queries"] == 15
    with pytest.raises(ReadQuotaReached):
        query.read(*args)
    receipts = list(map(json.loads, path.read_text().splitlines()))
    assert [row["charged"] for row in receipts] == list(range(1, 10))
    assert [row["mode"] for row in receipts] == ["batched_dense"]*3 + ["dense"]*3 + ["on_demand"]*3


@pytest.mark.parametrize("bad", [[], [-1], [8192], [1.0], [[10]], [True]])
def test_invalid_queries_refused_before_issue(tmp_path, bad):
    ledger = tmp_path / "reads.jsonl"
    query = ThermalHONFQuery(MockPublic(), ledger=ledger, quota=1)
    with pytest.raises(ValueError, match="cell indices"):
        query.read(["bad"], [np.ones((2, 3))], [20], [["first", "second"]], bad)
    assert not ledger.exists()
