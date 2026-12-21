"""A formal sampler must see every slot and bind the same stored field inventory on resume."""

import json

import pytest

from channelthermal.inverse.field_bank_capture import PER_SOURCE_LIMIT
from channelthermal.inverse.field_fit_data import _inventory_identity


def test_formal_source_slots_and_frozen_payload(tmp_path):
    coverage = tmp_path / "coverage"
    coverage.mkdir()
    path = coverage / "slots_example.jsonl"
    rows = [dict(attempt_id=f"synthetic:{slot}", source_index=0, slot=slot, legal=slot != 0)
            for slot in range(PER_SOURCE_LIMIT)]

    def write(records):
        path.write_text("".join(json.dumps(row) + "\n" for row in records))

    write(rows[:-1])
    with pytest.raises(ValueError, match="slot"):
        _inventory_identity(tmp_path, 1)
    write(rows[:-1] + [dict(rows[-1], slot=0)])
    with pytest.raises(ValueError, match="slot"):
        _inventory_identity(tmp_path, 1)
    write(rows)
    payload = coverage / "children_000000.npz"
    payload.write_bytes(b"synthetic field fixture")
    first = _inventory_identity(tmp_path, 1)
    assert first["legal"] == PER_SOURCE_LIMIT - 1
    assert first == _inventory_identity(tmp_path, 1)
    payload.write_bytes(b"changed synthetic fixture")
    assert first != _inventory_identity(tmp_path, 1)
