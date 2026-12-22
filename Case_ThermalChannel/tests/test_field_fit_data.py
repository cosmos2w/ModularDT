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


def test_supplementary_preference_scope_does_not_change_ordinary_visits(monkeypatch):
    from types import SimpleNamespace
    from channelthermal.inverse.field_bank import FieldBank
    from channelthermal.inverse.field_fit_data import FieldTraining
    from honf_inverse_core.assembly import field_replay

    # Synthetic pair identities. Exercise only the provider's selection and cache boundaries.
    table = SimpleNamespace(weak=object(), guarded_preferences=((3, 4),), unguarded_preferences=((5, 6),))
    bank = FieldBank.__new__(FieldBank)
    bank.neutral_preference = False
    bank.preference_focus = "reversal"
    bank._focused_tables = {}
    monkeypatch.setattr(bank, "_get", lambda _: table)

    def select(_, bank_table, *, include_unguarded=False):
        return bank_table.guarded_preferences + (bank_table.unguarded_preferences if include_unguarded else ())

    monkeypatch.setattr(bank, "_focused_questions", select)
    monkeypatch.setattr(field_replay, "focused_examples", lambda i, q, groups, neutral: groups)
    provider = SimpleNamespace(bank=bank, train_indices=[0], monitor=[0],
                               input_paths={"include_unguarded_preferences": True})
    assert list(FieldTraining.replay_examples(provider, "training")) == [(3, 4), (5, 6)]
    assert not bank._focused_tables
    assert list(FieldTraining.replay_examples(provider, "monitoring")) == [(3, 4)]
    assert bank.focused_preferences(0) == ((3, 4),)
    provider.input_paths.clear()
    assert list(FieldTraining.replay_examples(provider, "training")) == [(3, 4)]
