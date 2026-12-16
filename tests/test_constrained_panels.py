"""Check inherited request ownership, bounds-independent noise and campaign accounting."""

from collections import Counter
from pathlib import Path

import pytest

from channelthermal.inverse.constrained_panels import prepare_panels, prompts, read_records
from channelthermal.inverse.local_assembly_data import LocalAssemblyProvider

ROOT = Path(__file__).resolve().parents[1] / "diagnostics/generated"
BANK = ROOT / "2026-12-15_Round-1_Query_Guided_Assembly__query-guided-self-assembly"
PREVIOUS = ROOT / "2026-12-16_Round-2_Local_Field_Assembly__query-guided-self-assembly"
SUPPORT = ROOT / "2026-12-16_Round-3_Constrained_Field_Assembly__query-guided-self-assembly/support"


@pytest.mark.skipif(not (SUPPORT / "amplitude_private.csv").is_file(), reason="Requires the measured Thermal fixture")
def test_constrained_panel_counts_and_pairing(tmp_path):
    provider = LocalAssemblyProvider(BANK, PREVIOUS / "support")
    panel = prepare_panels(provider, PREVIOUS / "assessment/epoch_1000", SUPPORT, tmp_path)
    rows = read_records(tmp_path / "public_requests.jsonl")
    by_id = {r["request_id"]: r for r in rows}
    assert all(set(row) == {"request_id", "seed_entropy", "request"} for row in rows)
    assert [len(list(prompts(panel, rows, epoch))) for epoch in (100, 500, 1000)] == [39, 211, 881]
    assert len(list(prompts(panel, rows, 1000, residual=True))) == 983
    assert len(list(prompts(panel, rows, 1000, controls=True))) == 219
    assert Counter(pair["family"] for pair in panel["magnitudes"]) == {"magnitude": 66, "reserved": 32}
    for pair in panel["pairs"]:
        assert by_id[pair["low"]]["seed_entropy"] == by_id[pair["high"]]["seed_entropy"]
    for pair in panel["magnitudes"]:
        assert by_id[pair["near"]]["seed_entropy"] == by_id[pair["far"]]["seed_entropy"]
    for curve in panel["curves"]:
        assert len({tuple(by_id[key]["seed_entropy"]) for key in curve["keys"]}) == 1
        requests = [provider.compiler.parse(by_id[key]["request"]) for key in curve["keys"]]
        bounds = [abs(req.terms[0].lower or req.terms[0].upper) for req in requests]
        assert len(bounds) == 5 and all(x < y for x, y in zip(bounds, bounds[1:]))


def test_unavailable_revision_consumes_attempt_without_calling_generator():
    from types import SimpleNamespace

    from channelthermal.inverse.constrained_assessment import _generate, _score

    prompt = {
        "request_id": "unavailable_observation",
        "request": {},
        "seed_entropy": [20261220],
        "variant": "member_revision",
        "draw_index": 0,
        "capture": False,
    }
    compiler = SimpleNamespace(parse=lambda record: record)
    row = _generate(compiler, None, None, prompt, source=None)
    outcome, dense = _score(row)
    assert row["status"] == "source_unavailable"
    assert outcome["first_failure"] == "source_unavailable"
    assert not outcome["success"] and not outcome["work"] and dense is None


def test_constrained_cli_source_ids_and_field_only_mask():
    from types import SimpleNamespace

    import numpy as np
    import torch

    from channelthermal.inverse.constrained_inference import _revision
    from channelthermal.inverse.local_assembly import ThermalLocalRequest, ThermalLocalScales

    compiler = SimpleNamespace(scales=ThermalLocalScales((0.0,) * 5, (1.0,) * 5))
    request = ThermalLocalRequest(2, 90, ())
    public = SimpleNamespace(
        active=torch.ones(1, 2, dtype=torch.bool),
        fixed=torch.zeros(1, 2, 3),
        values=torch.zeros(1, 2, 5),
        observed=torch.zeros(1, 2, 5, dtype=torch.bool),
        measure=torch.ones(1, 2),
    )
    current = {
        "provenance": "native_replay",
        "member_ids": [17, 23],
        "members": [[2.0, 2.0, 1.25], [5.0, 2.0, 1.25]],
        "fields": np.ones((2, 5)),
        "valid": np.array([[True] * 5, [False] * 5]),
        "read": {"member_ids": [23, 17], "strength": [0.3, 0.4], "shares": [[0.2, 0.8], [0.45, 0.55]]},
    }
    source = _revision(compiler, request, public, current, use_prior=True)
    torch.testing.assert_close(source.shares, torch.tensor([[[0.8, 0.2], [0.0, 0.0]]]))
    torch.testing.assert_close(source.strength, torch.tensor([[0.3, 0.0]]))
    current.pop("read")
    masked = _revision(compiler, request, public, current, use_prior=False)
    assert torch.equal(source.members, masked.members) and torch.equal(source.fields, masked.fields)
    assert not masked.shares.any() and not masked.strength.any() and not masked.prior.any()
