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
