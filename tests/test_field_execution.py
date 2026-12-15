"""The runtime controls optimizer work only and remains separate from scientific state."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from honf_forward_core.interaction_reused_member_routing import DetailAnchoredMemberRoutingCore, anchored
from honf_runtime.field_execution import FieldExecution
from honf_runtime.unified_training import TrainingEngine
from tests.anchored_fixtures import _base_config
from tests.test_unified_csv_recording import CsvToyProvider, _config_for_test


def test_template_and_public_fresh_default_agree(tmp_path):
    path = Path(__file__).parents[1] / "configs/examples/protected_factual_response.json"
    template = json.loads(path.read_text())
    fresh = FieldExecution.for_fit(None, tmp_path, resume=False)
    assert asdict(fresh) == template["field_runtime"]
    assert fresh.indexed_native and fresh.indexed_response
    for case in ("thermal", "wind"):
        runtime = FieldExecution(**json.loads(path.with_name(f"{case}_field_runtime.json").read_text()))
        assert runtime.indexed_native and runtime.indexed_response
        assert runtime.retention > 0 and runtime.checkpoint_above_bytes > 0
    adaptive = FieldExecution(**json.loads(path.with_name("memory_aware_field_runtime.json").read_text()))
    assert adaptive.retention == 1.0 and adaptive.checkpoint_above_fraction == .6
    assert adaptive.checkpoint_above_bytes is None
    assert "field_runtime" not in template["factual_response"]


@pytest.mark.parametrize("native,response", [(True, False), (False, True), (True, True), (False, False)])
def test_only_eligible_training_uses_the_requested_stage(monkeypatch, native, response):
    # The scope selects a path without launching a kernel or requiring a GPU here.
    monkeypatch.setattr("honf_runtime.field_execution.find_spec", lambda name: object())
    model = SimpleNamespace(core=DetailAnchoredMemberRoutingCore(dict(_base_config(), context_dim=128)))
    policy = FieldExecution(native, response, .5, 24 << 30)
    execute, record = policy.bind(model, "cuda", 500)
    assert record["indexed_reader_eligible"]
    for epoch, expected in ((500, native), (501, response)):
        with execute(epoch):
            assert anchored._training_execution.get() is expected
            assert anchored._decoder_execution.get() == .5
            assert anchored._retention_cutoff.get() == 24 << 30
    assert not anchored._training_execution.get() and anchored._retention_cutoff.get() is None
    assert not policy.bind(model, "cpu", 500)[1]["indexed_reader_eligible"]
    assert not policy.bind(model, "cuda", 500)[1]["field_runtime"].get("device")
    monkeypatch.setattr("honf_runtime.field_execution.find_spec", lambda name: None)
    assert not policy.bind(model, "cuda", 500)[1]["indexed_reader_eligible"]
    monkeypatch.setattr("honf_runtime.field_execution.find_spec", lambda name: object())
    model.core.double()
    assert not policy.bind(model, "cuda", 500)[1]["indexed_reader_eligible"]


def test_fit_records_execution_and_restores_explicit_opt_out(tmp_path, monkeypatch):
    monkeypatch.setattr("honf_runtime.unified_training._render_loss_curves", lambda *a, **kw: None)
    run = tmp_path / "fields"
    identity = {"recipe": {"factual_response": {"reconstruction_epochs": 2}}}
    policy = FieldExecution(False, False, .5, 24 << 30)
    assert FieldExecution.for_fit(None, run, resume=True) is None
    model = torch.nn.Linear(1, 1)
    for stop, resume in ((2, False), (4, True)):
        engine = TrainingEngine(_config_for_test(), device="cpu")
        execution = FieldExecution.for_fit(None if resume else asdict(policy), run, resume=resume)
        assert execution == policy
        engine.fit(model, CsvToyProvider(), run, identity=identity, arm="adaptive_detail", stop_after=stop,
                   resume_checkpoint="latest" if resume else None, field_runtime=execution)
        payload = torch.load(run / "checkpoints/latest_model.pt", map_location="cpu", weights_only=False)
        assert payload["experiment_identity"]["recipe"] == identity["recipe"]
        assert payload["epoch"] == stop
        assert json.loads((run / "logs/active_process.json").read_text())["field_runtime"] == asdict(policy)
    launches = [json.loads(line) for line in (run / "logs/events.jsonl").read_text().splitlines()]
    assert [row["field_runtime"] for row in launches if row["event"] in ("launch", "resume")] == [asdict(policy)] * 2
    assert FieldExecution.for_fit({"indexed_response": True}, run, resume=True).indexed_response


@pytest.mark.parametrize("invalid", [{"indexed_native": 1}, {"indexed_response": "true"}, {"retention": 1.5},
                                      {"checkpoint_above_bytes": 0}, {"retention": "retain"},
                                      {"checkpoint_above_fraction": True}, {"checkpoint_above_fraction": 1},
                                      {"checkpoint_above_fraction": 0}, {"checkpoint_above_fraction": float("nan")},
                                      {"checkpoint_above_fraction": .6, "checkpoint_above_bytes": 2}])
def test_invalid_execution_is_rejected(invalid):
    with pytest.raises(ValueError):
        FieldExecution(**invalid)


def test_relative_cutoff_resolves_per_launch_and_respects_allocator_limit(tmp_path, monkeypatch):
    # Resolve before entering a tile loop. A subsequent resume on a different
    # device must use its current free memory, not the old resolved byte count.
    policy = FieldExecution(retention=1.0, checkpoint_above_fraction=.6)
    model = torch.nn.Linear(1, 1)
    _, record = policy.bind(model, "cpu", 500)
    assert record["resolved_retention"] == 0 and record["resolved_checkpoint_above_bytes"] is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (50, 100))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 10)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: .8, raising=False)
    execute, record = policy.bind(model, "cuda", 500)
    assert record["resolved_checkpoint_above_bytes"] == 36
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (95, 100))
    with execute(501):
        assert anchored._retention_cutoff.get() == 36
        assert anchored._decoder_execution.get() == 1.0
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/active_process.json").write_text(json.dumps(record))
    resumed = FieldExecution.for_fit(None, tmp_path, resume=True)
    assert resumed == policy
    assert resumed.bind(model, "cuda", 500)[1]["resolved_checkpoint_above_bytes"] == 48
