from __future__ import annotations

import copy
import json

import pytest

from honf_runtime.training_output import _render_loss_curves
from tests.test_unified_loss_curves import _capture_figures


@pytest.mark.parametrize("child_policy", ["sampled_equal_probability", "dual"])
def test_child_curves_preserve_prefix_values_and_reader_definitions(tmp_path, monkeypatch, child_policy):
    metrics, plots = tmp_path / "metrics", tmp_path / "plots" / "training"
    metrics.mkdir()
    inherited_terms = {
        "flow/u": {"panel": "native_prediction", "formula": "sampled source reader"},
        "temperature/fluid": {"panel": "native_prediction", "formula": "sampled source reader"},
    }
    child_terms = {
        name: {"panel": "native_prediction", "label": name, "formula": f"child {child_policy}"}
        for name in inherited_terms
    }
    receipt = {
        "source_checkpoint": "parent/checkpoints/epoch_1000_model.pt",
        "inherited_through_epoch": 1000,
        "inherited_reader_policy": "sampled_equal_probability",
        "child_reader_policy": child_policy,
        "inherited_recording_definitions": "inherited_recording_definitions.json",
    }
    (metrics / receipt["inherited_recording_definitions"]).write_text(json.dumps({"terms": inherited_terms}))
    (metrics / "native_reader_branch.json").write_text(json.dumps(receipt))
    history = [
        {"epoch": 999, "phase": "joint", "arm": "R14-Detail-LocalECover", "case_visits": 150,
         "train_losses": {"flow/u": .1, "temperature/fluid": .2}, "train_loss_total": .3000000000000001,
         "validation_objective": {"terms": {"flow/u": .08, "temperature/fluid": .12}}},
        {"epoch": 1000, "phase": "joint", "arm": "R14-Detail-LocalECover", "case_visits": 150,
         "train_losses": {"flow/u": .2, "temperature/fluid": .3}, "train_loss_total": .5,
         "validation_objective": {"terms": {"flow/u": .1, "temperature/fluid": .15}}},
        {"epoch": 1001, "phase": "joint", "arm": "R14-Detail-LocalECover", "case_visits": 150,
         "train_losses": {"flow/u": .3, "temperature/fluid": .4}, "train_loss_total": .7,
         "validation_objective": {"terms": {"flow/u": .12, "temperature/fluid": .18}}},
    ]
    identity = {"observation_response": {"mode": "coupled_native", "variant": "native_control",
                "validation_objective_complete": True, "reader_policy": child_policy}}
    before = copy.deepcopy((history, child_terms, identity))
    captured = _capture_figures(monkeypatch, plots)

    # The initializer supplies its receipt; later ordinary refreshes discover
    # the same receipt alongside the saved history.
    _render_loss_curves(history[:2], plots, "field_score", child_terms, identity,
                        metadata_output=metrics, separate_totals=True, history_branch=receipt)
    first = captured[0]
    assert "from epoch 1001" in first["title"]
    initial_train = first["titles"].index("Total TRAIN loss")
    assert first["epochs"][initial_train][0].tolist() == [999, 1000]
    assert first["lines"][initial_train][0].tolist() == [.3000000000000001, .5]
    assert all((plots / f"loss_curves_initial.{suffix}").is_file() for suffix in ("pdf", "png"))
    initial_metadata = (metrics / "loss_curves_initial_metadata.json").read_bytes()
    # A refresh may replace current curves, but never the inherited initial view.
    (plots / "loss_curves_initial.png").write_bytes(b"initial-view")

    captured.clear()
    _render_loss_curves(history, plots, "field_score", child_terms, identity,
                        metadata_output=metrics, separate_totals=True)
    figure = captured[0]
    train_panel = figure["titles"].index("Total TRAIN loss")
    validation_panel = figure["titles"].index("Total measurable validation loss")
    assert figure["labels"][train_panel][:2] == [
        "TRAIN inherited: sampled-reader estimate",
        "TRAIN child: paired-reader objective" if child_policy == "dual"
        else "TRAIN child: sampled-reader estimate",
    ]
    assert figure["epochs"][train_panel][0].tolist() == [999, 1000]
    assert figure["epochs"][train_panel][1].tolist() == [1001]
    assert figure["lines"][train_panel][0].tolist() == [.3000000000000001, .5]
    assert figure["lines"][train_panel][1].tolist() == [.7]
    assert figure["labels"][validation_panel][0] == "VALIDATION: dual-reader objective"
    assert figure["lines"][validation_panel][0].tolist() == pytest.approx([.2, .25, .3])
    assert all(r1 - r0 == 1 and c1 - c0 == 1 for r0, r1, c0, c1 in figure["cells"])
    for axis_epochs in figure["epochs"]:
        assert any(list(values) == [1000.5, 1000.5] for values in axis_epochs)
    metadata = json.loads((metrics / "loss_curves_metadata.json").read_text())
    assert metadata["inherited_term_definitions"] == inherited_terms
    assert metadata["term_definitions"] == child_terms
    assert metadata["native_reader_history_branch"]["inherited_epochs"] == "1..1000"
    assert metadata["native_reader_history_branch"]["child_epochs"] == "1001 onward"
    assert "sampled" in metadata["training_objective_pairing"]["training_loss"]
    assert ("averages full and restricted" in metadata["native_reader_history_branch"]["child_training_loss"]) == (child_policy == "dual")
    assert "paired_work_series" not in metadata
    assert (plots / "loss_curves_initial.png").read_bytes() == b"initial-view"
    assert (metrics / "loss_curves_initial_metadata.json").read_bytes() == initial_metadata
    assert (history, child_terms, identity) == before
