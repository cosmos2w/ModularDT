from __future__ import annotations

import copy
import json

import pytest

from honf_runtime.training_output import _native_reader_history_intervals, _render_loss_curves
from tests.test_unified_loss_curves import _capture_figures


@pytest.mark.parametrize("child_policy", ["sampled_equal_probability", "dual"])
@pytest.mark.parametrize("parent_policy", ["sampled_equal_probability", "dual"])
def test_child_curves_preserve_prefix_values_and_reader_definitions(tmp_path, monkeypatch, child_policy, parent_policy):
    metrics, plots = tmp_path / "metrics", tmp_path / "plots" / "training"
    metrics.mkdir()
    inherited_terms = {
        "flow/u": {"panel": "native_prediction", "formula": f"source reader: {parent_policy}"},
        "temperature/fluid": {"panel": "native_prediction", "formula": f"source reader: {parent_policy}"},
    }
    child_terms = {
        name: {"panel": "native_prediction", "label": name, "formula": f"child {child_policy}"}
        for name in inherited_terms
    }
    receipt = {
        "source_checkpoint": "parent/checkpoints/epoch_1000_model.pt",
        "inherited_through_epoch": 1000,
        "inherited_reader_policy": parent_policy,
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
    assert ("through epoch 1000: paired readers" if parent_policy == "dual" else
            "through epoch 1000: sampled reader") in first["title"]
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
        "TRAIN inherited: paired-reader objective" if parent_policy == "dual"
        else "TRAIN inherited: sampled-reader estimate",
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
    assert ("sampled" in metadata["training_objective_pairing"]["training_loss"]) == (
        "sampled_equal_probability" in {parent_policy, child_policy})
    assert ("averages full and restricted" in metadata["native_reader_history_branch"]["child_training_loss"]) == (child_policy == "dual")
    assert "paired_work_series" not in metadata
    assert (plots / "loss_curves_initial.png").read_bytes() == b"initial-view"
    assert (metrics / "loss_curves_initial_metadata.json").read_bytes() == initial_metadata
    assert (history, child_terms, identity) == before


@pytest.mark.parametrize("parent_policy", ["dual", "sampled_equal_probability"])
@pytest.mark.parametrize("child_policy", ["dual", "sampled_equal_probability"])
def test_curves_preserve_each_inherited_definition_interval(tmp_path, monkeypatch, parent_policy, child_policy):
    metrics, plots = tmp_path / "metrics", tmp_path / "plots" / "training"
    metrics.mkdir()
    configs = tmp_path / "configs"
    configs.mkdir()
    definitions = [
        {"terms": {"flow/u": {"formula": f"original definition {index}"}},
         "training_loss_order": ["flow/u"], "training_total_order": ["flow/u"]}
        for index in range(3)
    ]
    paths = [metrics / "first.json", metrics / "second.json", configs / "metric_definitions.json"]
    for path, item in zip(paths, definitions):
        path.write_text(json.dumps(item, indent=2) + "\n")
    receipt = {
        "source_checkpoint": "relocated-parent/checkpoints/epoch_2000_model.pt",
        "inherited_through_epoch": 2000,
        "inherited_reader_policy": parent_policy,
        "child_reader_policy": child_policy,
        "inherited_recording_definitions": "second.json",
        "child_recording_definitions": "../configs/metric_definitions.json",
        "child_definitions_begin_epoch": 2001,
        "recording_definition_intervals": [
            {"start_epoch": 1, "end_epoch": 1000, "reader_policy": "sampled_equal_probability",
             "recording_definitions": "first.json"},
            {"start_epoch": 1001, "end_epoch": 2000, "reader_policy": parent_policy,
             "recording_definitions": "second.json"},
            {"start_epoch": 2001, "end_epoch": None, "reader_policy": child_policy,
             "recording_definitions": "../configs/metric_definitions.json"},
        ],
    }
    (metrics / "native_reader_branch.json").write_text(json.dumps(receipt))
    history = [{"epoch": epoch, "phase": "joint", "arm": "R14-Detail-LocalECover", "case_visits": 150,
                "train_losses": {"flow/u": value}, "train_loss_total": total,
                "validation_objective": {"terms": {"flow/u": value / 2}}}
               for epoch, value, total in ((999, .1, .3000000000000001), (1000, .2, .5),
                                            (1001, .3, .7), (2000, .4, .9), (2001, .5, 1.1))]
    identity = {"observation_response": {"mode": "coupled_native", "variant": "native_control",
                "validation_objective_complete": True, "reader_policy": child_policy}}
    original = copy.deepcopy((history, receipt, definitions, identity))
    definition_bytes = [path.read_bytes() for path in paths]
    captured = _capture_figures(monkeypatch, plots)
    _render_loss_curves(history[:4], plots, "field_score", definitions[-1]["terms"], identity,
                        metadata_output=metrics, separate_totals=True, history_branch=receipt)
    assert all((plots / f"loss_curves_initial.{suffix}").is_file() for suffix in ("pdf", "png"))
    initial_metadata = (metrics / "loss_curves_initial_metadata.json").read_bytes()
    captured.clear()
    _render_loss_curves(history, plots, "field_score", definitions[-1]["terms"], identity,
                        metadata_output=metrics, separate_totals=True)
    figure = captured[0]
    total_panel = figure["titles"].index("Total TRAIN loss")
    assert figure["labels"][total_panel][:3] == [
        "TRAIN inherited epochs 1–1000: sampled-reader estimate",
        "TRAIN inherited epochs 1001–2000: " + ("paired-reader objective" if parent_policy == "dual"
                                                 else "sampled-reader estimate"),
        "TRAIN child from epoch 2001: " + ("paired-reader objective" if child_policy == "dual"
                                           else "sampled-reader estimate"),
    ]
    assert [list(x) for x in figure["epochs"][total_panel][:3]] == [[999, 1000], [1001, 2000], [2001]]
    assert [list(x) for x in figure["lines"][total_panel][:3]] == [[.3000000000000001, .5], [.7, .9], [1.1]]
    prediction_panel = figure["titles"].index("Prediction losses")
    assert [list(x) for x in figure["lines"][prediction_panel][:3]] == [[.1, .2], [.3, .4], [.5]]
    validation_panel = figure["titles"].index("Total measurable validation loss")
    assert figure["labels"][validation_panel][0] == "VALIDATION: dual-reader objective"
    assert list(figure["lines"][validation_panel][0]) == pytest.approx([.05, .1, .15, .2, .25])
    assert "epochs 1–1000: sampled reader" in figure["title"]
    assert f"epochs 1001–2000: {'paired readers' if parent_policy == 'dual' else 'sampled reader'}" in figure["title"]
    assert f"from epoch 2001: {'paired readers' if child_policy == 'dual' else 'sampled reader'}" in figure["title"]
    for axis_epochs in figure["epochs"]:
        assert any(list(values) == [1000.5, 1000.5] for values in axis_epochs)
        assert any(list(values) == [2000.5, 2000.5] for values in axis_epochs)
    metadata = json.loads((metrics / "loss_curves_metadata.json").read_text())
    intervals = metadata["recording_definition_intervals"]
    assert [(item["start_epoch"], item["end_epoch"], item["reader_policy"]) for item in intervals] == [
        (1, 1000, "sampled_equal_probability"), (1001, 2000, parent_policy),
        (2001, None, child_policy)]
    assert [item["term_definitions"] for item in intervals] == [item["terms"] for item in definitions]
    assert [item["training_loss_order"] for item in intervals] == [["flow/u"]] * 3
    assert metadata["inherited_term_definitions"] == definitions[1]["terms"]
    assert "both readers" in metadata["training_objective_pairing"]["validation_loss"]
    assert (metrics / "loss_curves_initial_metadata.json").read_bytes() == initial_metadata
    assert [path.read_bytes() for path in paths] == definition_bytes
    assert (history, receipt, definitions, identity) == original


def test_interval_reader_rejects_gaps_and_missing_recording_definitions(tmp_path):
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    (metrics / "first.json").write_text(json.dumps({"terms": {"flow/u": {"formula": "original"}}}))
    receipt = {"inherited_through_epoch": 2, "inherited_reader_policy": "dual", "child_reader_policy": "dual",
               "inherited_recording_definitions": "first.json",
               "recording_definition_intervals": [
                   {"start_epoch": 1, "end_epoch": 2, "reader_policy": "sampled_equal_probability",
                    "recording_definitions": "first.json"},
                   {"start_epoch": 3, "end_epoch": None, "reader_policy": "dual",
                    "recording_definitions": "../configs/metric_definitions.json"}]}
    with pytest.raises(FileNotFoundError):
        _native_reader_history_intervals(receipt, metrics)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/metric_definitions.json").write_text(json.dumps({"terms": {}}))
    with pytest.raises(ValueError, match="immediate parent boundary"):
        _native_reader_history_intervals(receipt, metrics)
    receipt["inherited_reader_policy"] = "sampled_equal_probability"
    intervals = _native_reader_history_intervals(receipt, metrics)
    assert intervals[0]["reader_policy"] == "sampled_equal_probability"
    receipt["recording_definition_intervals"][1]["start_epoch"] = 4
    with pytest.raises(ValueError, match="noncontiguous"):
        _native_reader_history_intervals(receipt, metrics)


@pytest.mark.parametrize(("parent_policy", "child_policy"), [
    ("dual", "sampled_equal_probability"),
    ("sampled_equal_probability", "dual"),
])
def test_public_child_initializer_preserves_intervals_for_csv_and_curves(
        tmp_path, monkeypatch, parent_policy, child_policy):
    """A second child consumes copied CSVs and both actual source definitions."""
    import csv
    import os
    from dataclasses import replace

    import torch
    from torch import nn

    from honf_runtime.native_schedule_child import child_recipe, initialize_native_schedule_child
    from honf_runtime.scalar_history import VALIDATION_COLUMNS, append_scalar_rows, read_scalar_rows
    from honf_runtime.training_output import read_training_history
    from honf_runtime.unified_training import TrainingEngine
    from tests.test_native_schedule_child import NativeProvider, make_native_parent

    original_run, source_path, source, engine = make_native_parent(tmp_path, epoch=200, horizon=300)
    original_history = (original_run / "metrics/history.csv").read_bytes()
    original_validation = (original_run / "metrics/validation.csv").read_bytes()
    original_definitions = (original_run / "configs/metric_definitions.json").read_bytes()
    first_run = tmp_path / "First_Native_Child"
    first_recipe = child_recipe(source, first_run, parent_policy, name="First_Native_Child")
    initialize_native_schedule_child(source_path, first_run, first_recipe, nn.Linear(1, 1),
                                     NativeProvider(first_recipe), engine, render_curves=False)

    # Complete a small, entirely synthetic saved source lineage. This writes
    # fixture records directly and performs no fitting or inference.
    first_history = first_run / "metrics/history.csv"
    with first_history.open(newline="") as stream:
        columns = tuple(next(csv.reader(stream)))
    template = read_scalar_rows(first_history)[-1]
    synthetic = [{**template, "epoch": epoch, "train_loss_total": .9000000000000001,
                  "train_losses.zeta": .7, "train_losses.alpha": .2}
                 for epoch in range(201, 301)]
    append_scalar_rows(first_history, columns, synthetic)
    first_validation = first_run / "metrics/validation.csv"
    append_scalar_rows(first_validation, VALIDATION_COLUMNS, [
        {"epoch": 300, "partition": "VALIDATION", "metric": "validation.field_score", "value": .2},
        {"epoch": 300, "partition": "VALIDATION", "metric": "validation_objective.terms.zeta", "value": .4},
        {"epoch": 300, "partition": "VALIDATION", "metric": "validation_objective.terms.alpha", "value": .1},
    ])
    completed = torch.load(first_run / "checkpoints/latest_model.pt", map_location="cpu", weights_only=False)
    completed.update(epoch=300, current_epoch=300, best_field_score=.2, committed_validation_rows=5,
                     pending_publications={})
    completed["provider_training_state"]["native"]["completed"] = 300
    completed["provider_training_state"]["coupled_native"].update(
        last_epoch=300, last_update=1, last_reader="dual" if parent_policy == "dual" else "full")
    completed["sampler_state"].update(completed_epoch=300, next_epoch=301, next_case_cursor=0)
    completed_path = first_run / "checkpoints/epoch_0300_model.pt"
    torch.save(completed, completed_path)
    torch.save(completed, first_run / "checkpoints/best_by_field_mse_model.pt")
    first_history_bytes, first_validation_bytes = first_history.read_bytes(), first_validation.read_bytes()
    first_definitions = (first_run / "configs/metric_definitions.json").read_bytes()
    completed_bytes = completed_path.read_bytes()

    second_run = tmp_path / "Second_Native_Child"
    second_recipe = child_recipe(completed, second_run, child_policy, name="Second_Native_Child")
    second_engine = TrainingEngine(replace(engine.config, total_epochs=400,
                                           checkpoint_epochs=(100, 200, 300, 400)), device="cpu")
    captured = _capture_figures(monkeypatch, tmp_path / "captured_figures")
    receipt = initialize_native_schedule_child(completed_path, second_run, second_recipe, nn.Linear(1, 1),
                                                NativeProvider(second_recipe), second_engine)
    interval_records = receipt["recording_definition_intervals"]
    assert [(item["start_epoch"], item["end_epoch"], item["reader_policy"]) for item in interval_records] == [
        (1, 200, "sampled_equal_probability"), (201, 300, parent_policy), (301, None, child_policy)]
    second_metrics = second_run / "metrics"
    assert (second_metrics / interval_records[0]["recording_definitions"]).read_bytes() == original_definitions
    assert (second_metrics / interval_records[1]["recording_definitions"]).read_bytes() == first_definitions
    assert not os.path.samefile(second_metrics / interval_records[0]["recording_definitions"],
                                original_run / "configs/metric_definitions.json")
    assert not os.path.samefile(second_metrics / interval_records[1]["recording_definitions"],
                                first_run / "configs/metric_definitions.json")
    assert (second_metrics / "history.csv").read_bytes() == first_history_bytes
    assert (second_metrics / "validation.csv").read_bytes() == first_validation_bytes
    assert not os.path.samefile(second_metrics / "history.csv", first_history)
    assert not os.path.samefile(second_metrics / "validation.csv", first_validation)
    assert (first_history.read_bytes(), first_validation.read_bytes()) == (first_history_bytes, first_validation_bytes)
    assert completed_path.read_bytes() == completed_bytes
    assert (original_run / "metrics/history.csv").read_bytes() == original_history
    assert (original_run / "metrics/validation.csv").read_bytes() == original_validation
    rows = read_training_history(second_metrics / "history.csv")
    assert len(rows) == 300 and rows[0]["epoch"] == 1 and rows[-1]["epoch"] == 300
    assert list(rows[-1]["train_losses"]) == ["zeta", "alpha"]
    assert rows[-1]["train_loss_total"] == .9000000000000001
    assert all((second_run / f"plots/training/loss_curves_initial.{ext}").is_file() for ext in ("png", "pdf"))
    initial_metadata = json.loads((second_metrics / "loss_curves_initial_metadata.json").read_text())
    assert [(item["start_epoch"], item["end_epoch"]) for item in initial_metadata["recording_definition_intervals"]] == [
        (1, 200), (201, 300), (301, None)]

    # Exercise ordinary history reload and renderer receipt discovery after an
    # independent child append, retaining the actual copied prefix bytewise.
    append_scalar_rows(second_metrics / "history.csv", columns, [
        {**template, "epoch": 301, "train_loss_total": 1.2,
         "train_losses.zeta": .8, "train_losses.alpha": .4}])
    assert (second_metrics / "history.csv").read_bytes().startswith(first_history_bytes)
    assert first_history.read_bytes() == first_history_bytes
    rows = read_training_history(second_metrics / "history.csv")
    captured.clear()
    identity = json.loads((second_run / "configs/experiment_identity.json").read_text())["provider_identity"]
    _render_loss_curves(rows, second_run / "plots/training", "field_score",
                        NativeProvider(second_recipe).loss_metadata(), identity,
                        metadata_output=second_metrics, separate_totals=True)
    figure = captured[0]
    total_panel = figure["titles"].index("Total TRAIN loss")
    assert [list(values) for values in figure["epochs"][total_panel][:3]] == [
        list(range(1, 201)), list(range(201, 301)), [301]]
    assert list(figure["lines"][total_panel][1]) == [.9000000000000001] * 100
    assert list(figure["lines"][total_panel][2]) == [1.2]
    metadata = json.loads((second_metrics / "loss_curves_metadata.json").read_text())
    assert [interval["training_loss_order"] for interval in metadata["recording_definition_intervals"]] == [
        ["zeta", "alpha"], ["zeta", "alpha"], ["zeta", "alpha"]]
    assert [interval["term_definitions"] for interval in metadata["recording_definition_intervals"]] == [
        json.loads(original_definitions)["terms"], json.loads(first_definitions)["terms"],
        NativeProvider(second_recipe).loss_metadata()]
