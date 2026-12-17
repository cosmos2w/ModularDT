"""Exercise actual response fitting, scalar recording and restoration across processes."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from honf_inverse_core.assembly.local_training import _equal_tree
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, DEFINITION_PATH, _epoch, fit_response
from honf_inverse_core.assembly.response_recording import TERMS, recording_definitions, total
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all
from honf_runtime.scalar_history import append_scalar_rows, read_scalar_rows


def _split():
    def source(start, values, field, operation, bands):
        return {
            "base": torch.arange(start, start + len(values)),
            "value": torch.tensor(values, dtype=torch.float32)[:, None],
            "field_eligible": torch.tensor(field, dtype=torch.bool),
            "operation_eligible": torch.tensor(operation, dtype=torch.bool),
            "bands_eligible": torch.tensor(bands, dtype=torch.bool),
        }

    return (
        source(0, [1, 3], [1, 1], [0, 1], [0, 0]),
        source(2, [2, 4, 6, 8, 10], [1, 0, 1, 0, 1], [0, 0, 1, 1, 0], [1, 0, 0, 0, 1]),
    )


def _eligible(packed):
    return tuple({term: source[f"{term}_eligible"] for term in TERMS} for source in packed)


def _values(response, batch):
    result = {}
    for weight, term in enumerate(TERMS, 1):
        mask = batch[f"{term}_eligible"]
        result[term] = torch.where(mask, weight * response, float("nan"))
        result[f"{term}_eligible"] = mask
    return result


def test_uneven_response_sources_have_equal_weight_and_full_coverage():
    packed = _split()
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    seen, gradients = [], []

    def record_gradient(optimizer, args, kwargs):
        gradients.append(model.weight.grad.item())

    optimizer.register_step_pre_hook(record_gradient)

    def loss(model, batch):
        seen.extend(batch["base"].tolist())
        return _values(model(batch["value"]).flatten(), batch)

    definitions = recording_definitions()
    masks = tuple(torch.stack(list(source.values()), dim=1) for source in _eligible(packed))
    row = _epoch(
        model,
        loss,
        packed,
        (2, 5),
        batch_size=3,
        definitions=definitions,
        optimizer=optimizer,
        generator=torch.Generator().manual_seed(0),
        masks=masks,
        gradient_clip=1000,
    )
    assert sorted(seen) == list(range(7))
    assert row["factual_visited"] == 2 and row["paired_visited"] == 5
    assert row["paired_unlabelled"] == 1 and row["paired_bands_eligible"] == 2
    assert (row["field"], row["operation"], row["bands"], row["total"]) == (8.0, 20.0, 36.0, 46.0)
    assert sum(gradients) / 3 == pytest.approx(23.0)


def _worker(run, stop, resume):
    torch.set_num_threads(1)
    config = {
        "configuration": "Aligned_Member_Response_Fixture",
        "seed": 1,
        "batch_size": 3,
        "total_epochs": 2,
        "warmup_epochs": 1,
        "checkpoint_every_epochs": 1,
        "validation_every_epochs": 2,
        "inputs": {"factual": "fixture_factual", "paired": "fixture_paired"},
    }
    if resume:
        config = json.loads((run / CONFIG_PATH).read_text())
    seed_all(config["seed"])
    model = nn.Sequential(nn.Linear(1, 4), nn.SiLU(), nn.Dropout(0.3), nn.Linear(4, 1))
    packed = _split()
    visited = []

    def loss(model, batch):
        response = model(batch["value"]).flatten()
        if model.training:
            visited.append(batch["base"].tolist())
            response = response + 0.01 * (random.random() + np.random.random())
        return _values(response.square(), batch)

    fit_response(
        model,
        loss,
        train=packed,
        validation=packed,
        run=run,
        config=config,
        train_eligible=_eligible(packed),
        normalization={"fields": np.array([1.0, 2.0]), "operations": torch.tensor([3.0])},
        resume=resume,
        stop_after=stop,
        disable_progress=True,
    )
    with (run / "fixture_visits.jsonl").open("a") as stream:
        for batch in visited:
            print(json.dumps(batch), file=stream)


def test_response_fresh_process_resume(tmp_path):
    def invoke(run, stop, resume=False):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
        entry = Path(__file__).resolve()
        return subprocess.run(
            [sys.executable, str(entry), str(run), str(stop), str(int(resume))],
            env=environment,
            capture_output=True,
            check=False,
            text=True,
            timeout=120,
        )

    def train(run, stop, resume=False):
        process = invoke(run, stop, resume)
        assert process.returncode == 0, process.stderr

    full = tmp_path / "Uninterrupted_Member_Response"
    resumed = tmp_path / "Resumed_Member_Response"
    train(full, 2)
    train(resumed, 1)
    history = resumed / "metrics/history.csv"
    validation = resumed / "metrics/validation.csv"
    original_prefix = history.read_bytes()
    definitions = recording_definitions()
    (first_row,) = read_scalar_rows(history)
    columns = tuple(item["name"] for item in definitions["training_columns"])
    append_scalar_rows(history, columns, [dict(first_row, epoch=2)])
    with history.open("ab") as stream:
        stream.write(b"3,torn")
    validation.write_bytes(b"epoch,torn_header")
    first_milestone = resumed / "checkpoints/epoch_1.pt"
    assert first_milestone.samefile(resumed / "checkpoints/clean_stop.pt")
    first_milestone.unlink()
    for file in (CONFIG_PATH, DEFINITION_PATH):
        path = resumed / file
        value = json.loads(path.read_text(), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
        path.write_text(json.dumps(value, separators=(",", ":")))
    saved_config = (resumed / CONFIG_PATH).read_bytes()
    saved_definition = (resumed / DEFINITION_PATH).read_bytes()
    train(resumed, 2, resume=True)
    assert first_milestone.samefile(resumed / "checkpoints/clean_stop.pt")
    assert history.read_bytes().startswith(original_prefix)
    assert (resumed / CONFIG_PATH).read_bytes() == saved_config
    assert (resumed / DEFINITION_PATH).read_bytes() == saved_definition
    assert len(list(history.parent.glob("history.recovery_*.csv"))) == 1
    assert len(list(validation.parent.glob("validation.recovery_*.csv"))) == 1
    assert (full / "fixture_visits.jsonl").read_bytes() == (resumed / "fixture_visits.jsonl").read_bytes()

    checkpoints = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (full, resumed)]
    for key in checkpoints[0]:
        assert _equal_tree(checkpoints[0][key], checkpoints[1][key]), key
    assert checkpoints[1]["scheduler"] == {"epoch": 2, "learning_rate": 3e-5}
    assert checkpoints[1]["best"]["epoch"] == 2
    assert checkpoints[1]["updates"] == 6
    assert (resumed / "checkpoints/final.pt").samefile(resumed / "checkpoints/best.pt")
    for file, definition, epochs in (("history", "training", [1, 2]), ("validation", "validation", [2])):
        assert (full / f"metrics/{file}.csv").read_bytes() == (resumed / f"metrics/{file}.csv").read_bytes()
        rows = read_scalar_rows(resumed / f"logs/{file}.csv")
        assert [int(row["epoch"]) for row in rows] == epochs
        for row in rows:
            assert list(row) == [column["name"] for column in definitions[f"{definition}_columns"]]
            assert float(row["total"]) == total({name: float(row[name]) for name in TERMS}, definitions)
    for run in (full, resumed):
        for name in ("loss_curves", "loss_curves_initial"):
            with Image.open(run / f"logs/{name}.png") as image:
                image.load()
                assert np.asarray(image).std() > 0
            assert (run / f"logs/{name}.pdf").read_bytes().startswith(b"%PDF")

    incompatible = json.loads(saved_definition)
    recording = incompatible["training_columns"]
    recording[1], recording[2] = recording[2], recording[1]
    recording[1]["unit"] = "changed unit"
    recording[-1]["name"] = "saved_fixture_column"
    (resumed / DEFINITION_PATH).write_text(json.dumps(incompatible))
    mismatch = invoke(resumed, 2, resume=True)
    assert mismatch.returncode != 0
    assert "Incompatible recording definitions" in mismatch.stderr
    assert "'added': ['gradient_norm']" in mismatch.stderr
    assert "'missing': ['saved_fixture_column']" in mismatch.stderr
    assert "'reordered': True" in mismatch.stderr
    assert "'changed': {'field'" in mismatch.stderr


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])))
