"""Check Round 7's exact epoch restart across independent Python processes."""

import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from honf_inverse_core.assembly.local_training import _equal_tree
from honf_inverse_core.assembly.multiregion_fit import fit_multiregion, resolved_configuration
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, DEFINITION_PATH
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all
from honf_runtime.scalar_history import read_scalar_rows

TERMS = (("motion_change", 1.0), ("physical_bias", 0.5), ("choice_regret", 0.25))


class Provider:
    normalization = {"field_scale": [1.5, 2.0]}
    provider = {"sizes": {"training": 35, "monitoring": 4, "training_diagnostic": 4},
                "sampling": "saved state for training, fixed inputs for both review panels"}

    def __init__(self):
        self.generator = torch.Generator().manual_seed(37)
        self.visits = 0

    def size(self, split):
        return self.provider["sizes"][split]

    def batch(self, split, indices, *, epoch, device):
        if split == "training":
            self.visits += len(indices)
            draw = torch.randn(len(indices), generator=self.generator)
            bump = epoch / 10 + random.random() + np.random.random()
        else:
            assert epoch == 0
            draw = indices.float() / 10
            bump = float(split == "monitoring")
        values = torch.stack((indices.float() / 35, draw, torch.full_like(draw, bump)), dim=-1)
        return {"features": values.to(device), "index": indices.to(device),
                "choice_label": torch.full((len(indices),), split != "monitoring", dtype=torch.bool, device=device)}

    def state_dict(self):
        return {"generator": self.generator.get_state(), "visits": self.visits}

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"])
        self.visits = state["visits"]


def objective(model, batch):
    inputs, indices = batch["features"], batch["index"]
    prediction = model(inputs).squeeze(-1)
    # The objective's mapping order is intentionally different from the saved accumulation order.
    return {
        "choice_regret": (prediction.square(), (indices % 3 != 0) & batch["choice_label"]),
        "motion_change": ((prediction - inputs[:, 0]).square(), indices >= 0),
        "physical_bias": ((prediction + inputs[:, 1]).square(), indices % 2 != 0),
    }


def _run_process(run, stop, *, resume=False):
    source = str(Path(__file__).resolve().parents[1] / "src")
    environment = dict(os.environ, MPLBACKEND="Agg")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (source, environment.get("PYTHONPATH"))))
    args = [sys.executable, __file__, str(run), str(stop)]
    if resume:
        args.append("resume")
    process = subprocess.run(args, env=environment, capture_output=True, text=True, timeout=90)
    assert process.returncode == 0, process.stderr


def test_multiregion_fresh_process_recovery(tmp_path):
    continuous = tmp_path / "Continuous_Multi_Region"
    resumed = tmp_path / "Resumed_Multi_Region"
    _run_process(continuous, 2)
    _run_process(resumed, 1)
    for name in (CONFIG_PATH, DEFINITION_PATH, "configs/provider.json"):
        path = resumed / name
        value = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(value, sort_keys=True, indent=4) + "\n", encoding="utf-8")

    table = resumed / "metrics/history.csv"
    prefix = table.read_bytes()
    full_line = prefix.splitlines()[-1]
    with table.open("ab") as stream:
        stream.write(b"2," + full_line.partition(b",")[2] + b"\r\n3,")
    # Model the window between committing latest and replacing its diagnostic selector.
    best = resumed / "checkpoints/best.pt"
    assert best.samefile(resumed / "checkpoints/latest.pt")
    best.unlink()

    _run_process(resumed, 2, resume=True)
    assert table.read_bytes().startswith(prefix)
    definitions = json.loads((resumed / DEFINITION_PATH).read_text(encoding="utf-8"))
    names = [name for name, _ in TERMS]
    assert definitions["total_accumulation_order"] == names
    for kind, file in (("training", "history"), ("validation", "validation")):
        left, right = (run / f"metrics/{file}.csv" for run in (continuous, resumed))
        assert left.read_bytes() == right.read_bytes()
        with right.open(newline="", encoding="utf-8") as stream:
            assert next(csv.reader(stream)) == [col["name"] for col in definitions[f"{kind}_columns"]]
    for row in read_scalar_rows(table):
        assert float(row["total"]) == sum(float(row[name]) * weight for name, weight in TERMS)
    assert len(list(table.parent.glob("history.recovery_*.csv"))) == 1
    assert best.is_file()
    selector = load_trusted_checkpoint(best)
    assert selector["epoch"] in (1, 2)
    assert selector["best"]["partition"] == "training_diagnostic"
    held = read_scalar_rows(resumed / "metrics/validation.csv")
    assert all(bool(row["total"]) == (row["partition"] == "training_diagnostic") for row in held)

    left, right = (load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (continuous, resumed))
    assert _equal_tree(left, right)
    assert right["provider_state"]["visits"] == right["counters"]["base_visits"] == 70
    assert right["epoch"] == right["scheduler"]["epoch"] == right["sampler"]["epoch"] == 2
    assert "history" not in right
    initial = load_trusted_checkpoint(resumed / "checkpoints/initial.pt")
    assert initial["epoch"] == 0 and not _equal_tree(initial["model"], right["model"])
    for suffix in ("", "_initial", "_paused"):
        with Image.open(resumed / f"logs/loss_curves{suffix}.png") as preview:
            preview.verify()
        assert (resumed / f"logs/loss_curves{suffix}.pdf").read_bytes().startswith(b"%PDF")


if __name__ == "__main__":
    run, stop = Path(sys.argv[1]), int(sys.argv[2])
    resume = len(sys.argv) > 3
    torch.set_num_threads(1)
    if resume:
        config = json.loads((run / CONFIG_PATH).read_text(encoding="utf-8"))
    else:
        config = resolved_configuration(configuration="Multi_Region_Recovery", seed=1, bank="synthetic",
                                        dimensions={"input": 3}, parents=[], technical=True)
    seed_all(config["seed"])
    model = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Dropout(0.25), torch.nn.Linear(8, 1))
    fit_multiregion(model, objective, Provider(), terms=TERMS, config=config, run=run, resume=resume,
                    stop_after=stop, disable_progress=True)
