"""Run the same curriculum through uninterrupted and fresh-process restoration paths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from honf_inverse_core.assembly.local_objective import LocalBatch
from honf_inverse_core.assembly.local_training import _definition_diff, _equal_tree, fit_local, local_recipe
from honf_inverse_core.assembly.local_types import LocalInitial, LocalPublic, LocalSpec
from honf_runtime.compat import load_trusted_checkpoint


class Fixture:
    spec = LocalSpec(2, 3, 2, 2, 2, 2)
    fit_ids = ("fit_one", "fit_two", "fit_three", "fit_four")
    dev_ids = ("dev_one", "dev_two")
    fit_views = (((0, 1), (2, 3), (4,), (5, 6), (7,)),) * len(fit_ids)
    validation_views = (0, 1)

    def __init__(self):
        self.public_normalization = {"coordinates": [1.0, 2.0], "fields": [3.0, 4.0]}
        self.training_normalization = {}

    def batch(self, rows, views, rng, *, split="fit"):
        count = len(rows)
        positions = torch.tensor([[[0.0, 0.0], [0.5, 0.25], [0.9, 1.0]]]).expand(count, -1, -1)
        fields = torch.as_tensor(rng.normal(size=(count, 3, 2)), dtype=torch.float32)
        times = torch.as_tensor(rng.uniform(size=count), dtype=torch.float32)
        observed = torch.zeros_like(fields, dtype=torch.bool)
        observed[:, 0, 0] = True
        valid = torch.ones_like(observed)
        valid[:, 2, 1] = False
        free = torch.ones((count, 2, 3), dtype=torch.bool)
        free[:, 0, -1] = False
        member_type = torch.tensor([[0, 1]]).expand(count, -1)
        members = torch.as_tensor(rng.normal(size=(count, 2, 3)), dtype=torch.float32)
        target = members + 0.25
        target[:, 0, -1] = 0.4
        members[:, 0, -1] = 0.4
        public = LocalPublic(
            terms=torch.tensor([[row, view] for row, view in zip(rows, views)], dtype=torch.float32)[:, None],
            term_mask=torch.ones((count, 1), dtype=torch.bool),
            support=torch.tensor([[[1.0], [-1.0], [0.0]]]).expand(count, -1, -1),
            global_terms=torch.zeros((count, 1), dtype=torch.bool),
            positions=positions,
            measure=torch.full((count, 3), 1 / 3),
            observed=observed,
            values=torch.where(observed, fields, 0.0),
            member_types=member_type,
            active=torch.ones((count, 2), dtype=torch.bool),
            fixed=torch.where(free, 0.0, members),
            free=free,
            condition=torch.tensor([[0.5, 1.0]]).expand(count, -1),
        )
        return LocalBatch(
            public,
            LocalInitial(members, fields),
            target,
            0.75 * fields,
            valid,
            times,
            torch.ones(count),
            base_center_trials=torch.tensor([row + 2 for row in rows]),
            base_attribute_trials=torch.tensor([view % 2 + 1 for view in views]),
        )

    @staticmethod
    def geometry_penalty(provisional, public):
        return (provisional[..., :2].abs() - 1.0).clamp_min(0.0).amax(dim=(1, 2))


def _run_process(output, stop, *, resume=False):
    variables = dict(os.environ)
    source = str(Path(__file__).resolve().parents[1] / "src")
    variables["PYTHONPATH"] = os.pathsep.join(filter(None, (source, variables.get("PYTHONPATH"))))
    command = [sys.executable, __file__, str(output), str(stop)]
    if resume:
        command.append("resume")
    subprocess.run(command, env=variables, check=True, capture_output=True, text=True)


def test_local_fresh_process_recovery(tmp_path):
    continuous, resumed = (tmp_path / name for name in ("Continuous_Assembly", "Restored_Assembly"))
    _run_process(continuous, 3)
    _run_process(resumed, 1)
    _run_process(resumed, 3, resume=True)
    for name in ("history.csv", "validation.csv"):
        assert (continuous / "metrics" / name).read_bytes() == (resumed / "metrics" / name).read_bytes()
    first, second = (load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (continuous, resumed))
    assert first["epoch"] == second["epoch"] == 3
    assert first["provider"]["family_count"] == second["provider"]["family_count"] == 5
    assert _equal_tree(first, second)
    assert (resumed / "logs/loss_curves.png").is_file()


def test_recording_order_and_semantics_are_distinguished():
    before = [
        {"name": "epoch", "unit": "epoch"},
        {"name": "common", "unit": "objective"},
        {"name": "obsolete", "unit": "scalar"},
    ]
    after = [
        {"name": "common", "unit": "standardized velocity"},
        {"unit": "epoch", "name": "epoch"},
        {"name": "new", "unit": "scalar"},
    ]
    diff = _definition_diff({"training_columns": before}, {"training_columns": after})["training_columns"]
    assert diff["added"] == ["new"] and diff["missing"] == ["obsolete"] and diff["reordered"]
    assert list(diff["changed"]) == ["common"]


if __name__ == "__main__":
    run, stop = Path(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(1)
    resume = len(sys.argv) > 3
    if resume:
        config = json.loads((run / "configs/resolved_config.json").read_text())
    else:
        config = local_recipe("Physical_Field_Assembly", {"membership": "local recovery fixture"})
        config.update(
            batch_size=2,
            validation_period=2,
            curriculum=[{"start": 1, "families": 1}, {"start": 2, "families": 4}, {"start": 3, "families": 5}],
        )
    fit_local(run, Fixture(), config, stop_after=stop, resume=resume, progress=False)
