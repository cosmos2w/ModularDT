"""Exercise exact fresh-process recovery against a captured Round 6 qualification bank."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from honf_inverse_core.assembly.local_training import _equal_tree
from honf_inverse_core.assembly.redesign_fit import PROVIDER_PATH
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, DEFINITION_PATH
from honf_runtime.compat import load_trusted_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def compare_recovered_runs(uninterrupted, resumed):
    """Check complete scientific state, ordered records, and the public curve view."""
    uninterrupted, resumed = Path(uninterrupted), Path(resumed)
    complete, split = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (uninterrupted, resumed)]
    for name in ("epoch", "model", "optimizer", "normalization", "provider", "sampler", "scheduler", "rng", "best", "updates"):
        assert _equal_tree(complete[name], split[name]), name
    for name in ("history", "validation"):
        first, second = [(run / f"metrics/{name}.csv").read_bytes() for run in (uninterrupted, resumed)]
        assert first == second, name
    for name in (CONFIG_PATH, DEFINITION_PATH, PROVIDER_PATH):
        first, second = [json.loads((run / name).read_text()) for run in (uninterrupted, resumed)]
        assert first == second, name
    for run in (uninterrupted, resumed):
        for suffix in ("", "_initial"):
            preview, master = (run / f"logs/loss_curves{suffix}.{extension}" for extension in ("png", "pdf"))
            assert preview.is_symlink() and master.is_symlink()
            with Image.open(preview) as image:
                image.verify()
            with master.open("rb") as stream:
                assert stream.read(5) == b"%PDF-"


def _reorder_objects(value):
    if isinstance(value, dict):
        return {key: _reorder_objects(value[key]) for key in reversed(value)}
    if isinstance(value, list):
        return [_reorder_objects(item) for item in value]
    return value


@pytest.mark.skipif(not os.getenv("HONF_REDESIGN_RECOVERY_BANK"), reason="needs the captured R6 qualification bank")
def test_fresh_process_recovers_the_saved_science_and_append_order(tmp_path):
    bank = Path(os.environ["HONF_REDESIGN_RECOVERY_BANK"]).resolve(strict=True)
    device = os.getenv("HONF_REDESIGN_RECOVERY_DEVICE", "cpu")
    direct = tmp_path / "Uninterrupted_Redesign_Physical_Fields"
    split = tmp_path / "Fresh_Process_Redesign_Physical_Fields"

    def invoke(run, epoch, *arguments):
        result = subprocess.run(
            [sys.executable, "tools/thermal_redesign_fit.py", "--run", str(run), "--device", device, "--stop-epoch",
             str(epoch), "--no-progress", *arguments], cwd=ROOT, capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout)["epoch"] == epoch

    science = ("--bank", str(bank), "--configuration", "Redesign_Physical_Fields", "--seed", "0", "--technical")
    invoke(direct, 2, *science)
    invoke(split, 1, *science)
    committed = (split / "metrics/history.csv").read_bytes()
    for name in (CONFIG_PATH, DEFINITION_PATH):
        path = split / name
        path.write_text(json.dumps(_reorder_objects(json.loads(path.read_text())), indent=3) + "\n")
    invoke(split, 2, "--resume")
    assert (split / "metrics/history.csv").read_bytes().startswith(committed)
    compare_recovered_runs(direct, split)
