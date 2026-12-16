"""Exercise the curriculum boundary and CSV append order in independent Python processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from channelthermal.inverse.constrained_data import ConstrainedProvider
from honf_inverse_core.assembly.local_training import _equal_tree, constrained_recipe, fit_local
from honf_runtime.compat import load_trusted_checkpoint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "diagnostics/generated"
BANK = DATA / "2026-12-15_Round-1_Query_Guided_Assembly__query-guided-self-assembly"
SUPPORT = DATA / "2026-12-16_Round-2_Local_Field_Assembly__query-guided-self-assembly/support"


class CurriculumBoundary(ConstrainedProvider):
    """Exercise the actual final early and first late curriculum choices in two fixture epochs."""

    def _visits_for_epoch(self, epoch):
        return super()._visits_for_epoch(499 + epoch)


def run_fixture(run, stop):
    torch.set_num_threads(1)
    config_file = run / "configs/resolved_config.json"
    resume = config_file.exists()
    if resume:
        config = json.loads(config_file.read_text())
    else:
        config = constrained_recipe("Residual_Field_Assembly", {"fixture": "curriculum boundary"})
        config["validation_period"] = 1
    provider = CurriculumBoundary(BANK, SUPPORT, seed=config["input_seed"])
    fit_local(run, provider, config, stop_after=stop, resume=resume, progress=False)
    visits = provider.visit_records()
    assert any(row["family"] == "aggregate" for row in visits) == (stop == 2)


@pytest.mark.skipif(not (SUPPORT / "membership.csv").is_file(), reason="Requires the original Thermal inverse fixture")
def test_constrained_fresh_process_recovery(tmp_path):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(str(ROOT / name) for name in ("src", "Case_ThermalChannel/src")),
    )
    continuous, restarted = tmp_path / "Continuous_Revision", tmp_path / "Restored_Revision"
    for run, stop in ((continuous, 2), (restarted, 1), (restarted, 2)):
        subprocess.run([sys.executable, __file__, str(run), str(stop)], env=env, check=True)
        if stop == 1:
            for name in ("resolved_config.json", "metric_definitions.json"):
                path = run / "configs" / name
                config = json.loads(path.read_text())
                path.write_text(json.dumps(dict(reversed(list(config.items()))), indent=4))
    checkpoints = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (continuous, restarted)]
    assert _equal_tree(*checkpoints)
    for name in ("history.csv", "validation.csv", "exposures_0002.json"):
        assert (continuous / "metrics" / name).read_bytes() == (restarted / "metrics" / name).read_bytes()
    for suffix in ("png", "pdf"):
        assert (restarted / "logs" / f"loss_curves.{suffix}").is_file()


if __name__ == "__main__":
    run_fixture(Path(sys.argv[1]), int(sys.argv[2]))
