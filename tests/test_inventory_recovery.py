"""Check the ordered likelihood and flow histories across a real process boundary."""

import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from PIL import Image

from honf_inverse_core.assembly.inventory_fit import train
from honf_inverse_core.assembly.inventory_sampling import PacketSampler
from honf_inverse_core.assembly.local_training import _equal_tree
from honf_runtime.compat import load_trusted_checkpoint

from test_inventory_flow import fixture


class RecoveryProvider:
    bank = "inventory_recovery_fixture"
    dimensions = dict(member_dim=10, global_dim=35, group_dim=8, address_dim=11)
    provider = dict(families=["technical_source"], role="technical qualification")
    normalization = dict(coordinate_scales=[[.5, .25, .15]] * 13)
    draws_per_family = 8

    def __init__(self):
        info = dict(family="technical_source", start="continuous", primary=True, joint=True,
                    several=True, rare=False, multiple=True, preservation=False)
        self.sampler = PacketSampler([info], [[[0, 1], [2]]], seed=2, split=0)
        torch.manual_seed(9876)
        self.inputs = fixture()[1]

    def state_dict(self):
        return self.sampler.state_dict()

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state)

    def size(self, split):
        return int(split != "training_diagnostic")

    def batches(self, split, order, batch_size, device):
        if split == "training":
            sampler = self.sampler
        else:
            sampler = RecoveryProvider().sampler
        sample = sampler.draw(order, 13)
        size = len(sample["answer"])
        zero = torch.zeros(size, dtype=torch.long)
        mask = torch.zeros(size, 13, 3, dtype=torch.bool)
        mask[torch.arange(size), sample["answer"], 0] = True
        mask[:, 3, 0] = True
        event = dict(hold=zero, inventory=zero, survivors=zero + 12, occupancy=zero, power_activity=zero,
                     active=mask, final=self.inputs["present"])
        p = torch.diag_embed(mask.transpose(1, 2).float())
        s = p.clone() * .2
        s[:, 0, 3, 3] = -.2
        yield dict(source=self.inputs, event=event, reference=torch.zeros(size, 13, 3),
                   target=mask.float() * .3, noise=torch.from_numpy(sample["noise"]),
                   time=torch.from_numpy(sample["time"]), projector=p, schedule=s)


def _process(run, stop, resume=False):
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    base = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = os.pathsep.join([str(base / "src"), str(base / "Case_ThermalChannel/src")])
    args = [sys.executable, __file__, str(run), str(stop)] + (["resume"] if resume else [])
    subprocess.run(args, check=True, env=env, timeout=120)


def test_inventory_fresh_process(tmp_path):
    continuous, restart = tmp_path / "continuous", tmp_path / "restart"
    _process(continuous, 2)
    _process(restart, 1)
    prefix = (restart / "metrics/history.csv").read_bytes()
    for path in (restart / "configs").glob("*.json"):
        value = json.loads(path.read_text())
        path.write_text(json.dumps(dict(reversed(list(value.items()))), sort_keys=True))
    _process(restart, 2, True)
    assert (restart / "metrics/history.csv").read_bytes().startswith(prefix)
    for file in ("history.csv", "validation.csv"):
        assert (restart / "metrics" / file).read_bytes() == (continuous / "metrics" / file).read_bytes()
    saved = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (continuous, restart)]
    assert _equal_tree(*saved)
    assert saved[1]["provider_state"]["visits"] == 2
    assert saved[1]["counters"]["optimizer_updates"] == 2
    assert (restart / "logs/loss_curves_initial.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(restart / "logs/loss_curves.png") as image:
        image.verify()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    resume = len(sys.argv) > 3
    recipe = (json.loads((path / "configs/resolved_config.json").read_text()) if resume
              else dict(configuration="Routed_Path_Flow", seed=2))
    train(RecoveryProvider(), recipe["configuration"], recipe["seed"], path, device=torch.device("cpu"),
          stop_after=int(sys.argv[2]), resume=resume, technical=True, disable_progress=True)
