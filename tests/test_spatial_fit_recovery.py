"""Exercise the spatial objective, partial batches and CSV recovery in fresh processes."""

import csv
from collections import OrderedDict
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from honf_inverse_core.assembly.inventory_decisions import TERMS
from honf_inverse_core.assembly.local_training import _equal_tree
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, DEFINITION_PATH
from honf_inverse_core.assembly.spatial_fit import restore_model, train
from honf_inverse_core.assembly.spatial_network import restore_model as build_model
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.scalar_history import read_scalar_rows

from test_inventory_flow import example_source, fixture


class RecoveryProvider:
    configuration = "Compiled_Moment_Flow"
    draws_per_family = 8
    strata = ("simple", "contrast")
    provider = {"source_role": "technical fixture"}
    normalization = {"coordinate_scales": [[.5, .25, .15]] * 13}

    def __init__(self):
        torch.manual_seed(80)
        self.inputs = fixture(1)[1]
        self.rng = np.random.default_rng(141)
        self.visit_count = 0

    def model(self):
        dimensions = dict(member_dim=10, global_dim=35, group_dim=8, address_dim=11, width=16, heads=4)
        return build_model(self.configuration, dimensions), dimensions

    def size(self, split):
        return 17 if split == "training" else 2

    def draw_epoch(self, split, order):
        rng = self.rng if split == "training" else np.random.default_rng(142)
        if split == "training":
            self.visit_count += len(order)
        visits = np.repeat(order, self.draws_per_family)
        noise = rng.standard_normal((len(visits), 13, 3), dtype=np.float32)
        time = rng.random(len(visits), dtype=np.float32)
        return visits, (noise, time)

    def batch(self, visits, random_inputs, left, right, device):
        sample = torch.as_tensor(visits[left:right])
        n = len(sample)
        inputs = {key: value.expand(n, *value.shape[1:]) for key, value in self.inputs.items()}
        choices = torch.zeros(n, dtype=torch.long)
        active = torch.zeros(n, 13, 3, dtype=torch.bool)
        active[torch.arange(n), sample % 6, 0] = True
        event = dict(hold=choices, inventory=choices, survivors=choices + 12, occupancy=choices,
                     power_activity=choices, active=active, final=inputs["present"])
        noise, time = random_inputs
        batch = dict(source=inputs, event=event, reference=torch.zeros(n, 13, 3), target=active.float() * .3,
                     noise=torch.from_numpy(noise[left:right]), time=torch.from_numpy(time[left:right]),
                     projector=torch.diag_embed(active.transpose(1, 2).float()))
        return batch, sample.remainder(2)

    def state_dict(self):
        return {"visit_count": self.visit_count, "rng": self.rng.bit_generator.state}

    def load_state_dict(self, state):
        self.visit_count = state["visit_count"]
        self.rng.bit_generator.state = state["rng"]

    def monitor_diagnostics(self, model, epoch):
        assert not model.training
        return {"monitor_age": epoch}


def _process(run, stop, *, resume=False, microbatch=5):
    root = Path(__file__).resolve().parents[1]
    environment = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root / "Case_ThermalChannel/src")))
    subprocess.run([sys.executable, __file__, str(run), str(stop), str(int(resume)), str(microbatch)],
                   check=True, env=environment, timeout=120)


def test_saved_spatial_objective_and_resume(tmp_path):
    continuous = tmp_path / "Uninterrupted_Spatial_Flow"
    resumed = tmp_path / "Resumed_Spatial_Flow"
    _process(continuous, 2)
    _process(resumed, 1)
    for file in (CONFIG_PATH, DEFINITION_PATH, "configs/provider.json"):
        path = resumed / file
        path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True, indent=4) + "\n")

    table = resumed / "metrics/history.csv"
    prefix = table.read_bytes()
    previous_measurement = prefix.splitlines()[-1]
    with table.open("ab") as stream:
        stream.write(b"2," + previous_measurement.partition(b",")[2] + b"\r\n3,")
    _process(resumed, 2, resume=True)
    assert table.read_bytes().startswith(prefix)
    assert len(list(table.parent.glob("history.recovery_*.csv"))) == 1

    saved_definitions = json.loads((resumed / DEFINITION_PATH).read_text())
    assert saved_definitions["total_accumulation_order"] == list(TERMS)
    for name, kind in (("history", "training"), ("validation", "validation")):
        before, after = (run / f"metrics/{name}.csv" for run in (continuous, resumed))
        assert before.read_bytes() == after.read_bytes()
        with after.open(newline="") as stream:
            assert next(csv.reader(stream)) == [col["name"] for col in saved_definitions[f"{kind}_columns"]]
        for row in read_scalar_rows(after):
            n = int(row["draws"])
            accumulated = sum(float(row[term] or 0.) * int(row[term + "_eligible"]) for term in TERMS)
            assert float(row["total"]) == pytest.approx(accumulated / n, abs=1e-12)
            assert int(row["simple_draws"]) + int(row["contrast_draws"]) == n
    assert [int(row["epoch"]) for row in read_scalar_rows(resumed / "metrics/validation.csv")] == [2, 2]

    left, right = [load_trusted_checkpoint(run / "checkpoints/latest.pt") for run in (continuous, resumed)]
    assert _equal_tree(left, right)
    assert right["counters"] == {"optimizer_updates": 4, "base_visits": 34}
    assert right["provider_state"]["visit_count"] == 34
    assert right["scheduler"]["epoch"] == right["sampler"]["epoch"] == right["epoch"] == 2
    generator, normalization = restore_model(resumed / "checkpoints/latest.pt")
    assert _equal_tree(generator.state_dict(), right["model"])
    assert normalization == right["normalization"]
    assert "history" not in right
    for suffix in ("", "_initial", "_paused"):
        assert (resumed / f"logs/loss_curves{suffix}.pdf").read_bytes().startswith(b"%PDF")
        with Image.open(resumed / f"logs/loss_curves{suffix}.png") as image:
            image.verify()


def test_reconditioning_permission_and_target_permutation(monkeypatch):
    from channelthermal.inverse import spatial_training
    from channelthermal.inverse.inventory_encoding import CAPACITY, CENTER, RANGE, SLOTS, encode_answer, source_arrays
    from honf_inverse_core.assembly.inventory_paths import apply_blocks, projectors

    source = dict(example_source(), source_id="current", power_mode="bounded", power_bounds=[5.5, 9.])
    original_envelope = dict(source, allowed_counts=[5], power_bounds=[7., 7.4])
    survivor_map = [0, 1, -1, 2, 3, 4]
    child = np.delete(source["members"], 2, axis=0)
    child[0, 0] += .02
    child[[0, 2], 2] += .60
    axes = np.zeros((6, 3), bool)
    axes[0, 0] = True
    axes[[0, 3], 2] = True
    edit = dict(source_id="current", survivor_map=survivor_map, birth_ids=[], mechanism="net_decrease",
                active_axes=axes.tolist(), members=child.tolist())
    answer = encode_answer(source, edit)
    reference = answer.pop("reference")
    displacement = answer.pop("displacement")
    scales = np.ones((SLOTS, 3))
    p, _ = projectors(answer["active"][None], answer["final"][None], [False], scales)
    data = spatial_training.SpatialTraining.__new__(spatial_training.SpatialTraining)
    data.events = {key: np.asarray(value)[None] for key, value in answer.items()}
    data.projector = p.astype(np.float32)
    data.target = displacement[None].astype(np.float32)
    data.reference = ((reference - CENTER) / RANGE)[None].astype(np.float32)
    data._prepared = {0: source}
    data._packet_cache = OrderedDict()
    data._packet_cache_limit = 1 << 20
    data._packet_cache_bytes = 0
    monkeypatch.setattr(spatial_training, "pack_condition", lambda prepared, _: source_arrays(prepared))
    visit = SimpleNamespace(source_index=0, group_index=5, hint_bias=0, condition=object(), edit_index=0,
                            stratum="reconditioning", realized_stratum="reconditioning", source_override=None)
    data._condition(visit)  # The same cache address must not leak the broader permissions.
    visit.source_override = original_envelope
    permutation = np.array([[2, 1, 0, *range(3, CAPACITY), CAPACITY]])
    noise = np.arange(SLOTS * 3, dtype=np.float32).reshape(1, SLOTS, 3)
    batch, _ = data.batch([visit], (permutation, noise, np.array([.3], dtype=np.float32)), 0, 1, "cpu")
    selected = batch["event"]
    inputs = batch["source"]
    assert selected["survivors"].item() == 0
    assert inputs["allowed"][0, 2, 0] and not inputs["allowed"][0, 2, 2]
    assert not inputs["allowed"][0, [0, 1, 3]].any()
    assert inputs["bounds"].tolist() == [[7., 7.4]]
    torch.testing.assert_close(selected["active"][0], torch.from_numpy(answer["active"][permutation[0]]))
    assert selected["power_activity"].item() == (1 << 2) + (1 << 3)
    torch.testing.assert_close(batch["noise"][0], torch.from_numpy(noise[0, permutation[0]]))
    torch.testing.assert_close(apply_blocks(batch["projector"], batch["target"]), batch["target"])
    torch.testing.assert_close(batch["target"][0], torch.from_numpy(displacement[permutation[0]].astype(np.float32)))


if __name__ == "__main__":
    run, stop, resume, microbatch = Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4])
    recipe = (json.loads((run / CONFIG_PATH).read_text()) if resume
              else {"bank": "spatial_fit_fixture", "capture": "fixed_test_source", "seed": 2})
    train(RecoveryProvider(), bank=recipe["bank"], capture=recipe["capture"], seed=recipe["seed"], run=run,
          device=torch.device("cpu"), stop_after=stop, resume=resume, technical=True, microbatch_sources=microbatch,
          disable_progress=True)
