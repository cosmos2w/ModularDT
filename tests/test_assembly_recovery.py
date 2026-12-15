"""Opt-in integration test on an existing local TRAIN bank. Retain evidence outside the checkout."""

import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
import torch

from honf_runtime.compat import load_trusted_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def assert_equal_state(left, right, path="checkpoint"):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=lambda detail: f"{path}: {detail}")
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=path)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            assert_equal_state(left[key], right[key], f"{path}/{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right)):
            assert_equal_state(a, b, f"{path}/{i}")
    else:
        assert left == right, path


def run_segment(bank, path, configuration, stop, device, resume=False):
    cmd = [
        sys.executable,
        "-u",
        "tools/thermal_query_assembly.py",
        "--bank",
        str(bank),
        "--device",
        device,
        "fit",
        "--configuration",
        configuration,
        "--run",
        str(path),
        "--stop-after",
        str(stop),
        "--audit-draws",
    ]
    if resume:
        cmd.append("--resume")
    (path / "logs").mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with (path / "logs/console.log").open("a") as stream:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, file=stream, end="", flush=True)
            print(line, end="", flush=True)
        assert process.wait() == 0, path
    return perf_counter() - start


@pytest.mark.skipif(
    not os.getenv("ASSEMBLY_BANK") or not os.getenv("ASSEMBLY_RUNS"),
    reason="Requires an explicit local bank and new qualification output directory",
)
@pytest.mark.parametrize("route", ["Joint_Context_Flow", "Shared_Query_Assembly"])
def test_real_assembly_resume(route):
    bank, root = Path(os.environ["ASSEMBLY_BANK"]), Path(os.environ["ASSEMBLY_RUNS"])
    device = os.environ.get("ASSEMBLY_DEVICE", "cpu")
    name = route + "_HONF"
    direct, split = root / name, root / (name + "_Resume")
    assert not direct.exists() and not split.exists()
    timings = [run_segment(bank, direct, name, 2, device), run_segment(bank, split, name, 1, device)]
    prefix = (split / "metrics/history.csv").read_bytes()

    # Reformat mappings in the test fixture only. All ordered definitions must survive.
    def reverse(pairs):
        return dict(reversed(pairs))

    for filename in ("resolved_config.json", "metric_definitions.json"):
        path = split / "configs" / filename
        path.write_text(json.dumps(json.loads(path.read_text(), object_pairs_hook=reverse)))
    timings.append(run_segment(bank, split, name, 2, device, resume=True))
    assert (split / "metrics/history.csv").read_bytes().startswith(prefix)
    assert (direct / "metrics/history.csv").read_bytes() == (split / "metrics/history.csv").read_bytes()
    for filename in ("resolved_config.json", "metric_definitions.json"):
        assert json.loads((direct / "configs" / filename).read_text()) == json.loads(
            (split / "configs" / filename).read_text()
        )
    for relative in ("checkpoints/latest.pt", "evaluations/draws_1.pt", "evaluations/draws_2.pt"):
        assert_equal_state(load_trusted_checkpoint(direct / relative), load_trusted_checkpoint(split / relative))
    for path in (direct, split):
        for suffix in (".pdf", ".png"):
            for stem in ("loss_curves", "loss_curves_initial"):
                assert (path / "logs" / (stem + suffix)).stat().st_size > 0
    (root / f"{name}_recovery.json").write_text(
        json.dumps(
            {
                "configuration": name,
                "process_seconds": timings,
                "completed_epoch": 2,
                "equal": [
                    "checkpoint including optimizer, scheduler, provider and RNG",
                    "draws and masks",
                    "ordered loss definitions",
                    "CSV bytes",
                    "unchanged prefix",
                ],
            },
            indent=2,
        )
    )
