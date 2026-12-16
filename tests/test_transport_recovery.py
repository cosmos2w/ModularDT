"""Definition checks and a public, real-process qualification with prepared Thermal data."""

import csv
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from honf_inverse_core.assembly.local_training import _definition_diff, _equal_tree
from honf_inverse_core.assembly.transport_network import INITIAL, MEMBER
from honf_inverse_core.assembly.transport_recording import definitions
from honf_runtime.compat import load_trusted_checkpoint


def test_recording_detects_changed_semantics_and_order():
    saved = definitions()
    assert not _definition_diff(saved, json.loads(json.dumps(saved, sort_keys=True)))
    incoming = deepcopy(saved)
    columns = incoming["training_columns"]
    columns[3]["unit"] = "other units"
    columns[1], columns[2] = columns[2], columns[1]
    columns[-1]["name"] = "new_column"
    difference = _definition_diff(saved, incoming)["training_columns"]
    assert difference["added"] == ["new_column"] and difference["missing"] == ["joint_variance"]
    assert difference["reordered"] and "task" in difference["changed"]


def _rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify_recovery(uninterrupted, resumed):
    left, right = (load_trusted_checkpoint(path / "checkpoints/latest.pt") for path in (uninterrupted, resumed))
    assert left.keys() == right.keys()
    for key in left:
        assert _equal_tree(left[key], right[key]), key
    assert left["epoch"] == 3 and left["schedule_age"] == 101 and left["best"]["epoch"] == 2
    for epoch in (1, 2, 3):
        original, restored = (
            load_trusted_checkpoint(path / f"metrics/draws_{epoch:04d}.pt")["batches"]
            for path in (uninterrupted, resumed)
        )
        assert _equal_tree(original, restored)
    assert any(g["family"] == "joint" for batch in original for g in batch["keys"])
    for table, expected in (("history", [1, 2, 3]), ("validation", [2])):
        original, restored = [_rows(path / f"metrics/{table}.csv") for path in (uninterrupted, resumed)]
        assert list(original[0]) == list(restored[0])
        assert [int(r["epoch"]) for r in restored] == expected
        assert all(int(row["eligible"]) > 0 for row in original)
        for before, after in zip(original, restored, strict=True):
            assert {k: v for k, v in before.items() if not k.endswith("_seconds")} == {
                k: v for k, v in after.items() if not k.endswith("_seconds")
            }
    for run in (uninterrupted, resumed):
        for suffix in ("", "_initial"):
            path = run / f"logs/loss_curves{suffix}.png"
            with Image.open(path) as image:
                image.load()
                assert np.asarray(image).std() > 0
            assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
        assert all((run / f"logs/{x}.csv").is_symlink() for x in ("history", "validation"))
    return {
        "equal_checkpoint_keys": list(left),
        "exact_draws": True,
        "exact_non_timing_columns": True,
        "curriculum_ages": [99, 100, 101],
        "validation_epoch": 2,
        "epochs_trained": 6,
    }


def qualify(root, source_flags, device):
    entry = Path(__file__).resolve().parents[1] / "tools/thermal_transport.py"
    common = [sys.executable, "-u", str(entry), "--device", device]
    uninterrupted = root / "Uninterrupted_Member_Recovery"
    resumed = root / "Resumed_Member_Recovery"

    def train(path, stop, *, resume=False, configuration=MEMBER):
        args = [*common, "fit", "--run", str(path), "--stop-after", str(stop)]
        if resume:
            args += ["--resume"]
        else:
            args += [*source_flags, "--configuration", configuration, "--qualification-start", "98"]
        subprocess.run(args, check=True)

    train(uninterrupted, 3)
    train(resumed, 2)
    history = resumed / "metrics/history.csv"
    prefix = history.read_bytes()
    for file in ("resolved_config.json", "metric_definitions.json"):
        path = resumed / "configs" / file
        value = json.loads(path.read_text(), object_pairs_hook=lambda pairs: dict(reversed(pairs)))
        path.write_text(json.dumps(value, separators=(",", ":")))
    train(resumed, 3, resume=True)
    assert history.read_bytes().startswith(prefix)
    result = verify_recovery(uninterrupted, resumed)
    masked = root / "Masked_Initial_Recovery"
    train(masked, 1, configuration=INITIAL)
    assert int(_rows(masked / "metrics/history.csv")[0]["calls"]) == 320
    result["epochs_trained"] += 1
    result["masked_control"] = INITIAL
    (root / "recovery.json").write_text(json.dumps(result, indent=2))


@pytest.mark.skipif("HONF_TRANSPORT_QUALIFICATION" not in os.environ, reason="Explicit real-data qualification only")
def test_transport_public_recovery():
    config = json.loads(Path(os.environ["HONF_TRANSPORT_QUALIFICATION"]).read_text())
    qualify(Path(config["root"]), config["source_flags"], config["device"])


def test_validation_has_only_the_realized_and_distribution_costs():
    from types import SimpleNamespace

    from channelthermal.inverse.transport_training import score_paths

    from honf_inverse_core.assembly.transport_objective import Reference
    from honf_inverse_core.assembly.transport_recording import total

    paths = [
        SimpleNamespace(
            cost=4.0, task=4.0, passed=False, initial_pass=False, failure="failed", states=[], motion=lambda _: 0.0
        )
    ] * 2
    terms, _, _ = score_paths(
        paths, [SimpleNamespace(pair_id=None)], [Reference((), np.array([]), 0, 1.0, 1.0)], 4, training=False
    )
    definition = definitions()
    terms.update(epoch=100, age=100, total=total(terms, definition, validation=True))
    assert terms["total"] == 4.0
    assert set(terms) == {col["name"] for col in definition["validation_columns"]}


def test_actions_on_first_record_before_scalar_history(tmp_path):
    from types import SimpleNamespace

    from channelthermal.inverse.transport_training import TransportProvider

    members = np.arange(6).reshape(2, 3)
    action = SimpleNamespace(mean=members, sample=members + 1)
    state = SimpleNamespace(members=members, stage=0, observation=SimpleNamespace(work={"native_union_rows": 160}))
    path = SimpleNamespace(
        request=SimpleNamespace(count=2),
        states=[state],
        actions=[action],
        noise=np.zeros((4, 2, 3)),
        failure="failed_at_next_read",
    )
    provider = SimpleNamespace(examples=[("pair_key", path)])
    TransportProvider.save_actions(provider, tmp_path, 1)
    with np.load(tmp_path / "metrics/actions/epoch_0001.npz") as history:
        np.testing.assert_array_equal(history["states"][0, 0], members)
        np.testing.assert_array_equal(history["sample"][0, 0], action.sample)
        assert np.isnan(history["states"][0, 1]).all()
        assert history["native_union_rows"].sum() == 160


def test_reaffirming_a_milestone_on_resume_leaves_no_extra_link(tmp_path):
    from honf_inverse_core.assembly.local_training import _snapshot_alias

    latest, milestone = tmp_path / "latest.pt", tmp_path / "epoch_0100.pt"
    latest.write_bytes(b"committed")
    _snapshot_alias(latest, milestone)
    _snapshot_alias(latest, milestone)
    assert milestone.samefile(latest)
    assert not milestone.with_suffix(".tmp").exists()
