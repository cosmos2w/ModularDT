"""Exercise the public CPU example in new processes without native case data."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from example_observation_response_fixture import _same
from honf_runtime.compat import load_trusted_checkpoint


PROJECT = Path(__file__).resolve().parents[1]
TOOL = PROJECT / "tools/example_field_response.py"
RECIPE = PROJECT / "configs/examples/analytic_field_response.json"
OUTPUT = Path("runs/field_response_example")


def run(directory, command, *options, recipe=RECIPE):
    directory.mkdir(exist_ok=True)
    environment = dict(os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
    result = subprocess.run([sys.executable, "-B", str(TOOL), command, "--device", "cpu",
                             "--recipe", str(recipe), *options],
                            cwd=directory, env=environment, text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout.splitlines()[-1])


def test_native_then_response_restart_preserves_adamw_streams_averages_and_history(tmp_path):
    uninterrupted, split = tmp_path / "full", tmp_path / "split"
    inspection = run(split, "inspect")
    plan = inspection["provider"]["factual_response"]
    assert inspection["train_cases"] == 6 and not (split / OUTPUT).exists()
    assert plan["branches"]["operating"]["pairs"] == 3
    assert plan["branches"]["structural"]["pairs"] == 6
    assert all(spec["source"] == "native_train_observations" for spec in plan["fields"].values())
    # One more joint epoch exercises recovery with nonempty response streams.
    settings = json.loads(RECIPE.read_text())
    settings["total_epochs"] = 3
    settings["execution"]["checkpoint_epochs"].append(3)
    recipe = tmp_path / "active_recovery.json"
    recipe.write_text(json.dumps(settings))
    args = ["--output", str(OUTPUT)]
    run(uninterrupted, "fit", *args, "--stop-after", "3", recipe=recipe)
    run(split, "fit", *args, "--stop-after", "1", recipe=recipe)
    resolved = OUTPUT / "configs/resolved_config.json"
    run(split, "fit", *args, "--resume", "latest", "--stop-after", "2", recipe=resolved)
    run(split, "fit", *args, "--resume", "latest", "--stop-after", "3", recipe=resolved)
    evaluation = run(split, "evaluate", *args, "--checkpoint", "latest", "--weights", "averaged", recipe=resolved)
    assert evaluation["field_score"] >= 0.
    runs = (uninterrupted / OUTPUT, split / OUTPUT)
    full, resumed = (load_trusted_checkpoint(p / "checkpoints/latest_model.pt", map_location="cpu") for p in runs)
    assert resumed["epoch"] == 3
    assert resumed["provider_training_state"]["factual_response"]["active_updates"] == 4
    for key in ("epoch", "model_state_dict", "optimizer_state_by_name", "rng_state", "sampler_state",
                "provider_training_state", "best_field_score", "optimizer_group_names", "optimizer_schedule_contract",
                "parameter_averaging_state"):
        assert _same(full[key], resumed[key]), key
    schema, restored = (json.loads((p / "configs/metric_definitions.json").read_text()) for p in runs)
    assert schema == restored
    assert (runs[0] / "metrics/validation.csv").read_bytes() == (runs[1] / "metrics/validation.csv").read_bytes()
    histories = []
    for directory in runs:
        with (directory / "metrics/history.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == schema["training_columns"]
            rows = list(reader)
        assert [row["epoch"] for row in rows] == ["1", "2", "3"]
        assert [float(row["work_counts.factual_operating_pairs"]) for row in rows] == [0, 3, 2]
        assert [float(row["work_counts.factual_structural_pairs"]) for row in rows] == [0, 1, 1]
        for row in rows:
            del row["train_seconds"], row["parameter_averaging_seconds"]
        histories.append(rows)
    assert histories[0] == histories[1]

    # Extending a saved fit continues the same cycle. No historical rows,
    # activation point or schedule should be regenerated for the new horizon.
    prefix = {name: (runs[1] / name).read_bytes() for name in
              ("metrics/history.csv", "metrics/validation.csv", "configs/metric_definitions.json")}
    run(split, "fit", *args, "--resume", "latest", "--extend-horizon", "--stop-after", "4",
        "--field-runtime", str(RECIPE.with_name("memory_aware_field_runtime.json")), recipe=resolved)
    extended = load_trusted_checkpoint(runs[1] / "checkpoints/latest_model.pt", map_location="cpu")
    assert extended["epoch"] == extended["experiment_identity"]["engine_config"]["total_epochs"] == 4
    assert extended["experiment_identity"]["recipe"] == resumed["experiment_identity"]["recipe"]
    assert extended["optimizer_schedule_contract"] == resumed["optimizer_schedule_contract"]
    assert extended["provider_training_state"]["factual_response"]["active_updates"] == 6
    assert extended["parameter_averaging_state"]["count"] == 4
    for name, data in prefix.items():
        assert (runs[1] / name).read_bytes().startswith(data)
    policy = json.loads((runs[1] / "logs/active_process.json").read_text())
    assert policy["field_runtime"]["checkpoint_above_fraction"] == .6
    assert policy["resolved_retention"] == 0
