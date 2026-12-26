"""Fit or resume a Thermal field-edit flow with a fixed original source membership."""

import argparse
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

import torch

from honf_inverse_core.assembly.field_fit import train
from honf_inverse_core.assembly.field_recipes import (
    CONFIGURATIONS, PHYSICAL_CONFIGURATIONS, QUESTION_VISIT_BRIDGE_TIME, TEACHING, field_recipe,
)
from honf_inverse_core.assembly.response_fit import CONFIG_PATH
from honf_inverse_core.assembly.field_replay_fit import EFFECT_MODES
from honf_inverse_core.assembly.field_replay_allocation import REPLAY_ALLOCATIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for key in ("bank", "r9", "normalization_path", "response", "derivatives", "receiver_values",
                'finite_response_checkpoint'):
        parser.add_argument("--" + key.replace("_", "-"), type=Path)
    parser.add_argument("--replay-allocation", choices=REPLAY_ALLOCATIONS)
    parser.add_argument("--replay-records", type=Path)
    parser.add_argument("--effect-mode", choices=EFFECT_MODES)
    parser.add_argument("--feasibility-weight", type=float,
                        help="Add terminal legality training to coupled replay (0.05), or measure matched rollouts (0)")
    parser.add_argument("--scale-conditional", action="store_true", default=None,
                        help="Train a request-dependent edit scale on coupled replay")
    parser.add_argument("--configuration", choices=CONFIGURATIONS)
    parser.add_argument("--teaching", choices=TEACHING, help="Matched training law for a control")
    parser.add_argument("--bridge-time-schedule", choices=(QUESTION_VISIT_BRIDGE_TIME,),
                        help="Rotate the bridge time on successive visits to each paired question")
    parser.add_argument("--preference-replay", choices=("joint", "interleaved"),
                        help="Add balanced paired draws to each source batch or update separately after it")
    parser.add_argument("--include-unguarded-preferences", action="store_true", default=None,
                        help="Expand training replay only, keeping guarded ordinary visits and monitoring")
    parser.add_argument("--include-protected-reversals", action="store_true", default=None,
                        help="Also replay weak paired hard demands under protection during training")
    parser.add_argument("--analytic-replay-path", action="store_true", default=None,
                        help="Use private posterior-mean Euler paths for the absolute replay loss")
    parser.add_argument("--weak-velocity-weight", type=float, help="Override the outer weak velocity coefficient")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--technical", action="store_true", default=None)
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument('--finite-probe-cache-gib', type=int, choices=range(37), metavar='0..36',
                        help='Per-process RAM budget for detached finite probe buffers. Public default is 2 GiB.')
    args = parser.parse_args()
    recipe = {key: str(value.resolve(strict=True)) if isinstance(value, Path) else value
              for key, value in vars(args).items()
              if key not in ("run", "device", "stop_after", "resume", "disable_progress", 'finite_probe_cache_gib')}
    if args.resume:
        saved = json.loads((args.run / CONFIG_PATH).read_text())
        for key, value in recipe.items():
            if key in ("teaching", "receiver_values", "bridge_time_schedule", "weak_velocity_weight",
                       "preference_replay", "include_unguarded_preferences", "include_protected_reversals",
                       "analytic_replay_path", "replay_allocation", "replay_records", "effect_mode",
                       "feasibility_weight", "scale_conditional", 'finite_response_checkpoint') \
                    and key not in saved and value is None:
                continue
            if value is not None and saved.get(key) != value:
                parser.error(f"Incompatible resume argument {key}: {value} vs {saved.get(key)}")
            recipe[key] = saved[key]
    if any(recipe[key] is None for key in ("bank", "r9", "normalization_path", "configuration", "seed")):
        parser.error("New fits require bank, r9, normalization path, configuration and seed")
    try:
        law = field_recipe(recipe["configuration"], recipe["teaching"], bridge_time_schedule=recipe["bridge_time_schedule"])
        if (recipe["weak_velocity_weight"] is not None or recipe["preference_replay"]) and not law.velocity:
            parser.error("Conditional replay and velocity weights require paired velocity")
    except ValueError as error:
        parser.error(str(error))
    if recipe["analytic_replay_path"] and not recipe["preference_replay"]:
        parser.error("Analytic paths require preference replay")
    if ((recipe["include_unguarded_preferences"] or recipe["include_protected_reversals"])
            and not recipe["preference_replay"]):
        parser.error("Expanding coverage requires preference replay")
    assisted = recipe["configuration"] == "Derivative_Assisted_Field_Edit_Flow"
    if any((recipe[key] is not None) != assisted for key in ("response", "derivatives")):
        parser.error("Only the derivative-assisted control accepts and requires response and derivatives")
    technical = bool(recipe.pop("technical"))
    if technical and args.stop_after is None:
        parser.error("Technical recovery checks require a stop epoch")
    physical = recipe['configuration'] in PHYSICAL_CONFIGURATIONS
    if args.finite_probe_cache_gib is not None and not physical:
        parser.error('Finite probe cache settings apply only to physical field flows')
    cache_bytes = None if args.finite_probe_cache_gib is None else args.finite_probe_cache_gib * 1024 ** 3
    started, cpu = perf_counter(), process_time()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
        torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from channelthermal.inverse.field_fit_data import FieldTraining

    data = FieldTraining(**recipe, run=args.run, device=device, technical=technical)
    outcome = train(data, run=args.run, device=device, stop_after=args.stop_after, resume=args.resume,
                    technical=technical, disable_progress=args.disable_progress, started=started,
                    probe_cache_bytes=cache_bytes)
    receipt = dict(outcome, cpu_seconds=process_time() - cpu, device=str(device),
                   new_epochs=outcome["epoch"] - outcome["start_epoch"])
    if physical:
        receipt['peak_process_resident_bytes'] = getrusage(RUSAGE_SELF).ru_maxrss * 1024
    with (args.run / "logs/process_costs.jsonl").open("a") as stream:
        print(json.dumps(receipt, allow_nan=False), file=stream)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
