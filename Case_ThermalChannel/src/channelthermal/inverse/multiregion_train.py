"""Public fitting and raw-checkpoint inference for Thermal multi-region design."""

import json
import os
from dataclasses import asdict
from graphlib import TopologicalSorter
from pathlib import Path
from time import perf_counter

import torch

from honf_inverse_core.assembly.multiregion_fit import (
    CHECKPOINT_SCHEMA,
    PROVIDER_PATH,
    REVIEW_EPOCHS,
    SEEDS,
    TOTAL_EPOCHS,
    fit_multiregion,
    resolved_configuration,
    stop_epoch,
)
from honf_inverse_core.assembly.multiregion_network import CONFIGURATIONS, MultiregionModel
from honf_inverse_core.assembly.response_fit import CONFIG_PATH
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all


def _run_path(root, configuration, seed):
    return root / configuration / f"seed_{seed}"


def campaign_schedule(root):
    """List every same-seed fit and its raw parent checkpoints in dependency order."""
    root = Path(root)
    graph = {name: recipe.parents for name, recipe in CONFIGURATIONS.items()}
    return [
        {
            "configuration": name,
            "seed": seed,
            "run": str(_run_path(root, name, seed)),
            "review_epochs": list(REVIEW_EPOCHS),
            "total_epochs": TOTAL_EPOCHS,
            "parents": {
                parent: str(_run_path(root, parent, seed) / f"checkpoints/epoch_{TOTAL_EPOCHS}.pt")
                for parent in graph[name]
            },
        }
        for name in TopologicalSorter(graph).static_order()
        for seed in SEEDS
    ]


def _checkpoint(path):
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoints/latest.pt"
    state = load_trusted_checkpoint(path)
    if state.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError(f"Expected a raw Thermal multi-region checkpoint at {path}")
    return path, state


def _from_state(state, support, device):
    model = MultiregionModel(state["configuration"], support=support, seed=state["seed"], **state["dimensions"])
    model.load_state_dict(state["model"])
    model.epoch = state["epoch"]
    model.normalization = state["normalization"]
    return model.to(device).eval()


def load_multiregion_model(checkpoint, device="cpu", *, expected_epoch=None, untrained=False):
    """Restore weights using the bank's static support and the checkpoint's normalization."""
    from .multiregion_train_inputs import load_support

    path = Path(checkpoint)
    if untrained:
        path = path / "checkpoints/initial.pt" if path.is_dir() else path.with_name("initial.pt")
    path, state = _checkpoint(path)
    required = 0 if untrained else expected_epoch
    if required is not None and state["epoch"] != required:
        raise ValueError(f"Expected raw epoch {required}, got epoch {state['epoch']} at {path}")
    device = torch.device(device)
    return _from_state(state, load_support(Path(state["bank"]), device), device)


def _prepare_parents(names, overrides, root, *, seed, bank, data, device, technical):
    unexpected = overrides.keys() - set(names)
    if unexpected:
        raise ValueError(f"Unexpected parent configurations: {sorted(unexpected)}")
    models, provenance = {}, []
    for name in names:
        if name in overrides:
            checkpoint = overrides[name]
        elif root is not None:
            checkpoint = _run_path(Path(root), name, seed) / f"checkpoints/epoch_{TOTAL_EPOCHS}.pt"
        else:
            raise ValueError(f"Specify --parents-root or the checkpoint of {name}")
        path, state = _checkpoint(checkpoint)
        if state["configuration"] != name or state["seed"] != seed:
            raise ValueError(f"Expected parent {name} seed {seed} at {path}")
        if (not technical and state["epoch"] != TOTAL_EPOCHS) or state["epoch"] < 1:
            raise ValueError(f"Parent {name} has incompatible completed epoch {state['epoch']}")
        if state["bank"] != str(bank) or state["normalization"] != data.normalization:
            raise ValueError(f"Parent {name} uses a different bank or field normalization")
        models[name] = _from_state(state, data.support, device)
        provenance.append({"configuration": name, "seed": seed, "epoch": state["epoch"],
                           "checkpoint": str(path.resolve())})
    return models, provenance


def train_multiregion(*, run, bank=None, configuration=None, seed=None, parents=None, parents_root=None,
                      device="cpu", stop_after=None, resume=False, technical=False, disable_progress=False):
    """Fit the declared recipe or resume with only runtime device and stop overrides."""
    from honf_inverse_core.assembly.multiregion_objective import MultiregionObjective, active_terms

    from .multiregion_train_inputs import DECISION_STAGES, prepare_multiregion_data

    started = perf_counter()
    run = Path(run)
    if resume:
        if any(value is not None for value in (bank, configuration, seed, parents_root)) or parents or technical:
            raise ValueError("Resume reloads the saved configuration. Supply run, runtime device and stop epoch.")
        saved = json.loads((run / CONFIG_PATH).read_text(encoding="utf-8"))
        bank, configuration, seed, technical = (saved[key] for key in ("bank", "configuration", "seed", "technical"))
    if bank is None or configuration not in CONFIGURATIONS or seed not in SEEDS:
        raise ValueError("A new fit requires a bank, a named Round 7 configuration and seed 0, 1 or 2")
    stop_epoch({"technical": technical, "total_epochs": TOTAL_EPOCHS}, stop_after)
    device = torch.device(device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    seed_all(seed)
    bank = Path(bank).resolve(strict=True)
    recipe = CONFIGURATIONS[configuration]
    provider = (
        json.loads((run / PROVIDER_PATH).read_text(encoding="utf-8"))
        if resume and recipe.stage in DECISION_STAGES else None
    )
    data = prepare_multiregion_data(bank, configuration, seed, device, saved_provider=provider)
    dimensions = {"width": 64, "heads": 4, "exchanges": 1, **data.dimensions}
    model = MultiregionModel(configuration, support=data.support, seed=seed, **dimensions).to(device)
    if resume:
        provenance = saved["parents"]
    else:
        models, provenance = _prepare_parents(
            recipe.parents, parents or {}, parents_root, seed=seed, bank=bank,
            data=data, device=device, technical=technical,
        )
        if models:
            model.load_parents(models)
        del models
    if data.replay_adaptive_history:
        if resume:
            _, checkpoint = _checkpoint(run)
            model.load_state_dict(checkpoint["model"])
            del checkpoint
        data.initialize_history(model.eval())
    config = resolved_configuration(configuration=configuration, seed=seed, bank=bank, dimensions=dimensions,
                                    parents=provenance, recipe=asdict(recipe), technical=technical)
    return fit_multiregion(
        model, MultiregionObjective(data.support, configuration), data, terms=active_terms(configuration), config=config,
        run=run, stop_after=stop_after, resume=resume, disable_progress=disable_progress, process_started=started,
    )
