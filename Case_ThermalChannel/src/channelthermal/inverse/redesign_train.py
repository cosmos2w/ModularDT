"""Public Thermal redesign fitting and inference from raw or freshly initialized weights."""

import json
import os
from pathlib import Path
from time import perf_counter

import torch

from honf_inverse_core.assembly.redesign_fit import CHECKPOINT_SCHEMA, fit_redesign
from honf_inverse_core.assembly.redesign_network import RedesignResponse
from honf_inverse_core.assembly.redesign_objective import CONFIGURATIONS, OPTIONAL_CONFIGURATIONS, RedesignObjective
from honf_inverse_core.assembly.redesign_recording import recording_definitions
from honf_inverse_core.assembly.response_fit import CONFIG_PATH
from honf_runtime.compat import load_trusted_checkpoint

from .response_bank import OPERATION_SUPPORTS
from .response_inputs import DIMENSIONS

RECIPES = {**CONFIGURATIONS, **OPTIONAL_CONFIGURATIONS}


def _model(configuration, seed, normalization, device):
    recipe = RECIPES[configuration]
    predictor = RedesignResponse(
        recipe.treatment, **DIMENSIONS, rank=recipe.rank, offset=recipe.offset,
        change_bias=recipe.change_bias, successor=recipe.successor, operations=len(OPERATION_SUPPORTS), seed=seed,
    )
    predictor.configuration = configuration
    predictor.normalization = normalization
    for key in ("field_scales", "operation_scales"):
        predictor.register_buffer(key, torch.as_tensor(normalization[key], dtype=torch.float32), persistent=False)
    return predictor.to(device)


def load_redesign_predictor(checkpoint, device="cpu", *, expected_epoch=None, untrained=False):
    """Restore raw response weights or recreate their literal matched fresh initialization."""
    checkpoint = Path(checkpoint)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "checkpoints/latest.pt"
    state = load_trusted_checkpoint(checkpoint)
    if state["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError(f"Not a Thermal redesign checkpoint: {checkpoint}")
    if expected_epoch is not None and expected_epoch != state["epoch"]:
        raise ValueError(f"Expected raw redesign epoch {expected_epoch}, got {state['epoch']}")
    model = _model(state["configuration"], state["seed"], state["normalization"], device)
    if not untrained:
        model.load_state_dict(state["model"])
    model.epoch = 0 if untrained else state["epoch"]
    return model.eval()


def train_redesign(*, run, device="cpu", bank=None, configuration=None, seed=None, stop_epoch=None,
                   resume=False, technical=False, disable_progress=False):
    """Execute the same public path for qualifications, scientific fits, and recovery."""
    from .redesign_bank import RedesignBank
    from .redesign_train_inputs import prepare_redesign_data
    from .redesign_train_monitor import RedesignMonitor

    start = perf_counter()
    run = Path(run)
    if resume:
        if bank is not None or configuration is not None or seed is not None or technical:
            raise ValueError("Resume reloads the saved science; supply only run, runtime device and stop epoch")
        saved = json.loads((run / CONFIG_PATH).read_text(encoding="utf-8"))
        bank, configuration, seed, technical = (saved[key] for key in ("bank", "configuration", "seed", "technical"))
    if bank is None or configuration not in RECIPES or seed not in (0, 1):
        raise ValueError("A fresh redesign fit requires the bank, a named configuration and seed 0 or 1")
    if technical and (stop_epoch is None or not 1 <= stop_epoch <= 128):
        raise ValueError("Qualification requires an explicit short stop within the 128-epoch round reserve")
    device = torch.device(device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    bank_path = Path(bank).resolve(strict=True)
    reader = RedesignBank.load(bank_path)
    recipe = RECIPES[configuration]
    data = prepare_redesign_data(reader, recipe, device)
    data.normalization["teacher"] = reader.metadata["teacher"]
    bank_identity = {key: value for key, value in reader.metadata.items() if key == "schema" or key.endswith("_receipt")}
    if recipe.offset and data.provider["weights"]["training"]["level_bias"]["valid_targets"] == 0:
        raise ValueError("The physical correction fit has no eligible learning-owner solver labels")
    del reader
    model = _model(configuration, seed, data.normalization, device)
    config = {
        "configuration": configuration, "seed": seed, "technical": technical, "bank": str(bank_path),
        "bank_identity": bank_identity, "validation_every_epochs": 1 if technical else 100,
        "checkpoint_every_epochs": 1 if technical else 100,
        "site_schedule": {"epoch_remainder_1": "required", "epoch_remainder_2": "all", "default": "plus_eight",
                          "ordered_epoch_cycle": 10, "monitoring": "plus_eight"},
    }
    return fit_redesign(
        model, RedesignObjective(recipe, data.operator), data, definitions=recording_definitions(recipe, technical=technical),
        config=config, run=run, stop_after=stop_epoch, resume=resume, disable_progress=disable_progress,
        monitoring_factory=RedesignMonitor, process_started=start,
    )
