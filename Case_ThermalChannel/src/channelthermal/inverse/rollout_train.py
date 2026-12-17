"""New response children and frozen-encoder action fits on the common Thermal FIT bank."""

import hashlib
import json
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch

from honf_inverse_core.assembly.action_objective import action_losses
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, fit_response
from honf_inverse_core.assembly.response_network import SignedResponse
from honf_inverse_core.assembly.response_objective import ResponseLoss
from honf_inverse_core.assembly.response_recording import recording_definitions
from honf_inverse_core.assembly.rollout_fit import fit_action
from honf_runtime.compat import load_trusted_checkpoint

from .action_model import ActionModel, build_head, prepare_action_data
from .response_bank import OPERATION_MATRIX
from .response_model import ResponseModel, load_response
from .rollout_bank import MENUS
from .rollout_response import pack_rollout_response
from .rollout_service_assessment import FIT_ARMS, RESPONSE_ARMS


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inherit_response(parent, finite):
    """Retain the complete linear map, adding zero rows for squared displacements."""
    if parent.capture or parent.network.quadratic:
        raise ValueError("Expected a linear Field_Response parent")
    normalization = deepcopy(parent.normalization)
    normalization["network"]["quadratic"] = finite
    child = SignedResponse(**normalization["network"]).to(parent.device)
    state = parent.network.state_dict()
    if finite:
        for name in ("properties.weight", "properties.bias"):
            state[name] = torch.cat((state[name], torch.zeros_like(state[name])))
    child.load_state_dict(state)
    return child, normalization


def response_definitions():
    definitions = recording_definitions()
    held = deepcopy(definitions["validation_columns"])
    for column in held:
        for tag, description in (("factual", "FIT root"), ("paired", "FIT visited")):
            column["meaning"] = column["meaning"].replace(tag, description).replace(tag.capitalize(), description)
    definitions["validation_columns"] = held
    definitions["validation_reduction"] = (
        "Held FIT actions at fixed weights. Equal weight across roots and visited states for field and operation. "
        "Only the visited states contribute band diagnostics. Blank for a missing required source mean."
    )
    return definitions


def load_child(path, parent, *, expected_configuration=None, expected_epoch=None):
    """Public service requires a matching parent and raw child weights. No bank or witness is used."""
    state = load_trusted_checkpoint(path)
    name, seed = state["configuration"], state["seed"]
    if expected_configuration is not None and expected_configuration != name:
        raise ValueError(f"Expected child {expected_configuration}, got {name}")
    if expected_epoch is not None and expected_epoch != state["epoch"]:
        raise ValueError(f"Expected child epoch {expected_epoch}, got {state['epoch']}")
    if (
        name not in FIT_ARMS
        or seed != parent.seed
        or parent.epoch != state["parent"]["epoch"]
        or parent.capture
        or parent.network.quadratic
        or parent.normalization["teacher"] != state["normalization"]["teacher"]
    ):
        raise ValueError("Child and raw field-response parent differ")
    if name in RESPONSE_ARMS:
        normalization = state["normalization"]
        network = SignedResponse(**normalization["network"])
        network.load_state_dict(state["model"])
        return ResponseModel(network.to(parent.device).eval(), parent.observations, normalization, state["epoch"], seed)
    head = build_head(name, seed, parent.device)
    head.load_state_dict(state["model"])
    return ActionModel(parent, head.eval())


def train_child(
    *,
    run,
    device,
    resume=False,
    stop_after=None,
    disable_progress=False,
    configuration=None,
    seed=None,
    parents=None,
    round1_root=None,
    bank=None,
    rollout=None,
    technical=False,
):
    """Use only saved input paths and definitions for an ordinary restart."""
    run = Path(run)
    if resume:
        if any(item is not None for item in (configuration, seed, parents, round1_root, bank, rollout)) or technical:
            raise ValueError("Resume uses saved scientific arguments")
        config = json.loads((run / CONFIG_PATH).read_text())
        configuration, seed = config["configuration"], config["seed"]
        parent_path = Path(config["parent"]["path"])
        round1_root, bank, rollout = (Path(config[key]) for key in ("round1_root", "bank", "rollout"))
    else:
        if configuration not in FIT_ARMS or seed not in (0, 1) or None in (parents, round1_root, bank, rollout):
            raise ValueError("Supply a configuration, seed, original parent runs and all three data paths")
        parent_path = (parents / f"Field_Response_seed_{seed}/checkpoints/epoch_1000.pt").resolve(strict=True)
        config = {
            "configuration": configuration,
            "seed": seed,
            "technical": technical,
            "round1_root": str(round1_root.resolve()),
            "bank": str(bank.resolve()),
            "rollout": str(rollout.resolve()),
            "parent": {"epoch": 1000, "path": str(parent_path), "sha256": _digest(parent_path)},
            "batch_size": 32 if configuration in RESPONSE_ARMS else 128,
            "validation_every_epochs": 1 if technical else 100,
            "checkpoint_every_epochs": 1 if technical else 100,
        }
    if config["technical"] and (stop_after is None or stop_after > 24):
        raise ValueError("Provide an explicit short qualification segment")
    config["rollout_sha256"] = _digest(rollout / MENUS)
    config["bank_sha256"] = {p.name: _digest(p) for p in sorted(bank.iterdir()) if p.is_file()}
    if _digest(parent_path) != config["parent"]["sha256"]:
        raise ValueError("Parent changed since launch")
    torch.use_deterministic_algorithms(True)
    parent = load_response(parent_path, round1_root, device, expected_epoch=1000)
    if parent.seed != seed or parent.capture or parent.network.quadratic:
        raise ValueError("Wrong seed or parent treatment")
    options = {
        "config": config,
        "run": run,
        "resume": resume,
        "stop_after": stop_after,
        "disable_progress": disable_progress,
    }
    if configuration in RESPONSE_ARMS:
        child, normalization = inherit_response(parent, configuration == "Response_Visited_State_Finite")
        physical = normalization["physical"]
        train, held, masks, receipt = pack_rollout_response(bank, rollout, physical, configuration, device)
        config["exposure"] = receipt
        loss = ResponseLoss(OPERATION_MATRIX.copy(), physical["field_std"], normalization["operation_scales"]).to(
            device
        )
        return fit_response(
            child,
            loss,
            train=train,
            validation=held,
            train_eligible=masks,
            normalization=normalization,
            definitions=response_definitions(),
            **options,
        )
    head = build_head(configuration, seed, device)
    train, held, receipt = prepare_action_data(parent, rollout, device)
    config["exposure"] = receipt
    return fit_action(
        head,
        partial(action_losses, configuration=configuration),
        train,
        held,
        normalization=parent.normalization,
        **options,
    )
