"""Optional epoch-wise parameter averaging for the shared trainer.

Only parameters are averaged. Inference always takes buffers from the raw
checkpoint, including integer clocks and saved physical normalization. A new
inference model must prepare its organization after loading the chosen weights.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn


def parameter_averaging_recording_columns():
    return ("parameter_averaging_seconds",), {
        "parameter_averaging_seconds": {
            "dtype": "float", "unit": "s",
            "meaning": "Elapsed device-synchronized parameter averaging time in this epoch",
        }
    }


def validate_parameter_averaging_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping) or set(config) != {"start_epoch", "half_life_epochs"}:
        raise ValueError("Parameter averaging requires start_epoch and half_life_epochs.")
    start, half_life = config["start_epoch"], config["half_life_epochs"]
    if type(start) is not int or start < 1:
        raise ValueError("Parameter averaging start_epoch must be a positive integer.")
    if isinstance(half_life, bool) or not isinstance(half_life, (int, float)) or not math.isfinite(half_life) or half_life <= 0:
        raise ValueError("Parameter averaging half_life_epochs must be positive and finite.")


def _parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    # Include aliases so a tied parameter cannot be overwritten by a raw alias
    # when its inference state dict is loaded.
    params = dict(model.named_parameters(remove_duplicate=False))
    if not params or any(not param.is_floating_point() for param in params.values()):
        raise ValueError("Parameter averaging requires floating-point model parameters.")
    return params


class ParameterAveraging:
    """One FP32 shadow, initialized at a completed epoch and updated once per epoch."""

    def __init__(self, config: Mapping[str, Any]):
        validate_parameter_averaging_config(config)
        self.start_epoch = int(config["start_epoch"])
        self.half_life_epochs = float(config["half_life_epochs"])
        self.beta = 2.0 ** (-1.0 / self.half_life_epochs)
        self.initialization_epoch: int | None = None
        self.last_completed_epoch: int | None = None
        # Count includes the initialized parameter sample.
        self.count = 0
        self.shadow: dict[str, torch.Tensor] = {}
        self._average = get_ema_multi_avg_fn(self.beta)

    @torch.no_grad()
    def completed_epoch(self, model: nn.Module, epoch: int) -> None:
        if epoch < self.start_epoch:
            if self.count:
                raise ValueError("Cannot advance an initialized average before its start epoch.")
            return
        params = _parameters(model)
        if not self.count:
            if epoch != self.start_epoch:
                raise ValueError("Parameter average must initialize at its declared completed epoch.")
            self.shadow = {name: value.detach().to(dtype=torch.float32).clone()
                           for name, value in params.items()}
            self.initialization_epoch = self.last_completed_epoch = epoch
            self.count = 1
            return
        if epoch != self.last_completed_epoch + 1 or self.shadow.keys() != params.keys():
            raise ValueError("Parameter averaging epoch or model parameter layout changed.")
        grouped: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for name, param in params.items():
            shadow = self.shadow[name]
            if shadow.shape != param.shape or shadow.device != param.device:
                raise ValueError(f"Parameter averaging shape or device changed for {name!r}.")
            averages, current = grouped.setdefault(shadow.device, ([], []))
            averages.append(shadow)
            current.append(param.detach().to(dtype=torch.float32))
        for averages, current in grouped.values():
            self._average(averages, current, None)
        self.last_completed_epoch = epoch
        self.count += 1

    def state_dict(self) -> dict[str, Any]:
        return {"start_epoch": self.start_epoch, "half_life_epochs": self.half_life_epochs,
                "initialization_epoch": self.initialization_epoch,
                "last_completed_epoch": self.last_completed_epoch, "count": self.count,
                "parameters": self.shadow}

    def load_state_dict(self, state: Mapping[str, Any], model: nn.Module, *, checkpoint_epoch: int) -> None:
        if (not isinstance(state, Mapping) or state.get("start_epoch") != self.start_epoch
                or state.get("half_life_epochs") != self.half_life_epochs):
            raise ValueError("Saved parameter averaging settings differ from the run configuration.")
        count = max(0, checkpoint_epoch - self.start_epoch + 1)
        initialization = self.start_epoch if count else None
        last = checkpoint_epoch if count else None
        if (state.get("count") != count or state.get("initialization_epoch") != initialization
                or state.get("last_completed_epoch") != last):
            raise ValueError("Saved parameter averaging clock does not match the checkpoint epoch.")
        values = state.get("parameters")
        if not isinstance(values, Mapping):
            raise ValueError("Saved parameter averaging state lacks its parameters.")
        params = _parameters(model) if count else {}
        if set(values) != set(params):
            raise ValueError("Saved averaged parameter names differ from the model.")
        self.shadow = {}
        for name, param in params.items():
            value = values[name]
            if not torch.is_tensor(value) or value.dtype != torch.float32 or value.shape != param.shape:
                raise ValueError(f"Saved averaged parameter {name!r} has the wrong shape or dtype.")
            self.shadow[name] = value.detach().to(device=param.device).clone()
        self.initialization_epoch, self.last_completed_epoch, self.count = initialization, last, count


def load_inference_weights(model: nn.Module, checkpoint: Mapping[str, Any], *, weights: str = "raw") -> None:
    """Load selected weights into a newly constructed inference model, then prepare its organization."""
    if weights not in ("raw", "averaged"):
        raise ValueError("Inference weights must be 'raw' or 'averaged'.")
    raw = checkpoint.get("model_state_dict")
    if not isinstance(raw, Mapping):
        raise ValueError("Checkpoint lacks its raw model state.")
    selected = dict(raw)
    if weights == "averaged":
        state = checkpoint.get("parameter_averaging_state")
        if not isinstance(state, Mapping) or not state.get("count"):
            raise ValueError("Averaged parameters are unavailable at this checkpoint.")
        config = {"start_epoch": state.get("start_epoch"), "half_life_epochs": state.get("half_life_epochs")}
        average = ParameterAveraging(config)
        average.load_state_dict(state, model, checkpoint_epoch=int(checkpoint["epoch"]))
        selected.update(average.shadow)
    model.load_state_dict(selected, strict=True)
