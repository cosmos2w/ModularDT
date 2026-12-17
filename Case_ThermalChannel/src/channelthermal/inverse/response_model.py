"""Loading and evaluating a Thermal response requires public scales and current observations only."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from honf_inverse_core.assembly.response_network import SignedResponse, coefficients
from honf_runtime.compat import load_trusted_checkpoint

from .local_assembly import ThermalLocalCompiler
from .response_inputs import encode_state, stack_batch
from .transport_geometry import MEMBER_RANGE
from .transport_observations import ThermalObservations


@dataclass
class ResponseModel:
    network: SignedResponse
    observations: ThermalObservations
    normalization: dict
    epoch: int
    seed: int

    @property
    def capture(self):
        return self.network.treatment != "Field_Response"

    @property
    def device(self):
        return next(self.network.parameters()).device

    @torch.inference_mode()
    def predict(self, observation, reynolds, free, *, intervention="aligned"):
        if self.capture and observation.shares is None and intervention != "mask":
            raise ValueError("Applied read evidence is missing for this model")
        encoded = encode_state(observation, reynolds, free, self.normalization["physical"])
        batch = stack_batch([encoded], self.device)
        output = coefficients(self.network, batch, intervention)[0].cpu().numpy()
        return output * self.observations.scale[None, None, :, None, None]

    def proposed_edit(self, observation, geometry, proposed, *, intervention="aligned"):
        move = geometry.move(observation.members, np.asarray(proposed))
        if move.failure:
            return {"motion": move.to_record(), "prediction": None}
        coeff = self.predict(observation, geometry.request.re, geometry.free, intervention=intervention)
        change = predict_change(coeff, move.accepted_increment / MEMBER_RANGE)
        return {
            "motion": move.to_record(),
            "prediction": change.tolist(),
            "valid": observation.valid.tolist(),
            "members": move.members.tolist(),
            "member_ids": list(observation.member_ids),
        }


def predict_change(coeff, motion):
    result = np.einsum("qfia,...ia->...qf", coeff[0], motion)
    if len(coeff) == 2:
        result += np.einsum("qfia,...ia->...qf", coeff[1], np.square(motion))
    return result


def load_response(checkpoint, round1_root, device="cpu", *, expected_epoch=None):
    state = load_trusted_checkpoint(checkpoint)
    if expected_epoch is not None and state["epoch"] != expected_epoch:
        raise ValueError(f"Expected response epoch {expected_epoch}, got {state['epoch']}")
    normalization = state["normalization"]
    network = SignedResponse(**normalization["network"])
    network.load_state_dict(state["model"])
    compiler = ThermalLocalCompiler(Path(round1_root), normalization["physical"])
    return ResponseModel(
        network.to(device).eval(),
        ThermalObservations(compiler, normalization),
        normalization,
        state["epoch"],
        normalization["seed"],
    )
