"""Round 9 shortened prior and Round 10 single-direction control."""

import numpy as np
import torch

from honf_inverse_core.assembly.inventory_decisions import decisions
from honf_inverse_core.assembly.inventory_network import Context
from honf_inverse_core.assembly.inventory_paths import integrate
from honf_inverse_core.assembly.spatial_response import active_members

from .inventory_encoding import CENTER, RANGE
from .spatial_service import _Packet

SHORTENED = "Shortened_Prior_Common_Correction"
LINEAR = "Linear_Response_Proposal"
REPLAY = "Round_9_Spatial_Edit_Response"


@torch.no_grad()
def prior_records(prior, snapshot, condition, uniforms, count, keep_inventory):
    """Use the historical discrete law under this request's actual permissions."""
    arrays, intervention = prior.condition(snapshot, _Packet(condition), prior.normalization, prior.treatment)
    batch = {key: torch.as_tensor(np.asarray(value), device=prior.device)[None] for key, value in arrays.items()}
    context = prior.model.encode(batch)
    context = Context(*(value.expand(count, *value.shape[1:]) for value in context))
    batch = {key: value.expand(count, *value.shape[1:]) for key, value in batch.items()}
    event, terms, probabilities = decisions(prior.model, context, batch, uniforms=uniforms,
                                           keep_inventory=keep_inventory)
    return context, event, terms, probabilities, intervention


@torch.no_grad()
def shortened_motion(prior, context, final, active, references, projectors, noise, trace):
    """Integrate the old proposal without executing the old transform or decoder."""
    count, slots, axes = references.shape
    # The historical sampler acts on one member projector per coordinate kind.
    matrix = projectors.reshape(count, slots, axes, slots, axes)
    blocks = np.stack([matrix[:, :, axis, :, axis] for axis in range(axes)], axis=1)
    standardized = torch.as_tensor((references - CENTER) / RANGE, device=prior.device, dtype=torch.float32)
    projector = torch.as_tensor(blocks, device=prior.device, dtype=torch.float32)
    output, path = integrate(lambda values, time: prior.model.velocity(context, final, active,
                                                                        standardized, values, time),
                             noise, projector, evaluations=8, trace=trace)
    path = torch.stack(path, dim=1).cpu().numpy() if trace else None
    return output.cpu().numpy(), path


def shortened_activity(jacobian, gap, axes, uniforms):
    """Keep the original activity subset construction, with joint interval gaps."""
    jacobian = torch.as_tensor(jacobian, dtype=torch.float32, device=uniforms.device)
    gap = torch.as_tensor(gap, dtype=torch.float32, device=uniforms.device)
    axes = torch.as_tensor(axes, device=uniforms.device)
    selected = active_members(jacobian[:, :, :-1] * jacobian.new_tensor([.55, .55, .38]), gap,
                              axes[:, :-1], uniforms[:, :-1])
    return torch.cat((selected, axes[:, -1:]), dim=1).cpu().numpy()


def linear_motion(jacobian, gap, projector, noise, damping):
    """Use one joint damped response direction and matched projected noise."""
    projected = jacobian @ projector
    gram = projected @ projected.T + damping * np.eye(len(gap))
    direction = projected.T @ np.linalg.solve(gram, gap)
    return direction + .1 * (projector @ noise)
