"""Thermal context and deployment of the conditional editor."""

import numpy as np
import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_inverse_core.assembly.field_alternative import ConditionalAlternativeFlow, SCHEMA
from honf_inverse_core.assembly.field_flow import stack_field_conditions
from honf_inverse_core.assembly.field_finite_score import packet_sites, score_request
from honf_inverse_core.assembly.joint_network import FLOW_EVALUATIONS


def alternative_context(packet, table, index, deterministic, response):
    """One legal anchor, one deterministic interval solve and all supported probes."""
    chart = table.motions.realized
    order = np.asarray(table.order, dtype=int)
    binding = packet.motion_map.binding
    n = len(binding.reference)
    rows = len(packet.rows)
    hard = len(packet.request.hard.rows)
    if index not in order or index != deterministic['base_probe']:
        raise ValueError('A supported probe must own the deterministic proposal')
    if response.shape != (3 * n, hard) or not np.isfinite(response).all():
        raise ValueError('Expected a finite, chart-bound physical response')
    # Ordered physical identity is also used for supervisor membership.
    order = order[np.any(chart.physical[order] != binding.reference, axis=(1, 2))]
    anchor = int(np.flatnonzero(order == index)[0]) + 1
    actions = np.zeros((len(order) + 1, n, 3), 'f')
    actions[1:] = chart.actions.numpy()[order]
    effects = table.scores.rows.numpy()[order]
    sites = packet_sites(packet)
    zero = torch.zeros(1, len(sites), len(packet.source.field_scale))
    hold = score_request(packet, sites, zero, np.ones((1, len(sites)), bool))
    effects = np.concatenate((hold.rows.numpy(), effects)).transpose(1, 0, 2)
    proposal = np.asarray(deterministic['initial']['members'])
    if not deterministic['initial']['legal']:
        proposal = chart.physical[index]
    solution = (proposal - binding.reference) / binding.scales
    # The only error signal is the disagreement between the public anchor
    # forecast and the frozen slope model applied to that same anchor.
    intercept = effects[:hard, anchor, 0]
    disagreement = intercept - actions[anchor].ravel() @ response
    prediction = intercept + (solution - actions[anchor]).ravel() @ response
    features = np.zeros((rows, n, 3, 6), 'f')
    features[:hard, :, :, 0] = response.T.reshape(hard, n, 3)
    limits = packet.rows[:hard]
    features[:hard, :, :, 1:] = np.stack((intercept, disagreement,
        (limits[:, 0] - prediction) * limits[:, 6], (limits[:, 1] - prediction) * limits[:, 7],
        limits[:, 12]), -1)[:, None, None]
    return dict(solutions=np.stack((actions[anchor], solution), -1), response_rows=features,
                public_actions=actions, public_effects=effects, anchor=anchor, order=order)


def collate_alternatives(packets, public, *, owners=None, device='cpu'):
    batch = stack_field_conditions(packets, device=device, owners=owners)
    n, members, axes = batch['free'].shape
    rows = batch['rows'].shape[1]
    count = max(len(v['public_actions']) for v in public)
    arrays = dict(solutions=np.zeros((n, members, axes, 2), 'f'),
                  response_rows=np.zeros((n, rows, members, axes, 6), 'f'),
                  public_actions=np.zeros((n, count, members, axes), 'f'),
                  public_effects=np.zeros((n, rows, count, public[0]['public_effects'].shape[-1]), 'f'),
                  public_valid=np.zeros((n, count), bool),
                  anchor=np.array([v['anchor'] for v in public], dtype=np.int64))
    for i, record in enumerate(public):
        for key in ('solutions', 'response_rows', 'public_actions', 'public_effects'):
            values = record[key]
            arrays[key][(i, *(slice(d) for d in values.shape))] = values
        arrays['public_valid'][i, :len(record['public_actions'])] = True
    for key, value in arrays.items():
        batch[key] = torch.as_tensor(value, device=device)
    return batch


class ThermalAlternativeFlow:
    def __init__(self, model):
        self.model = model.eval()
        self.device = next(model.parameters()).device

    @classmethod
    def load(cls, checkpoint, device):
        state = load_trusted_checkpoint(checkpoint)
        if state['schema'] != SCHEMA:
            raise ValueError('Expected a conditional alternative checkpoint')
        model = ConditionalAlternativeFlow(**state['dimensions'])
        model.load_state_dict(state['model'])
        return cls(model.to(device))

    @torch.no_grad()
    def draw(self, packet, table, indices, deterministic_draws, response, noise, uniforms):
        """Uniform column zero samples a public probe. Column one fixes the free branch."""
        if not len(indices):
            return []
        count = len(indices)
        members = len(packet.source.members)
        noise = torch.as_tensor(noise, device=self.device, dtype=torch.float32)
        uniforms = torch.as_tensor(uniforms, device=self.device, dtype=torch.float64)
        if noise.shape != (count, members, 3) or uniforms.shape != (count, 2):
            raise ValueError("Expected one noise chart and two uniforms per assigned slot")
        if not (torch.isfinite(noise).all() and ((uniforms >= 0) & (uniforms < 1)).all()):
            raise ValueError("Nonfinite noise or uniform outside [0,1)")
        items = [alternative_context(packet, table, k, draw, response)
                 for k, draw in zip(indices, deterministic_draws, strict=True)]
        batch = collate_alternatives([packet] * count, items, device=self.device)
        context = self.model.encode(batch)
        motions, choices = self.model.generate(context, batch['anchor'], noise[:, None], uniforms[:, None])
        probabilities = self.model.distribution(context).cpu().numpy()
        results = []
        for i, choice in enumerate(choices[:, 0].tolist()):
            mode = ('free' if choice < 0 else 'hold' if choice == 0 else
                    'retain' if choice == items[i]['anchor'] else 'continuous')
            action = motions[i, 0].cpu().numpy().astype(float)
            if mode == 'retain':
                action = table.motions.realized.tangent[indices[i]].copy()
            probability = .25 if choice < 0 else .75 * float(probabilities[i, choice])
            results.append(dict(action=action, mode=mode, probability=probability,
                                chosen_probe=int(items[i]['order'][choice - 1]) if choice > 0 else None,
                                nfe=FLOW_EVALUATIONS, uniforms=uniforms[i].tolist(),
                                branch_probability=.25 if choice < 0 else .75,
                                hold_probability=.75 * float(probabilities[i, 0]),
                                retain_probability=.75 * float(probabilities[i, items[i]['anchor']])))
        return results
