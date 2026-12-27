"""Thermal proposal-only service. Correction is a separate consumer of physical motions."""

from dataclasses import dataclass, field

import numpy as np
import torch

from honf_inverse_core.assembly.field_encoding import DERIVATIVE
from honf_inverse_core.assembly.field_fit import restore_model
from honf_inverse_core.assembly.field_flow import integrate_field_flow, stack_field_conditions
from honf_inverse_core.assembly.field_flow_batch import PHYSICAL_RESPONSE
from honf_inverse_core.assembly.field_recipes import DONOR_CONTROL, REASSIGNED_PROGRESS_FLOW
from honf_inverse_core.assembly.field_scale import sample_scale

from .field_amplitudes import unavailable_stage
from .field_correction import projected_draws
from .field_flow import prepare_thermal_field
from .field_scale import edit_scale
from .joint_service import matched_inputs


@dataclass
class FieldGenerator:
    model: torch.nn.Module
    normalization: dict
    configuration: str
    seed: int
    epoch: int
    _prepared: tuple | None = field(init=False, default=None, repr=False)

    @classmethod
    def load(cls, checkpoint, device="cpu"):
        return cls(*restore_model(checkpoint, device))

    @torch.no_grad()
    def draw(self, snapshot, request, contrast, *, seed, count=8, first_slot=0, trace=True,
             derivatives=None, intervention=None, projected_values=None, scale_marginal=None,
             finite_intervention=None):
        if count < 1 or first_slot < 0:
            raise ValueError("Expected a positive sample count and nonnegative slot")
        if (self.configuration == DERIVATIVE) != (derivatives is not None):
            raise ValueError("Only the derivative-assisted comparator accepts response derivatives")
        source = snapshot.source
        device = next(self.model.parameters()).device
        physical = getattr(self.model, 'finite_response', None)
        if physical is None:
            if finite_intervention is not None:
                raise ValueError('Finite interventions require the physical field flow')
            binding = prepare_thermal_field(snapshot, self.normalization, contrast=contrast,
                                            treatment=intervention or self.configuration, derivatives=derivatives,
                                            relation_seed=self.seed, projected_values=projected_values)
            response = self.model.response is not None
        else:
            if intervention is not None:
                raise ValueError('This field flow uses the relation treatment of its frozen response')
            binding = self._prepare_finite(snapshot, contrast, projected_values)
            response = PHYSICAL_RESPONSE
        receiver = self.model.signed_receiver
        value_width = receiver.value.in_features if response and receiver is not None else None
        batch = stack_field_conditions([binding.pack(request)], device, response=response, receiver_value_dim=value_width)
        if finite_intervention is not None:
            batch['finite_intervention'] = finite_intervention
        uniforms, noise = matched_inputs(source, seed, count, first_slot, device)
        context = batch
        classes = getattr(self.model, "scale_classes", ())
        if hasattr(self.model, 'motion_score'):
            context = self.model.encode(batch)
            paired = torch.stack((uniforms['hold'], uniforms['inventory']), -1)[None]
            chosen = self.model.select(context, paired)
            context = self.model.condition(context, chosen)
        if classes:
            context = self.model.encode(batch)
            learned = self.model.rollout_scale_distribution(context)
            distribution = learned if scale_marginal is None else self.model.rollout_scale_distribution(context, scale_marginal)
            # The first of the existing public slot uniforms is independent of
            # Gaussian member noise, and is the same for either request.
            scale = sample_scale(distribution, uniforms["hold"][None])
            context = self.model.condition_rollout_scale(context, scale)
        elif scale_marginal is not None:
            raise ValueError("A fixed scale marginal requires scale-conditional weights")
        result = integrate_field_flow(self.model, context, noise[None, :, :len(source["members"])], return_trace=trace)
        if trace:
            motions, paths, velocities = (x[0].cpu().numpy() for x in result)
        else:
            motions, paths, velocities = result[0].cpu().numpy(), None, None
        proposals = projected_draws(source, request.hard, self.normalization["coordinate_scales"], motions,
                                    paths=paths, velocities=velocities, first_slot=first_slot)
        if physical is not None:
            reader = self.model.probe_reader
            proposals[0]['finite_preparation'] = {**reader.last_work, 'shared_draws': count}
            if reader.retain_catalogue:
                proposals[0]['finite_catalogue'] = reader.last_catalogue[0].tolist()
        if hasattr(self.model, 'motion_score'):
            probabilities = self.model.distribution(context)[0].tolist()
            for proposal, index in zip(proposals, chosen[0].tolist(), strict=True):
                proposal['probe_choice'] = dict(slot=index, free=index < 0, no_valid_probe=not any(probabilities),
                                                probability=probabilities[index] if index >= 0 else None)
        if classes:
            used, predicted = distribution[0].tolist(), learned[0].tolist()
            for proposal, intended in zip(proposals, scale[0].tolist(), strict=True):
                actual = edit_scale(source, proposal["initial"]["members"])
                proposal["scale"] = dict(intended_class=classes[intended], achieved_class=classes[actual.index],
                                         probabilities=used, learned_probabilities=predicted,
                                         spatial_distance=actual.spatial_distance, control_magnitude=actual.control_magnitude,
                                         control_only=actual.control_only)
        return proposals

    @torch.no_grad()
    def direct(self, snapshot, request, contrast, projected_values, *, first_slot=0, count=2):
        """Submit distinct finite motions from the same reader used to condition the sampler."""
        if getattr(self.model, 'finite_response', None) is None or count < 1:
            raise ValueError("Direct search requires a finite response and a positive slot count")
        binding = self._prepare_finite(snapshot, contrast, projected_values)
        reader = self.model.probe_reader
        probes, order, utility = reader.rank_probes(self.model.response, self.model.frozen_decoder,
                                                  binding.pack(request))
        selected = order[:count]
        if probes.tangent is None:
            raise ValueError("Direct Thermal proposals require the realized probe chart")
        motions = [*probes.tangent[selected]]
        motions.extend(np.zeros_like(binding.current) for _ in range(count - len(selected)))
        draws = projected_draws(snapshot.source, request.hard, self.normalization["coordinate_scales"],
                                motions, first_slot=first_slot, tangent=True)
        for i, draw in enumerate(draws):
            draw["nfe"] = 0
            if i >= len(selected):
                draw['initial'] = unavailable_stage("no_distinct_supported_probe")
                continue
            j = selected[i]
            if not np.array_equal(draw["initial"]["members"], probes.physical[j]):
                raise ValueError("A selected finite probe changed before correction")
            draw.update(probe_index=int(j), predicted_utility=float(utility[j]))
        if reader.retain_catalogue:
            draws[0]['finite_catalogue'] = probes.physical.tolist()
        draws[0]["finite_preparation"] = dict(reader.last_work, shared_draws=count,
                                              ranked_indices=order.tolist(), ranked_utility=utility[order].tolist())
        return draws

    def clear_cache(self):
        """End the lifetime of the prepared state and its finite predictions together."""
        self._prepared = None
        if getattr(self.model, 'finite_response', None) is not None:
            self.model.probe_reader.clear_cache()

    def _prepare_finite(self, snapshot, contrast, projected):
        from .field_progress import ThermalFiniteMotion

        source = snapshot.source
        # The permission chart can change even if the observation is reused.
        permission = (tuple(source['power_bounds']), source['power_mode'], tuple(source['allowed_counts']),
                      np.asarray(source['locked_axes']).tobytes(), np.asarray(source['locked_survival']).tobytes(),
                      tuple(source['member_ids']), np.asarray(source['members']).tobytes(), source['reynolds'])
        state = (snapshot, contrast, projected)
        if (self._prepared is not None and permission == self._prepared[1]
                and all(x is y for x, y in zip(state, self._prepared[0], strict=True))):
            return self._prepared[2]
        treatment = DONOR_CONTROL if self.configuration == REASSIGNED_PROGRESS_FLOW else self.configuration
        binding = prepare_thermal_field(snapshot, self.normalization, contrast=contrast, treatment=treatment,
                                        relation_seed=self.seed, projected_values=projected,
                                        response_treatment=self.model.finite_response['relation_treatment'])
        motion = ThermalFiniteMotion(binding)
        self._prepared = state, permission, motion
        return motion
