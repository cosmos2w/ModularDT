"""An edit flow whose checkpoint includes a fitted, frozen physical response."""

from copy import deepcopy

import torch

from .field_effects import FiniteEffectDecoder, FiniteEffectEncoder
from .field_finite_condition import FiniteCompatibilityMotion, FiniteProbeReader
from .field_flow import FieldFlow


class PhysicalFieldFlow(FieldFlow):
    """Share the edit flow across requests and use the same frozen effect model."""

    def __init__(self, *, finite_response, finite_compatibility, **dimensions):
        response_dims = finite_response['dimensions']
        super().__init__(**dimensions, finite_width=FiniteCompatibilityMotion.output_width)
        if (dimensions['axes'] != response_dims['axes']
                or dimensions['response_width'] != response_dims['width']
                or dimensions['response_fields'] != response_dims['fields']
                or dimensions['row_dim'] != response_dims.get('row_dim', 19)):
            raise ValueError('Frozen response and field flow use different coordinate, field or row charts')
        self.finite_response = finite_response
        self.finite_compatibility = bool(finite_compatibility)
        self.response = FiniteEffectEncoder(**response_dims).eval().requires_grad_(False)
        self.frozen_decoder = FiniteEffectDecoder(response_dims['width'], response_dims['axes']).eval().requires_grad_(False)
        self.response_row = deepcopy(self.response.row_combiner).requires_grad_(True)
        self.response_row_weight = deepcopy(self.response.row_weight).requires_grad_(True)
        self.finite_motion = FiniteCompatibilityMotion()
        self.probe_reader = FiniteProbeReader()

    def train(self, mode=True):
        super().train(mode)
        self.response.eval()
        self.frozen_decoder.eval()
        return self

    def initialize_response(self, encoder, decoder):
        """Copy response weights and initialize the independent inverse row combiner."""
        self.response.load_state_dict(encoder.state_dict())
        self.frozen_decoder.load_state_dict(decoder.state_dict())
        self.response_row.load_state_dict(encoder.row_combiner.state_dict())
        self.response_row_weight.load_state_dict(encoder.row_weight.state_dict())

    def _response_condition(self, batch, attention):
        axes, finite, _ = self._read_response(batch, attention)
        return axes, finite

    def _read_response(self, batch, attention, *, include_actions=False):
        intervention = batch.get('finite_intervention')
        if intervention not in (None, 'zero_compatibility', 'permuted_signed_effects'):
            raise ValueError(f'Unknown finite response intervention {intervention!r}')
        effect_request = batch['effect_request']
        packets = batch['finite_packets']
        with torch.no_grad():
            features = self.response(effect_request[0])
        axes = self.response.for_request(effect_request, batch, features=features,
                                         row_combiner=self.response_row, row_weight=self.response_row_weight)
        rows = self.probe_reader.read(self.response, self.frozen_decoder, packets, owners=axes.shape[1],
                                      rows=attention.shape[1], device=axes.device,
                                      **({'include_actions': True} if include_actions else {}))
        if not self.finite_compatibility or intervention == 'zero_compatibility':
            with torch.no_grad():
                finite = torch.zeros_like(self.finite_motion(*rows[:3], attention))
        else:
            finite = self.finite_motion(*rows[:3], attention, permutation=intervention == 'permuted_signed_effects')
        return axes, finite, rows
