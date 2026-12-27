"""Evaluate different physical response models on the same legal finite table."""

from copy import copy
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.field_effects import load_finite_response, load_residual_response
from honf_inverse_core.assembly.field_finite_condition import FiniteProbeReader
from honf_inverse_core.assembly.field_finite_score import packet_sites

from .field_flow import prepare_thermal_response_scene


class ThermalResponseSlope:
    """Use raw fields or add corrections before applying the physical row operators."""

    def __init__(self, checkpoint, device, *, residual=True):
        load = load_residual_response if residual else load_finite_response
        self.encoder, self.decoder, self.meta = load(checkpoint, device)
        self.residual = residual
        self.reader = FiniteProbeReader()
        if not self.meta['physical_view']:
            raise ValueError("The slope requires an actual physical source")

    @torch.no_grad()
    def predict(self, scene, source, sites, actions, work=None, *, parts=False):
        # The generator and its other readers can retain their original view.
        view = copy(source)
        normalization = self.meta['normalization']
        if not np.array_equal(source.field_scale, normalization['field_std']):
            raise ValueError("Field units differ from the finite response training units")
        view.response_scene = prepare_thermal_response_scene(
            scene.snapshot, normalization, contrast=scene.contrast, projected_values=scene.projected,
            treatment=self.meta['relation_treatment'], relation_seed=self.meta['seed'])
        return self.reader.predict(self.encoder, self.decoder, view, sites, actions, work=work, parts=parts).cpu()

    def __call__(self, parent, packet, table, work):
        start = perf_counter()
        binding = packet.motion_map.binding
        scale = np.asarray(self.meta['normalization']['coordinate_scales'])[:len(binding.reference)]
        if not np.array_equal(binding.scales, scale):
            raise ValueError("The probe and response motion units differ")
        count = dict(finite_probe_decoder_calls=0, finite_probe_action_site_pairs=0)
        result = self.predict(parent.read.scene, packet.source, packet_sites(packet),
                              table.motions.realized.actions, count)
        work.update(slope_seconds=perf_counter() - start, slope_model=self.meta['configuration'],
                    slope_work=count)
        return table.changes + result if self.residual else result
