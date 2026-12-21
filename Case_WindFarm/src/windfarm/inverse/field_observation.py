"""Bind fixed-wind horizontal edits to native three-component observations."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import torch

from honf_forward_core.interaction_reused_member_routing.anchored import observe_applied_address_reads
from honf_inverse_core.assembly.field_encoding import FieldObservation, FieldPaths, FieldScene
from honf_inverse_core.assembly.field_feedback import FieldRealization, FieldStateRead
from honf_inverse_core.assembly.joint_coordinates import tangent

from ..content_hypergraph import WIND_CONTENT_COORDINATE_FRAME
from .packet_completion import DESIGN_LOWER_D, DESIGN_UPPER_D, wind_geometry_validity


class WindFieldObserver:
    """Fixed operating input and sampling locations, with no stored CFD fields in the observer."""

    def __init__(self, model, case, positions_D, measure_m3, site_ids, motion_scale_D):
        self.model = model
        self.case = replace(case, run=None, receiver_anchor_coords=None,
                            receiver_anchor_weights=None, receiver_anchor_roles=None)
        if not np.asarray(case.module_present).all():
            raise ValueError("Wind field editing requires a native, unpadded turbine list")
        self.positions = np.array(positions_D, dtype=np.float32, copy=True)
        self.measure = np.array(measure_m3, dtype=np.float64, copy=True)
        self.site_ids = tuple(site_ids)
        self.member_ids = tuple(range(int(case.n_turbines)))
        self.initial = self._layout(case.module_centers[:, :2])
        self.lower = np.maximum(DESIGN_LOWER_D, case.support.lower_D[:2])
        self.upper = np.minimum(DESIGN_UPPER_D, case.support.upper_D[:2])
        self.scales = np.broadcast_to(np.asarray(motion_scale_D, dtype=np.float64), self.initial.shape)
        self.free = np.ones(self.initial.shape, dtype=bool)
        self.projector = tangent(self.free, self.scales, ())
        self.scenario = (case.case, int(case.index), float(case.wind_direction_deg), float(case.diameter_m),
                         tuple(map(float, case.module_centers[:, 2])), tuple(map(float, case.global_context)))
        if (self.positions.ndim != 2 or self.positions.shape[1] != 3
                or np.any(self.positions < case.support.lower_D) or np.any(self.positions > case.support.upper_D)):
            raise ValueError("Every Wind receiver must lie in the fixed three-dimensional native support")
        if not self.is_legal(self.initial):
            raise ValueError("Wind source lacks a legal fixed-height layout in the declared design box")

    def _layout(self, horizontal):
        values = np.array(horizontal, dtype=np.float32, copy=True)
        if values.shape != (len(self.member_ids), 2):
            raise ValueError("Wind horizontal coordinates must align with the original turbine IDs")
        values.setflags(write=False)
        return values

    def _centers(self, horizontal):
        return np.column_stack((horizontal, self.case.module_centers[:, 2]))

    def identify(self, horizontal):
        identity = sha256(repr(self.scenario).encode())
        identity.update(np.ascontiguousarray(horizontal, dtype='<f4').tobytes())
        return identity.hexdigest()

    def is_legal(self, horizontal):
        checks = wind_geometry_validity(self._centers(horizontal), float(self.case.module_features[:, 0].max()),
                                       support_lower_D=self.case.support.lower_D,
                                       support_upper_D=self.case.support.upper_D)
        return checks['inside_design_box'] and checks['inside_native_domain'] and checks['rotors_nonoverlap']

    def realize(self, parent, request, action):
        layout = self._layout(np.clip(parent.state + self.scales * action, self.lower, self.upper))
        return FieldRealization(layout) if self.is_legal(layout) else FieldRealization(None, 'Wind geometry')

    @torch.inference_mode()
    def observe(self, horizontal):
        if not self.is_legal(horizontal):
            raise ValueError("Cannot read a Wind layout outside the physical support")
        parameter = next(self.model.parameters())
        centers = torch.as_tensor(self._centers(horizontal), dtype=parameter.dtype, device=parameter.device)
        queries = torch.as_tensor(self.positions, dtype=parameter.dtype, device=parameter.device)
        indices, weights = [], []

        def capture(prepared, query, reads, anchors, read_index, donor_slot, original, is_module,
                    coefficient, union_index, coalesced):
            batch, site, _ = reads[read_index].unbind(-1)
            donor_ids = torch.cat((prepared.scene.module_ids, prepared.scene.environment_ids), dim=-1)
            if (not torch.equal(donor_ids[batch, donor_slot], original)
                    or not torch.equal(donor_slot < len(self.member_ids), is_module)):
                raise ValueError("Wind applied paths lost their original donor IDs")
            live = coefficient > 0
            indices.append(torch.stack((site, anchors[read_index], donor_slot), dim=-1)[live].cpu().numpy())
            weights.append(coefficient[live].cpu().numpy())

        with observe_applied_address_reads(capture):
            scene = self.model.make_scene(self.case, centers, module_ids=self.member_ids)
            query = self.model.make_query(scene, queries)
            output = self.model.core.decode(self.model.core.prepare(scene), query)
            velocity, _, _ = self.model.transforms.physical_velocity(output.joint_fields, query.coordinates)
        if scene.coordinate_frame_key != WIND_CONTENT_COORDINATE_FRAME or not indices:
            raise ValueError("Wind observer did not expose applied routes in the saved wind-relative frame")
        receivers = scene.environment_coordinates[0].cpu().numpy()
        observed = FieldObservation(velocity[0].cpu().numpy(), np.ones((len(queries), 3), dtype=bool),
                                    self.positions, self.measure, self.site_ids,
                                    WIND_CONTENT_COORDINATE_FRAME, self.scenario)
        paths = FieldPaths(np.concatenate(indices), np.concatenate(weights), environment_donors=receivers)
        normalizer = self.model.transforms.normalizer
        field_scale = np.asarray(normalizer.safe_std) * normalizer.u_ref_mps
        result = FieldScene(observed, scene.module_features[0].cpu().numpy(), centers.cpu().numpy(),
                            self.free, self.scales, self.projector, receivers, paths=paths,
                            context=scene.operating_features[0].cpu().numpy(), member_ids=self.member_ids,
                            position_origin=self.case.support.lower_D, position_scale=self.case.support.extent_D,
                            field_scale=field_scale, field_center=np.asarray(normalizer.mean) * normalizer.u_ref_mps,
                            receiver_measure=scene.environment_measure[0].cpu().numpy(),
                            axis_reference=(horizontal - self.case.support.lower_D[:2]) / self.case.support.extent_D[:2])
        return FieldStateRead(self.identify(horizontal), result)
