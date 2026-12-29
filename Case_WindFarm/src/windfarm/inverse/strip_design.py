"""Eight crosswind strips in each of two fixed inflow boxes at three winds."""

from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import torch
from honf_forward_core.interaction_reused_member_routing.anchored import observe_applied_address_reads

from .site_design import WINDS, WindSite, inflow_boxes, inflow_quadrature

STRIP_ORDERS = (4, 2, 6)


def lateral_strips(hubs):
    boxes, _ = inflow_boxes(hubs)
    strips = np.repeat(boxes, 8, axis=0)
    strips[:, 1, :] = strips[:, 1, :1] + np.tile(np.arange(8), 2)[:, None] / 8 + [0.0, 0.125]
    return strips


class InflowStripSite:
    """Keep the original site's geometry rules and read all winds as one batch.

    The only cached tensors describe static member attributes, environmental
    locations and query points. Every candidate gets new physical coordinates
    and a fresh forward preparation before decoding.
    """

    def __init__(self, site: WindSite, *, locked=None, batch_size=3):
        self.site = site
        self.model = site.observers[0].model
        self.locked = locked
        self.batch_size = batch_size
        if (
            batch_size < 1
            or locked is not None
            and (locked not in range(len(site.origins[0])) or locked in site.receivers)
        ):
            raise ValueError("Invalid batch size or requested additional lock")
        self.cases = [obs.case for obs in site.observers]
        self.boxes = np.stack(
            [lateral_strips(case.module_centers[list(site.receivers)]) for case in self.cases]
        )
        points, weights, labels = inflow_quadrature(self.boxes[0], 80, STRIP_ORDERS)
        # Identical points relative to each hub, retaining float64 geometry until casting.
        self.points = np.stack(
            [points, *(inflow_quadrature(box, 80, STRIP_ORDERS)[0] for box in self.boxes[1:])]
        )
        self.labels = labels
        self.weights = weights / np.bincount(labels, weights=weights)[labels]
        self.measurement_xy = (self.boxes.mean(3)[..., :2] @ site.rotations.transpose(0, 2, 1)).reshape(48, 2)
        self._templates = {}

    def legal(self, delta):
        return self.site.legal(delta) and (self.locked is None or not np.any(np.asarray(delta)[self.locked]))

    def physical_id(self, delta):
        return np.ascontiguousarray(self.site.coordinates(delta), dtype="<f4").tobytes()

    def read(self, deltas, paths=False):
        if not all(self.legal(delta) for delta in deltas):
            raise ValueError("Invalid physical relocation or locked member")
        count = 1 if paths else self.batch_size
        return [
            record
            for start in range(0, len(deltas), count)
            for record in self._batch(deltas[start : start + count], paths)
        ]

    def _template(self, count):
        if count not in self._templates:
            scene = self.model.make_scene_batch(self.cases * count)
            q = scene.module_coordinates.new_tensor(self.points).repeat(count, 1, 1)
            self._templates[count] = scene, self.model.make_query(scene, q)
        return self._templates[count]

    @torch.inference_mode()
    def _batch(self, deltas, paths):
        base, query = self._template(len(deltas))
        xy = np.concatenate([self.site.coordinates(delta) for delta in deltas])
        centers = base.module_coordinates.clone()
        centers[:, :, :2] = centers.new_tensor(xy)
        scene = replace(base, module_coordinates=centers)
        n, receivers = scene.num_modules, scene.num_environment_tokens
        if paths:
            mass = np.zeros((48, receivers, n + receivers))
            counts = np.zeros((48, 2), dtype=np.int64)

        def capture(
            prepared,
            tile,
            reads,
            anchors,
            read_index,
            donor_slot,
            original,
            is_module,
            coefficient,
            union_index,
            coalesced,
        ):
            batch, site, _ = reads[read_index].unbind(-1)
            ids = torch.cat((scene.module_ids, scene.environment_ids), dim=-1)
            if not torch.equal(ids[batch, donor_slot], original) or not torch.equal(donor_slot < n, is_module):
                raise ValueError("The applied path lost its original donor identity")
            points, wind, receiver, donor = (
                torch.stack((tile.query_ids[batch, site], batch, anchors[read_index], donor_slot)).cpu().numpy()
            )
            weights = coefficient.cpu().numpy()
            if not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError("Invalid applied Wind path")
            rows = wind * 16 + self.labels[points]
            keys = (rows * receivers + receiver) * (n + receivers) + donor
            mass.ravel()[:] += np.bincount(keys, weights=weights * self.weights[points], minlength=mass.size)
            counts.ravel()[:] += np.bincount((2 * rows + (donor >= n))[weights > 0], minlength=counts.size)

        with observe_applied_address_reads(capture) if paths else nullcontext():
            prepared = self.model.core.prepare(scene)
            output = self.model.core.decode(prepared, query)
            velocity, _, _ = self.model.transforms.physical_velocity(output.joint_fields, query.coordinates)
        speed = velocity[..., 0].cpu().numpy().reshape(len(deltas), 48, -1)
        if not np.isfinite(speed).all():
            raise ValueError("Unsupported inflow velocity")
        values = speed @ self.weights[: speed.shape[-1]]
        records = [
            {"values": means, "peak": field.max(axis=1)} for means, field in zip(values, speed, strict=True)
        ]
        if paths:
            if not np.all(counts.sum(1) > 0):
                raise ValueError("No applied path on a Wind strip")
            turbine = mass[:, :, :n]
            env = mass[:, :, n:]
            anchor = scene.environment_coordinates.cpu().numpy().astype(float)
            distance = np.linalg.norm(anchor[:, :, None] - centers.cpu().numpy()[:, None], axis=-1)
            receiver_xy = anchor[..., :2] @ self.site.rotations.transpose(0, 2, 1)
            measured = self.measurement_xy
            records[0].update(
                receiver_mass=turbine,
                receiver_distance=distance.repeat(16, axis=0),
                receiver_xy=receiver_xy.repeat(16, axis=0),
                receiver_role=np.ones(receivers, int),
                measurement_xy=measured,
                mass=turbine.sum(1),
                distance=np.linalg.norm(measured[:, None] - (self.site.origins[0] + deltas[0]), axis=2),
                path_counts=counts,
                environment_mass=env.sum(2),
                environment_donor_mass=env.sum(1),
            )
        return records


def strip_context(prefix, *, frames, supports, **options):
    """Use the tightest native and design clearances in the three aligned frames."""
    from honf_inverse_core.assembly.relocation_context import physical_context

    from .packet_completion import DESIGN_LOWER_D, DESIGN_UPPER_D

    frames = np.asarray(frames, float)
    supports = np.asarray(supports, float)
    lower = np.maximum(supports[:, 0, :2], DESIGN_LOWER_D)
    upper = np.minimum(supports[:, 1, :2], DESIGN_UPPER_D)
    bounds = np.stack((frames - lower[:, None], upper[:, None] - frames), axis=-1)
    limits = bounds.min(0).reshape(len(frames[0]), 4)
    if not np.isfinite(limits).all() or np.min(limits) < 0:
        raise ValueError("Member outside original physical support")
    return physical_context(
        prefix,
        xy=frames[0],
        bounds=limits,
        quantities=np.full(48, 3),
        measures=np.full(48, 0.125),
        flow=0,
        angles=np.repeat(np.deg2rad(np.asarray(WINDS) - 270), 16),
        strips=np.tile((np.arange(8) + 0.5) / 8 - 0.5, 6),
        **options,
    )
