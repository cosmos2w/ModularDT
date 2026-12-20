"""Spatial field requests on the same hybrid edit law and bounded decoder."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from honf_inverse_core.assembly.spatial_conditions import SpatialCondition
from .inventory_encoding import resource_masks
from .inventory_service import InventoryGenerator
from .spatial_reader import POSITIONS


@dataclass(frozen=True)
class _Packet:
    condition: SpatialCondition

    @property
    def required_xy(self):
        return POSITIONS[list(self.condition.required_sites)]

    @property
    def rows(self):
        # The episode stores full terms once, separately from the sampled records.
        return tuple(dict(scale=r.scale, low=r.low, high=r.high, role=r.role,
                          low_closed=r.low_closed, high_closed=r.high_closed,
                          dimension=r.dimension, hint_strength=r.hint_strength)
                     for r in self.condition.rows)


class SpatialGenerator(InventoryGenerator):
    def __init__(self, model, normalization, configuration, seed, epoch):
        super().__init__(model, normalization, configuration, seed, epoch, treatment=configuration)

        self._prepared = OrderedDict()

    def condition(self, snapshot, packet, normalization, treatment):
        from .spatial_encoding import _segment_indices, pack_condition, prepare_source

        key = id(snapshot), treatment
        if key not in self._prepared:
            if len(self._prepared) == 32:
                self._prepared.popitem(last=False)
            self._prepared[key] = snapshot, prepare_source(snapshot, normalization, treatment, cache_bytes=2**21)
        self._prepared.move_to_end(key)
        _, prepared = self._prepared[key]
        arrays = pack_condition(prepared, packet.condition)
        if prepared.routes is None:
            return arrays, None
        arrays.update(_segment_indices(arrays))
        return arrays, prepared.routes.statistics

    @classmethod
    def load(cls, checkpoint, device="cpu", *, frozen=False):
        from honf_runtime.compat import load_trusted_checkpoint

        if frozen:
            old = InventoryGenerator.load(checkpoint, device=device)
            if old.configuration != "Routed_Field_Flow" or old.epoch != 1000:
                raise ValueError("Expected the final raw routed straight reference")
            return cls(old.model, old.normalization, "Frozen_R8_Moments", old.seed, old.epoch)
        from honf_inverse_core.assembly.spatial_fit import restore_model

        state = load_trusted_checkpoint(checkpoint, map_location="cpu")
        model, normalization = restore_model(checkpoint, device)
        return cls(model, normalization, state["configuration"], state["seed"], state["epoch"])

    def draw(self, snapshot, packet, **kwargs):
        field = snapshot.observation.field
        if packet.impossible or not field.valid[list(packet.required_sites)].any(axis=1).all():
            raise ValueError("No valid clearance for this condition")
        if any(not field.valid[site, factor] for site, factor in packet.required_factors):
            raise ValueError("Unavailable requested field")
        eligible = resource_masks(snapshot.source)
        if kwargs.get("keep_inventory"):
            eligible[1:] = False
        batch = super().draw(snapshot, _Packet(packet), **kwargs)
        batch["inventory_options"] = eligible.any(axis=1).tolist()
        batch["inventory_choices"] = int(eligible.sum())
        return batch


def next_source(source, draw, capture_id):
    """Transfer surviving locks, persistent IDs and the immutable initial envelope."""
    if not draw["legal"]:
        raise ValueError("A rejected edit cannot become a parent")
    ids = draw["member_ids"]
    locks = dict(zip(source["member_ids"], source["locked_axes"], strict=True))
    survival = dict(zip(source["member_ids"], source["locked_survival"], strict=True))
    if any(survival[k] for k in survival.keys() - set(ids)):
        raise ValueError("A locked disk was removed")
    if len(set(ids)) != len(ids) or len(ids) not in source["allowed_counts"]:
        raise ValueError("Invalid member IDs or escaped inventory envelope")
    if not np.isfinite(draw["members"]).all():
        raise ValueError("Non-finite member coordinates")
    return {**source, "capture_id": capture_id, "members": draw["members"], "member_ids": ids,
            "locked_axes": [locks.get(k, [False] * 3) for k in ids],
            "locked_survival": [survival.get(k, False) for k in ids]}
