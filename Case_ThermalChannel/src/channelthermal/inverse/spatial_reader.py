"""Native-site frozen field and applied path observations for spatial requests."""

from dataclasses import replace

import numpy as np

from .inventory_capture import InventoryCapture
from .inventory_reader import InventoryReader
from .multiregion_operations import CELLS, INLET, OUTLET, TARGET_MASK
from .redesign_service_reading import ServiceReader
from .transport_reader import TransportReader

SITES = np.arange(8192)
POSITIONS = (np.column_stack((SITES % 128, SITES // 128)) + .5) * (6 / 64)
PERMITTED = np.ones((len(SITES), 5), bool)
PERMITTED[CELLS] = TARGET_MASK
PERMITTED[:, 3] = False


def visible_field_mask(field, sites=SITES):
    """Physical support for native fields in the supplied cell order."""
    clearance = np.min(np.linalg.norm(
        POSITIONS[sites, None] - field.members[None, :, :2], axis=-1), axis=1)
    return field.valid & PERMITTED[sites] & (clearance >= .45001)[:, None]


def visible_observation(observation):
    field = observation.field
    valid = visible_field_mask(field)
    available = valid.any(1) & (field.module_mass > 0)
    return replace(observation, field=replace(
        field, fields=np.where(valid, field.fields, 0.), valid=valid,
        organization_available=available, shares=np.where(available[:, None], field.shares, 0.)))


class SpatialReader(InventoryReader):
    """Install the complete physical cell map before building any read stencil."""

    inlet, outlet = CELLS[INLET], CELLS[OUTLET]

    @classmethod
    def from_prescribed(cls, checkpoint, *, device, ledger, quota):
        """Use the same full public dispatch without loading a request bank."""
        reader = cls.__new__(cls)
        reader.native = TransportReader.from_native_cells(checkpoint, SITES, device=device)
        reader.counter = ServiceReader(reader.native, mode="batched_dense", ledger=ledger, quota=quota)
        return reader

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        compiler = self.native.compiler
        compiler.cell_indices = SITES
        compiler.positions = POSITIONS
        compiler.normalized_positions = POSITIONS / (12, 6)
        compiler.query_ids = tuple(f"cell_{i:04d}" for i in SITES)

    def read(self, keys, members, reynolds, member_ids):
        return [visible_observation(item) for item in super().read(keys, members, reynolds, member_ids)]


class SpatialCapture(InventoryCapture):
    cells, positions = SITES, POSITIONS

    def __init__(self, root):
        super().__init__(root)
        if self.shards and self._load(self.shards[0])["fields"].shape[1:] != (8192, 5):
            raise ValueError("Expected native spatial captures, received a cropped observation.")
