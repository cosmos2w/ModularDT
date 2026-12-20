"""Read and charge the complete Thermal observation union in one native call per layout."""

from pathlib import Path

import numpy as np

from .multiregion_operations import CELLS, XY, INLET, OUTLET
from .redesign_service_reading import ServiceReader
from .transport_reader import TransportReader


class MultiregionReader:
    inlet, outlet = INLET, OUTLET

    def __init__(self, round1, checkpoint, *, device, ledger, quota, expected=None):
        self.native = native = TransportReader(Path(round1), Path(checkpoint), device=device)
        if not np.array_equal(native.compiler.cell_indices, CELLS[:32]):
            raise ValueError("Original public Thermal coordinates changed")
        if expected is not None and native.identity != expected:
            raise ValueError("Teacher identity differs from saved experiment")
        # Use the same mapping for stencils and applied original-member coefficients.
        native.compiler.positions = XY.copy()
        native.compiler.cell_indices = CELLS.copy()
        native.compiler.query_ids += tuple(f"cell_{i:04d}" for i in CELLS[32:])
        native.compiler.normalized_positions = XY / (12, 6)
        self.counter = ServiceReader(native, mode="batched_dense", ledger=ledger, quota=quota)

    def read(self, keys, members, reynolds, member_ids, *, organization=True):
        if not len(keys) == len(members) == len(reynolds) == len(member_ids) or not keys:
            raise ValueError("Every layout needs a charge key, prescribed inputs and member order")
        self.counter._charge(keys, "batched_dense")
        observations = self.native.read_batch(
            members, reynolds, member_ids=member_ids, case_keys=keys, organization=organization, native_grid=True,
        )
        work = self.native.last_batch_work
        if work["native_fluid_queries"] != 8192 * len(keys) or work["additional_reader_calls"]:
            raise RuntimeError("Expected a single full native evaluation per input")
        for obs in observations:
            if not obs.valid[self.inlet].all() or not obs.valid[self.outlet].all():
                raise ValueError("Missing observations inside a guaranteed fluid band")
        return observations
