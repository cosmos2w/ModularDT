"""Measured Thermal FIT retrieval with label access limited to inherited FIT rows."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from honf_inverse_core.assembly.bank import align_ids

from .assembly_bank import FIELD_CHANNELS, read_train_designs
from .local_assembly_data import _csv_rows, _split_designs
from .redesign_bank_arrays import take_npz_rows


@dataclass(frozen=True)
class FitDesign:
    case_id: str
    group: str
    re: float
    members: np.ndarray
    member_ids: tuple
    fields: np.ndarray
    valid: np.ndarray


class MeasuredFitLookup:
    """Preserve the original case order and score all terms on each measured FIT design."""

    def __init__(self, round1_root, round2_support, compiler):
        root = Path(round1_root)
        designs = read_train_designs(root)
        fit, _ = _split_designs(designs, _csv_rows(Path(round2_support) / "membership.csv"))
        path = root / "dataset" / "train_public_query_fields.npz"
        with np.load(path, allow_pickle=False) as saved:
            input_order = align_ids(saved["case_ids"], [item["case_id"] for item in designs], label="Physical case axis")
            queries = align_ids(saved["query_ids"], compiler.query_ids, label="Physical query axis")
            channels = align_ids(saved["channels"], FIELD_CHANNELS, label="Physical field axis")
        row_ids = [item["source_row"] for item in fit]
        selected = take_npz_rows(path, ("fields", "valid_fluid"), input_order[row_ids])
        fields = selected["fields"][:, queries][:, :, channels]
        fluid = selected["valid_fluid"][:, queries]
        if len(fit) != 351 or len({item["geometry_group"] for item in fit}) != 205:
            raise ValueError("Expected the inherited 351 measured FIT layouts in 205 geometry groups")
        self.by_condition = defaultdict(list)
        self.compiler = compiler
        for index, item in enumerate(fit):
            reynolds = float(item["condition"]["re"])
            members = np.column_stack((item["centers"], item["heat_powers"]))
            ids = tuple(int(slot) for slot in item["member_ids"])
            valid = np.broadcast_to(fluid[index, :, None], fields[index].shape) & np.isfinite(fields[index])
            self.by_condition[item["module_count"], reynolds].append(
                FitDesign(item["case_id"], item["geometry_group"], reynolds, members, ids, fields[index], valid)
            )

    def answers(self, request):
        return tuple(
            state for state in self.by_condition[request.count, request.re]
            if all(term["met"] for term in self.compiler.score_terms(request, state.fields, state.valid, {}))
        )
