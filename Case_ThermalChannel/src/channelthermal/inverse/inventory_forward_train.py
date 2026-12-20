"""Weak layout pairs from original Thermal Forward TRAIN fields with literal FIT ownership."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from . import multiregion_operations as native
from .inventory_bank import edit_record, native_observations, physical_key, source_record, write_json, write_measured
from .inventory_geometry import POWER_ATOL, RANGE, SUPPORTED_COUNTS, static_failures
from .inventory_packets import OPERATION_NAMES, evaluate


CROSS_COUNT_POWER_RATIO = 1.10


@dataclass(frozen=True)
class NativeLayout:
    case_id: str
    reynolds: float
    members: np.ndarray
    settings: str

    @property
    def count(self):
        return len(self.members)

    @property
    def power(self):
        return float(self.members[:, 2].sum())

    @property
    def identity(self):
        return physical_key(self.reynolds, self.members)


def factual_train_membership(round5):
    """Use R5 metadata for case membership only. Read fields exclusively from Forward TRAIN."""
    bank = Path(round5) / "bank"
    with (bank / "base_attempts.jsonl").open() as stream:
        factual = [row["base_id"] for row in map(json.loads, stream)
                   if row["partition"] == "FIT" and row["population"] == "fit_factual"]
    diagnostic = json.loads((bank / "bank.json").read_text())["fit_diagnostic_ids"]
    if len(factual) != 351 or len(set(factual)) != 351 or len(diagnostic) != 35 or len(set(diagnostic)) != 35:
        raise ValueError("The literal historical FIT factual roster or its 35 monitors changed")
    if not set(diagnostic) <= set(factual):
        raise ValueError("A fixed monitor is absent from the permitted FIT factual roster")
    return factual, diagnostic


def global_controls(config):
    """Compare every global-solver setting, including Re, except numerical retry ceilings.

    Volume heat source, transport and convergence use the domain, flow and thermal
    sections. Local polar-grid and interface settings configure companion arrays
    extracted by save_frame after each global field has already been advanced.
    """
    settings = {name: config[name] for name in ("domain", "flow", "thermal")}
    settings["thermal"] = {key: value for key, value in config["thermal"].items()
                           if key not in ("max_solve_time", "max_steps")}
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _case(archive, case_id):
    group = archive["cases"][case_id]
    if (group.attrs["split"] != "train" or group.attrs["target_mode"] != "converged_final"
            or not group.attrs["converged"] or group.attrs["packed_unconverged"]):
        raise ValueError(f"The native TRAIN terminal field is not qualified for {case_id}")
    return group


def read_native_layout(archive, case_id):
    """Preserve the solver's ordered FP64 layout, rather than packed FP32 descriptors."""
    config = json.loads(_case(archive, case_id)["case_config_json"][()])
    re = float(config["flow"]["re"])
    layout = config["layout"]
    members = np.column_stack((layout["centers"], layout["heat_powers"]))
    if (not np.isfinite(re) or members.shape != (layout["num_modules"], 3)
            or not np.isfinite(members).all() or not config["runtime"]["converged"]):
        raise ValueError(f"Invalid physical TRAIN layout metadata for {case_id}")
    return NativeLayout(case_id, re, members, global_controls(config))


def read_native_observations(archive, case_id):
    """Return native operation-support fields, valid factors, ordered layout, and Re."""
    layout = read_native_layout(archive, case_id)
    group = _case(archive, case_id)
    fields, solid = group["steady_field"][:], group["module_mask"][:]
    xy = np.stack((group["x_grid"][:], group["y_grid"][:]), axis=-1)
    if (fields.shape != (64, 128, 5) or solid.shape != (64, 128)
            or not np.array_equal(xy.reshape(-1, 2)[native.CELLS], native.XY)
            or not np.isin(solid, (0, 1)).all() or not np.isfinite(fields).all()):
        raise ValueError(f"Unexpected native coordinates, material mask or fields for {case_id}")
    observations, valid = native_observations(fields, np.where(solid, 0, -1), layout.members)
    return observations, valid, layout.members, layout.reynolds


def _source(layout, diagnostic):
    family = f"train_{layout.case_id}"
    state = {"root_id": family, "state_id": family, "member_ids": [f"module:{i}" for i in range(layout.count)],
             "members": layout.members.tolist(), "free": [[True] * 3 for _ in layout.members],
             "depth": 0, "reynolds": layout.reynolds, "role": "forward_train"}
    allowed = sorted({layout.count - 1, layout.count, layout.count + 1} & SUPPORTED_COUNTS)
    return source_record(state, family, {family} if diagnostic else set(), "bounded", permissions={"allowed_counts": allowed})


def native_pair_candidates(layouts):
    """Enumerate pairs once. Each retained pair later supplies both ordered directions."""
    groups = defaultdict(list)
    for layout in layouts:
        if not static_failures(layout.members):
            groups[layout.settings].append(layout)
    for group in groups.values():
        for first, second in combinations(group, 2):
            if first.identity == second.identity or abs(first.count - second.count) > 1:
                continue
            if first.count != second.count:
                low, high = max(first.count, second.count), min(1.5 * first.count, 1.5 * second.count)
                smaller, larger = sorted((first.power, second.power))
                if smaller < low - POWER_ATOL or larger > high + POWER_ATOL or larger / smaller > CROSS_COUNT_POWER_RATIO:
                    continue
            yield first, second


def _record(dataset, sources, source, child, source_index, child_index, *, origin):
    first = sources[source.case_id]
    # Assign the nearby incumbents in the target's actual serialized physical order.
    ids = [f"weak_birth:{source.case_id}:{child.case_id}:{i}" for i in range(child.count)]
    for i, j in zip(source_index, child_index, strict=True):
        ids[j] = first["member_ids"][i]
    state = {"root_id": first["family_id"], "state_id": f"train_{child.case_id}", "reynolds": child.reynolds,
             "members": child.members.tolist(), "member_ids": ids}
    name = f"{first['source_id']}->{state['state_id']}"
    result = edit_record(first, state, name, origin, (dataset, source.case_id), (dataset, child.case_id))
    result["bank"] = "forward_train"
    result["matching_rule"] = "exact_hold" if origin == "hold" else "normalized_XY_Hungarian"
    return result


def build_forward_train(dataset, round5, output):
    """Create source/edit rows and exact physical deltas on the permitted native fields."""
    dataset, output = str(Path(dataset).resolve()), Path(output)
    factual, diagnostic = factual_train_membership(round5)
    with h5py.File(dataset, "r") as archive:
        roles = defaultdict(set)
        for key, role in zip(archive["case_ids"].asstr()[:], archive["splits"].asstr()[:], strict=True):
            roles[key].add(role)
        if any(roles[key] != {"train"} for key in factual):
            raise ValueError("The FIT factual roster is not exclusively original Forward TRAIN")
        if tuple(archive["channel_order"].asstr()[:]) != native.CHANNELS:
            raise ValueError("Packed native field channels differ from the Thermal operations")
        layouts = [read_native_layout(archive, key) for key in factual]
        sources = {layout.case_id: _source(layout, layout.case_id in diagnostic) for layout in layouts}
        failures = {row.case_id: static_failures(row.members) for row in layouts}
        if any(failures.values()):
            invalid = {key: value for key, value in failures.items() if value}
            raise ValueError(f"FIT factual source violates the declared bounded design law: {invalid}")
        records = []
        paired = set()
        counts = Counter()
        for first, second in native_pair_candidates(layouts):
            # One physical correspondence and its inverse. Names encode provenance, not persistent hardware identity.
            rows, columns = linear_sum_assignment(cdist(first.members[:, :2] / RANGE[:2], second.members[:, :2] / RANGE[:2], metric="sqeuclidean"))
            records.append(_record(dataset, sources, first, second, rows, columns, origin="weak_layout_pair"))
            records.append(_record(dataset, sources, second, first, columns, rows, origin="weak_layout_pair"))
            counts["same_count" if first.count == second.count else "one_count_step"] += 2
            paired.update((first.case_id, second.case_id))
        for row in layouts:
            indices = np.arange(row.count)
            records.append(_record(dataset, sources, row, row, indices, indices, origin="hold"))
        values = {}
        for row in layouts:
            fields, mask, _, _ = read_native_observations(archive, row.case_id)
            values[row.case_id] = evaluate(fields, mask)
    changes = np.stack([values[row["child_reference"][1]] - values[row["source_reference"][1]] for row in records])
    write_measured(output, sources.values(), records, changes)
    audit = {
        "original_packed_dataset": dataset, "membership_source": str(Path(round5).resolve() / "bank/base_attempts.jsonl"),
        "diagnostic_membership_source": str(Path(round5).resolve() / "bank/bank.json"),
        "train_case_ids": factual, "diagnostic_case_ids": diagnostic,
        "fit_case_count": len(factual), "diagnostic_case_count": len(diagnostic), "unique_physical_layouts": len({row.identity for row in layouts}),
        "count_of_sources_with_a_non_hold_pair": len(paired), "directed_non_hold_pairs": dict(counts), "hold_pairs": len(layouts),
        "count_of_sources_with_no_non_hold_pair": len(layouts) - len(paired), "operation_names": list(OPERATION_NAMES),
        "matching": "Minimum squared XY assignment in normalized physical box units, with inverse correspondence for the reverse direction",
        "pair_controls": "Exact global domain, flow, and thermal settings, excluding retry ceilings. Same or adjacent supported counts, with both total powers legal under both counts' bounds.",
        "pair_provenance": "Both endpoints are original independently measured native TRAIN layouts. Assignment creates a weak correspondence, not a measured installation or deletion history.",
        "cross_count_maximum_power_ratio": CROSS_COUNT_POWER_RATIO, "diagnostic_rows_have_other_pairs": [key for key in diagnostic if key in paired],
    }
    write_json(output / "membership.json", audit)
    return audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("round5", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit = build_forward_train(args.dataset, args.round5, args.output)
    print({key: audit[key] for key in ("fit_case_count", "diagnostic_case_count", "directed_non_hold_pairs", "hold_pairs")})


if __name__ == "__main__":
    main()
