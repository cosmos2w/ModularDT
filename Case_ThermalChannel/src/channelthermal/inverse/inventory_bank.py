"""Round 8 source ownership and independent Thermal layout evidence."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import islice
from functools import lru_cache
import json
from pathlib import Path

import h5py
import numpy as np

from . import multiregion_operations as native
from .inventory_geometry import POWER_ATOL, RANGE, SUPPORTED_COUNTS, separation, static_failures
from .inventory_packets import evaluate


ATOL = POWER_ATOL


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def write_rows(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def physical_key(reynolds, members, *, ordered=False):
    triples = tuple(tuple(float(value) for value in disk) for disk in members)
    return float(reynolds), triples if ordered else tuple(sorted(triples))


def matched_distance(first, second):
    """Unordered padded matching with the declared unmatched cost and cap."""
    return separation(first, second)["distance"]


def inherited_sources(round7):
    """Resolve the later split before exporting any inherited layout."""
    plan = json.loads((Path(round7) / "development/combined/bank_plan.json").read_text())
    monitor = set(plan["monitor_ids"]["training_scales"])
    families = {root for root, role in plan["roles"].items() if role == "learning"}
    if not monitor <= families:
        raise ValueError("The inherited monitoring panel contains a non-learning root")
    roots = []
    for family_id in sorted(families):
        state = plan["states"][plan["root_states"][family_id]]
        if state.get("quarantine") or state["owner_id"] != family_id or state["role"] != "learning":
            raise ValueError(f"Invalid learning ownership for {family_id}")
        roots.append(capture_record(state, family_id, monitor))
    return plan, families, roots


def capture_record(state, capture_id, monitor):
    return {
        "source_id": capture_id,
        "capture_id": capture_id,
        "family_id": state["root_id"],
        "members": state["members"],
        "member_ids": state["member_ids"],
        "reynolds": state["reynolds"],
        "role": state["role"],
        "monitor": state["state_id"] == state["root_id"] and state["root_id"] in monitor,
    }


def source_record(state, capture_id, monitor, mode, *, role=None, permissions=None):
    source = capture_record(state, capture_id, monitor)
    members = np.asarray(state["members"], dtype=np.float64)
    count = len(members)
    total = float(members[:, 2].sum())
    permissions = permissions or {}
    source.update(
        source_id=f"{capture_id}:{mode}", power_mode=mode,
        original_source=state["depth"] == 0,
        power_bounds=[count, 1.5 * count] if mode == "bounded" else [total, total],
        allowed_counts=permissions.get("allowed_counts", [count]),
        locked_survival=permissions.get("survival_lock", [False] * count),
        locked_axes=permissions.get("immutable_axes", np.logical_not(state["free"]).tolist()),
        socket_sites=permissions.get("socket_sites") or [],
        source_occupancy=permissions.get("source_occupancy") or [],
        required_public=list(state.get("required_queries", ())),
    )
    if role is not None:
        source["role"] = role
    return source


def edit_record(source, child, edit_id, origin, source_ref, child_ref, *, metadata=None):
    """Verify surviving IDs, active axes, geometry and power before an edit can be used."""
    before, after = (np.asarray(row["members"], dtype=np.float64) for row in (source, child))
    before_ids, after_ids = source["member_ids"], child["member_ids"]
    if (len(set(before_ids)) != len(before_ids) or len(set(after_ids)) != len(after_ids)
            or len(before_ids) != len(before) or len(after_ids) != len(after)):
        raise ValueError("member_identity")
    if source["family_id"] != child["root_id"] or source["reynolds"] != child["reynolds"]:
        raise ValueError("family_or_controls")
    if len(after) not in source["allowed_counts"] or len(after) not in SUPPORTED_COUNTS:
        raise ValueError("count")
    fixed_total = None if source["power_mode"] == "bounded" else source["power_bounds"][0]
    failures = static_failures(after, allowed_counts=source["allowed_counts"], fixed_total=fixed_total)
    if failures:
        raise ValueError(failures[0])
    after_index = {key: index for index, key in enumerate(after_ids)}
    survivor_map = [after_index.get(key, -1) for key in before_ids]
    survives = np.asarray(survivor_map) >= 0
    if (np.asarray(source["locked_survival"], dtype=bool) & ~survives).any():
        raise ValueError("locked_survival")
    difference = np.zeros(before.shape, dtype=np.float64)
    difference[survives] = after[np.asarray(survivor_map)[survives]] - before[survives]
    active = difference != 0
    if (active & np.asarray(source["locked_axes"], dtype=bool)).any():
        raise ValueError("locked_axis")
    total = float(after[:, 2].sum())
    low, high = source["power_bounds"]
    if not max(float(len(after)), low) - ATOL <= total <= min(1.5 * len(after), high) + ATOL:
        raise ValueError("power_law")
    occupancy = []
    if source["power_mode"] == "socket":
        pair = np.all(after[:, None, :2] == np.asarray(source["socket_sites"])[None, :, :], axis=-1)
        if not (pair.sum(axis=1) == 1).all() or not np.allclose(after[:, 2], total / len(after), atol=1e-14, rtol=0):
            raise ValueError("socket_law")
        occupancy = pair.argmax(axis=1).tolist()
        if len(set(occupancy)) != len(occupancy):
            raise ValueError("socket_occupancy")
        for previous, current in enumerate(survivor_map):
            stayed = source["source_occupancy"][previous] in occupancy
            if stayed != (current >= 0) or stayed and source["source_occupancy"][previous] != occupancy[current]:
                raise ValueError("socket_correspondence")
    if len(after) > len(before):
        mechanism = "net_increase"
    elif len(after) < len(before):
        mechanism = "net_decrease"
    elif not survives.all():
        mechanism = "replacement"
    else:
        position, power = (np.any(np.abs(values) > ATOL) for values in (difference[:, :2], difference[:, 2]))
        mechanism = ("hold", "power_only", "motion_only", "motion_and_power")[2 * int(position) + int(power)]
    if mechanism == "hold" and not np.array_equal(after[np.asarray(survivor_map)], before):
        raise ValueError("numerically_indeterminate_edit")
    if metadata and metadata.get("motion") is not None:
        history_motion = np.asarray(metadata["motion"]) * RANGE
        if list(before_ids) != list(after_ids) or not np.allclose(history_motion, difference, atol=1e-10, rtol=0):
            raise ValueError("executed_motion")
    return {
        "edit_id": edit_id, "source_id": source["source_id"], "child_id": child["state_id"],
        "members": child["members"], "member_ids": after_ids, "final_count": len(after),
        "active_axes": active.tolist(), "survivor_map": survivor_map,
        "birth_ids": [key for key in after_ids if key not in before_ids],
        "child_occupancy": occupancy,
        "mechanism": mechanism, "origin": origin,
        "source_reference": source_ref, "child_reference": child_ref,
        "largest_position_motion": float(np.linalg.norm(difference[:, :2], axis=1).max()),
        "largest_power_motion": float(np.abs(difference[:, 2]).max()),
        "position_radius": float(np.linalg.norm(difference[:, :2] / RANGE[:2], axis=1).max()),
        "power_radius": float(np.abs(difference[:, 2] / RANGE[2]).max()),
    }


@dataclass(frozen=True)
class LegacyRecords:
    sources: dict
    captures: dict
    edits: list
    rectangles: list
    states: dict
    paths: dict
    parity: list
    receipts: dict


def _archive_paths(round6, round7):
    return {
        "r6": Path(round6) / "development/simulation/physical.h5",
        "r7_construction": Path(round7) / "private/construction/simulation/physical.h5",
        "r7_visited": Path(round7) / "development/visited/simulation/physical.h5",
    }


def _archive_cases(path):
    with h5py.File(path, "r") as archive:
        return set(archive["cases"])


def _reference(state, label, paths, archive_cases):
    key = state.get("physical_id")
    if label == "r7":
        label = "r7_visited" if key in archive_cases["r7_visited"] else "r7_construction"
    if key in archive_cases[label]:
        return str(paths[label].absolute()), key
    return None


def _rectangles(plan, label):
    if label == "r6":
        for root, triplets in plan["mixed"].items():
            for triplet in triplets:
                yield root, triplet
    else:
        for root, rectangle in plan["rectangles"].items():
            if rectangle["complete_geometry"]:
                yield root, rectangle["actions"]


def reconcile_legacy(round6, round7):
    plan7, families, roots = inherited_sources(round7)
    plan6 = json.loads((Path(round6) / "development/training_geometry/bank_plan.json").read_text())
    monitor = set(plan7["monitor_ids"]["training_scales"])
    plans = {"r6": plan6, "r7": plan7}
    paths = _archive_paths(round6, round7)
    archive_cases = {label: _archive_cases(path) for label, path in paths.items()}
    # Excluded states contribute ownership keys only. Their solver values are never read.
    forbidden = {physical_key(state["reynolds"], state["members"])
                 for plan in plans.values() for state in plan["states"].values()
                 if state["root_id"] not in families or state.get("quarantine")}
    private = {
        physical_key(plan7["states"][row["child_id"]]["reynolds"], plan7["states"][row["child_id"]]["members"])
        for row in plan7["actions"].values() if row.get("child_id") and "private_witness" in row["uses"]
    }
    forbidden |= private
    owners = defaultdict(set)
    for plan in plans.values():
        for state in plan["states"].values():
            if state["root_id"] in families and state.get("physical_id"):
                owners[physical_key(state["reynolds"], state["members"])].add(state["root_id"])
    cross_family = {key for key, owners_for_key in owners.items() if len(owners_for_key) > 1}
    forbidden |= cross_family
    counts = Counter()
    measured = {}
    state_refs = {}
    sources, captures, rectangles = {}, {}, []
    capture_ids = {}
    links = {}
    raw_links = {}
    raw_states = {}
    accepted = {}
    for label, plan in plans.items():
        state_key = {key: physical_key(row["reynolds"], row["members"])
                     for key, row in plan["states"].items() if row["root_id"] in families and not row.get("quarantine")}
        raw_states[label] = {state_key[key] for key in state_key if plan["states"][key].get("physical_id")}
        raw_links[label] = set()
        for key, unordered in state_key.items():
            state = plan["states"][key]
            if unordered in forbidden or state["role"] != "learning" or state["owner_id"] != state["root_id"]:
                continue
            ref = _reference(state, label, paths, archive_cases)
            if ref is None:
                continue
            state_refs[label, key] = ref
            measured[ref] = state
        for action_id, action in plan["actions"].items():
            base_id, child_id = action["base_id"], action.get("child_id")
            if base_id not in state_key or child_id not in state_key:
                continue
            pair = state_key[base_id], state_key[child_id]
            if pair[0] == pair[1]:
                continue
            before, after = (plan["states"][key] for key in (base_id, child_id))
            if before.get("physical_id") and after.get("physical_id"):
                raw_links[label].add(pair)
            if set(pair) & forbidden:
                counts["withheld_identity"] += 1
                continue
            before_ref, after_ref = state_refs.get((label, base_id)), state_refs.get((label, child_id))
            if before_ref is None or after_ref is None:
                counts["missing_independent_pair"] += 1
                continue
            if action.get("failure") or set(action.get("uses", ())) <= {"teacher_only", "private_witness"} and label == "r7":
                counts["withheld_action"] += 1
                continue
            if before["member_ids"] != after["member_ids"] or before["free"] != after["free"]:
                counts["legacy_correspondence"] += 1
                continue
            power_change = sum(row[2] for row in before["members"]) - sum(row[2] for row in after["members"])
            conserved = abs(power_change) <= ATOL
            if action.get("power_rule") == "fixed_total" and not conserved:
                counts["invalid_fixed_total"] += 1
                continue
            ordered = physical_key(before["reynolds"], before["members"], ordered=True)
            identity = (before["root_id"], ordered, tuple(before["member_ids"]), tuple(map(tuple, before["free"])))
            capture_id = capture_ids.setdefault(identity, before["state_id"])
            for mode in (("bounded", "fixed") if conserved else ("bounded",)):
                source = source_record(before, capture_id, monitor, mode)
                try:
                    edit = edit_record(source, after, f"{action_id}:{mode}", "observed", before_ref, after_ref, metadata=action)
                except ValueError as error:
                    counts[str(error)] += 1
                    continue
                edit["bank"] = label
                sources[source["source_id"]] = source
                captures[capture_id] = capture_record(before, capture_id, monitor)
                accepted[label, action_id] = (edit, pair)
                key = source["source_id"], pair[1]
                if key in links:
                    counts["duplicate_directed_outcome"] += 1
                else:
                    links[key] = edit
    rectangle_keys = set()
    for label, plan in plans.items():
        for root, triplet in _rectangles(plan, label):
            if root not in families or len(triplet) != 3 or not all((label, action) in accepted for action in triplet):
                continue
            rows, pairs = zip(*(accepted[label, action] for action in triplet), strict=True)
            if len({pair[0] for pair in pairs}) != 1 or len({pairs[0][0], *(pair[1] for pair in pairs)}) != 4:
                continue
            key = pairs[0][0], frozenset((pairs[0][1], pairs[1][1]))
            if key in rectangle_keys:
                continue
            source = sources[rows[0]["source_id"]]
            original = np.asarray(source["members"])
            first, second, both = (np.asarray(row["members"]) - original for row in rows)
            first_actor, second_actor = [np.flatnonzero(np.any(np.abs(delta) > ATOL, axis=1)) for delta in (first, second)]
            if (len(first_actor) != 1 or len(second_actor) != 1 or first_actor[0] == second_actor[0]
                    or not np.allclose(first + second, both, atol=1e-10, rtol=0)):
                counts["invalid_rectangle"] += 1
                continue
            rectangle_keys.add(key)
            rectangles.append({
                "family_id": root, "source_id": source["source_id"], "capture_id": source["capture_id"],
                "bank": label, "monitor": root in monitor,
                "member_index": [int(first_actor[0]), int(second_actor[0])],
                "motion": [first[first_actor[0]].tolist(), second[second_actor[0]].tolist()],
                "references": [rows[0]["source_reference"], *(row["child_reference"] for row in rows)],
                "action_ids": list(triplet),
            })
    shared = defaultdict(dict)
    for ref, state in measured.items():
        layout = physical_key(state["reynolds"], state["members"], ordered=True)
        shared[layout]["r6" if ref[0] == str(paths["r6"].absolute()) else "r7"] = ref
    parity = [(refs["r6"], refs["r7"]) for refs in shared.values() if len(refs) == 2]
    receipts = {
        "allowlist_families": len(families), "historical_roles": dict(Counter(plan7["roles"].values())),
        "root_count": len(roots), "cross_family_exact_identities": len(cross_family),
        "private_witness_keys": len(private), "excluded": dict(counts),
        "candidate_physical_inputs": {label: len(rows) for label, rows in raw_states.items()},
        "candidate_directed_pairs": {label: len(rows) for label, rows in raw_links.items()},
        "candidate_union_physical_inputs": len(set.union(*raw_states.values())),
        "candidate_union_directed_pairs": len(set.union(*raw_links.values())),
        "candidate_rectangles": len(rectangles),
    }
    return LegacyRecords(sources, captures, list(links.values()), rectangles, measured, paths, parity, receipts)


def _validate_archive(archive):
    expected = {
        "field_order": ",".join(native.CHANNELS), "member_order": "x,y,power",
        "target_mode": "converged_final", "fluid": "module_id < 0",
    }
    if any(archive.attrs.get(name) != value for name, value in expected.items()):
        raise ValueError(f"Native archive conventions differ in {archive.filename}")
    if not np.array_equal(archive["query_cell_indices"][:], native.CELLS[:32]):
        raise ValueError(f"Native public cells differ in {archive.filename}")
    if not np.array_equal(archive["xy"][:].reshape(-1, 2)[native.CELLS], native.XY):
        raise ValueError(f"Native coordinate map differs in {archive.filename}")
    if not np.array_equal(archive["positions"][:], native.XY[:32]):
        raise ValueError(f"Native public coordinates differ in {archive.filename}")


@lru_cache(maxsize=8)
def _open_archive(path):
    archive = h5py.File(path, "r")
    try:
        _validate_archive(archive)
    except Exception:
        archive.close()
        raise
    return archive


def read_physical(reference, *, state=None, archive=None):
    """Read one independently converged layout by an already authorized reference."""
    path, key = reference
    archive = _open_archive(path) if archive is None else archive
    group = archive["cases"][key]
    config = json.loads(group.attrs["runtime"])
    runtime = config["runtime"]
    if not runtime["converged"] or runtime["converged_step"] != runtime["final_step"]:
        raise ValueError("unconverged")
    members = group["members"][:]
    re = group.attrs["reynolds"]
    layout = config["layout"]
    if (members.dtype != np.dtype("float64") or config["flow"]["re"] != re
            or not np.array_equal(members, np.column_stack((layout["centers"], layout["heat_powers"])))):
        raise ValueError("physical_config_identity")
    if state is not None:
        if re != state["reynolds"] or not np.array_equal(members, state["members"]):
            raise ValueError("physical_ordered_identity")
        if "role" in group.attrs and group.attrs["role"] != state["role"]:
            raise ValueError("physical_role")
        if "root_id" in group.attrs and group.attrs["root_id"] != state["root_id"]:
            raise ValueError("physical_owner")
    # Match physical solver controls, excluding runtime penalties, retry limits and case labels.
    settings = {
        "domain": {"lx": 12.0, "ly": 6.0, "nx": 128, "ny": 64, "module_radius": 0.45, "min_gap": 0.2},
        "flow": {"dt": 0.01, "warmup_time": 10.0, "u_in": 1.0, "viscosity_scale": 1.0,
                 "flow_model": "analytic_wake", "apply_projection": False},
        "thermal": {"enabled": True, "t_in": 0.0, "t_wall": 0.0, "solid_alpha": 0.01,
                    "fluid_alpha": 0.02, "solid_k": 1.0, "fluid_k": 1.0, "heat_start_time": 0.1,
                    "stop_on_convergence": True, "convergence_window": 10, "convergence_tol": 1e-4,
                    "convergence_rel_tol": 1e-5, "require_heat_active_for_convergence": True},
    }
    if any(config[section].get(key) != value for section, values in settings.items() for key, value in values.items()):
        raise ValueError("physical_solver_controls")
    field, mask = group["field"][:], group["module_id"][:]
    if (field.shape != (64, 128, 5) or mask.shape != (64, 128) or not np.isfinite(field).all()
            or not np.array_equal(np.unique(mask), np.arange(-1, len(members)))):
        raise ValueError("physical_field_or_material_mask")
    if (not np.array_equal(mask.ravel()[native.CELLS[:32]] < 0, group["query_fluid"][:])
            or not np.array_equal(field.reshape(-1, 5)[native.CELLS[:32]], group["query_fields"][:])):
        raise ValueError("physical_public_parity")
    return field, mask, members


def native_observations(field, mask, members):
    native_fields = field.reshape(-1, 5)[native.CELLS].astype(np.float64)
    public_clear = np.min(np.linalg.norm(members[:, None, :2] - native.XY[None, :32, :], axis=-1), axis=0)
    fluid = mask.ravel()[native.CELLS] < 0
    fluid[:32] &= public_clear >= 0.45001
    return native_fields, fluid[:, None] & native.TARGET_MASK & np.isfinite(native_fields)


def _parity(rectified, states):
    maximum_error = np.zeros(5, dtype=np.float64)
    with ExitStack() as stack:
        paths = {path for pair in rectified for path, _ in pair}
        archives = {path: stack.enter_context(h5py.File(path, "r")) for path in paths}
        for archive in archives.values():
            _validate_archive(archive)
        for old, new in rectified:
            first, first_mask, _ = read_physical(old, state=states[old], archive=archives[old[0]])
            second, second_mask, _ = read_physical(new, state=states[new], archive=archives[new[0]])
            maximum_error = np.maximum(maximum_error, np.max(np.abs(first - second), axis=(0, 1)))
            if not np.array_equal(first_mask, second_mask):
                raise ValueError(f"R6/R7 overlap {old[1]}, {new[1]} changes the material mask")
    if not rectified or np.any(maximum_error):
        raise ValueError(f"R6/R7 exact-input parity failed with {len(rectified)} pairs and errors {maximum_error}")
    return {"same_ordered_layouts": len(rectified), "maximum_channel_errors": maximum_error.tolist(),
            "exact_material_masks": True, "physical_channels": list(native.CHANNELS)}


def _measure_references(rows):
    results = []
    for ref, state in rows:
        try:
            values = evaluate(*native_observations(*read_physical(ref, state=state)))
        except (KeyError, ValueError) as error:
            results.append((ref, None, str(error)))
        else:
            results.append((ref, values, None))
    return results


def measure_references(states, workers=1):
    """Cache physical operation values only, without duplicating native fields."""
    ordered = iter(sorted(states.items()))
    batches = iter(lambda: list(islice(ordered, 64)), [])
    values, excluded = {}, Counter()
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
            measured = pool.map(_measure_references, batches)
        else:
            measured = map(_measure_references, batches)
        for group in measured:
            for ref, results, failure in group:
                if failure is None:
                    values[ref] = results
                else:
                    excluded[failure] += 1
    return values, excluded


def _hold(source, state, reference):
    return edit_record(source, state, f"{source['source_id']}:hold", "hold", reference, reference)


def _augment_legacy(sources, edits, states):
    """Reverse same-ID motions only when the new source already has its own capture."""
    source_lookup = {
        (row["family_id"], physical_key(row["reynolds"], row["members"], ordered=True),
         row["power_mode"], tuple(row["member_ids"])): row for row in sources.values()
    }
    unique = {(row["source_id"], physical_key(sources[row["source_id"]]["reynolds"], row["members"])) for row in edits}
    holds = {}
    for row in edits:
        source = sources[row["source_id"]]
        before_ref, after_ref = tuple(row["source_reference"]), tuple(row["child_reference"])
        holds.setdefault(source["source_id"], (source, states[before_ref], before_ref))
        other = source_lookup.get((source["family_id"], physical_key(source["reynolds"], row["members"], ordered=True),
                                   source["power_mode"], tuple(row["member_ids"])))
        if (other is None or other["locked_axes"] != source["locked_axes"]
                or other["locked_survival"] != source["locked_survival"]):
            continue
        key = other["source_id"], physical_key(source["reynolds"], source["members"])
        if key in unique:
            continue
        try:
            reverse = edit_record(other, states[before_ref], f"{row['edit_id']}:reverse", "reverse", after_ref, before_ref)
        except ValueError:
            continue
        reverse["bank"] = row["bank"]
        unique.add(key)
        yield reverse
    for source, state, reference in holds.values():
        yield _hold(source, state, reference)


def measure_legacy(records, output, workers):
    parity = _parity(records.parity, records.states)
    original_refs = {tuple(row[key]) for row in records.edits for key in ("source_reference", "child_reference")}
    rectangle_refs = {tuple(ref) for row in records.rectangles for ref in row["references"]}
    values, exclusions = measure_references({ref: records.states[ref] for ref in original_refs | rectangle_refs}, workers)
    edits = [row for row in records.edits if all(tuple(row[key]) in values for key in ("source_reference", "child_reference"))]
    edits += list(_augment_legacy(records.sources, edits, records.states))
    rectangles = [row for row in records.rectangles if all(tuple(ref) in values for ref in row["references"])]
    changes = np.stack([values[tuple(row["child_reference"])] - values[tuple(row["source_reference"])] for row in edits])
    source_ids = {row["source_id"] for row in edits}
    sources = [row for key, row in records.sources.items() if key in source_ids]
    write_measured(output / "inherited", sources, edits, changes)
    write_rows(output / "inherited_rectangles.jsonl", rectangles)
    write_json(output / "inherited_audit.json", {
        **records.receipts, "physical_R6_R7_parity": parity, "physical_reference_failures": dict(exclusions),
        "measured_states": len(values), "source_conditions": len(sources), "measured_rectangles": len(rectangles),
        "links_by_origin": dict(Counter(row["origin"] for row in edits)),
        "families": len({row["family_id"] for row in sources}),
    })


def write_measured(output, sources, edits, changes):
    write_rows(output / "sources.jsonl", sources)
    write_rows(output / "edits.jsonl", edits)
    temporary = output / "operations.tmp.npz"
    np.savez_compressed(temporary, changes=changes)
    temporary.replace(output / "operations.npz")


def read_measured(path):
    path = Path(path)
    evidence = path if (path / "operations.npz").exists() else path / "private"
    with np.load(evidence / "operations.npz", allow_pickle=False) as arrays:
        return read_rows(path / "sources.jsonl"), read_rows(evidence / "edits.jsonl"), arrays["changes"]


def _constructed_state(layout, *, member_ids=None, depth=None):
    return {
        "state_id": str(layout.design_id), "root_id": str(layout.family_id), "role": str(layout.role),
        "depth": int(not layout.source_layout) if depth is None else depth, "reynolds": float(layout.reynolds),
        "members": layout.members.tolist(), "member_ids": list(layout.member_ids if member_ids is None else member_ids),
        "free": np.ones(layout.members.shape, dtype=bool).tolist(),
    }


CONSTRUCTION_GROUPS = (
    "fit_continuous", "fit_socket", "development_continuous", "familiar_probe", "fresh_continuous", "fresh_socket",
)


def _socket_slots(family, layout):
    sites = np.asarray(family["socket_sites"])
    at = np.all(layout.members[:, None, :2] == sites[None], axis=-1)
    if not (at.sum(axis=1) == 1).all():
        raise ValueError("Socket inventory refers to an undeclared site")
    return at.argmax(axis=1).tolist()


def construction_records(construction):
    """Load the sealed construction inputs without using any solver measurements."""
    from .inventory_construction import read_layouts

    root = Path(construction).absolute()
    manifest = json.loads((root / "panels.json").read_text())
    designs = root / "designs.h5"
    grouped = {}
    identities, overlaps = {}, []
    for role in CONSTRUCTION_GROUPS:
        families = defaultdict(list)
        for layout in read_layouts(designs, role):
            families[layout.family_id].append(layout)
            identity = physical_key(layout.reynolds, layout.members)
            owner = identities.setdefault(identity, (role, layout.family_id, layout.design_id))
            if owner != (role, layout.family_id, layout.design_id):
                overlaps.append({"first": owner, "second": [role, layout.family_id, layout.design_id]})
        expected = manifest["panels"][role]["selected"]
        if list(families) != expected:
            raise ValueError(f"Construction observation order differs from the sealed {role} selection")
        grouped[role] = families
    if overlaps:
        raise ValueError(f"Constructed designs overlap across family, role or sibling: {overlaps[:3]}")
    return manifest, grouped


def socket_capture_extras(construction, output):
    manifest, grouped = construction_records(construction)
    captures = []
    for root, layouts in grouped["fit_socket"].items():
        for layout in layouts:
            if layout.source_layout or len(layout.members) != 6:
                continue
            state = _constructed_state(layout, depth=0)
            captures.append({**capture_record(state, state["state_id"], set()), "physical_id": str(layout.physical_id)})
    write_rows(Path(output) / "socket_capture_extras.jsonl", captures)


def measure_construction(construction, output, workers=1):
    root = Path(construction).absolute()
    manifest, grouped = construction_records(root)
    archive = str(root / "simulation/physical.h5")
    states = {(archive, layout.physical_id): _constructed_state(layout)
              for families in grouped.values() for layouts in families.values() for layout in layouts}
    # The native archive reports familiarity probes as their separate physical role.
    for families in grouped.values():
        for family_id in families:
            if manifest["families"][family_id].get("ancestor_id") is not None:
                raise ValueError(f"New family has an inherited ancestor: {family_id}")
    values, physical_exclusions = measure_references(states, workers)
    audit = {"native_reference_failures": dict(physical_exclusions), "roles": {}}
    for role, families in grouped.items():
        sources, changes, edits = [], [], []
        failures = Counter()
        socket = role.endswith("_socket")
        for family_id, designs in families.items():
            family = manifest["families"][family_id]
            if role == "familiar_probe":
                initial = next(layout for layout in grouped["fit_continuous"][family_id] if layout.source_layout)
            else:
                initial = next(layout for layout in designs if layout.source_layout)
            starts = [initial]
            if role == "fit_socket":
                starts += [layout for layout in designs if not layout.source_layout and len(layout.members) == 6]
            for original in starts:
                slots = _socket_slots(family, original) if socket else []
                base_state = _constructed_state(original, depth=0)
                base_ref = archive, original.physical_id
                if base_ref not in values:
                    failures["unresolved_source"] += 1
                    continue
                permissions = {**family, "source_occupancy": slots}
                source = source_record(base_state, original.design_id, set(), "socket" if socket else "fixed",
                                       role=role, permissions=permissions)
                total = float(family["total_power"])
                source["power_bounds"] = [total, total]
                source["default_occupation"] = bool(original.source_layout)
                sources.append(source)
                edit_list = designs if role != "familiar_probe" else [initial, *designs]
                for child in edit_list:
                    target_ref = archive, child.physical_id
                    if target_ref not in values:
                        failures["unresolved_child"] += 1
                        continue
                    ids = child.member_ids
                    if socket:
                        occupied = dict(zip(slots, original.member_ids, strict=True))
                        ids = tuple(occupied.get(site, f"{family_id}_socket_{site + 1:02d}_new_disk")
                                    for site in _socket_slots(family, child))
                    child_state = _constructed_state(child, member_ids=ids)
                    origin = "hold" if target_ref == base_ref else "observed"
                    edit_id = f"{source['source_id']}->{child.design_id}"
                    try:
                        edit = edit_record(source, child_state, edit_id, origin, base_ref, target_ref)
                    except ValueError as error:
                        failures[str(error)] += 1
                        continue
                    if not socket and origin != "hold":
                        recorded = np.asarray(edit["active_axes"], dtype=bool)
                        for i, j in enumerate(edit["survivor_map"]):
                            if j >= 0 and not np.array_equal(recorded[i], child.active[j]):
                                raise ValueError(f"Construction activity changed for {edit_id}, member {i}")
                    edits.append(edit)
                    changes.append(values[target_ref] - values[base_ref])
        if sources:
            write_measured(Path(output) / role, sources, edits, np.stack(changes))
        audit["roles"][role] = {"families": len({source['family_id'] for source in sources}),
                                "sources": len(sources), "edits": len(edits), "failures": dict(failures),
                                "intended_designs": sum(map(len, families.values()))}
    write_json(Path(output) / "construction_join.json", audit)


def _main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("round7", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--roots-only", action="store_true")
    parser.add_argument("--round6", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--construction", type=Path)
    parser.add_argument("--socket-starts-only", action="store_true")
    args = parser.parse_args()
    if args.roots_only:
        _, _, roots = inherited_sources(args.round7)
        write_rows(args.output / "inherited_roots.jsonl", roots)
    elif args.construction:
        socket_capture_extras(args.construction, args.output)
        if not args.socket_starts_only:
            measure_construction(args.construction, args.output, args.workers)
    else:
        records = reconcile_legacy(args.round6, args.round7)
        write_rows(args.output / "inherited_sources.jsonl", records.captures.values())
        write_rows(args.output / "inherited_rectangles.jsonl", records.rectangles)
        write_json(args.output / "historical_inventory_precheck.json", records.receipts)
        if not args.metadata_only:
            measure_legacy(records, args.output, args.workers)


if __name__ == "__main__":
    _main()
