#!/usr/bin/env python3
"""Lock a Wind layout board from predictions, then score it against saved CFD.

The lock phase reads prescribed inputs only. The separate score phase opens the
saved velocity arrays after the prediction choices have been written to disk.
The lock's JSON definition specifies validation population size, reference
speed, rotor diameter, hub height, x/y rectangle, core half-width, primary and
sensitivity midpoint spacings, wind directions, and families of turbine counts
with layout IDs. The score phase uses that definition from the saved lock.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for relative in ("src", "Case_ThermalChannel/src", "Case_WindFarm/src", "tools"):
    sys.path.insert(0, str(ROOT / relative))

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from thermal_state_response_evaluate import restore_model
from windfarm.training.field_response import _native_stencils


OUTPUT_BUDGET = 64 * 1024**2
MINIMUM_HEADROOM = 200 * 1024**3
ROOT_HEADROOM = 20 * 1024**3


def quadrature(spacing_m, definition):
    """Declared physical midpoint positions and masks; no saved output is read."""
    spacing_m = float(spacing_m)
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Wind midpoint spacing must be finite and positive.")
    bounds = definition["rectangle_m"]
    def axis(name):
        low, high = map(float, bounds[name])
        count = int(round((high - low) / spacing_m))
        if (not np.isfinite((low, high)).all() or count < 1
                or not np.isclose(low + count * spacing_m, high, rtol=0, atol=1e-8)):
            raise ValueError("Wind rectangle bounds must contain an integer number of midpoint cells.")
        return low + (np.arange(count, dtype=np.float64) + .5) * spacing_m
    x, y = axis("x"), axis("y")
    half_width = float(definition["core_half_width_m"])
    hub_height = float(definition["hub_height_m"])
    if not np.isfinite((half_width, hub_height)).all() or half_width <= 0:
        raise ValueError("Wind core width and hub height must be finite, with positive core width.")
    xx, yy = np.meshgrid(x, y, indexing="ij")
    coordinates = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, hub_height)))
    core = np.abs(coordinates[:, 1]) < half_width
    left = coordinates[:, 1] <= -half_width
    right = coordinates[:, 1] >= half_width
    if not np.all(core | left | right) or not all(mask.any() for mask in (core, left, right)):
        raise ValueError("The declared Wind rectangle must contain core and both outer-strip positions.")
    return coordinates, {"core": core, "outer": left | right, "outer_left": left, "outer_right": right}


def field_summary(velocity, masks):
    velocity = np.asarray(velocity, dtype=np.float64)
    n = len(masks["core"])
    if velocity.shape != (n, 3) or not np.isfinite(velocity).all():
        raise ValueError("Wind board velocities must be finite at every fixed physical position.")
    return {name + "_ux_mps": float(velocity[mask, 0].mean(dtype=np.float64))
            for name, mask in masks.items()}


def board_requests(provider, definition):
    """Resolve declared validation layout IDs from prescribed input metadata."""
    metadata = provider.view.metadata
    rows = tuple(map(int, provider.validation_rows))
    if len(set(rows)) != len(rows) or len(rows) != int(definition["validation_population_size"]):
        raise ValueError("The Wind validation membership differs from the declared board population.")
    families = definition["families"]
    directions = tuple(float(value) for value in definition["directions_deg"])
    if not families or not directions or len(set(directions)) != len(directions) or not np.isfinite(directions).all():
        raise ValueError("Declare nonempty layout families and unique finite directions.")
    requests = []
    seen_counts = set()
    for family in families:
        count = int(family["turbine_count"])
        layouts = tuple(map(int, family["layout_ids"]))
        if count < 1 or count in seen_counts or len(layouts) < 2 or len(set(layouts)) != len(layouts):
            raise ValueError("Each Wind family needs a unique positive count and at least two distinct layouts.")
        seen_counts.add(count)
        for direction in directions:
            members = []
            for layout in layouts:
                hits = [row for row in rows if int(metadata["n_turbines"][row]) == count
                        and int(metadata["layout_index"][row]) == layout
                        and float(metadata["wd_deg"][row]) == direction]
                if len(hits) != 1:
                    raise ValueError(f"Expected one VALID row for count {count}, layout {layout}, direction {direction}.")
                members.append(hits[0])
            members.sort()
            requests.append({"request_id": f"n{count}_wd{direction:g}", "family_count": count,
                             "direction_deg": direction, "rows": members, "baseline_row": members[0]})
    if len({row for request in requests for row in request["rows"]}) != sum(len(item["rows"]) for item in requests):
        raise ValueError("A validation row cannot appear in multiple board requests.")
    return requests


def geometry_distance(first, second):
    """RMS minimum-assignment distance of unordered active XY positions in D."""
    def points(case):
        return np.asarray(case.module_centers, dtype=np.float64)[np.asarray(case.module_present, dtype=bool), :2]
    left, right = points(first), points(second)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != 2 or not len(left):
        raise ValueError("A Wind layout comparison needs equally many active turbine positions.")
    squared = ((left[:, None, :] - right[None, :, :]) ** 2).sum(-1)
    i, j = linear_sum_assignment(squared)
    return float(np.sqrt(squared[i, j].mean(dtype=np.float64)))


def feasible(values, baseline):
    return values["outer_ux_mps"] >= baseline["outer_ux_mps"]


def proposal_finalist(baseline, candidates):
    """Pick one nonbaseline prediction; break all ties by source row ID."""
    if not candidates:
        raise ValueError("A design request needs at least one nonbaseline candidate.")
    admitted = {row: values for row, values in candidates.items() if feasible(values, baseline)}
    pool = admitted or candidates
    row = min(pool, key=lambda key: (-pool[key]["core_ux_mps"], int(key)))
    return int(row), bool(admitted)


def choose_final(baseline_row, baseline, candidate_row, candidate):
    if feasible(candidate, baseline) and candidate["core_ux_mps"] > baseline["core_ux_mps"]:
        return int(candidate_row)
    return int(baseline_row)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_memory(device):
    if device.type == "cuda":
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)


def _memory(device):
    if device.type != "cuda":
        return {}
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}


def _clock(device, operation):
    _sync(device)
    before = time.perf_counter()
    value = operation()
    _sync(device)
    return value, time.perf_counter() - before


def _native(model, case, positions_m):
    parameter = next(model.parameters())
    device = parameter.device
    _reset_memory(device)
    start = time.perf_counter()
    positions_D = np.asarray(positions_m, dtype=np.float64) / float(case.diameter_m)
    case.geometry_for_queries(positions_D)
    def prepare():
        scene = model.make_scene(case)
        coordinates = torch.as_tensor(positions_D, device=device, dtype=parameter.dtype)
        query = model.make_query(scene, coordinates)
        return scene, query, model.core.prepare(scene)
    (scene, query, prepared), preparation_s = _clock(device, prepare)
    def read():
        output = model.core.decode(prepared, query, intervention={"read_mode": "full"})
        return output.joint_fields, output.work_counts
    (normalized, work), read_s = _clock(device, read)
    physical, transform_s = _clock(device, lambda: model.transforms.physical_velocity(normalized, query.coordinates)[0])
    values, transfer_s = _clock(device, lambda: physical[0].detach().cpu().numpy().copy())
    elapsed = time.perf_counter() - start
    return {"velocity": values, "prepared": prepared, "query": query,
            "cost": {"total_s": elapsed, "preparation_s": preparation_s, "full_read_and_head_s": read_s,
                     "physical_transform_s": transform_s, "device_to_host_s": transfer_s,
                     "execution": "ordinary full core.decode", "prepare_work": dict(prepared.work_counts),
                     "read_work": dict(work), **_memory(device)}}


def _proposal_baseline(model, case, positions_m, ordinary_baseline):
    """Time one complete baseline read that also retains the proposal inputs."""
    parameter = next(model.parameters())
    device = parameter.device
    _reset_memory(device)
    start = time.perf_counter()
    positions_D = np.asarray(positions_m, dtype=np.float64) / float(case.diameter_m)
    case.geometry_for_queries(positions_D)
    def prepare():
        scene = model.make_scene(case)
        query = model.make_query(scene, torch.as_tensor(positions_D, device=device, dtype=parameter.dtype))
        return query, model.core.prepare(scene)
    (query, prepared), preparation_s = _clock(device, prepare)
    inputs, input_s = _clock(device, lambda: model.core.decode_head_inputs(prepared, query, read_mode="full"))
    fields, head_s = _clock(device, lambda: model.core.evaluate_head_inputs(inputs))
    physical, transform_s = _clock(device, lambda: model.transforms.physical_velocity(fields, query.coordinates)[0])
    velocity, transfer_s = _clock(device, lambda: physical[0].detach().cpu().numpy().copy())
    cost = {"total_s": time.perf_counter() - start, "preparation_s": preparation_s,
            "full_read_head_inputs_s": input_s, "head_evaluation_s": head_s,
            "physical_transform_s": transform_s, "device_to_host_s": transfer_s,
            "execution": "single full head-input read and joint-head evaluation",
            "prepare_work": dict(prepared.work_counts), "read_work": dict(inputs.work_counts),
            "joint_head_query_rows": int(inputs.query_mask.sum()), **_memory(device)}

    # The ordinary full read and the message-only read are validation work;
    # neither is part of the proposal baseline's standalone charged time.
    def validate():
        message = model.core.decode_message_only(prepared, query, read_mode="full").message
        fields = model.core.evaluate_head_inputs(inputs, message)
        zero_velocity = model.transforms.physical_velocity(fields, query.coordinates)[0][0].detach().cpu().numpy()
        return message, zero_velocity
    (message, zero_velocity), parity_s = _clock(device, validate)
    torch.testing.assert_close(message, inputs.receiver_message, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(velocity, ordinary_baseline["velocity"], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(zero_velocity, velocity, rtol=2e-5, atol=2e-6)
    parity = {"message_max_abs": float((message - inputs.receiver_message).abs().max()),
              "physical_max_abs_mps": float(np.abs(velocity - ordinary_baseline["velocity"]).max()),
              "zero_edit_physical_max_abs_mps": float(np.abs(zero_velocity - velocity).max()),
              "diagnostic_seconds": parity_s}
    return inputs, velocity, cost, parity


def _preview(model, case, positions_m, baseline_inputs):
    parameter = next(model.parameters())
    device = parameter.device
    _reset_memory(device)
    start = time.perf_counter()
    positions_D = np.asarray(positions_m, dtype=np.float64) / float(case.diameter_m)
    case.geometry_for_queries(positions_D)
    def prepare():
        scene = model.make_scene(case)
        query = model.make_query(scene, torch.as_tensor(positions_D, device=device, dtype=parameter.dtype))
        return query, model.core.prepare(scene)
    (query, prepared), preparation_s = _clock(device, prepare)
    read, message_s = _clock(device, lambda: model.core.decode_message_only(prepared, query, read_mode="full"))
    def evaluate():
        fields = model.core.evaluate_head_inputs(baseline_inputs, read.message)
        return model.transforms.physical_velocity(fields, query.coordinates)[0]
    physical, head_s = _clock(device, evaluate)
    values, transfer_s = _clock(device, lambda: physical[0].detach().cpu().numpy().copy())
    return {"velocity": values, "message": read.message, "cost": {
        "total_s": time.perf_counter() - start, "preparation_s": preparation_s,
        "message_read_s": message_s, "head_and_physical_transform_s": head_s,
        "device_to_host_s": transfer_s, "prepare_work": dict(prepared.work_counts),
        "read_work": dict(read.work_counts), **_memory(device)}}


def _require_case(case, direction, count, positions_m, definition):
    if (int(case.n_turbines) != count or float(case.wind_direction_deg) != direction
            or float(case.diameter_m) != float(definition["rotor_diameter_m"])
            or float(case.hub_height_m) != float(definition["hub_height_m"])):
        raise ValueError("A Wind case differs from the declared count, direction, rotor or hub conditions.")
    case.geometry_for_queries(positions_m / float(case.diameter_m))


def _new_output(output):
    output = Path(output).expanduser().resolve(strict=False)
    data2 = Path("/data2")
    if not data2.is_dir() or not os.path.ismount(data2):
        raise RuntimeError("The /data2 filesystem must be mounted for Wind board evidence.")
    if output.suffix != ".json" or not output.is_relative_to(data2 / "wanglz/ModularDT"):
        raise ValueError("Use a new .json output under /data2/wanglz/ModularDT/.")
    archive = output.with_suffix(".npz")
    if any(path.exists() or path.is_symlink() for path in (output, archive)):
        raise FileExistsError("A Wind board output already exists.")
    usage = shutil.disk_usage(data2)
    if usage.free - OUTPUT_BUDGET < MINIMUM_HEADROOM:
        raise RuntimeError("The Wind board output budget would breach /data2 free-space headroom.")
    root_usage = shutil.disk_usage("/")
    if root_usage.free < ROOT_HEADROOM:
        raise RuntimeError("The root filesystem is below the required free-space headroom.")
    return output, archive, {"free_before_bytes": usage.free, "hard_new_bytes": OUTPUT_BUDGET,
                             "estimated_peak_temporary_bytes": OUTPUT_BUDGET,
                             "minimum_free_headroom_bytes": MINIMUM_HEADROOM,
                             "root_free_before_bytes": root_usage.free,
                             "root_minimum_free_headroom_bytes": ROOT_HEADROOM}


def _write(output, archive, document, arrays):
    document["array_archive"] = archive.name
    serialized = (json.dumps(document, indent=2, allow_nan=False) + "\n").encode()
    estimate = len(serialized) + sum(value.nbytes for value in arrays.values()) + 1024**2
    if estimate > OUTPUT_BUDGET:
        raise ValueError("Wind board evidence exceeds its declared storage budget.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with output.open("xb") as stream:
        stream.write(serialized)


def lock(recipe, run, checkpoint, *, definition, device, weights, output, direct_only=False):
    output, archive, storage = _new_output(output)
    if recipe.get("dataset") != "wind":
        raise ValueError("Wind board requires a Wind recipe.")
    model, provider, saved, checkpoint_path = restore_model(recipe, run, checkpoint, device, weights=weights)
    if float(provider.view.reference_speed_mps) != float(definition["reference_speed_mps"]):
        raise ValueError("The Wind reference speed differs from the declared board conditions.")
    if not direct_only and getattr(model.core, "message_reuse", None) != "receiver_specific":
        raise ValueError("Message shortlisting requires a receiver-specific model; use direct-only for a control.")
    requests = board_requests(provider, definition)
    positions, masks = quadrature(definition["primary_spacing_m"], definition)
    quadrature(definition["sensitivity_spacing_m"], definition)
    if float(definition["primary_spacing_m"]) == float(definition["sensitivity_spacing_m"]):
        raise ValueError("Primary and sensitivity quadratures need different spacings.")
    arrays = {"positions_m": positions}
    records = []
    model.eval()
    with torch.no_grad():
        for request in requests:
            rows, baseline_row = request["rows"], request["baseline_row"]
            cases = {row: provider.view.run(row) for row in rows}
            for case in cases.values():
                _require_case(case, request["direction_deg"], request["family_count"], positions, definition)
            base = _native(model, cases[baseline_row], positions)
            baseline = field_summary(base["velocity"], masks)
            arrays[f"full_row_{baseline_row}"] = base["velocity"]
            # Each policy is charged its own baseline read. Do not retain the
            # ordinary baseline's GPU organization during the proposal read.
            base.pop("prepared", None)
            base.pop("query", None)
            record = {**request, "baseline": baseline, "baseline_cost": base["cost"], "candidates": {},
                      "policies": {}}
            alternatives = [row for row in rows if row != baseline_row]
            previews, finalists = {}, []
            if not direct_only:
                baseline_inputs, proposal_baseline_field, proposal_baseline_cost, parity = _proposal_baseline(
                    model, cases[baseline_row], positions, base)
                proposal_baseline = field_summary(proposal_baseline_field, masks)
                arrays[f"proposal_baseline_row_{baseline_row}"] = proposal_baseline_field
                record["baseline_proposal"] = proposal_baseline
                record["baseline_proposal_cost"] = proposal_baseline_cost
                record["zero_edit_parity"] = parity
                for row in alternatives:
                    previews[row] = _preview(model, cases[row], positions, baseline_inputs)
                    arrays[f"preview_{request['request_id']}_row_{row}"] = previews[row]["velocity"]
                    record["candidates"][str(row)] = {"proposal": field_summary(previews[row]["velocity"], masks),
                                                        "proposal_cost": previews[row]["cost"]}
                    previews[row].pop("message", None)
                predicted = {row: record["candidates"][str(row)]["proposal"] for row in alternatives}
                reuse_finalist, had_feasible = proposal_finalist(proposal_baseline, predicted)
                del baseline_inputs
                geometry_start = time.perf_counter()
                distances = {row: geometry_distance(cases[baseline_row], cases[row]) for row in alternatives}
                geometry_finalist = min(alternatives, key=lambda row: (distances[row], row))
                geometry_s = time.perf_counter() - geometry_start
                finalists = list(dict.fromkeys((reuse_finalist, geometry_finalist)))
            full = {}
            for row in finalists + [row for row in alternatives if row not in finalists]:
                full[row] = _native(model, cases[row], positions)
                full[row].pop("prepared", None)
                full[row].pop("query", None)
                arrays[f"full_row_{row}"] = full[row]["velocity"]
                item = record["candidates"].setdefault(str(row), {})
                item.update(full=field_summary(full[row]["velocity"], masks), full_cost=full[row]["cost"])
            predicted_full = {row: record["candidates"][str(row)]["full"] for row in alternatives}
            direct_finalist, _ = proposal_finalist(baseline, predicted_full)
            record["policies"]["direct"] = {
                "finalist_row": direct_finalist,
                "locked_row": choose_final(baseline_row, baseline, direct_finalist, predicted_full[direct_finalist]),
                "charged_seconds": base["cost"]["total_s"] + sum(full[row]["cost"]["total_s"] for row in alternatives),
                "full_alternative_replays": len(alternatives)}
            if not direct_only:
                for name, finalist, policy_baseline, baseline_cost, overhead in (
                        ("reused_message", reuse_finalist, proposal_baseline, proposal_baseline_cost["total_s"],
                         sum(previews[row]["cost"]["total_s"] for row in alternatives)),
                        ("input_geometry", geometry_finalist, baseline, base["cost"]["total_s"], geometry_s)):
                    record["policies"][name] = {
                        "finalist_row": finalist,
                        "locked_row": choose_final(baseline_row, policy_baseline, finalist, predicted_full[finalist]),
                        "charged_seconds": baseline_cost + overhead + full[finalist]["cost"]["total_s"],
                        "full_alternative_replays": 1}
                record["proposal_has_feasible_alternative"] = had_feasible
                record["geometry_distance_D"] = {str(row): distances[row] for row in alternatives}
                record["geometry_selection_s"] = geometry_s
            records.append(record)
    document = {"schema": "wind_receiver_message_board_lock_v1", "split": "validation", "checkpoint": str(checkpoint_path),
                "epoch": int(saved["epoch"]), "weights": weights, "device": str(next(model.parameters()).device),
                "mode": "direct_only" if direct_only else "receiver_specific", "requests": records,
                "definition": definition, "read_mode": "full",
                "regions": {name: int(mask.sum()) for name, mask in masks.items()},
                "objective": "maximize mean Ux in the declared core",
                "guard": "combined outer-strip mean Ux >= baseline; raw, no tolerance",
                "fallback": "highest proposal core mean, then lowest source row ID",
                "physical_references_joined": False, "storage": storage}
    _write(output, archive, document, arrays)
    return document


def _rmse(first, second):
    difference = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    return np.sqrt(np.mean(difference * difference, axis=0, dtype=np.float64)).tolist()


def score(recipe, run, checkpoint, *, device, weights, lock_path, output):
    """Join saved native-centre CFD interpolation only to an existing lock."""
    output, archive, storage = _new_output(output)
    lock_path = Path(lock_path).expanduser().resolve(strict=True)
    locked = json.loads(lock_path.read_text())
    if locked.get("schema") != "wind_receiver_message_board_lock_v1" or locked.get("physical_references_joined"):
        raise ValueError("Supply an unscored prediction lock from this Wind board.")
    name = locked.get("array_archive")
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("The lock must name its colocated prediction array archive.")
    model, provider, saved, checkpoint_path = restore_model(recipe, run, checkpoint, device, weights=weights)
    del model
    if (Path(checkpoint_path).resolve() != Path(locked["checkpoint"]).resolve()
            or int(saved["epoch"]) != int(locked["epoch"]) or weights != locked["weights"]):
        raise ValueError("The saved Wind lock and requested checkpoint/weights differ.")
    definition = locked["definition"]
    declared = board_requests(provider, definition)
    if [{key: item[key] for key in ("request_id", "family_count", "direction_deg", "rows", "baseline_row")}
        for item in locked["requests"]] != declared:
        raise ValueError("The fixed VALID board differs from the prediction lock.")
    primary_positions, primary_masks = quadrature(definition["primary_spacing_m"], definition)
    sensitivity_positions, sensitivity_masks = quadrature(definition["sensitivity_spacing_m"], definition)
    arrays = {"positions_primary_m": primary_positions, "positions_sensitivity_m": sensitivity_positions}
    records = []
    start = time.perf_counter()
    with np.load(lock_path.parent / name, allow_pickle=False) as predictions:
        if not np.array_equal(predictions["positions_m"], primary_positions):
            raise ValueError("Prediction lock physical coordinates do not match the fixed board.")
        for request in locked["requests"]:
            baseline_row = request["baseline_row"]
            references_primary, references_sensitivity = {}, {}
            for row in request["rows"]:
                # This is the first place the board reads saved CFD velocity values.
                run_view = provider.view.volume.run(row)
                _, _, references_primary[row] = _native_stencils(run_view, primary_positions)
                _, _, references_sensitivity[row] = _native_stencils(run_view, sensitivity_positions)
                arrays[f"reference_primary_row_{row}"] = references_primary[row]
                arrays[f"reference_sensitivity_row_{row}"] = references_sensitivity[row]
            truth_primary = {row: field_summary(values, primary_masks) for row, values in references_primary.items()}
            truth_sensitivity = {row: field_summary(values, sensitivity_masks) for row, values in references_sensitivity.items()}
            baseline_truth = truth_primary[baseline_row]
            baseline_prediction = np.asarray(predictions[f"full_row_{baseline_row}"])
            proposal_baseline_key = f"proposal_baseline_row_{baseline_row}"
            proposal_baseline_prediction = (np.asarray(predictions[proposal_baseline_key])
                                            if proposal_baseline_key in predictions else baseline_prediction)
            proposal_baseline = request.get("baseline_proposal", request["baseline"])
            row_results = {}
            for row in request["rows"]:
                predicted = np.asarray(predictions[f"full_row_{row}"])
                actual = references_primary[row]
                result = {"reference_primary": truth_primary[row], "reference_sensitivity": truth_sensitivity[row],
                          "native_state_rmse_mps": _rmse(predicted, actual)}
                if row != baseline_row:
                    candidate = request["candidates"][str(row)]
                    sensitivity = {}
                    for region in ("core", "outer"):
                        key = region + "_ux_mps"
                        primary_change = truth_primary[row][key] - truth_primary[baseline_row][key]
                        sensitivity_change = truth_sensitivity[row][key] - truth_sensitivity[baseline_row][key]
                        sensitivity[region] = {"delta_primary_mps": primary_change,
                                               "delta_sensitivity_mps": sensitivity_change,
                                               "sensitivity_mps": max(1e-4, 2 * abs(primary_change - sensitivity_change))}
                    truth_feasible = feasible(truth_primary[row], baseline_truth)
                    predicted_feasible = feasible(candidate["full"], request["baseline"])
                    result.update({"reference_change": sensitivity,
                                   "native_change_rmse_mps": _rmse(predicted.astype(np.float64) - baseline_prediction.astype(np.float64),
                                                                     actual - references_primary[baseline_row]),
                                   "zero_change_rmse_mps": _rmse(np.zeros_like(actual),
                                                                   actual - references_primary[baseline_row]),
                                   "true_feasible": truth_feasible, "predicted_feasible": predicted_feasible,
                                   "false_feasible": predicted_feasible and not truth_feasible,
                                   "false_infeasible": truth_feasible and not predicted_feasible,
                                   "raw_guard_violation_mps": max(0., baseline_truth["outer_ux_mps"]
                                                                    - truth_primary[row]["outer_ux_mps"])})
                    preview_key = f"preview_{request['request_id']}_row_{row}"
                    if preview_key in predictions:
                        preview = np.asarray(predictions[preview_key])
                        proposal_feasible = feasible(candidate["proposal"], proposal_baseline)
                        result.update({"proposal_state_rmse_mps": _rmse(preview, actual),
                                       "proposal_change_rmse_mps": _rmse(preview.astype(np.float64) - proposal_baseline_prediction.astype(np.float64),
                                                                           actual - references_primary[baseline_row]),
                                       "proposal_false_feasible": proposal_feasible and not truth_feasible,
                                       "proposal_false_infeasible": truth_feasible and not proposal_feasible})
                row_results[str(row)] = result
            truth_feasible_rows = [row for row in request["rows"] if feasible(truth_primary[row], baseline_truth)]
            oracle_row = min(truth_feasible_rows, key=lambda row: (-truth_primary[row]["core_ux_mps"], row))
            oracle_value = truth_primary[oracle_row]["core_ux_mps"]
            predicted_scores = {baseline_row: request["baseline"], **{
                int(row): values["full"] for row, values in request["candidates"].items()}}
            objective_order = {
                "reference_rows": sorted(request["rows"], key=lambda row: (-truth_primary[row]["core_ux_mps"], row)),
                "predicted_full_rows": sorted(request["rows"],
                                              key=lambda row: (-predicted_scores[row]["core_ux_mps"], row)),
            }
            if "reused_message" in request["policies"]:
                proposal_scores = {baseline_row: proposal_baseline, **{
                    int(row): values["proposal"] for row, values in request["candidates"].items()}}
                objective_order["proposal_rows"] = sorted(request["rows"],
                    key=lambda row: (-proposal_scores[row]["core_ux_mps"], row))
            policies = {}
            for name, policy in request["policies"].items():
                selected, finalist = policy["locked_row"], policy["finalist_row"]
                selected_truth = truth_primary[selected]
                is_feasible = feasible(selected_truth, baseline_truth)
                realized = selected_truth["core_ux_mps"] if is_feasible else baseline_truth["core_ux_mps"]
                shortlist_rows = request["rows"] if name == "direct" else [baseline_row, finalist]
                shortlist_feasible = [row for row in shortlist_rows if feasible(truth_primary[row], baseline_truth)]
                shortlist_best = max(truth_primary[row]["core_ux_mps"] for row in shortlist_feasible)
                policies[name] = {**policy, "raw_selected_core_change_mps": selected_truth["core_ux_mps"]
                                  - baseline_truth["core_ux_mps"],
                                  "raw_selected_guard_change_mps": selected_truth["outer_ux_mps"]
                                  - baseline_truth["outer_ux_mps"],
                                  "raw_guard_violation_mps": max(0., baseline_truth["outer_ux_mps"]
                                                                   - selected_truth["outer_ux_mps"]),
                                  "physically_feasible": is_feasible,
                                  "physically_accepted_change_mps": realized - baseline_truth["core_ux_mps"],
                                  "shortlist_exclusion_regret_mps": oracle_value - shortlist_best,
                                  "complete_pool_regret_mps": oracle_value - realized}
            records.append({"request_id": request["request_id"], "family_count": request["family_count"],
                            "direction_deg": request["direction_deg"], "rows": request["rows"],
                            "baseline_row": baseline_row, "oracle_row": oracle_row,
                            "oracle_headroom_mps": oracle_value - baseline_truth["core_ux_mps"],
                            "objective_order": objective_order, "rows_scored": row_results, "policies": policies})
    family_summary = {}
    for family in sorted({row["family_count"] for row in records}):
        group = [row for row in records if row["family_count"] == family]
        names = group[0]["policies"]
        family_summary[str(family)] = {name: {
            "mean_complete_pool_regret_mps": float(np.mean([row["policies"][name]["complete_pool_regret_mps"] for row in group])),
            "mean_shortlist_exclusion_regret_mps": float(np.mean([row["policies"][name]["shortlist_exclusion_regret_mps"] for row in group])),
            "mean_physically_accepted_change_mps": float(np.mean([row["policies"][name]["physically_accepted_change_mps"] for row in group])),
            "mean_charged_seconds": float(np.mean([row["policies"][name]["charged_seconds"] for row in group])),
        } for name in names}
    pool_costs = {}
    for size in sorted({len(row["rows"]) for row in records}):
        group = [row for row in records if len(row["rows"]) == size]
        if not group:
            continue
        pool_costs[str(size)] = {name: {
            "request_count": len(group),
            "summed_charged_seconds": float(sum(row["policies"][name]["charged_seconds"] for row in group)),
            "mean_charged_seconds": float(np.mean([row["policies"][name]["charged_seconds"] for row in group])),
            "summed_alternative_replays": sum(row["policies"][name]["full_alternative_replays"] for row in group),
        } for name in group[0]["policies"]}
    document = {"schema": "wind_receiver_message_board_score_v1", "prediction_lock": str(lock_path),
                "checkpoint": locked["checkpoint"], "epoch": locked["epoch"], "weights": weights,
                "split": "validation", "definition": definition, "requests": records, "family_summary": family_summary,
                "pool_size_costs": pool_costs,
                "reference": "saved OpenFOAM velocity arrays, FP64 trilinear interpolation at fixed physical coordinates",
                "sensitivity": "max(1e-4 m/s, 2*abs(delta_primary - delta_sensitivity)); not an online guard or CFD error estimate",
                "population": {"requests": len(records), "layout_families": len(family_summary),
                               "requests_by_pool_size": {key: next(iter(values.values()))["request_count"]
                                                         for key, values in pool_costs.items()}},
                "elapsed_reference_scoring_s": time.perf_counter() - start, "storage": storage}
    _write(output, archive, document, arrays)
    return document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    for name in ("lock", "score"):
        item = sub.add_parser(name)
        item.add_argument("--recipe", required=True, type=Path)
        item.add_argument("--run", required=True, type=Path)
        item.add_argument("--checkpoint", default="latest")
        item.add_argument("--weights", choices=("raw", "averaged"), default="raw")
        item.add_argument("--device", default="cpu")
        item.add_argument("--output", required=True, type=Path)
        if name == "lock":
            item.add_argument("--direct-only", action="store_true")
            item.add_argument("--board", required=True, type=Path, help="Input-only layout and physical-probe definition JSON")
        else:
            item.add_argument("--lock", required=True, type=Path)
    args = parser.parse_args(argv)
    recipe = json.loads(args.recipe.read_text())
    common = dict(device=args.device, weights=args.weights, output=args.output)
    if args.phase == "lock":
        result = lock(recipe, args.run, args.checkpoint, definition=json.loads(args.board.read_text()),
                      direct_only=args.direct_only, **common)
    else:
        result = score(recipe, args.run, args.checkpoint, lock_path=args.lock, **common)
    print(json.dumps({"phase": args.phase, "output": str(args.output), "epoch": result["epoch"],
                      "requests": len(result["requests"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
