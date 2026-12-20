"""Input-only Thermal interventions and frozen teacher reductions for Round 10."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch

from .inventory_bank import edit_record, read_rows, write_json, write_rows
from .inventory_geometry import LOWER, POWER_ATOL, RANGE, UPPER, project_power, realize, separation, static_failures
from .inventory_solver import physical_identity
from .multiregion_reader import MultiregionReader
from .spatial_bank import family_scale, load_authority
from .spatial_conditions import XY, legacy_functional, native_observations, row_levels
from .spatial_reader import POSITIONS, SITES, SpatialReader
from .spatial_response_pairs import RESPONSE_FACTORS, _window_pool


SEED = 20261220
TEACHER_CLASSES = ("power_redistribution", "conserved_spatial", "conserved_mixed", "bounded_mixed")
WINDOW_PAIRS_PER_SOURCE = 64
STATIC_ATTEMPTS = 8


def owner(source):
    """Geometry ownership ignores power, ordering and operating control."""
    return tuple(sorted(tuple(member[:2]) for member in source["members"]))


def training_window_pairs(source, ordinal, seed=SEED):
    """Choose allowed, disjoint source-clear supports using prescribed geometry only."""
    windows, left, right, excluded = _window_pool()
    if excluded:
        raise ValueError("Reserved supports entered the Round 10 training lattice")
    clear = np.zeros(len(windows), bool)
    for index, sites in enumerate(windows):
        clear[index] = not static_failures(source["members"], required_xy=XY[sites])
    choices = np.flatnonzero(clear[left] & clear[right])
    rng = np.random.default_rng([seed, ordinal, 23])
    return rng.permutation(choices)[:WINDOW_PAIRS_PER_SOURCE]


def teacher_source(source, kind):
    """Return the actual resource law and editable axes of an intervention."""
    members = np.asarray(source["members"], dtype=np.float64)
    locked = np.asarray(source["locked_axes"], dtype=bool).copy()
    if kind == "power_redistribution":
        locked[:, :2] = True
    if kind == "conserved_spatial":
        locked[:, 2] = True
    policy = {**source, "allowed_counts": [len(members)], "locked_axes": locked.tolist()}
    if kind != "bounded_mixed":
        value = float(members[:, 2].sum())
        policy.update(power_mode="fixed", power_bounds=[value, value])
    return policy


def _directions(source, kind, amplitude, sign, rng, *, recovery):
    """Draw in normalized units before bounding the absolute FP64 member values."""
    before = np.asarray(source["members"], dtype=np.float64)
    base_free = ~np.asarray(source["locked_axes"], dtype=bool)
    count = len(before)
    free_xy = np.flatnonzero(base_free[:, :2].any(axis=1))
    direction = np.zeros_like(before)
    match kind:
        case "power_redistribution":
            floor, ceil = 0.0, 0.0
        case "conserved_spatial":
            floor, ceil = ((0.015, 0.04), (0.04, 0.10))[amplitude]
        case "conserved_mixed" | "bounded_mixed":
            floor, ceil = ((0.04, 0.10), (0.10, 0.16))[amplitude]
        case _:
            raise ValueError(f"Unknown intervention {kind}")
    if recovery:
        floor, ceil = 0.035, 0.085
    if floor:
        if len(free_xy) < 2:
            return None
        width = min(len(free_xy), max(2, count // 2 + amplitude + 1))
        group = rng.choice(free_xy, width, replace=False)
        direction[group, :2] = rng.normal(size=(width, 2)) * base_free[group, :2]
        magnitude = np.linalg.norm(direction[:, :2]) / np.sqrt(count)
        if magnitude <= 1e-12:
            return None
        direction[:, :2] *= rng.uniform(floor + 0.0005, ceil) / magnitude
    # Fixed and bounded mixed edits share their spatial directions and power transfer.
    free_power = np.flatnonzero(base_free[:, 2])
    if kind != "conserved_spatial":
        if len(free_power) < 2:
            return None
        group = rng.choice(free_power, min(len(free_power), 2 + amplitude), replace=False)
        power = rng.normal(size=len(group))
        power -= np.mean(power)
        power *= (0.065, 0.185)[amplitude] / max(np.max(np.abs(power)), 1e-12)
        if kind == "bounded_mixed":
            low, high = source["power_bounds"]
            total_room = high - before[:, 2].sum() if sign > 0 else before[:, 2].sum() - low
            power += min(0.22, max(0.0, total_room) / (2 * RANGE[2])) / len(group)
        direction[group, 2] = power
    return direction * sign, (floor, ceil)


def _candidate(source, kind, amplitude, sign, rng, required_xy, *, recovery):
    draw = _directions(source, kind, amplitude, sign, rng, recovery=recovery)
    if draw is None:
        return None, "rank_or_locks"
    direction, distance_bounds = draw
    before = np.asarray(source["members"], dtype=np.float64)
    policy = teacher_source(source, kind)
    locked = np.asarray(policy["locked_axes"], dtype=bool)
    physical = direction * RANGE
    # Bound both signs of the spatial ray by the box using the same factor.
    xy = np.abs(physical[:, :2])
    room = np.minimum(UPPER[:2] - before[:, :2], before[:, :2] - LOWER[:2])
    cap = np.divide(room, xy, out=np.full_like(xy, np.inf), where=xy > 0)
    # If one sign is blocked, the other sign still gets its own trial.
    one_sided = np.where(physical[:, :2] > 0, UPPER[:2] - before[:, :2], before[:, :2] - LOWER[:2])
    factor = min(1., float(cap.min()))
    if distance_bounds[0] and factor * np.linalg.norm(direction[:, :2]) / np.sqrt(len(before)) < distance_bounds[0]:
        factor = min(1., float(np.divide(one_sided, xy, out=np.full_like(xy, np.inf), where=xy > 0).min()))
    governed = before + physical
    governed[:, :2] = np.where(xy > 0, np.clip(before[:, :2] + physical[:, :2] * factor, LOWER[:2], UPPER[:2]),
                               before[:, :2])
    active = (direction != 0) & ~locked
    edited_power = active[:, 2]
    fixed = policy["power_mode"] == "fixed"
    lo, hi = policy["power_bounds"]
    if edited_power.any():
        fixed_sum = float(before[~edited_power, 2].sum())
        total = float(np.clip(governed[:, 2].sum(), max(lo, len(before)), min(hi, 1.5 * len(before))))
        total = float(before[:, 2].sum()) if fixed else total
        try:
            governed[edited_power, 2] = project_power(governed[edited_power, 2], total - fixed_sum)
        except ValueError:
            return None, "power_capacity"
    # Reserve both packet windows even when a question uses only one.
    result = realize(before, source["member_ids"], np.ones(len(before), bool), active, governed,
                     fixed_total=lo if fixed else None, required_xy=required_xy, locked=locked,
                     must_keep=source["locked_survival"], allowed_counts=policy["allowed_counts"],
                     power_bounds=policy["power_bounds"])
    if not result["legal"]:
        return None, result["reason"]
    after = result["members"]
    distance = separation(before, after)
    moved = np.linalg.norm((after[:, :2] - before[:, :2]) / RANGE[:2], axis=1) > 1e-9
    touched_power = np.abs(after[:, 2] - before[:, 2]) > 1e-9
    if distance["distance"] <= 1e-8:
        return None, "collapsed"
    if distance_bounds[0] and (not distance_bounds[0] <= distance["spatial"] <= distance_bounds[1]
                               or moved.sum() < 2):
        return None, "executed_spatial_band"
    if kind != "conserved_spatial" and touched_power.sum() < 2:
        return None, "collapsed_redistribution"
    net = float(after[:, 2].sum() - before[:, 2].sum())
    if kind == "bounded_mixed" and abs(net) <= POWER_ATOL:
        return None, "collapsed_total_change"
    return {"members": after.tolist(), "nominal_normalized_motion": direction.tolist(),
            "executed_normalized_motion": ((after - before) / RANGE).tolist(),
            "intended_spatial_rms": float(np.linalg.norm(direction[:, :2]) / np.sqrt(len(before))),
            "executed_spatial_distance": distance["spatial"], "executed_joint_distance": distance["distance"],
            "actual_heat_change": net, "geometry_repaired": bool(result["repair_steps"]),
            "position_ray_scale": factor}, None


def teacher_attempts(source, ordinal, *, required_sites=None, excluded=(), recovery=False, seed=SEED):
    """Return all 16 primary or eight recovery slots, with input-only refusal evidence.

    For an independent audit, supply the predeclared union of native site IDs and
    a disjoint source/input identity list. This function reads neither fields nor scores.
    """
    before = np.asarray(source["members"], dtype=np.float64)
    seen = set(excluded) | {physical_identity(before, source["reynolds"], unordered=True)}
    primary = source["source_id"].split(":")[0]
    tag = "recovery" if recovery else "primary"
    kinds = ("conserved_spatial", "conserved_mixed") if recovery else TEACHER_CLASSES
    windows, left, right, _ = _window_pool()
    allowed_pairs = training_window_pairs(source, ordinal, seed) if required_sites is None else None
    records = []
    for kind in kinds:
        for amplitude in range(2):
            stream_class = min(TEACHER_CLASSES.index(kind), TEACHER_CLASSES.index("conserved_mixed"))
            rng_address = [seed, ordinal, int(recovery), stream_class, amplitude]
            if allowed_pairs is None:
                sites = tuple(sorted(set(map(int, required_sites))))
                pair = None
            elif len(allowed_pairs):
                pair = int(allowed_pairs[(stream_class * 2 + amplitude) % len(allowed_pairs)])
                sites = tuple(sorted(np.r_[windows[left[pair]], windows[right[pair]]].tolist()))
            else:
                sites, pair = (), None
            selected = [None, None]
            failures = [Counter(), Counter()]
            for attempt in range(STATIC_ATTEMPTS):
                if allowed_pairs is not None and pair is None:
                    for reasons in failures:
                        reasons["no_clear_training_window_pair"] += 1
                    break
                candidates = []
                for index, sign in enumerate((-1, 1)):
                    rng = np.random.default_rng([*rng_address, attempt])
                    value, reason = _candidate(source, kind, amplitude, sign, rng, XY[list(sites)],
                                               recovery=recovery)
                    if value is not None:
                        key = physical_identity(value["members"], source["reynolds"], unordered=True)
                        if key in seen:
                            value, reason = None, "duplicate_physical_identity"
                        else:
                            value.update(physical_id=key, static_attempt=attempt + 1)
                    if reason is not None:
                        failures[index][reason] += 1
                    candidates.append(value)
                if all(item is not None for item in candidates) and candidates[0]["physical_id"] != candidates[1]["physical_id"]:
                    selected = candidates
                    break
                for index, value in enumerate(candidates):
                    if selected[index] is None and value is not None:
                        selected[index] = value
            for index, (sign, value) in enumerate(zip((-1, 1), selected, strict=True)):
                ident = f"round10_{primary}_{tag}_{kind}_{amplitude}_{sign:+d}"
                record = dict(attempt_id=ident, source_id=source["source_id"], source_index=ordinal,
                              kind=kind, sign=sign, amplitude=amplitude, tranche=tag, requested_sites=sites,
                              window_pair=pair, reynolds=source["reynolds"], member_ids=source["member_ids"],
                              legal=value is not None, rejections=dict(failures[index]))
                if value is not None:
                    if value["physical_id"] in seen:
                        record.update(legal=False, rejections={**record["rejections"], "duplicate_selected": 1})
                    else:
                        record.update(value)
                        seen.add(value["physical_id"])
                records.append(record)
    return tuple(records)


def teacher_edit(source, record):
    policy = teacher_source(source, record["kind"])
    target = dict(root_id=source["family_id"], state_id=record["attempt_id"], members=record["members"],
                  member_ids=record["member_ids"], reynolds=source["reynolds"])
    return policy, edit_record(policy, target, record["attempt_id"], "frozen_honf", source["capture_id"],
                              record["physical_id"], metadata={"motion": record["executed_normalized_motion"]})


def window_levels(fields, masks, scales):
    """Mean temperature, mean streamwise velocity, section flow and pressure drop in training-scale units."""
    windows = _window_pool()[0]
    valid = np.logical_and.reduce([masks[..., windows, factor].all(-1) for factor in RESPONSE_FACTORS])
    columns = [np.where(valid, fields[..., windows, factor].mean(-1, dtype=np.float64), np.nan)
               / family_scale(scales, name, 8, 8) for factor, name in ((4, "temperature"), (0, "velocity"))]
    for name in ("flow", "pressure_drop"):
        row = legacy_functional(name)
        columns.append((row_levels(row, fields, masks) / scales["operations"][name])[..., None])
    return np.concatenate(columns, axis=-1)


class JointTeacherReader(MultiregionReader):
    """Use the same complete native field evaluation without exporting child routes."""

    inlet, outlet = SpatialReader.inlet, SpatialReader.outlet

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        compiler = self.native.compiler
        compiler.cell_indices = SITES
        compiler.positions = POSITIONS
        compiler.normalized_positions = POSITIONS / (12, 6)
        compiler.query_ids = tuple(f"cell_{index:04d}" for index in SITES)

    def observe(self, rows):
        keys = [row["attempt_id"] for row in rows]
        self.counter._charge(keys, "batched_dense")
        observed = self.native.read_batch([row["members"] for row in rows], [row["reynolds"] for row in rows],
                                          member_ids=[row["member_ids"] for row in rows], case_keys=keys,
                                          organization=False, native_grid=True)
        work = self.native.last_batch_work
        if work["native_fluid_queries"] != len(SITES) * len(keys) or work["additional_reader_calls"]:
            raise RuntimeError("Expected a single native evaluation per teacher layout")
        return tuple(native_observations(item.fields, item.valid.any(-1), item.members) for item in observed)


def _pool(sources, output, *, excluded, recovery):
    """Cache only input-defined attempts so resumed reads use exactly the same layouts."""
    stem = "recovery" if recovery else "primary"
    attempts_path = output / f"{stem}_attempts.jsonl"
    if attempts_path.exists():
        return read_rows(attempts_path)
    seen = {physical_identity(source["members"], source["reynolds"], unordered=True) for source in sources}
    seen.update(excluded)
    if recovery:
        seen.update(row["physical_id"] for row in read_rows(output / "primary_attempts.jsonl") if row["legal"])
    attempts = []
    for index, source in enumerate(sources):
        made = teacher_attempts(source, index, excluded=seen, recovery=recovery)
        seen.update(row["physical_id"] for row in made if row["legal"])
        attempts.extend(made)
    write_rows(attempts_path, attempts)
    return attempts


def _batch_file(path, ids, levels):
    with path.with_suffix(".part").open("wb") as stream:
        np.savez(stream, ids=np.asarray(ids), levels=levels)
    path.with_suffix(".part").replace(path)


def capture_pool(r9, round1, output, *, device, batch, excluded=(), recovery=False):
    """Save compact teacher row levels and account for each native read."""
    t0 = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    r9 = Path(r9)
    inventory = json.loads((r9 / "bank/inventory.json").read_text())
    scales = json.loads((r9 / "bank/scales.json").read_text())
    _, sources, _, _, _, _ = load_authority(inventory["authority"])
    attempted = _pool(sources, output, excluded=excluded, recovery=recovery)
    children = sorted((row for row in attempted if row["legal"]), key=lambda row: (len(row["members"]), row["attempt_id"]))
    stem = "recovery" if recovery else "primary"
    settings = inventory["frozen_reader"]
    complete, receipt = (output / f"{stem}_{name}" for name in ("levels.npz", "receipt.json"))
    ids = [row["attempt_id"] for row in children]
    if complete.is_file() and receipt.is_file():
        saved_receipt = json.loads(receipt.read_text())
        with np.load(complete, allow_pickle=False) as data:
            if (data["ids"].tolist() != ids or data["levels"].shape != (len(ids), 2 * len(_window_pool()[0]) + 2)
                    or saved_receipt["teacher"] != settings or saved_receipt["unique"] != len(ids)):
                raise ValueError("Complete teacher reductions do not match the attempt pool or reader identity")
        return {**saved_receipt, "new_read_count": 0, "reused_read_count": len(ids),
                "reuse_seconds": perf_counter() - t0}
    reader = JointTeacherReader(round1, settings["checkpoint"], device=device, expected=settings,
                                ledger=output / "honf_attempts.jsonl", quota=8500)
    device_info = dict(device=str(reader.native.device), torch=torch.__version__, cuda=torch.version.cuda)
    if reader.native.device.type == "cuda":
        props = torch.cuda.get_device_properties(reader.native.device)
        device_info.update(name=props.name, uuid=str(getattr(props, "uuid", "")))
    timing, work, fresh_reads = Counter(), Counter(), 0
    saved = {}
    for chunk in sorted(output.glob(f"{stem}_reductions_*.npz")):
        with np.load(chunk, allow_pickle=False) as data:
            for ident, level in zip(data["ids"], data["levels"], strict=True):
                if str(ident) in saved:
                    raise ValueError(f"Repeated frozen child {ident}")
                saved[str(ident)] = level
    pending = [row for row in children if row["attempt_id"] not in saved]
    if set(saved) - {row["attempt_id"] for row in children}:
        raise ValueError("Saved reductions differ from the immutable teacher layouts")
    for offset in range(0, len(pending), batch):
        rows = pending[offset:offset + batch]
        fields, masks = (np.stack(items) for items in zip(*reader.observe(rows), strict=True))
        compact = window_levels(fields, masks, scales)
        ids = [row["attempt_id"] for row in rows]
        _batch_file(output / f"{stem}_reductions_{len(saved):05d}.npz", ids, compact)
        timing.update(reader.native.last_batch_timing)
        work.update(reader.native.last_batch_work)
        fresh_reads += len(rows)
        saved.update(zip(ids, compact, strict=True))
        if offset == 0 or offset % (batch * 32) == 0 or len(saved) == len(children):
            print(f"Frozen HONF {stem}: {len(saved)}/{len(children)} legal children in {perf_counter() - t0:.1f}s",
                  flush=True)
    # Consumers load one compact contiguous array in attempted child order.
    _batch_file(complete, ids, np.stack([saved[ident] for ident in ids]))
    rejections = Counter()
    for row in attempted:
        rejections.update(row["rejections"])
    summary = dict(teacher=reader.native.identity, device=device_info, attempts=len(attempted), unique=len(children),
                   legal_by_class=dict(Counter(row["kind"] for row in children)),
                   attempted_by_class=dict(Counter(row["kind"] for row in attempted)),
                   source_count=len({row["source_id"] for row in children}), rejections=dict(rejections),
                   new_read_count=fresh_reads, total_reduced=len(saved), seconds=perf_counter() - t0,
                   new_read_timing=dict(timing), new_read_work=dict(work))
    write_json(receipt, summary)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--round1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--exclude", type=Path)
    parser.add_argument("--recovery", action="store_true")
    args = parser.parse_args()
    excluded = json.loads(args.exclude.read_text()) if args.exclude else ()
    print(json.dumps(capture_pool(args.r9, args.round1, args.output, device=args.device, batch=args.batch,
                                  excluded=excluded, recovery=args.recovery), indent=2))


if __name__ == "__main__":
    main()
