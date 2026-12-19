"""Input-selected continuous edits and exhaustive Thermal socket fixtures."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from .inventory_geometry import LOWER, UPPER, RANGE, project_power, static_failures
from .inventory_solver import GIB, physical_identity, solve_layouts, verify_parity
from .local_assembly import MIN_CENTER_DISTANCE, sample_legal_base
from .multiregion_geometry import LOCAL_RADIUS

SCHEMA = "thermal_inventory_construction_v1"
SEED = 20261219
COUNTS = (5, 6, 7)
REYNOLDS = (70., 90., 130.)
TOTALS = (7.05, 7.20, 7.40)
GROUPS = ("fit_continuous", "development_continuous", "fresh_continuous", "familiar_probe", "fit_socket", "fresh_socket")
POPULATIONS = {"fit_continuous": 120, "development_continuous": 60, "fresh_continuous": 300, "fit_socket": 24, "fresh_socket": 120}
SAMPLE_COUNTS = {"fit_continuous": 120, "development_continuous": 6, "fresh_continuous": 30, "fit_socket": 24, "fresh_socket": 12}
MECHANISMS = ("birth", "deletion", "replacement", "motion", "power", "motion_and_power")
ACTIVITY_ATOL = 1e-8
INITIAL_SOLVES = 6576


@dataclass(frozen=True)
class InventoryLayout:
    family_id: str
    design_id: str
    source_id: str
    physical_id: str
    mechanism: str
    reynolds: float
    total_power: float
    source_layout: bool
    members: np.ndarray
    member_ids: tuple[str, ...]
    active: np.ndarray
    role: str

    @property
    def Re(self):
        return self.reynolds


def _json(path, data):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def _rng(seed, group, index=0, objective=0):
    return np.random.default_rng(np.random.SeedSequence([seed, GROUPS.index(group), index, objective]))


def _family(group, index, count, reynolds, total, rng):
    ident = f"{group}_{index + 1:04d}"
    socket = group.endswith("_socket")
    socket_sites, source_occupancy = None, None
    if socket:
        for _ in range(128):
            layout, _trials = sample_legal_base(7, rng)
            sites = layout[:, :2]
            left, right = np.triu_indices(7, 1)
            if np.all(np.linalg.norm(sites[left] - sites[right], axis=-1) >= 1.35):
                break
        else:
            raise RuntimeError("Could not sample seven separated socket sites")
        socket_sites = sites.tolist()
        source_occupancy = rng.choice(7, 6, replace=False).tolist()
        members = np.column_stack((sites[source_occupancy], np.full(6, total / 6.)))
        member_ids = [f"{ident}_socket_{i + 1:02d}_incumbent" for i in source_occupancy]
    else:
        members, _trials = sample_legal_base(count, rng)
        members[:, 2] = project_power(members[:, 2], total)
        member_ids = [f"{ident}_incumbent_{i + 1:02d}" for i in range(count)]
    lock = np.zeros(count, dtype=bool)
    immutable = np.zeros((count, 3), dtype=bool)
    if not socket and index % 5 == 0:
        survival, axis, power = rng.choice(count, 3, replace=False)
        lock[survival] = True
        immutable[axis, rng.integers(2)] = True
        immutable[power, 2] = True
        if index % 10 == 0:
            immutable[survival] = True
    if static_failures(members, allowed_counts=COUNTS, fixed_total=total):
        raise RuntimeError("Constructed an illegal source layout")
    return {
        "family_id": ident, "source_id": f"{ident}_source", "physical_id": physical_identity(members, reynolds),
        "members": members.tolist(), "member_ids": member_ids, "reynolds": reynolds, "total_power": total,
        "survival_lock": lock.tolist(), "immutable_axes": immutable.tolist(), "allowed_counts": list(COUNTS),
        "power_law": "equal_socket_power" if socket else "fixed_total", "socket_sites": socket_sites,
        "source_occupancy": source_occupancy, "role": group, "ancestor_id": None, "population_index": index,
    }


def _select(keys, size, families, rng):
    """Balance count first, then spread selected starts across resource and flow controls."""
    counts = np.array([len(families[key]["members"]) for key in keys])
    expected = [np.sum(counts == n) * size / len(keys) for n in COUNTS]
    quota = np.floor(expected).astype(int)
    priority = np.argsort(-(np.asarray(expected) - quota), kind="stable")
    quota[priority[:size - quota.sum()]] += 1
    selected = []
    for count, requested in zip(COUNTS, quota):
        strata = {}
        for key, n in zip(keys, counts):
            if n == count:
                family = families[key]
                strata.setdefault((family["reynolds"], family["total_power"]), []).append(key)
        bins = [list(rng.permutation(stratum)) for stratum in strata.values()]
        rng.shuffle(bins)
        spread = [key for row in range(max(map(len, bins), default=0)) for stratum in bins for key in stratum[row:row + 1]]
        selected.extend(spread[:requested])
    return [str(key) for key in rng.permutation(selected)]


def prepare_sources(output, *, seed=SEED):
    """Seal the entire input population and publish only the requested source snapshots."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "panels.json"
    sources_path = output / "sources.jsonl"
    if path.exists() and sources_path.exists():
        manifest = json.loads(path.read_text())
        if manifest["seed"] != seed or manifest["schema"] != SCHEMA:
            raise ValueError("Existing panels use a different seed or schema")
        return manifest
    families, panels = {}, {}
    controls = [(reynolds, total) for reynolds in REYNOLDS for total in TOTALS]
    for group, size in POPULATIONS.items():
        rng = _rng(seed, group)
        counts = np.full(size, 6) if group.endswith("_socket") else np.repeat(COUNTS, [size // 5, 3 * size // 5, size // 5])
        rng.shuffle(counts)
        settings = [controls[index] for _ in range((size + 8) // 9) for index in rng.permutation(9)]
        keys = []
        for index, (count, (reynolds, total)) in enumerate(zip(counts, settings)):
            family = _family(group, index, int(count), reynolds, total, _rng(seed, group, index, 1))
            ident = family["family_id"]
            families[ident] = family
            keys.append(ident)
        selected = _select(keys, SAMPLE_COUNTS[group], families, _rng(seed, group, objective=2))
        panels[group] = {"population": keys, "selected": selected, "remaining": [key for key in keys if key not in selected]}
    for sample, source, count in (("familiar_probe", "fit_continuous", 12), ("fit_socket_monitor", "fit_socket", 2)):
        keys = panels[source]["population"]
        selected = _select(keys, count, families, _rng(seed, source, objective=3))
        panels[sample] = {"population": keys, "selected": selected, "remaining": [key for key in keys if key not in selected]}
    manifest = {"schema": SCHEMA, "seed": seed, "panels": panels, "families": families}
    _json(path, manifest)
    pending = sources_path.with_suffix(".jsonl.part")
    columns = ("source_id", "family_id", "members", "reynolds", "member_ids", "role", "physical_id")
    with pending.open("w") as stream:
        for role in POPULATIONS:
            for ident in panels[role]["selected"]:
                stream.write(json.dumps({column: families[ident][column] for column in columns}) + "\n")
    pending.replace(sources_path)
    return manifest


def _allocation(count):
    if count == 5:
        return dict(zip(MECHANISMS, (12, 0, 5, 5, 5, 5)))
    if count == 7:
        return dict(zip(MECHANISMS, (0, 12, 5, 5, 5, 5)))
    return dict(zip(MECHANISMS, (8, 8, 4, 4, 4, 4)))


def _record(family, design_id, members, ids, active, mechanism, role, *, source=False):
    return InventoryLayout(
        family["family_id"], design_id, family["source_id"], physical_identity(members, family["reynolds"]),
        mechanism, family["reynolds"], family["total_power"], source, members, tuple(ids), active, role,
    )


def _source(family):
    members = np.asarray(family["members"], dtype=np.float64)
    return _record(
        family, family["source_id"], members, family["member_ids"], np.zeros_like(members, dtype=bool),
        "hold", family["role"], source=True,
    )


def _birth_location(members, side, rng, earlier=None, removed=None):
    points = rng.uniform(LOWER[:2], UPPER[:2], size=(64, 2))
    delta = points[:, None] - members[None, :, :2]
    free = np.all(np.linalg.norm(delta, axis=-1) > MIN_CENTER_DISTANCE + 1e-8, axis=-1)
    if earlier is not None:
        free &= np.linalg.norm((points - earlier) / RANGE[:2], axis=-1) > 0.15
    if removed is not None:
        free &= np.linalg.norm((points - removed) / RANGE[:2], axis=-1) > 0.10
    if not free.any():
        return None
    preferred = free & ((points[:, 1] >= 3.) == side)
    return points[np.flatnonzero(preferred if preferred.any() else free)[0]]


def _move_positions(members, chosen, *, magnitude, normalized_lower, sign, rng):
    axes = np.argwhere(chosen)
    for pos_index, (member, axis) in enumerate(axes):
        current = members[member, axis]
        low = max(-magnitude, (LOWER[axis] - current) / RANGE[axis])
        high = min(magnitude, (UPPER[axis] - current) / RANGE[axis])
        negative = low < -normalized_lower
        positive = high > normalized_lower
        if not negative and not positive:
            return False
        prefer_positive = (sign + pos_index) % 2 == 0
        if positive and (prefer_positive or not negative):
            shift = rng.uniform(normalized_lower, high)
        else:
            shift = rng.uniform(low, -normalized_lower)
        members[member, axis] = current + RANGE[axis] * shift
    return True


def _continuous_candidate(
    family, source, keep, active, *, magnitude, min_shift, sibling, has_birth, rng, first_birth, seen, failures,
):
    incumbents = source.members[keep]
    survivor_count = len(incumbents)
    active_xy = active[:survivor_count, :2]
    for attempt in range(40):
        members = incumbents.copy()
        sign = sibling if attempt < 8 else rng.integers(2)
        if active_xy.any() and not _move_positions(
            members, active_xy, magnitude=magnitude, normalized_lower=min_shift, sign=sign, rng=rng,
        ):
            failures["motion_capacity"] += 1
            continue
        if has_birth:
            removed = source.members[~keep][0, :2] if (~keep).any() else None
            xy = _birth_location(members, sibling == 0, rng, earlier=first_birth, removed=removed)
            if xy is None:
                failures["birth_clearance"] += 1
                continue
            members = np.vstack((members, [*xy, family["total_power"] / (survivor_count + 1)]))
        powers = active[:, 2]
        if powers.any():
            remaining = family["total_power"] - members[~powers, 2].sum()
            average = remaining / powers.sum()
            center = 0.8 * members[powers, 2] + 0.2 * average if attempt < 8 else average
            proposal = center + rng.uniform(-0.40, 0.40, size=powers.sum())
            members[powers, 2] = project_power(proposal, remaining)
            survivor_power = powers[:survivor_count]
            if np.any(np.abs(incumbents[survivor_power, 2] - members[:survivor_count][survivor_power, 2]) <= ACTIVITY_ATOL):
                failures["inactive_power_draw"] += 1
                continue
        failed = static_failures(members, allowed_counts=COUNTS, fixed_total=family["total_power"])
        if failed:
            failures.update(failed)
            continue
        unordered = physical_identity(members, source.reynolds, unordered=True)
        if unordered in seen:
            failures["same_unordered_input"] += 1
            continue
        return members, unordered
    return None


def _siblings(family, source, mechanism, n_edits, role, rng, seen, failures, start_index):
    """Create measured siblings that share the exact survivor and active-axis choices."""
    base = source.members
    locked = np.asarray(family["survival_lock"], bool)
    immutable = np.asarray(family["immutable_axes"], bool)
    has_birth = mechanism in ("birth", "replacement")
    has_deletion = mechanism in ("deletion", "replacement")
    removal_order = rng.permutation(np.flatnonzero(~locked))
    result = []
    for pair in range((n_edits + 1) // 2):
        keep = np.ones(len(base), dtype=bool)
        if has_deletion:
            keep[removal_order[pair % len(removal_order)]] = False
        blocked = immutable[keep]
        ids = np.asarray(source.member_ids)[keep].tolist()
        local = mechanism == "motion" and pair == 0
        moving = mechanism in ("motion", "motion_and_power") or mechanism in ("birth", "deletion") and pair % 2 == 1
        magnitude = LOCAL_RADIUS if local else 0.40 if mechanism == "motion" else 0.12
        min_shift = 0.008 if local else 0.10 if mechanism == "motion" else 0.017
        target = min(2, n_edits - 2 * pair)
        for _ in range(48):
            active_xy = np.zeros((len(ids), 2), dtype=bool)
            if moving:
                possible = np.flatnonzero((~blocked[:, :2]).any(axis=-1))
                actors = 2 if mechanism == "motion_and_power" else 1
                for row in rng.choice(possible, actors, replace=False):
                    axes = np.flatnonzero(~blocked[row, :2])
                    if local or mechanism in ("birth", "deletion"):
                        axes = rng.choice(axes, 1)
                    active_xy[row, axes] = True
            active = np.column_stack((active_xy, ~blocked[:, 2] & (mechanism != "motion")))
            if has_birth:
                active = np.vstack((active, [True, True, True]))
            candidates, pending = [], set()
            for sibling in range(target):
                first_birth = candidates[0][-1, :2] if has_birth and candidates else None
                candidate = _continuous_candidate(
                    family, source, keep, active, magnitude=magnitude, min_shift=min_shift, sibling=sibling,
                    has_birth=has_birth, rng=rng, first_birth=first_birth, seen=seen | pending, failures=failures,
                )
                if candidate is None:
                    failures["incomplete_discrete_record"] += 1
                    break
                members, key = candidate
                candidates.append(members)
                pending.add(key)
            if len(candidates) == target:
                seen.update(pending)
                for members in candidates:
                    child = f"{source.family_id}_{role}_edit_{start_index + len(result) + 1:02d}"
                    member_ids = ids + ([f"{child}_new_disk"] if has_birth else [])
                    result.append(_record(family, child, members, member_ids, active.copy(), mechanism, role))
                break
        else:
            raise RuntimeError(f"{source.family_id} could not construct {mechanism} siblings: {dict(failures)}")
    return result


def _continuous(family, role, seed, seen):
    source = _source(family)
    rng = _rng(seed, role, family["population_index"], 4)
    layouts, failures = [], Counter()
    for mechanism, n_edits in _allocation(len(source.members)).items():
        if n_edits:
            layouts.extend(_siblings(family, source, mechanism, n_edits, role, rng, seen, failures, len(layouts)))
    assert len(layouts) == 32
    if role == "familiar_probe":
        return layouts, failures
    return [source, *layouts], failures


def _sockets(family, seen):
    source = _source(family)
    sites = np.asarray(family["socket_sites"], dtype=np.float64)
    origin = dict(zip(family["source_occupancy"], source.member_ids, strict=True))
    result = [source]
    for count in COUNTS:
        for slots in combinations(range(len(sites)), count):
            if set(slots) == origin.keys():
                continue
            retained = [slot for slot in origin if slot in slots]
            born = [slot for slot in slots if slot not in origin]
            ordered = retained + born
            members = np.column_stack((sites[ordered], np.full(count, family["total_power"] / count)))
            ids = [origin[slot] for slot in retained] + [f"{source.family_id}_socket_{slot + 1:02d}_new_disk" for slot in born]
            active = np.zeros((count, 3), dtype=bool)
            active[:len(retained), 2] = count != len(source.members)
            mechanism = "birth" if count == 7 else "deletion" if count == 5 else "replacement"
            ident = f"{source.family_id}_occupation_" + "".join(str(slot + 1) for slot in slots)
            unordered = physical_identity(members, source.reynolds, unordered=True)
            if unordered in seen or static_failures(members, allowed_counts=COUNTS, fixed_total=family["total_power"]):
                raise RuntimeError("Socket enumeration generated an illegal or duplicated layout")
            seen.add(unordered)
            result.append(_record(family, ident, members, ids, active, mechanism, family["role"]))
    assert len(result) == 29
    return result


def _write_group(group, layouts):
    offsets = np.r_[0, np.cumsum([len(layout.members) for layout in layouts])].astype(np.int64)
    group["member_offsets"] = offsets
    group["members"] = np.concatenate([layout.members for layout in layouts])
    group["active"] = np.concatenate([layout.active for layout in layouts])
    strings = h5py.string_dtype("utf-8")
    group.create_dataset("member_ids", data=[ident for layout in layouts for ident in layout.member_ids], dtype=strings)
    for key in ("family_id", "design_id", "source_id", "physical_id", "mechanism", "role"):
        group.create_dataset(key, data=[getattr(layout, key) for layout in layouts], dtype=strings)
    group["Re"] = np.array([layout.reynolds for layout in layouts], dtype=np.float64)
    group["total_power"] = np.array([layout.total_power for layout in layouts], dtype=np.float64)
    group["source_layout"] = np.array([layout.source_layout for layout in layouts])


def read_layouts(path, group):
    """Reload exact FP64 rows, preserving row-local physical IDs and the executed event."""
    with h5py.File(path, "r") as archive:
        rows = archive[group]
        member_ids = rows["member_ids"].asstr()[:]
        offsets, members, active = rows["member_offsets"][:], rows["members"][:], rows["active"][:]
        arrays = {key: rows[key].asstr()[:] for key in ("family_id", "design_id", "source_id", "physical_id", "mechanism", "role")}
        arrays.update(reynolds=rows["Re"][:], total_power=rows["total_power"][:], source_layout=rows["source_layout"][:])
        for index, (left, right) in enumerate(zip(offsets[:-1], offsets[1:])):
            yield InventoryLayout(
                **{key: values[index] for key, values in arrays.items()}, members=members[left:right],
                member_ids=tuple(member_ids[left:right]), active=active[left:right],
            )


def construct(output, *, seed=SEED):
    """Serialize the 6,576 sealed solve inputs and the construction rejection ledger."""
    output = Path(output)
    manifest = prepare_sources(output, seed=seed)
    panels, families = manifest["panels"], manifest["families"]
    data = output / "designs.h5"
    if data.exists():
        with h5py.File(data, "r") as existing:
            if existing.attrs["panels_sha256"] != sha256((output / "panels.json").read_bytes()).hexdigest():
                raise ValueError("Construction bank is bound to a different panel seal")
        return data
    seen = {physical_identity(family["members"], family["reynolds"], unordered=True) for family in families.values()}
    if len(seen) != len(families):
        raise ValueError("The input-only panel population contains a duplicate")
    usage = shutil.disk_usage(output)
    if usage.free < 150 * GIB + INITIAL_SOLVES * 500_000:
        raise RuntimeError("Insufficient DATA2 capacity for Thermal construction")
    pending = data.with_suffix(".h5.part")
    failures, counts = {}, {}
    with h5py.File(pending, "w") as archive:
        archive.attrs.update(
            schema=SCHEMA, seed=seed, member_order="x,y,power",
            panels_sha256=sha256((output / "panels.json").read_bytes()).hexdigest(),
        )
        for role in GROUPS:
            designs = []
            for ident in panels[role]["selected"]:
                if role.endswith("_socket"):
                    designs.extend(_sockets(families[ident], seen))
                else:
                    layout, rejected = _continuous(families[ident], role, seed, seen)
                    designs.extend(layout)
                    failures[f"{role}/{ident}"] = dict(rejected)
            counts[role] = {
                "inputs": len(designs), "sources": sum(layout.source_layout for layout in designs),
                "mechanisms": dict(Counter(layout.mechanism for layout in designs)),
            }
            _write_group(archive.create_group(role), designs)
    if sum(row["inputs"] for row in counts.values()) != INITIAL_SOLVES:
        raise RuntimeError("Construction inputs differ from the reserved solve budget")
    _json(output / "construction_audit.json", {
        "groups": counts, "rejected_proposals": failures, "free_bytes": usage.free,
        "native_archive_estimate_bytes": INITIAL_SOLVES * 500_000,
        "power_law": "per-family exact fixed total",
        "local_motion_limit": LOCAL_RADIUS, "local_motion_children_per_continuous_family": 2,
        "output_hard_budget_bytes": 120 * GIB, "minimum_data2_free_bytes": 150 * GIB,
    })
    pending.replace(data)
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=["sources", "construct", "solve", "parity"])
    cli.add_argument("output", type=Path)
    cli.add_argument("--demo", type=Path, default=Path("../1_Demo_ChannelThermal"))
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--workers", type=int, default=22)
    cli.add_argument("--retry-reserve", type=int, default=100)
    args = cli.parse_args()
    if args.operation == "sources":
        prepare_sources(args.output, seed=args.seed)
    elif args.operation == "parity":
        print(verify_parity(args.demo, args.output), flush=True)
    elif args.operation == "construct":
        print(construct(args.output, seed=args.seed), flush=True)
    else:
        path = construct(args.output, seed=args.seed)
        layouts = (layout for group in GROUPS for layout in read_layouts(path, group))
        print(f"Dispatching {INITIAL_SOLVES} sealed inputs across {args.workers} workers", flush=True)
        summary = solve_layouts(
            layouts, args.output / "simulation", demo=args.demo, parity=args.output / "parity.json",
            workers=args.workers, max_new_attempts=INITIAL_SOLVES + args.retry_reserve,
        )
        print(summary, flush=True)


if __name__ == "__main__":
    main()
