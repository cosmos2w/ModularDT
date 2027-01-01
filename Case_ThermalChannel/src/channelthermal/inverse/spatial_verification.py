"""Independent physical verification after spatial proposal and return ledgers close."""

from contextlib import ExitStack
import gzip
import json

import h5py
import numpy as np

from honf_inverse_core.assembly.spatial_conditions import (
    SpatialRow, SpatialTerm, condition_values, passes,
)
from .inventory_bank import read_rows, write_json
from .inventory_geometry import separation, static_failures
from .inventory_solver import SolveInput, physical_identity, solve_layouts
from .spatial_conditions import XY, compile_condition, legacy_row, native_observations
from .spatial_feedback import observed_tiles
from .spatial_goals import Goal, assess
from .spatial_panels import panel_goal
from .spatial_population import policy_source


def _streams(paths):
    for path in paths:
        with gzip.open(path, "rt") as stream:
            yield from map(json.loads, stream)


def _local_step(batch):
    rows = []
    for desc, support in zip(batch["rows"], batch["condition"], strict=True):
        terms = tuple(SpatialTerm(site, tuple(factors), weight, reference,
                                  desc["dimension"], None if hint is None else tuple(hint))
                      for site, factors, weight, reference, hint in support["terms"])
        rows.append(SpatialRow(terms=terms, required_sites=tuple(support["required_sites"]),
                               required_factors=tuple(map(tuple, support["required_factors"])), **desc))
    return compile_condition(rows, batch["required_sites"])


class Assessment:
    """Separate the solver inputs, source references and independently scored records."""

    def __init__(self, root, prior):
        panel = root / "assessment"
        self.scales = json.loads((root / "bank/scales.json").read_text())
        self.native = json.loads((prior / "bank/forward_train/membership.json").read_text())["original_packed_dataset"]
        self.references = panel / "private/simulation/physical.h5"
        self.history = prior.parent / "construction/simulation/physical.h5"
        self.sources, self.supports = {}, {}
        for name in ("fresh", "exposed"):
            for entry in read_rows(panel / f"{name}.jsonl"):
                source = entry["source"]
                self.sources[source["family_id"]] = source
                self.supports[source["family_id"]] = entry["supports"]
        for source in read_rows(panel / "historical.jsonl"):
            self.sources[source["family_id"]] = source
        self.historical = {(r["source_id"], r["stratum"]): r["rows"]
                           for r in read_rows(panel / "historical_packets.jsonl")}
        self.bands = {r["family_id"]: r["band"] for r in read_rows(panel / "bands.jsonl")}
        self.goals = {}

    def request(self, record, task=None):
        family = record["family_id"]
        task = task or record["task"]
        key = family, task
        if key in self.goals:
            return self.goals[key]
        source = self.sources[family]
        if record["panel"] == "historical":
            rows = self.historical[source["source_id"], task]
            goal = Goal(compile_condition([legacy_row(row) for row in rows]))
        else:
            goal = panel_goal(task, self.supports[family], self.scales, self.bands.get(family, 0))
            if task == "structural_redesign":
                source = policy_source(source, "fixed")
        self.goals[key] = source, goal
        return source, goal

    def plan(self, paths):
        count, slots = 0, 0
        jobs = {}
        for record in _streams(paths):
            source, goal = self.request(record)
            start = physical_identity(source["members"], source["reynolds"])
            draws = [d for batch in record["rounds"] for d in batch["draws"]]
            if not record.get("failure") and [d["index"] for d in draws] != list(range(8)):
                raise ValueError("Incomplete decision record")
            if record.get("strategy") and any(d["return_slot"] is not None and
                                              not 0 <= d["return_slot"] <= d["index"] for d in draws):
                raise ValueError("A decision sees an unpaid future draw")
            count += 1
            slots += 8
            for draw in draws:
                if not draw["legal"]:
                    continue
                members = np.asarray(draw["members"])
                lo, hi = source["power_bounds"]
                if (static_failures(members, allowed_counts=source["allowed_counts"],
                                    required_xy=XY[list(goal.physical.required_sites)])
                        or not lo - 1e-8 <= members[:, 2].sum() <= hi + 1e-8):
                    raise ValueError("A legal draw violates the initial envelope")
                job = SolveInput(members, source["reynolds"], lo if source["power_mode"] == "fixed" else None,
                                 source["family_id"], record["panel"])
                if job.physical_id != draw["physical_id"]:
                    raise ValueError("Solver inputs changed after the decision")
                if job.physical_id != start:
                    jobs.setdefault(job.physical_id, job)
        return jobs, dict(streams=count, slots=slots, files=list(map(str, paths)), unique_edited=len(jobs))

    def verify(self, paths, output, *, demo, parity, workers, allowance, caches=()):
        jobs, receipt = self.plan(paths)
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "decisions.json", receipt)
        solve_layouts(jobs.values(), output / "simulation", demo=demo, parity=parity,
                      max_new_attempts=allowance, workers=workers, cache_paths=(self.references, self.history, *caches))
        self.score(paths, output)

    def score(self, paths, output):
        with ExitStack() as stack:
            archives = {name: stack.enter_context(h5py.File(path, "r")) for name, path in
                        (("fresh", self.references), ("historical", self.history), ("exposed", self.native),
                         ("generated", output / "simulation/physical.h5"))}
            baseline = {}
            temporary = output / "scored.partial"
            with gzip.open(temporary, "wt", compresslevel=2) as stream:
                for record in _streams(paths):
                    source, goal = self.request(record)
                    family = source["family_id"]
                    if family not in baseline:
                        baseline[family] = _initial(archives, record, source)
                    self._score_record(record, source, goal, baseline[family], archives["generated"])
                    print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=stream)
            temporary.replace(output / "scored.jsonl.gz")

    def _score_record(self, record, source, goal, base, archive):
        cross = {"upstream": "downstream", "downstream": "upstream",
                 "opposed_positive": "opposed_negative", "opposed_negative": "opposed_positive"}
        other = self.request(record, cross[record["task"]])[1] if record["task"] in cross else None
        if record["strategy"] and goal is not None and base is not None:
            record["physical_initial"] = assess(goal, base[0], base[0], source["members"], source["members"],
                                                initial_valid=base[1], valid=base[1])
        fields = {-1: base}
        initial_key = physical_identity(source["members"], source["reynolds"])
        charged = {initial_key}
        for batch in record["rounds"]:
            step = _local_step(batch) if record["strategy"] else None
            for draw in batch["draws"]:
                draw.update(passed=False, cross=False, solver_call=False, status="illegal")
                if not draw["legal"]:
                    continue
                key = draw["physical_id"]
                draw["solver_call"] = key not in charged
                charged.add(key)
                current = base if key == initial_key else _physical(archive, key, draw["members"], source["reynolds"])
                fields[draw["index"]] = current
                if base is None or current is None:
                    draw["status"] = "unverified"
                    continue
                verdict = assess(goal, base[0], current[0], source["members"], draw["members"],
                                 initial_valid=base[1], valid=current[1])
                distance = separation(source["members"], draw["members"],
                                      left_ids=source["member_ids"], right_ids=draw["member_ids"])
                draw.update(status="verified" if verdict["available"] else "unavailable", verdict=verdict,
                            passed=bool(verdict["passed"] and not distance["duplicate"]),
                            distance=distance)
                if other is not None:
                    alt = assess(other, base[0], current[0], source["members"], draw["members"],
                                 initial_valid=base[1], valid=current[1])
                    draw["cross"] = bool(alt["passed"] and not distance["duplicate"])
                    draw["cross_values"] = alt.get("values")
                if step is not None:
                    before = fields[batch["parent"]]
                    if before is None:
                        continue
                    values = condition_values(step, current[0], current[1], initial=before[0], initial_valid=before[1])
                    draw["step_pass"] = bool(passes(step, values))
                    if np.isfinite(values).all():
                        draw["physical_step"] = values.tolist()
                        draw["physical_tiles"] = observed_tiles(step, before[0], current[0],
                                                               self.scales["field_std"]).tolist()


def _physical(archive, key, members, reynolds):
    if key not in archive["cases"]:
        return None
    case = archive["cases"][key]
    if not np.array_equal(case["members"][:], members) or case.attrs["reynolds"] != reynolds:
        raise ValueError("Physical fields refer to different inputs")
    return native_observations(case["field"][:], case["module_id"][:], members)


def _initial(archives, record, source):
    panel = record["panel"]
    if panel == "exposed":
        case = archives[panel]["cases"][source["capture_id"].removeprefix("train_")]
        if case.attrs["split"] != "train" or not case.attrs["converged"]:
            raise ValueError("Invalid exposed source")
        return native_observations(case["steady_field"][:], case["module_mask"][:] == 0, source["members"])
    key = physical_identity(source["members"], source["reynolds"])
    return _physical(archives["fresh" if panel == "episodes" else panel], key, source["members"], source["reynolds"])


def material_reference(fields, module_ids, members, receivers):
    """Independently integrate material temperatures, source loads and outlet flow.

    Reconstruct cell ownership from the prescribed centers, then use the
    solver's own labels to verify every weighted corner. Both meshes cover
    the same outlet slab of width 12/128. No learned reader is involved.
    """
    from .assembly_bank import DOMAIN
    from .finite_request import interior_summary

    fields = np.asarray(fields)
    module_ids = np.asarray(module_ids)
    members = np.asarray(members, dtype=float)
    receivers = np.asarray(receivers)
    if (module_ids.shape not in ((64, 128), (128, 256))
            or fields.shape != module_ids.shape + (5,) or not np.isfinite(fields).all()
            or static_failures(members) or receivers.shape != (2,) or receivers.dtype.kind not in "iu"
            or len(np.unique(receivers)) != 2 or receivers.min() < 0 or receivers.max() >= len(members)):
        raise ValueError("Expected native or refined Thermal fields and two distinct original receivers")
    ny, nx = module_ids.shape
    cell = np.array([DOMAIN["lx"] / nx, DOMAIN["ly"] / ny])
    radius = DOMAIN["module_radius"]
    x = (np.arange(nx) + .5) * cell[0]
    y = (np.arange(ny) + .5) * cell[1]
    counts = []
    for i, (cx, cy, _) in enumerate(members):
        solid = np.hypot(x[None] - cx, y[:, None] - cy) <= radius
        if not np.array_equal(solid, module_ids == i):
            raise ValueError("Solver cells do not match the submitted solid identity")
        counts.append(int(solid.sum()))
    width = nx // 128
    if (module_ids[:, -width:] != -1).any() or not np.array_equal(np.unique(module_ids), np.arange(-1, len(members))):
        raise ValueError("Invalid fluid outlet or module labels")
    axis = np.linspace(-1., 1., 64)
    local = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    local = local[np.linalg.norm(local, axis=1) <= .70]
    positions = members[receivers, None, :2] + radius * local
    fraction = positions / cell - .5
    lower = np.floor(fraction).astype(int)
    fraction -= lower
    temperature = np.zeros(positions.shape[:-1])
    for offset in ((0, 0), (1, 0), (0, 1), (1, 1)):
        weight = np.where(offset, fraction, 1. - fraction).prod(axis=-1)
        cols, rows = np.moveaxis(lower + offset, -1, 0)
        if ((weight != 0.) & (module_ids[rows, cols] != receivers[:, None])).any():
            raise ValueError("A weighted material corner falls outside its prescribed solid")
        temperature += weight * fields[rows, cols, 4]
    summary = interior_summary(local, temperature)
    flux = fields[:, -width:, 0].astype(float).sum(axis=0) * cell[1]
    source = np.array(counts) * cell.prod() * members[:, 2]
    return dict(values=np.r_[summary.pop("mean"), flux.mean()], cell_counts=counts, source_by_module=source,
                source_total=source.sum(), outlet_edge=flux[-1], points_per_disk=len(local), **summary)


def intake_reference(fields, module_ids, members, receivers, *, patch=False):
    """Integrate the same physical fluid strips by cell centers on either simulator mesh."""
    row = material_reference(fields, module_ids, members, receivers)
    fields = np.asarray(fields)
    ny, nx = fields.shape[:2]
    x = (np.arange(nx) + .5) * 12 / nx
    y = (np.arange(ny) + .5) * 6 / ny
    columns = np.flatnonzero(x >= 11.25)
    edges = np.linspace(.75, 5.25, 9)
    strips = []
    patches = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        support = np.ix_(np.flatnonzero((y >= lo) & (y < hi)), columns)
        if (np.asarray(module_ids)[support] != -1).any():
            raise ValueError("The intake region intersects a solid component")
        strip = fields[support].astype(float)
        if strip.shape != (6 * ny // 64, 8 * nx // 128, 5):
            raise ValueError("The intake support did not preserve physical area")
        temp, speed = strip[..., 4], strip[..., 0]
        strips.append([temp.mean(), speed.mean(), temp.max(), (speed * temp).mean()])
        if patch:
            patch_rows = np.flatnonzero((y >= lo + .1875) & (y < lo + .375))
            patch_cols = np.flatnonzero((x >= 11.25) & (x < 11.625))
            support = np.ix_(patch_rows, patch_cols)
            patch_temp = fields[support][..., 4].astype(float)
            if (patch_temp.shape != (2 * ny // 64, 4 * nx // 128)
                    or (np.asarray(module_ids)[support] != -1).any()):
                raise ValueError("The Thermal patch did not preserve fluid support")
            patches.append([patch_temp.mean(), patch_temp.max()])
    temp, speed, peak, heat = np.asarray(strips).T
    row.update(values=np.r_[temp, speed, row["values"]], strip_max=peak, strip_heat=heat)
    if patch:
        patch_mean, patch_peak = np.asarray(patches).T
        row.update(patch_values=np.r_[patch_mean, row["values"][8:]], patch_max=patch_peak)
    return row
