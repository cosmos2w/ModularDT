"""Independent Thermal inventory solves with exact serialized inputs and native fields."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
import importlib
import io
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic, process_time, time

import h5py
import numpy as np

from .inventory_geometry import static_failures

CHANNELS = ("u", "v", "p", "omega", "temperature")
PUBLIC_CELLS = (np.arange(7, 64, 16)[:, None] * 128 + np.arange(7, 128, 16)).ravel()
SCHEMA = "independent_thermal_channel_inventory_v1"
GIB = 2**30


@dataclass(frozen=True)
class SolveInput:
    members: np.ndarray
    reynolds: float
    total_power: float | None = None
    family_id: str = ""
    role: str = ""

    @property
    def physical_id(self):
        return physical_identity(self.members, self.reynolds)


def physical_identity(members, reynolds, *, unordered=False):
    """Exact FP64 identity. Ordered equality is required for cache reuse."""
    members = np.asarray(members, dtype="<f8")
    if unordered:
        members = members[np.lexsort(members.T[::-1])]
    digest = sha256(np.asarray([reynolds], dtype="<f8").tobytes())
    digest.update(members.tobytes())
    return digest.hexdigest()


def _write_json(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


class _NativeSolver:
    def __init__(self, demo):
        self.src = Path(demo).resolve() / "src"
        self.dataset = self.src.parent / "Data_Saved/Processed_ChannelThermal_Dataset/packed_dataset.h5"
        sys.path.insert(0, str(self.src))
        try:
            self.sim = importlib.import_module("simulate_channelthermal")
            self.prep = importlib.import_module("preprocess_channelthermal_dataset")
        finally:
            sys.path.remove(str(self.src))
        for module in (self.sim, self.prep):
            if Path(module.__file__).resolve().parent != self.src:
                raise RuntimeError("Native solver modules were imported from a different checkout")
        with h5py.File(self.dataset) as archived:
            self.template = json.loads(archived["cases/0001/case_config_json"][()])
        if tuple(self.prep.CHANNEL_ORDER) != CHANNELS:
            raise ValueError("Native output channel order changed")
        recipe = {
            key: value for key, value in self.template.items()
            if key not in ("runtime", "save", "layout", "execution")
        }
        recipe["save"] = {key: val for key, val in self.template["save"].items() if key not in ("root_dir", "case_id", "tag")}
        recipe["device"] = "cpu"
        recipe["retry_ceiling"] = 400.
        sources = ("simulate_channelthermal.py", "preprocess_channelthermal_dataset.py", "_helpers_forward/channelthermal_common.py")
        self.source_sha256 = {name: sha256((self.src / name).read_bytes()).hexdigest() for name in sources}
        recipe["sources"] = self.source_sha256
        recipe["schema"] = SCHEMA
        self.settings = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()

    def run(self, job, scratch, retry, *, refined=False):
        """Keep the same physical problem and output interval on a twice-finer mesh."""
        started, cpu_started = monotonic(), process_time()
        with TemporaryDirectory(dir=scratch) as directory:
            config = json.loads(json.dumps(self.template))
            config["flow"]["re"] = job.reynolds
            config["execution"]["device"] = "cpu"
            config["layout"].update(
                num_modules=len(job.members), centers=job.members[:, :2].tolist(),
                heat_powers=job.members[:, 2].tolist(),
            )
            if refined:
                config["domain"].update(nx=256, ny=128)
                config["flow"].update(dt=.005, save_stride=100)
                config["thermal"].update(convergence_tol=2.5e-5, convergence_rel_tol=2.5e-6)
            if retry or refined:
                config["thermal"]["max_solve_time"] = 400.
            config["save"].update(root_dir=directory, case_id=job.physical_id, tag="independent")
            cfg = self.sim.materialize_layout(self.sim.config_from_dict(config).finalize())
            if not np.array_equal(cfg.layout.centers, job.members[:, :2]) or not np.array_equal(
                cfg.layout.heat_powers, job.members[:, 2]
            ):
                raise RuntimeError("Native solver altered the submitted member triples")
            # The converged-final preprocessor needs only the final saved frame.
            frame = {}
            save_frame = self.sim.save_frame
            self.sim.save_frame = lambda path, **payload: frame.update(path=path, payload=payload)
            try:
                with redirect_stdout(io.StringIO()):
                    raw = self.sim.run_case(cfg)
            finally:
                self.sim.save_frame = save_frame
            save_frame(frame["path"], **frame["payload"])
            actual = json.loads((raw / "case_config.json").read_text())
            actual["save"].pop("root_dir", None)
            runtime = actual["runtime"]
            frames = self.prep.read_frame_index(raw)
            raw_case = self.prep.RawCase("independent_inventory", raw, cfg, actual, frames)
            selection = self.prep.select_final_window(
                raw_case, None, target_mode="converged_final",
                require_converged=True, min_final_window_frames=1,
            )
            receipt = {
                "status": "timeout", "step": runtime["final_step"], "final_time": runtime["final_time"],
                "ceiling": config["thermal"]["max_solve_time"],
            }
            arrays = None
            if selection.selected_rows:
                if (
                    len(selection.selected_rows) != 1 or not runtime["converged"]
                    or int(selection.selected_rows[0]["step"]) != runtime["final_step"]
                    or runtime["final_step"] != runtime["converged_step"] or len(frames) < 10
                ):
                    raise RuntimeError("Native output is not a verified converged final frame")
                tensor, raw_frame, _ = self.prep.stack_field_window(raw, selection.selected_rows)
                window = frames[-10:]
                absolute = config["thermal"]["convergence_tol"]
                relative = config["thermal"]["convergence_rel_tol"]
                if any(not (float(row["delta_inf"]) <= 1.00001 * absolute
                            and float(row["delta_l2_rel"]) <= 1.00001 * relative) for row in window):
                    raise RuntimeError("Native convergence window did not meet the frozen tolerances")
                with np.load(raw / "grid.npz") as grid:
                    xy = np.stack([grid["x_grid"], grid["y_grid"]], axis=-1)
                arrays = {
                    "field": tensor[0], "xy": xy, "members": job.members, "module_id": raw_frame["module_id"],
                    "internal": raw_frame["module_internal_temperature"], "disk_mask": raw_frame["module_internal_mask"],
                    "interface": raw_frame["interface_response"], "runtime": actual, "window": window,
                }
                shape = (config["domain"]["ny"], config["domain"]["nx"], 5)
                if arrays["field"].shape != shape or not np.isfinite(arrays["field"]).all():
                    raise RuntimeError("Native solver produced incomplete or nonfinite fields")
                if not np.array_equal(np.unique(arrays["module_id"]), np.arange(-1, len(job.members))):
                    raise RuntimeError("Native material mask omitted a submitted disk")
                receipt["status"] = "converged"
            elif runtime["converged"] or runtime["final_time"] != config["thermal"]["max_solve_time"]:
                raise RuntimeError("No final solver output before the declared stopping condition")
        receipt.update(worker_seconds=monotonic() - started, cpu_seconds=process_time() - cpu_started)
        return arrays, receipt


def verify_parity(demo, output):
    """Independently reproduce archived TRAIN 0001 before using new results."""
    runner = _NativeSolver(demo)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = runner.template
    members = np.column_stack((source["layout"]["centers"], source["layout"]["heat_powers"]))
    arrays, result = runner.run(SolveInput(members, source["flow"]["re"]), output, retry=False)
    if arrays is None:
        raise RuntimeError("TRAIN 0001 parity solve did not converge")
    with h5py.File(runner.dataset) as archived:
        reference = archived["cases/0001"]
        error = np.abs(reference["steady_field"][:] - arrays["field"]).max(axis=(0, 1))
        mask = np.array_equal(arrays["module_id"] >= 0, reference["module_mask"][:].astype(bool))
        xy = np.stack([reference["x_grid"][:], reference["y_grid"][:]], axis=-1)
        grid = np.array_equal(arrays["xy"], xy)
    if np.any(error) or not mask or not grid or result["step"] != source["runtime"]["final_step"] or result["step"] != 9900:
        raise RuntimeError(f"TRAIN 0001 parity failed: fields {error}, grid {grid}, mask {mask}, step {result['step']}")
    result.update(
        train_case="0001", max_errors=error.tolist(), field_order=CHANNELS, module_mask=mask,
        grid=grid, settings=runner.settings, solver_sha256=runner.source_sha256,
    )
    path = output / "parity.json"
    _write_json(path, result)
    return result


def _store(h5, job, arrays, receipt):
    if "xy" not in h5:
        h5["xy"] = arrays["xy"]
        h5["positions"] = arrays["xy"].reshape(-1, 2)[PUBLIC_CELLS]
    elif not np.array_equal(h5["xy"][:], arrays["xy"]):
        raise RuntimeError("Native physical coordinates vary within one solver archive")
    group = h5.create_group("writing")
    for key in ("field", "module_id", "members", "interface", "internal", "disk_mask"):
        group.create_dataset(key, data=arrays[key], compression="lzf", shuffle=True)
    group.attrs.update(
        reynolds=job.reynolds, runtime=json.dumps(arrays["runtime"]), convergence_window=json.dumps(arrays["window"]),
        elapsed=receipt["worker_seconds"], worker_seconds=receipt["worker_seconds"], cpu_seconds=receipt["cpu_seconds"],
        role=job.role, root_id=job.family_id, attempt=receipt["attempt"],
    )
    group["query_fields"] = arrays["field"].reshape(-1, 5)[PUBLIC_CELLS]
    group["query_fluid"] = arrays["module_id"].ravel()[PUBLIC_CELLS] < 0
    h5.move("writing", f"cases/{job.physical_id}")


_worker = None


def _init_worker(demo):
    global _worker
    _worker = _NativeSolver(demo)


def _simulate(job, scratch, retry):
    return _worker.run(job, scratch, retry)


def solve_layouts(
    layouts, output, *, demo, parity, workers=22, max_new_attempts, cache_paths=(),
):
    """Solve distinct legal serialized inputs, with one 400-unit retry for numerical timeout.

    Cache paths must come from a permitted archive generated by this same solver.
    The caller supplies a sealed draw ledger before calling this function for assessment.
    """
    start = monotonic()
    output = Path(output).resolve()
    runner = _NativeSolver(demo)
    qualification = json.loads(Path(parity).read_text())
    if qualification["settings"] != runner.settings or qualification["status"] != "converged" or qualification["step"] != 9900:
        raise ValueError("Native solver recipe is missing matching TRAIN 0001 parity")
    jobs = {}
    logical = 0
    for layout in layouts:
        logical += 1
        job = SolveInput(
            np.array(layout.members, dtype=np.float64, copy=True), float(layout.reynolds),
            getattr(layout, "total_power", None), getattr(layout, "family_id", ""), getattr(layout, "role", ""),
        )
        if static_failures(job.members, fixed_total=job.total_power) or not np.isfinite(job.reynolds):
            raise ValueError(f"Refusing illegal independent solve {job.physical_id}")
        jobs.setdefault(job.physical_id, job)
    if workers < 1 or max_new_attempts < 0:
        raise ValueError("Invalid solve worker or attempt reservation")
    output.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(output)
    if usage.free < 150 * GIB + len(jobs) * 500_000:
        raise RuntimeError("Native field archive would exceed the free-space allowance")
    data_path = output / "physical.h5"
    plan = output / "reservation.json"
    ledger = output / "attempts.jsonl"
    cache_paths = [Path(path).resolve() for path in cache_paths]
    manifest = {
        "settings": runner.settings, "logical_inputs": logical, "physical_ids": list(jobs),
        "max_new_attempts": max_new_attempts, "cache_paths": list(map(str, cache_paths)),
    }
    if plan.exists():
        if json.loads(plan.read_text()) != manifest:
            raise ValueError("Simulation reservation does not match the previous archive")
    else:
        _write_json(plan, manifest)
    records = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    submitted = {(item["physical_id"], item["attempt"]) for item in records if item["event"] == "submitted"}
    completed = {
        (item["physical_id"], item["attempt"]): item for item in records if item["event"] == "completed"
    }
    cached = {}
    for other in cache_paths:
        if data_path == other:
            raise ValueError("An archive cannot cache from itself")
        with h5py.File(other) as file:
            if file.attrs["settings"] != runner.settings:
                raise ValueError("Native cache recipe differs from the active solver")
            for ident in jobs.keys() & file["cases"].keys():
                data = file["cases"][ident]
                job = jobs[ident]
                if data.attrs["reynolds"] != job.reynolds or not np.array_equal(data["members"][:], job.members):
                    raise ValueError(f"Native cache inputs differ from requested layout {ident}")
                cached.setdefault(ident, other)

    def submit(pool, log, job, attempt):
        key = job.physical_id, attempt
        submitted.add(key)
        log.write(json.dumps({"event": "submitted", "physical_id": key[0], "attempt": attempt, "time": time()}) + "\n")
        log.flush()
        return pool.submit(_simulate, job, output, attempt == 2)

    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker, initargs=(demo,),
    ) as pool, h5py.File(data_path, "a") as h5, ledger.open("a", buffering=1) as log:
        if "cases" not in h5:
            h5.attrs.update(
                schema=SCHEMA, settings=runner.settings, target_mode="converged_final",
                field_order="u,v,p,omega,temperature", member_order="x,y,power", fluid="module_id < 0",
            )
            h5.create_group("cases")
            h5["query_cell_indices"] = PUBLIC_CELLS
        if h5.attrs["settings"] != runner.settings:
            raise ValueError("Existing native archive uses a different solver recipe")
        if "writing" in h5:
            del h5["writing"]
        cases = h5["cases"]
        for ident, file in cached.items():
            if ident not in cases:
                cases[ident] = h5py.ExternalLink(str(file), f"/cases/{ident}")
                if "xy" not in h5:
                    with h5py.File(file) as other:
                        for key in ("xy", "positions"):
                            h5[key] = other[key][:]
        # Solve all initial cases before consuming the numerical retry reserve.
        for attempt in (1, 2):
            todo = [
                job for ident, job in jobs.items()
                if ident not in cases and (ident, attempt) not in submitted
                and (attempt == 1 or completed.get((ident, 1), {}).get("status") == "timeout")
            ]
            remaining = max_new_attempts - len(submitted)
            if attempt == 1 and len(todo) > remaining:
                raise ValueError("Initial inputs exceed the declared new solve limit")
            todo = todo[:max(0, remaining)]
            pending = {}
            iterator = iter(todo)
            for job in iterator:
                pending[submit(pool, log, job, attempt)] = job
                if len(pending) == workers:
                    break
            for _ in range(len(todo)):
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                future = next(iter(done))
                job = pending.pop(future)
                arrays, receipt = future.result()
                ident = job.physical_id
                receipt.update(event="completed", physical_id=ident, attempt=attempt, time=time())
                if arrays is not None:
                    _store(h5, job, arrays, receipt)
                    h5.flush()
                completed[ident, attempt] = receipt
                log.write(json.dumps(receipt) + "\n")
                next_job = next(iterator, None)
                if next_job is not None:
                    pending[submit(pool, log, next_job, attempt)] = next_job
        statuses = {ident: "reused" if ident in cached else "converged" if ident in cases else "unverified" for ident in jobs}
    summary = {
        "settings": runner.settings, "logical_inputs": logical, "distinct_inputs": len(jobs),
        "statuses": dict(Counter(statuses.values())), "attempts_submitted": len(submitted),
        "attempts_completed": len(completed), "retries": sum(attempt == 2 for _, attempt in submitted),
        "unverified": [ident for ident, status in statuses.items() if status == "unverified"],
        "worker_seconds": sum(item["worker_seconds"] for item in completed.values()),
        "cpu_seconds": sum(item["cpu_seconds"] for item in completed.values()),
        "wall_seconds": monotonic() - start, "archive_bytes": data_path.stat().st_size,
        "workers": workers, "free_bytes_before": usage.free, "free_bytes_after": shutil.disk_usage(output).free,
    }
    _write_json(output / "summary.json", summary)
    return summary
