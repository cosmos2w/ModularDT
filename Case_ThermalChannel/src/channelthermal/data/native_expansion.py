"""Link selected native TRAIN cases and independently packed additions without copying fields."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from .datasets import CHANNEL_ORDER, fit_global_normalizer


def _catalog(pack):
    ids = pack["case_ids"].asstr()[:]
    splits = pack["splits"].asstr()[:]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate native case ID")
    return dict(zip(ids, splits, strict=True))


def write_native_view(path, base, train_ids, validation_ids, additions=None):
    """Create a read-only external-link view. All normalization comes from the original TRAIN IDs.

    The validation records retain their source split names. The caller supplies the authorized
    exposed validation cohort. Additions must have fresh IDs and a converged TRAIN record.
    """
    path, base = Path(path), Path(base).resolve(strict=True)
    additions = {} if additions is None else dict(additions)
    train_ids, validation_ids = list(train_ids), list(validation_ids)
    ids = train_ids + list(additions) + validation_ids
    if not train_ids or not validation_ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique IDs and disjoint, nonempty original TRAIN and validation cohorts")
    with h5py.File(base, "r") as source:
        catalog = _catalog(source)
        if any(catalog.get(k) != "train" for k in train_ids) or set(additions).intersection(catalog):
            raise ValueError("Changed original membership or reused a native ID")
        if any(catalog.get(k) not in {"test", "validation"} or k == "0273" for k in validation_ids):
            raise ValueError("Unsupported validation member")
        splits = [catalog.get(k, "train") for k in ids]
        files = {k: base for k in train_ids + validation_ids}
        for key, location in additions.items():
            files[key] = Path(location).resolve(strict=True)
            with h5py.File(files[key], "r") as extra:
                if _catalog(extra).get(key) != "train" or extra[f"cases/{key}"].attrs["split"] != "train":
                    raise ValueError(f"Addition {key} is outside TRAIN")
                group = extra[f"cases/{key}"]
                if not group.attrs["converged"] or group.attrs["packed_unconverged"]:
                    raise ValueError(f"Addition {key} did not converge")
                for field in ("target_mode", "max_modules", "local_grid_size", "n_interface_points",
                              "exclude_module_interior_from_global_points"):
                    if source.attrs[field] != extra.attrs[field]:
                        raise ValueError(f"Native pack mismatch in {field}")
                for name in set(source) - {"cases", "case_ids", "splits", "normalization"}:
                    if not np.array_equal(source[name][:], extra[name][:]):
                        raise ValueError(f"Native pack mismatch in {name}")
        stats = fit_global_normalizer(base, train_ids).stats
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        pending = path.with_suffix(path.suffix + ".part")
        with h5py.File(pending, "x") as view:
            view.attrs.update(source.attrs)
            view.attrs["view_schema"] = "thermal_native_selection_v1"
            view.attrs["normalization_case_ids"] = json.dumps(train_ids)
            for name in set(source) - {"cases", "case_ids", "splits", "normalization"}:
                source.copy(name, view)
            view.create_dataset("case_ids", data=ids, dtype=h5py.string_dtype())
            view.create_dataset("splits", data=splits, dtype=h5py.string_dtype())
            normalizer = view.create_group("normalization")
            for name, value in stats.items():
                normalizer[name] = value
            cases = view.create_group("cases")
            for key in ids:
                cases[key] = h5py.ExternalLink(str(files[key]), f"/cases/{key}")
        with h5py.File(pending, "r") as view:
            for key, split in _catalog(view).items():
                if view[f"cases/{key}"].attrs["split"] != split:
                    raise ValueError(f"Reopened split mismatch for {key}")
        pending.chmod(0o444)
        pending.rename(path)


def pack_native_case(preprocessor, raw_dir, output, case_id, *, sampling_seed):
    """Use the demo's converged-final preprocessor with the native 4,096-point recipe."""
    raw_dir, output = Path(raw_dir), Path(output)
    if (output / "packed_dataset.h5").exists():
        raise FileExistsError(output / "packed_dataset.h5")
    payload = json.loads((raw_dir / "case_config.json").read_text())
    if payload["save"]["case_id"] != case_id:
        raise ValueError("Submitted case ID changed during simulation")
    cfg = preprocessor.config_from_dict(payload)
    rows = preprocessor.read_frame_index(raw_dir)
    raw = preprocessor.RawCase("train", raw_dir, cfg, payload, rows)
    selection = preprocessor.select_final_window(
        raw, None, target_mode="converged_final", require_converged=True, min_final_window_frames=1,
    )
    runtime = payload["runtime"]
    window = cfg.thermal.convergence_window
    if (len(selection.selected_rows) != 1 or not runtime["converged"]
            or runtime["final_step"] != runtime["converged_step"]
            or int(selection.selected_rows[0]["step"]) != runtime["final_step"]
            or len(rows) < window or any(
                not (float(row["delta_inf"]) <= 1.00001 * cfg.thermal.convergence_tol
                     and float(row["delta_l2_rel"]) <= 1.00001 * cfg.thermal.convergence_rel_tol)
                for row in rows[-window:])):
        raise ValueError("No verified converged final frame")
    sampling = SimpleNamespace(
        boundary_focus_fraction=.25, near_module_fraction=.25, gradient_focus_fraction=.25,
        uniform_fraction=.25, boundary_ring_inner=0., boundary_ring_outer=.30,
        boundary_point_weight=3., near_module_point_weight=1.5,
        structure_target_env_tokens_x=24, structure_target_env_tokens_y=12,
    )
    record = preprocessor.process_case(raw, case_id, "train", selection, 4096, sampling_seed,
                                       True, 1.e-3, 1.e4, sampling)
    return preprocessor.write_h5(output, [record], 12, True, target_mode="converged_final", require_converged=True)


def verify_native_case(pack, raw_dir, case_id, members, reynolds, receivers):
    """Read a final frame independently, reconstruct its material map and compare inverse readings."""
    from ..inverse.spatial_verification import intake_reference

    raw_dir = Path(raw_dir)
    members = np.asarray(members, dtype=np.float64)
    actual = json.loads((raw_dir / "case_config.json").read_text())
    layout = actual["layout"]
    if (not np.array_equal(members, np.column_stack((layout["centers"], layout["heat_powers"])))
            or reynolds != actual["flow"]["re"] or actual["runtime"]["nu"] != .9 / reynolds):
        raise ValueError("Changed submitted centers, loads or flow")
    with h5py.File(pack, "r") as stored:
        group = stored[f"cases/{case_id}"]
        if (_catalog(stored).get(case_id) != "train" or group.attrs["split"] != "train"
                or json.loads(group["case_config_json"][()]) != actual
                or tuple(stored["channel_order"].asstr()[:]) != CHANNEL_ORDER):
            raise ValueError("Reopened native TRAIN case does not match the submitted record")
        indices = group["selected_frame_ids"][:]
        if len(indices) != 1 or not group.attrs["converged"]:
            raise ValueError("Expected one converged frame")
        with (np.load(raw_dir / "grid.npz") as grid,
              np.load(raw_dir / "scene" / f"frame_{indices[0]:06d}.npz") as raw):
            for key in ("x_grid", "y_grid"):
                np.testing.assert_array_equal(group[key][:], grid[key])
            x, y = group["x_grid"][:].astype(float), group["y_grid"][:].astype(float)
            ids = np.full(x.shape, -1)
            for index, (cx, cy, _) in enumerate(members):
                ids[np.hypot(x - cx, y - cy) <= actual["domain"]["module_radius"]] = index
            np.testing.assert_array_equal(ids, raw["module_id"])
            np.testing.assert_array_equal(group["module_mask"][:], ids >= 0)
            np.testing.assert_array_equal(group["module_internal_mask"][:], raw["module_internal_mask"])
            np.testing.assert_array_equal(np.flatnonzero(group["module_present"][:]), np.arange(len(members)))
            for name in ("module_internal_temperature", "interface_response"):
                np.testing.assert_array_equal(group[name][:len(members)], raw[name])
            np.testing.assert_array_equal(group["heat_powers"][:len(members)], members[:, 2].astype(np.float32))
            np.testing.assert_array_equal(group["module_centers"][:len(members)], members[:, :2].astype(np.float32))
            reference = np.stack([raw[key] for key in CHANNEL_ORDER], axis=-1)
            field = group["steady_field"][:]
            np.testing.assert_array_equal(field, reference)
            expected = intake_reference(reference, raw["module_id"], members, receivers)
            observed = intake_reference(field, ids, members, receivers)
            for name, values in expected.items():
                np.testing.assert_array_equal(values, observed[name])
            material = group["material_parameters"].attrs
            for key in ("solid_k", "fluid_k", "solid_alpha", "fluid_alpha"):
                if material[key] != actual["thermal"][key]:
                    raise ValueError(f"Material mismatch in {key}")
            if material["nu"] != actual["runtime"]["nu"] or material["re"] != reynolds:
                raise ValueError("Packed flow differs from prescription")
            return dict(case_id=case_id, shape=list(field.shape), fields=list(CHANNEL_ORDER),
                        max_abs_error=np.abs(field - reference).max(axis=(0, 1)).tolist(),
                        final_step=actual["runtime"]["final_step"], viscosity=float(material["nu"]),
                        receivers=list(receivers), values=observed["values"].tolist(),
                        source_by_module=observed["source_by_module"].tolist(), cell_counts=observed["cell_counts"],
                        fluid_cells=int((ids < 0).sum()), raw_inverse_equal=True)
