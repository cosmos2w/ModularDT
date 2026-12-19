"""Prepare one reusable source-by-operation cache for the Thermal generator."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
from scipy.spatial.distance import cdist

from .inventory_capture import InventoryCapture
from .inventory_encoding import field_features
from .inventory_packets import OPERATIONS, OPERATION_NAMES
from .inventory_routes import INFERENCE_ROUTES, ROUTED, TRAINING_ROUTES, PreparedRoutes, prepare_routes
from .multiregion_operations import TARGET_MASK


@dataclass(frozen=True)
class CachedSource:
    """Compiled operation arrays in OPERATION_NAMES order, with no saved targets."""

    record: dict
    operation_valid: np.ndarray
    field_features: np.ndarray
    routes: dict[str, PreparedRoutes]
    schedule_member: np.ndarray
    schedule_geometry: np.ndarray


class InventoryRouteCache:
    """Read compact arrays by capture ID and close the file after materialization."""

    def __init__(self, path):
        self.file = h5py.File(path, "r")
        self.settings = json.loads(self.file.attrs["settings"])
        self.operations = tuple(self.settings["operations"])
        if self.operations != OPERATION_NAMES:
            raise ValueError("Cached operation order disagrees with the maintained physical definitions.")
        self.locations = {key: slot for slot, key in enumerate(self.file["source_ids"].asstr()[:])}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.file.close()

    def __getitem__(self, capture_id):
        source = self.file[f"sources/{self.locations[capture_id]}"]
        record = json.loads(source.attrs["record"])
        support = source["group_support"][:]
        routes = {name: PreparedRoutes(
            treatment["member"][:], treatment["environment_mass"][:], treatment["environment_features"][:], support,
            intervention=json.loads(treatment.attrs["intervention"]),
        ) for name, treatment in source["routes"].items()}
        return CachedSource(record, source["valid"][:], source["field_features"][:], routes,
                            source["schedule_member"][:], source["schedule_geometry"][:])


def _permissions(record, inherited, panels):
    source_id = record["capture_id"]
    if record["role"] == "learning":
        source = inherited[source_id]
        axes = np.asarray(source["locked_axes"], bool)
        survival = np.asarray(source["locked_survival"], bool)
    else:
        source = panels["families"][record["family_id"]]
        axes = np.asarray(source["immutable_axes"], bool)
        survival = np.asarray(source["survival_lock"], bool)
        if record["role"] == "fit_socket" and source_id != source["source_id"]:
            # Alternate six-occupied starts keep physical socket identities.
            # A newly occupied site inherits no prior incumbent lock.
            before = np.asarray(source["members"], dtype=np.float64)[:, :2]
            after = np.asarray(record["members"], dtype=np.float64)[:, :2]
            sockets = np.asarray(source["socket_sites"], dtype=np.float64)
            match = (after[:, None] == sockets).all(-1)
            if not match.any(axis=-1).all() or np.unique(match.argmax(axis=-1)).size != len(after):
                raise ValueError(f"Alternate socket source {source_id} contains unbound locations.")
            if record["reynolds"] != source["reynolds"]:
                raise ValueError(f"Alternate socket source {source_id} has different physical controls.")
            correspondence = (after[:, None] == before).all(-1)
            return (correspondence.astype(np.int8) @ np.column_stack((survival, axes))).astype(bool)
    if (source["member_ids"] != record["member_ids"] or source["members"] != record["members"]
            or source["reynolds"] != record["reynolds"]):
        raise ValueError(f"Permissions refer to a different ordered source than {source_id}.")
    return np.column_stack((survival, axes))


def _learn_length(capture, fitting):
    address_xy = capture[fitting[0]].environment_positions
    positions = np.concatenate([np.asarray(capture.rows[key]["members"])[:, :2] for key in fitting])
    nearest = cdist(positions, address_xy).min(axis=1)
    return float(np.median(nearest[nearest > 0]))


def _compile(source, observation, locks, normalization, length, treatments):
    field = observation.field
    valid = np.asarray([(field.valid & TARGET_MASK)[operation.required].all() for operation in OPERATIONS.values()])
    if not valid.any():
        raise ValueError(f"The source {source['capture_id']} has no supported physical operation.")
    weights = np.stack([operation.signed_weights() for operation in OPERATIONS.values()])
    weights[~valid] = 0.0
    features = {index: field_features(field.fields, field.valid, operation, normalization)
                for index, operation in enumerate(OPERATIONS.values()) if valid[index]}
    feature_width = len(next(iter(features.values())))
    fields = np.zeros((len(OPERATIONS), feature_width), dtype=np.float32)
    for index, values in features.items():
        fields[index] = values
    routes = {treatment: prepare_routes(
        observation, weights, treatment=treatment, locks=locks, key=source["capture_id"],
        geometry_length=length, schedule=treatment == ROUTED,
    ) for treatment in treatments}
    routed = routes[ROUTED]
    return CachedSource(source, valid, fields, routes, routed.schedule_member, routed.schedule_geometry)


def compile_cache(capture, output, *, earlier_plan, inherited_sources, construction_panels, allow_ids=None):
    """Compile signed route summaries outside the epoch and draw loops."""
    started = perf_counter()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.h5")
    keys = [key for key in capture.locations if allow_ids is None or key in allow_ids]
    fitting = [key for key in keys if capture.rows[key]["role"] in ("learning", "fit_continuous", "fit_socket")]
    if not fitting:
        raise ValueError("Fitting source geometry is required to set the common address length.")
    length = _learn_length(capture, fitting)
    normalization = earlier_plan["normalization"]["physical"]
    fitting_roles = {capture.rows[key]["role"] for key in fitting}
    interventions = set(construction_panels["panels"]["familiar_probe"]["selected"])
    interventions |= set(construction_panels["panels"]["fresh_continuous"]["selected"])
    norm_rows = []
    settings = dict(operations=OPERATION_NAMES, sides=["positive", "negative"], spatial_bins=[4, 4],
                    environment_features=["x_over_12", "y_over_6", "x_squared", "x_times_y", "y_squared",
                                          "square_root_relative_area", "nearest_incumbent_distance",
                                          "nearest_wall_distance"],
                    geometry_length=length, teacher=capture.teacher, normalization=normalization)
    inherited = {}
    for source in inherited_sources:
        identity = source["capture_id"]
        previous = inherited.setdefault(identity, source)
        if any(previous[key] != source[key] for key in ("members", "member_ids", "reynolds", "locked_axes", "locked_survival")):
            raise ValueError(f"Shared capture {identity} has conflicting geometry or lock flags between power laws.")
    with h5py.File(temp, "w") as file:
        root = file.create_group("sources")
        file.create_dataset("source_ids", data=np.asarray(keys, dtype=h5py.string_dtype()))
        for index, capture_id in enumerate(keys):
            current = capture.rows[capture_id]
            locks = _permissions(current, inherited, construction_panels)
            current = dict(current, locked_survival=locks[:, 0].tolist(), locked_axes=locks[:, 1:].tolist())
            extra = INFERENCE_ROUTES if current["family_id"] in interventions else ()
            cached = _compile(current, capture[capture_id], locks, normalization, length, (*TRAINING_ROUTES, *extra))
            group = root.create_group(str(index))
            group.attrs["record"] = json.dumps(cached.record, separators=(",", ":"))
            group["valid"] = cached.operation_valid
            group["field_features"] = cached.field_features
            group["schedule_member"] = cached.schedule_member
            group["schedule_geometry"] = cached.schedule_geometry
            group["group_support"] = cached.routes[ROUTED].group_support
            features = group.create_group("routes")
            for treatment, route in cached.routes.items():
                dst = features.create_group(treatment)
                dst["member"] = route.member
                dst["environment_mass"] = route.environment_mass
                dst["environment_features"] = route.environment_features
                dst.attrs["intervention"] = json.dumps(route.intervention, separators=(",", ":"))
            if current["role"] in fitting_roles:
                norm = np.linalg.norm(cached.schedule_member[cached.operation_valid], axis=-1).ravel()
                norm_rows.append(norm[norm > 0])
            if (index + 1) % 500 == 0 or index + 1 == len(keys):
                print(f"Compiled {index + 1}/{len(keys)} source-operation routes", flush=True)
        positive_norms = np.concatenate(norm_rows)
        m0 = max(1e-8, float(np.percentile(positive_norms, 5))) if positive_norms.size else 1e-8
        settings.update(operation_profile_floor=m0, positive_operation_member_norms=len(positive_norms),
                        seconds=perf_counter() - started, sources=len(keys))
        file.attrs["settings"] = json.dumps(settings, separators=(",", ":"))
    temp.replace(path)
    return dict(settings, bytes=path.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--earlier-plan", required=True, type=Path)
    parser.add_argument("--inherited-sources", required=True, type=Path)
    parser.add_argument("--construction-panels", required=True, type=Path)
    parser.add_argument("--ids", type=Path)
    args = parser.parse_args()
    allowed = None if args.ids is None else set(args.ids.read_text().splitlines())
    info = compile_cache(InventoryCapture(args.capture), args.output,
                         earlier_plan=json.loads(args.earlier_plan.read_text()),
                         inherited_sources=[json.loads(line) for line in args.inherited_sources.open()],
                         construction_panels=json.loads(args.construction_panels.read_text()), allow_ids=allowed)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
