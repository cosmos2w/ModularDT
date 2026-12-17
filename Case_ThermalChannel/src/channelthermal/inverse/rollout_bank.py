"""Import and read the immutable Round 5 Thermal FIT rollout bank."""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .assembly_bank import FIELD_CHANNELS
from .local_assembly import FIELD_UNITS, ThermalLocalCompiler
from .local_assembly_assessment import read_records
from .response_assessment import read_bundle
from .response_bank import FIELD_LABEL_MASK
from .transport_geometry import MEMBER_RANGE, TransportGeometry
from .transport_observations import ThermalObservations

SCHEMA = "thermal_fit_rollout_bank_v1"
MENUS = "menus.jsonl.gz"
METHODS = tuple(f"{method}_seed_{seed}" for method in ("Field_Response", "Aligned_Member_Response") for seed in (0, 1))


def iter_menus(path: Path):
    """Yield current-state menus; candidate observations and continuations are supervision."""
    path = Path(path)
    if path.is_dir():
        if _json(path / "bank.json")["schema"] != SCHEMA:
            raise ValueError("Unrecognized Thermal FIT rollout bank schema")
        path = path / MENUS
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scene_key(menu, members):
    return menu["re"], tuple(menu["member_ids"]), np.ascontiguousarray(members, dtype=np.float64).tobytes()


def observation_arrays(record):
    fields = np.asarray(record["fields"], dtype=np.float32)
    valid = np.asarray(record["valid"], dtype=bool)
    if fields.shape != FIELD_LABEL_MASK.shape or valid.shape != fields.shape or np.any(valid & ~np.isfinite(fields)):
        raise ValueError("Thermal rollout observations must retain the original cells, channels and valid mask")
    return SimpleNamespace(fields=fields, valid=valid)


def motion_family(source, child):
    motion = (np.asarray(child) - source) / MEMBER_RANGE
    position, power = np.count_nonzero(abs(motion[:, :2]) > 1e-10), np.count_nonzero(abs(motion[:, 2]) > 1e-10)
    if not position and not power:
        return "hold"
    if position == 1 and not power:
        return "position"
    if not position and power == 1:
        return "power"
    if not position and power == 2 and abs(motion[:, 2].sum()) < 1e-10:
        return "exchange"
    return "mixed"


def candidate(
    menu,
    *,
    kind,
    radius,
    members,
    family=None,
    sign=None,
    proposed=None,
    failure=None,
    validation=False,
    provenance=None,
):
    source = np.asarray(menu["state"]["members"])
    return {
        "kind": kind,
        "family": family or ("mixed" if members is None else motion_family(source, members)),
        "sign": sign,
        "radius": radius,
        "accepted_radius": None
        if members is None
        else float(np.abs((np.asarray(members) - source) / MEMBER_RANGE).max()),
        "members": None if members is None else np.asarray(members).tolist(),
        "proposed_members": None if proposed is None else np.asarray(proposed).tolist(),
        "fields": None,
        "valid": None,
        "status": "geometry_failed" if members is None else "pending",
        "failure": failure,
        "matched": False,
        "validation": validation,
        "native_verified": False,
        "continuation": {},
        "weight": 1.0,
        "provenance": provenance or [],
    }


class FitRolloutArchive:
    """Verify the public FIT requests and collect exact recorded geometry transitions."""

    def __init__(self, round5_root: Path, round1_root: Path):
        self.round5 = Path(round5_root).resolve()
        self.followup = self.round5 / "assessment/fit_followup"
        self.original_bank = self.round5 / "bank"
        panel = _json(self.followup / "panel.json")
        self.pairs, self.joints = panel["pairs"], panel["joint"]
        protected = _json(self.followup.parent / "fit_ids.json")
        if self.pairs != protected["pairs"] or len(self.pairs) != 41 or len(self.joints) != 8:
            raise ValueError("FIT rollout panel must use the saved 41 protected pairs and eight joint requests")
        self.roots = {row["base_id"]: row for row in self.pairs}
        self.joint_ids = {row["base_id"]: row["request_id"] for row in self.joints}
        allowed = {(row["base_id"], row[side], side) for row in self.pairs for side in ("near", "far")} | {
            (row["base_id"], row["request_id"], "joint") for row in self.joints
        }
        self.schedule = [
            row for row in panel["schedule"] if (row["base_id"], row["request_id"], row["side"]) in allowed
        ]
        if len(self.schedule) != 90 or len(allowed) != 90 or len(self.roots) != 41 or len(self.joint_ids) != 8:
            raise ValueError("FIT rollout membership or request uniqueness differs from the saved panel")
        self.inherited = _json(self.original_bank / "bank.json")
        self.teacher = self.inherited["teacher"]
        self.normalization = _json(Path(self.inherited["round4_support"]) / "normalization.json")
        self.compiler = ThermalLocalCompiler(Path(round1_root), self.normalization["physical"])
        self.scoring = ThermalObservations(self.compiler, self.normalization)
        if (
            self.normalization["physical"] != self.inherited["physical_normalization"]
            or tuple(self.inherited["query_ids"]) != self.compiler.query_ids
            or tuple(self.inherited["field_channels"]) != FIELD_CHANNELS
            or tuple(self.inherited["field_units"]) != FIELD_UNITS
        ):
            raise ValueError("Thermal FIT rollout cells, physical units or normalization differ from the response bank")
        receipts = sorted((self.round5 / "technical/fit_followup").glob("worker_*.json"))
        if not receipts or any(_json(path)["teacher"] != self.teacher for path in receipts):
            raise ValueError("The archived paid rollout reads do not identify the inherited frozen teacher")
        self.receipts = [str(path.relative_to(self.round5)) for path in receipts]
        request_ids = {key for _, key, _ in allowed}
        original_requests = {
            row["request_id"]: row["request"]
            for row in read_records(self.original_bank / "public_requests.jsonl")
            if row["request_id"] in request_ids
        }
        self.original_fit_bases = {
            row["base_id"]: row
            for row in read_records(self.original_bank / "base_attempts.jsonl")
            if row["partition"] == "FIT" and row["status"] == "measured"
        }
        self.requests = {}
        self.root_requests = {key: {} for key in self.roots}
        self.geometries = {}
        self.menu_by_root = {key: {} for key in self.roots}
        self.source_by_scene = {}
        self.work = Counter()
        self.trajectories = {}
        for task in self.schedule:
            base_id, key, public = task["base_id"], task["request_id"], task["request"]
            original = self.original_fit_bases[base_id]
            if (
                original["partition"] != "FIT"
                or original["population"] != "fit_protected"
                or original["status"] != "measured"
                or original["members"] != task["start"]
                or original["seed"] != task["source_seed"]
                or original_requests[key] != public
            ):
                raise ValueError(f"{key} differs from its verified FIT root or original interval")
            request = self.compiler.parse(public)
            self.requests[key] = request
            self.root_requests[base_id][key] = public
            geometry = TransportGeometry.from_request(
                self.compiler, request, member_ids=original["member_ids"], free=original["free"]
            )
            first = self.geometries.setdefault(base_id, geometry)
            if geometry.sensor_ids != first.sensor_ids or (request.count, request.re, request.budget) != (
                first.request.count,
                first.request.re,
                first.request.budget,
            ):
                raise ValueError(f"{key} changes the physical support of its saved FIT root")

    @property
    def menus(self):
        return [menu for group in self.menu_by_root.values() for menu in group.values()]

    def measure(self, key, record):
        return self.scoring.measure(self.requests[key], observation_arrays(record)).to_record()

    def observe_archived(self, base_id, key, state, provenance):
        geometry = self.geometries[base_id]
        members = np.asarray(state["members"], dtype=np.float64)
        _, failures = geometry.check(members)
        if failures:
            raise ValueError(f"Archived evaluated state fails exact geometry for {key}: {failures}")
        if state["fields"] is None:
            if state["measurement"] is not None or state["calls"] != 0:
                raise ValueError(f"Archived unavailable state claims a paid measurement for {key}")
            self.work["archive_unavailable_states"] += 1
            return None
        measured = self.measure(key, state)
        if measured != state["measurement"] or state["calls"] != 1 or state["missing"]:
            raise ValueError(
                f"Archived Thermal measurement disagrees with native fields or support for {key}: {provenance}"
            )
        measured_state = dict(state, native_verified=True)
        lookup = (self.requests[key].re, geometry.member_ids, members.tobytes())
        previous = self.source_by_scene.setdefault(lookup, measured_state)
        one, other = observation_arrays(previous), observation_arrays(measured_state)
        if not np.array_equal(one.valid, other.valid) or not np.allclose(
            one.fields[one.valid], other.fields[one.valid], rtol=2e-6, atol=2e-7
        ):
            raise ValueError(f"Repeated archived reads disagree for {key}: {provenance}")
        return measured_state

    def add_menu(self, base_id, state, provenance, depth):
        group = self.menu_by_root[base_id]
        geometry = self.geometries[base_id]
        key = scene_key({"re": geometry.request.re, "member_ids": geometry.member_ids}, state["members"])
        if key not in group:
            pair = self.roots[base_id]
            group[key] = {
                "menu_id": f"{base_id}:state:{len(group):04d}",
                "base_id": base_id,
                "partition": "FIT",
                "depth": depth,
                "pair": [pair["near"], pair["far"]],
                "requests": self.root_requests[base_id],
                "re": geometry.request.re,
                "count": geometry.request.count,
                "member_ids": list(geometry.member_ids),
                "free": geometry.free.tolist(),
                "state": state,
                "state_provenance": [],
                "response_group": None,
                "candidates": [],
            }
        menu = group[key]
        menu["depth"] = min(menu["depth"], depth)
        menu["state_provenance"].append(provenance)
        if "shares" in state and "shares" not in menu["state"]:
            # Retain an aligned capture when available on the identical physical state.
            menu["state"].update(
                {name: state[name] for name in ("shares", "module_mass", "environment_mass", "available")}
            )
        return menu

    def import_trajectories(self):
        for task in self.schedule:
            base_id, key = task["base_id"], task["request_id"]
            for method in METHODS:
                path = self.followup / "live" / method / f"{key}_0.json.gz"
                (row,) = read_bundle(path)
                if (
                    (row["request_id"], row["pair"], row["draw"], row["model"], row["variant"])
                    != (key, base_id, 0, method, "Required_Queries")
                    or row["start"]["members"] != task["start"]
                    or tuple(row["member_ids"]) != self.geometries[base_id].member_ids
                    or row["calls"] != sum(state["calls"] for state in row["states"])
                    or not 1 <= row["calls"] <= 9
                ):
                    raise ValueError(f"Unexpected archive lineage, protected start or read count in {path}")
                states, menus = row["states"], []
                provenance_path = str(path.relative_to(self.round5))
                for index, state in enumerate(states):
                    provenance = {"record": provenance_path, "request_id": key, "method": method, "state": index}
                    measured = self.observe_archived(base_id, key, state, provenance)
                    menus.append(None if measured is None else self.add_menu(base_id, measured, provenance, index))
                self.trajectories[method, key] = menus
                self._import_actions(row, menus, provenance_path)
                self.work.update(archive_trajectories=1, archive_paid_reads=row["calls"])
        self._import_failure_probes()

    def _import_actions(self, row, menus, path):
        request_id, states = row["request_id"], row["states"]
        first_hit = next(
            (i for i, state in enumerate(states) if state["measurement"] and state["measurement"]["success"]), None
        )
        if row["success"] != (first_hit is not None) or (first_hit is not None and first_hit != len(states) - 1):
            raise ValueError(f"The archived rollout does not stop at its first verified pass in {path}")
        complete_miss = (
            row["calls"] == 9
            or bool(row["failure"])
            or (bool(row["actions"]) and row["actions"][-1]["status"] != "move")
        )
        for index, action in enumerate(row["actions"]):
            menu, trace = menus[index], action["audit"]
            if menu is None:
                raise ValueError(f"An archived action has no measured source in {path}")
            provenance = {"record": path, "request_id": request_id, "action": index, "status": action["status"]}
            source = np.asarray(states[index]["members"])
            motion = trace.get("intended_normalized_motion")
            proposed = None if motion is None else source + np.asarray(motion) * MEMBER_RANGE
            child = None
            if action["status"] == "move":
                child = states[index + 1]["members"]
                decoded = trace["geometry"]["accepted_increment"]
                if decoded is None or not np.allclose(np.asarray(child) - source, decoded, rtol=0.0, atol=1e-12):
                    raise ValueError(f"Executed Thermal action differs from its realized geometry in {path}")
            elif action["status"] == "hold":
                child = source
            attempt = candidate(
                menu,
                kind="archived_move" if child is not None else "archived_failed",
                radius=action["radius"],
                members=child,
                proposed=proposed,
                failure=trace.get("failure"),
                provenance=[provenance],
            )
            if child is not None and action["status"] == "move":
                if menus[index + 1] is None:
                    attempt.update(status="observation_missing", reuse_missing=True)
                elif first_hit is not None:
                    remaining = sum(state["calls"] for state in states[index + 2 : first_hit + 1])
                    attempt["continuation"][request_id] = {"hit": True, "remaining": remaining}
                elif complete_miss:
                    attempt["continuation"][request_id] = {"hit": False, "remaining": None}
            elif action["status"] == "hold" and complete_miss:
                attempt["continuation"][request_id] = {"hit": False, "remaining": None}
            menu["candidates"].append(attempt)
            self.work[f"archive_action_{action['status']}"] += 1

    def _import_failure_probes(self):
        for task in self.schedule:
            base_id, key = task["base_id"], task["request_id"]
            path = self.followup / "failure_probes" / f"{key}.json.gz"
            if not path.is_file():
                continue
            (bundle,) = read_bundle(path)
            if bundle["base_id"] != base_id or bundle["request_id"] != key:
                raise ValueError(f"Unexpected diagnostic probe source in {path}")
            menu = self.trajectories["Field_Response_seed_0", key][7]
            source = np.asarray(menu["state"]["members"])
            for row in bundle["rows"]:
                # The fixed half and opposite moves are from a registered trajectory.
                # The separate random alternatives are not imported into training.
                if row["label"] not in ("Half", "Opposite"):
                    continue
                detail = row.get("detail") or {}
                state, move = detail.get("state"), detail.get("move") or {}
                provenance = {"record": str(path.relative_to(self.round5)), "request_id": key, "label": row["label"]}
                observed = None if state is None else self.observe_archived(base_id, key, state, provenance)
                proposed = move.get("proposed_increment")
                attempt = candidate(
                    menu,
                    kind=f"archived_{row['label'].lower()}",
                    radius=bundle["radius"],
                    members=None if state is None else state["members"],
                    proposed=None if proposed is None else source + np.asarray(proposed),
                    failure=move.get("failure"),
                    provenance=[provenance],
                )
                if observed and observed["measurement"]["success"]:
                    attempt["continuation"][key] = {"hit": True, "remaining": 0}
                if state is not None and observed is None:
                    attempt.update(status="observation_missing", reuse_missing=True)
                menu["candidates"].append(attempt)
                self.work[f"archive_fixed_{row['label'].lower()}"] += 1
