"""Plan Round 6 development inputs before obtaining independent reference fields."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from zlib import crc32

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .local_assembly import FIELD_CHANNELS, QUERY_IDS, ThermalLocalCompiler, ThermalLocalRequest
from .local_assembly_assessment import read_records
from .redesign_bank_arrays import take_npz_rows
from .response_bank import OPERATION_SUPPORTS
from .response_bank_probes import required_rows
from .rollout_bank import iter_menus
from .transport_geometry import MEMBER_RANGE, TransportGeometry

SCHEMA = "thermal_redesign_development_plan_v1"
SEED = 2026121706
RADII = (0.015, 0.03, 0.06, 0.10, 0.12)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def draw_key(*parts):
    joined = json.dumps((SEED, *parts), separators=(",", ":")).encode()
    return crc32(joined)


def input_key(reynolds, members, *, unordered=False):
    """Key the physical coordinates, powers and environment by their exact FP64 bytes."""
    array = np.asarray(members, dtype="<f8")
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError("Expected finite Thermal member triples")
    if unordered:
        array = array[np.lexsort(array.T[::-1])]
    return np.asarray((reynolds,), dtype="<f8").tobytes() + array.tobytes()


def position_distance(source, child):
    """Find the assignment in physical units, then compute range-scaled position RMS."""
    source = np.asarray(source, dtype=float)[:, :2]
    child = np.asarray(child, dtype=float)[:, :2]
    left, right = linear_sum_assignment(cdist(source, child, metric="sqeuclidean"))
    return float(np.sqrt(np.mean(((source[left] - child[right]) / MEMBER_RANGE[:2]) ** 2)))


def stratified_sample(roots, count, purpose):
    """Allocate an exact sample size proportionally across input strata."""
    if not 0 <= count <= len(roots):
        raise ValueError("The requested Thermal role size exceeds eligible roots")
    if not roots:
        return ()
    strata = defaultdict(list)
    for root in roots:
        regime = np.searchsorted((70, 130), root["reynolds"], side="left").item()
        strata[root["count"], tuple(map(tuple, root["required_rows"])), regime].append(root["base_id"])
    quotas = {key: divmod(len(members) * count, len(roots)) for key, members in strata.items()}
    remainder = count - sum(quota[0] for quota in quotas.values())
    extra = sorted(strata, key=lambda key: (-quotas[key][1], draw_key(purpose, key)))[:remainder]
    selected = []
    for key, members in strata.items():
        members.sort(key=lambda item: draw_key(purpose, item))
        selected.extend(members[: quotas[key][0] + (key in extra)])
    return tuple(sorted(selected, key=lambda item: draw_key(purpose, item)))


def _witness_components(pairs, joint, support):
    requests = defaultdict(list)
    for pair in pairs:
        requests[pair["near"]].append(pair["base_id"])
        requests[pair["far"]].append(pair["base_id"])
    for task in joint:
        requests[task["request_id"]].append(task["base_id"])
    groups = {pair["base_id"]: pair["base_id"] for pair in pairs}

    def find(root):
        while root != groups[root]:
            root = groups[root]
        return root

    witnesses = {}
    seen = set()
    for row in read_records(support / "fit_private_references.jsonl"):
        request_id = row["request_id"]
        if request_id not in requests:
            continue
        seen.add(request_id)
        for root in requests[request_id]:
            for key in row["geometry_states"]:
                first = witnesses.setdefault(key, root)
                groups[find(root)] = find(first)
    if seen != requests.keys():
        raise ValueError("Some inherited FIT task IDs lack reference-group provenance")
    return {root: find(root) for root in groups}


def load_protocol(round5, round1):
    """Open the inherited FIT membership and public requests only."""
    round5 = Path(round5)
    original = round5 / "bank"
    entries = [row for row in read_records(original / "base_attempts.jsonl") if row["partition"] == "FIT"]
    roots = {row["base_id"]: row for row in entries}
    factual = [row for row in entries if row["population"] == "fit_factual"]
    protected = [row for row in entries if row["population"] == "fit_protected"]
    metadata = read_json(original / "bank.json")
    support = Path(metadata["round4_support"])
    audit = read_json(support / "fit_audit.json")
    if (len(factual), len({row["geometry_group"] for row in factual}), len(protected)) != (351, 205, 410):
        raise ValueError("The inherited 351 factual / 205 owner / 410 protected FIT membership differs")
    if any(row["source_row"] is not None or row["geometry_group"] is not None for row in protected):
        raise ValueError("Protected FIT roots must retain the random-root grouping key")
    if len(roots) != len(entries) or any(row["status"] != "measured" for row in entries):
        raise ValueError("Inherited Thermal FIT roots must be measured and unique")
    factual_monitors = audit["diagnostic_ids"]
    if metadata["fit_diagnostic_ids"] != factual_monitors or not set(factual_monitors) <= {row["base_id"] for row in factual}:
        raise ValueError("The inherited diagnostic sample differs from Round 4")
    fit = {row["request_id"]: row["request"] for row in read_records(support / "fit_public_requests.jsonl")}
    original_requests = {
        row["request_id"]: row["request"]
        for row in read_records(original / "public_requests.jsonl")
        if row["request_id"] in fit
    }
    if fit != original_requests:
        raise ValueError("Inherited FIT requests or exact interval predicates differ from Round 4")
    pairs = metadata["fit_pairs"]
    inherited_pairs = list(read_records(support / "fit_magnitude_pairs.jsonl"))
    if [(row["near"], row["far"]) for row in pairs] != [(row["near"], row["far"]) for row in inherited_pairs]:
        raise ValueError("The inherited FIT pair order differs from Round 4")
    panel = read_json(round5 / "assessment/fit_followup/panel.json")
    if panel["pairs"] != read_json(round5 / "assessment/fit_ids.json")["pairs"]:
        raise ValueError("The terminal FIT panel differs from the protected selection")
    terminal = {p["base_id"] for p in panel["pairs"]}
    schedule = [row for row in panel["schedule"] if row["side"] in ("near", "far", "joint")]
    if len(terminal) != 41 or len(panel["joint"]) != 8 or len(schedule) != 90:
        raise ValueError("Expected the inherited 41 protected FIT roots and eight joint tasks")
    for task in schedule:
        if task["start"] != roots[task["base_id"]]["members"] or task["request"] != fit[task["request_id"]]:
            raise ValueError(f"The terminal input changed for {task['request_id']}")
    normalization = read_json(support / "normalization.json")
    if normalization["physical"] != metadata["physical_normalization"]:
        raise ValueError("The inherited FIT field scales changed")
    compiler = ThermalLocalCompiler(round1, normalization["physical"])
    terminal_terms = {
        term_record(term)
        for row in panel["joint"]
        for term in fit[row["request_id"]]["terms"]
    }
    forbidden_joint_ids = {row["request_id"] for row in panel["joint"]}
    joint_by_context = defaultdict(list)
    for key, request in fit.items():
        if key in forbidden_joint_ids or not key.startswith("joint_"):
            continue
        parsed = compiler.parse(request)
        rows = required_rows(parsed)
        if len(parsed.terms) != 2 or len(rows) != 4 or required_sites(rows) != (15, 23):
            continue
        changed = []
        for term in parsed.terms:
            left, right = (QUERY_IDS.index(site.name) for site in term.supports)
            channel = FIELD_CHANNELS.index(term.channel)
            scale = normalization["demand"]["difference_iqr"][left][right][channel]
            if not np.isfinite(scale) or scale <= 0. or (term.lower is None) == (term.upper is None):
                raise ValueError(f"The inherited joint {key} does not define a positive FIT-scaled one-sided contrast")
            changed.append(replace(term, lower=None if term.lower is None else 0.08 * scale,
                                   upper=None if term.upper is None else -0.08 * scale))
        public = replace(parsed, terms=tuple(changed)).to_record()
        if any(term_record(term) in terminal_terms for term in public["terms"]):
            raise ValueError(f"The changed FIT joint {key} duplicates a reserved individual term")
        joint_by_context[parsed.count, parsed.re].append((required_sites(rows), key, public))
    tasks = {}
    for pair in pairs:
        root = roots[pair["base_id"]]
        if tuple(root["request_ids"]) != (pair["near"], pair["far"]):
            raise ValueError("The inherited FIT task references no longer match their root")
        tasks[root["base_id"]] = {side: fit[pair[side]] for side in ("near", "far")}
        if root["base_id"] in terminal:
            continue
        sites = required_sites(root["required_rows"])
        same_support = [(key, public) for query, key, public in joint_by_context[root["count"], root["reynolds"]]
                        if query == sites]
        if same_support:
            _, public = min(same_support, key=lambda item: draw_key("joint_task", root["base_id"], item[0]))
            tasks[root["base_id"]]["joint"] = public
    origins = _witness_components(pairs, panel["joint"], support)
    if (len(set(origins.values())), len({origins[root] for root in terminal})) != (52, 29):
        raise ValueError("The inherited request-witness connectivity differs from the work plan")
    return roots, tasks, panel, compiler, normalization, metadata, origins, tuple(factual_monitors)


def term_record(term):
    return json.dumps(term, sort_keys=True, separators=(",", ":"))


def required_sites(rows):
    return tuple(sorted({row[0] for row in rows}))


def _nearest_distance(value, term):
    lower = -np.inf if term["lower"] is None else term["lower"]
    upper = np.inf if term["upper"] is None else term["upper"]
    return np.maximum(np.maximum(lower - value, value - upper), 0.)


def historical_directions(round5, roots, tasks):
    """Reuse R5 isolated responses to identify signed directions toward unmet bounds."""
    original = Path(round5) / "bank"
    roots = {key: row for key, row in roots.items() if key in tasks}
    candidates = defaultdict(list)
    for action in read_records(original / "usable_edits.jsonl"):
        if action["base_id"] in roots and action["family"] in ("position", "power"):
            candidates[action["base_id"]].append(action["label_row"])
    bases = tuple(roots.values())
    origins = take_npz_rows(original / "current_observations.npz", ("fields",),
                            [row["observation_row"] for row in bases])["fields"]
    indices = sorted({index for group in candidates.values() for index in group})
    labels = take_npz_rows(original / "edit_labels.npz", ("normalized_motion", "operation_delta", "operation_valid"),
                           indices)
    take = {row: index for index, row in enumerate(indices)}
    directions = {}
    for root, origin in zip(bases, origins, strict=True):
        key = root["base_id"]
        if not candidates[key]:
            continue
        near, far = (tasks[key][side]["terms"][0] for side in ("near", "far"))
        left, right = (QUERY_IDS.index(term["name"]) for term in near["supports"])
        channel = root["required_rows"][0][1]
        operation = OPERATION_SUPPORTS.index((left, right, channel))
        value = float(origin[left, channel]) - float(origin[right, channel])
        index = [take[row] for row in candidates[key]]
        old_motion = labels["normalized_motion"][index, :root["count"]]
        delta = labels["operation_delta"][index, operation]
        progress = np.maximum(*(_nearest_distance(value, term) - _nearest_distance(value + delta, term)
                                for term in (near, far)))
        valid = labels["operation_valid"][index, operation] & ((abs(old_motion) > 1e-12).sum(axis=(1, 2)) == 1)
        order = np.argsort(-np.where(valid, progress, -np.inf), kind="stable")
        choices = []
        keys = set()
        for row in order:
            if not valid[row] or progress[row] <= 0.:
                break
            direction = np.sign(np.where(abs(old_motion[row]) > 1e-12, old_motion[row], 0.))
            packed = direction.tobytes()
            if packed not in keys:
                choices.append(direction)
                keys.add(packed)
            if len(choices) == 4:
                break
        directions[key] = choices
    return directions


class DevelopmentPlanner:
    """Retain exact admitted states, requested displacements, and bounded repair attempts."""

    def __init__(self, compiler, forbidden, *, max_edited, max_physical):
        self.compiler = compiler
        self.forbidden = forbidden
        self.max_edited = max_edited
        self.max_physical = max_physical
        self.states, self.root_states, self.actions, self.cases = {}, {}, {}, {}
        self.mixed, self.successors, self.calibration_paths = defaultdict(list), defaultdict(list), {}
        self.charge = Counter()

    def begin(self, source, role):
        self.source = source
        self.root = source["base_id"]
        self.role = role
        self.members = np.asarray(source["members"], dtype=float)
        self.input_ids = {}
        self.geometry = TransportGeometry(
            ThermalLocalRequest(source["count"], source["reynolds"], ()),
            {key: self.compiler.positions[QUERY_IDS.index(key)] for key in source["required_queries"]},
            member_ids=source["member_ids"],
            free=source["free"],
        )
        _, failures = self.geometry.check(self.members)
        if failures:
            raise ValueError(f"The inherited root {self.root} fails the original geometry guard: {failures}")
        self.root_states[self.root] = self.add_state(self.members, depth=0)
        self.states[self.root_states[self.root]]["source_geometry"] = source["geometry"]
        if role in ("learning", "calibration"):
            self.mark_physical(self.root_states[self.root])

    def add_state(self, members, *, depth):
        fingerprint = input_key(self.source["reynolds"], members)
        key = self.input_ids.get(fingerprint)
        if key is None:
            key = self.root if depth == 0 else f"{self.root}:state:{len(self.states):05d}"
        if key not in self.states:
            self.states[key] = {
                "state_id": key,
                "root_id": self.root,
                "owner_id": self.source["geometry_group"] or self.root,
                "role": self.role,
                "population": self.source["population"],
                "depth": depth,
                "reynolds": self.source["reynolds"],
                "members": members.tolist(),
                "member_ids": self.source["member_ids"],
                "free": self.source["free"],
                "required_queries": self.source["required_queries"],
                "physical_id": None,
                "source_row": self.source["source_row"],
                "source_seed": self.source["seed"],
            }
        self.input_ids[fingerprint] = key
        return key

    def mark_physical(self, state_id):
        state = self.states[state_id]
        if self.role not in ("learning", "calibration"):
            raise ValueError("Physical development labels require a development role")
        if input_key(state["reynolds"], state["members"], unordered=True) in self.forbidden:
            self.charge["physical_audit_excluded"] += 1
            return
        key = input_key(state["reynolds"], state["members"])
        if key not in self.cases:
            if len(self.cases) == self.max_physical:
                raise ValueError("The planned independent simulation allocation is exhausted")
            self.cases[key] = {
                "id": f"development_{len(self.cases):05d}",
                "members": state["members"],
                "re": state["reynolds"],
                "role": self.role,
                "root_id": self.root,
            }
        elif self.cases[key]["role"] != self.role:
            raise ValueError("One independent input was admitted in multiple physical roles")
        state["physical_id"] = self.cases[key]["id"]

    def _proposal(self, base_id, family, kind, comparison, candidates, *, exact=False):
        state = self.states[base_id]
        base = np.asarray(state["members"], dtype=float)
        key = f"{self.root}:new:{len(self.actions):05d}"
        attempts = []
        action = {
            "action_id": key,
            "base_id": base_id,
            "child_id": None,
            "family": family,
            "kind": kind,
            "comparison": comparison,
            "provenance": "new",
            "attempts": attempts,
        }
        self.actions[key] = action
        for command in candidates:
            proposed = base + command * MEMBER_RANGE
            if exact and self.geometry.check(proposed)[1]:
                attempts.append({"reason": "infeasible_exact_action", "proposed_motion": command.tolist()})
                continue
            result = self.geometry.move(base, proposed, step_fraction=float(abs(command).max()))
            detail = {"proposed_motion": command.tolist(), "realization": result.to_record()}
            attempts.append(detail)
            if result.members is None or result.zero or (exact and not np.array_equal(result.members, proposed)):
                detail["reason"] = result.failure or ("hold_after_repair" if result.zero else "inexact_action")
                continue
            child = result.members
            digest = input_key(state["reynolds"], child)
            if input_key(state["reynolds"], child, unordered=True) in self.forbidden:
                detail["reason"] = "excluded_evaluation_input"
                continue
            if digest in self.input_ids:
                detail["reason"] = "duplicate_input"
                continue
            if self.charge["edited"] == self.max_edited:
                raise ValueError("The planned new teacher edit allocation is exhausted")
            destination = self.add_state(child, depth=state["depth"] + 1)
            executed = (child - base) / MEMBER_RANGE
            action.update(
                child_id=destination,
                motion=executed.tolist(),
                proposed_motion=command.tolist(),
                distance=position_distance(self.members, child),
                step_max=float(np.abs(executed).max()),
                step_rms=float(np.sqrt(np.mean(executed ** 2))),
                selection_probability=None,
            )
            self.charge["edited"] += 1
            return key
        self.charge["failed_action"] += 1
        return None

    def hold(self, state_id):
        members = self.states[state_id]["members"]
        key = f"{state_id}:hold"
        if key not in self.actions:
            self.actions[key] = {
                "action_id": key, "base_id": state_id, "child_id": state_id, "family": "hold",
                "kind": "hold", "comparison": "both", "provenance": "new", "attempts": [],
                "motion": np.zeros_like(members).tolist(), "proposed_motion": np.zeros_like(members).tolist(),
                "distance": position_distance(self.members, members), "step_max": 0., "step_rms": 0.,
                "selection_probability": None,
            }
        return key

    def axial(self, base_id, comparison, *, count, variant):
        rng = np.random.default_rng(draw_key("single_coordinate", self.root, variant))
        member_order = rng.permutation(len(self.members))
        first_axis = draw_key("rotating_axis", self.root, variant) % 3
        accepted = []
        for slot in range(count):
            axis = (first_axis + slot // 4) % 3
            sign = (-1., 1.)[slot % 2]
            radius = RADII[(draw_key("rotating_radius", self.root, variant) + slot // 2) % len(RADII)]
            eligible = [row for row in member_order if self.geometry.free[row, axis]]
            if not eligible:
                continue
            commands = []
            for trial in range(min(4, len(eligible) * 2)):
                row = eligible[(slot // 2 + trial) % len(eligible)]
                motion = np.zeros_like(self.members)
                motion[row, axis] = sign * radius * (1.0 if trial < len(eligible) else 0.5)
                commands.append(motion)
            action = self._proposal(
                base_id, "power" if axis == 2 else "position", "isolated", comparison,
                commands, exact=True,
            )
            accepted.append(action)
        return accepted

    def rectangles(self, base_id):
        rng = np.random.default_rng(draw_key("additive_rectangles", self.root))
        pairs = list(combinations(range(len(self.members)), 2))
        pairs.sort(key=lambda pair: np.linalg.norm(self.members[pair[0], :2] - self.members[pair[1], :2]))
        base = np.asarray(self.states[base_id]["members"])
        rectangles = []
        for number, order in enumerate((pairs, pairs[::-1])):
            tried = []
            for trial in range(4):
                first, second = order[trial % len(order)]
                axis = (rng.integers(2) + number) % 2
                radius = RADII[(draw_key("rectangle_radius", self.root, number) + trial) % len(RADII)]
                left, right = np.zeros_like(base), np.zeros_like(base)
                left[first, axis] = rng.choice((-1., 1.)) * radius
                right[second, axis] = rng.choice((-1., 1.)) * radius
                commands = (left, right, left + right)
                corners = [base + command * MEMBER_RANGE for command in commands]
                attempted = [command.tolist() for command in commands]
                if not (self.geometry.free[first, axis] and self.geometry.free[second, axis]):
                    tried.append({"reason": "fixed_axis", "corners": attempted})
                    continue
                if any(self.geometry.check(corner)[1] for corner in corners):
                    tried.append({"reason": "infeasible_corner", "corners": attempted})
                    continue
                offsets = self.geometry.current_planes(base, clearance_buffer=0.)
                if any(np.any(offsets.slack + np.einsum("ijk,jk->i", offsets.matrix, corner - base) < -1e-11)
                       for corner in corners):
                    tried.append({"reason": "infeasible_segment", "corners": attempted})
                    continue
                reason = next(("duplicate_input" for corner in corners if input_key(self.source["reynolds"], corner)
                               in self.input_ids), None)
                if reason is None and any(input_key(self.source["reynolds"], corner, unordered=True)
                                          in self.forbidden for corner in corners):
                    reason = "excluded_evaluation_input"
                if reason is not None:
                    tried.append({"reason": reason, "corners": attempted})
                    continue
                indices = tuple(self._proposal(base_id, "position" if i < 2 else "paired", "rectangle", "both",
                                               (command,), exact=True) for i, command in enumerate(commands))
                if any(key is None for key in indices):
                    tried.append({"reason": "failed_realization", "corners": attempted})
                    break
                np.testing.assert_allclose(np.asarray(self.actions[indices[0]]["motion"])
                                           + self.actions[indices[1]]["motion"], self.actions[indices[2]]["motion"],
                                           atol=1e-12, rtol=0.)
                rectangles.append(indices)
                self.mixed[base_id].append(indices)
                if self.role in ("learning", "calibration"):
                    for key in indices:
                        self.mark_physical(self.actions[key]["child_id"])
                break
            else:
                self.charge["failed_rectangle"] += 1
            if tried:
                self.states[base_id].setdefault("rectangle_attempts", []).append(tried)
        return rectangles

    def collective(self, base_id, comparison, *, mode, variant):
        rng = np.random.default_rng(draw_key("collective", self.root, variant, mode))
        base = np.asarray(self.states[base_id]["members"])
        commands = []
        for trial in range(4):
            member, other = rng.choice(len(base), size=2, replace=False)
            move = np.zeros_like(base)
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
            if mode == "exchange":
                if not self.geometry.free[[member, other], 2].all():
                    continue
                move[[member, other], 2] = (0.08, -0.08)
            elif mode == "translation":
                move[:, :2] = direction * (0.025 + 0.015 * (trial % 2))
            elif mode == "cluster":
                group = np.linalg.norm(base[member, :2] - base[:, :2], axis=-1) <= 3.
                move[group, :2] = direction * (0.12 - 0.02 * trial)
            elif mode == "rearrangement":
                move[member, :2] = direction * 0.16
                move[other, :2] = -direction * 0.16
            elif mode == "diversity":
                # Remove collective translation from the proposed direction before the legal projection.
                move[:, :2] = rng.normal(size=(len(base), 2))
                move[:, :2] -= move[:, :2].mean(0)
                move[:, :2] *= (0.12 - 0.02 * trial) / abs(move[:, :2]).max()
            elif mode == "mixed":
                move[member, :2] = direction * 0.055
                move[other, 2] = rng.choice((-0.05, 0.05))
            else:
                raise ValueError(f"Unknown Thermal action family {mode}")
            commands.append(move)
        family = "large" if mode in ("cluster", "rearrangement", "diversity") else mode
        return self._proposal(base_id, family, mode, comparison, commands, exact=mode == "exchange")

    def matched_visits(self, root, visited, *, slots):
        """Match family and commanded scale between fresh root probes and visited probes."""
        self.hold(visited)
        for slot, mode in enumerate(("exchange", "mixed", "cluster", "translation", "axial", "axial")[:slots]):
            tag = f"matched_{slot}"
            if mode == "axial":
                first = self.axial(root, "root", count=1, variant=tag)[0]
                second = self.axial(visited, "visited", count=1, variant=tag)[0]
            else:
                first = self.collective(root, "root", mode=mode, variant=tag)
                second = self.collective(visited, "visited", mode=mode, variant=tag)
            if first is None or second is None:
                for key in (first, second):
                    if key is not None:
                        self.actions[key]["comparison"] = "unmatched"
                self.charge["unmatched_slots"] += 1

    def add_successors(self, first, *, shortlist):
        end = self.actions[first]["child_id"]
        outcomes = []
        for choice, mode in enumerate(("mixed", "diversity")):
            child_action = self.collective(end, "successor" if shortlist else "physical_path", mode=mode,
                                          variant=("successor", first, choice))
            if child_action is not None:
                outcomes.append(child_action)
                if shortlist:
                    self.successors[first].append(child_action)
                self.mark_physical(self.actions[child_action]["child_id"])
        return tuple(outcomes)

    def amplitude(self, root, directions):
        """Keep the same signed axis at a small and a larger eligible radius."""
        for direction in directions:
            low = self.members + direction * 0.06 * MEMBER_RANGE
            high = self.members + direction * 0.12 * MEMBER_RANGE
            if any(self.geometry.check(corner)[1] or input_key(self.source["reynolds"], corner) in self.input_ids
                   for corner in (low, high)):
                continue
            axis = np.nonzero(direction)[1][0]
            family = "power" if axis == 2 else "position"
            actions = [self._proposal(root, family, "amplitude", "both", (direction * radius,), exact=True)
                       for radius in (0.06, 0.12)]
            if all(actions):
                return actions
        self.charge["missing_directed_amplitude"] += 1
        return ()

    def root_menu(self, *, successors, directions):
        starting_edit_count = self.charge["edited"]
        root = self.root_states[self.root]
        hold = self.hold(root)
        self.rectangles(root)
        if self.role != "calibration":
            self.axial(root, "both", count=6, variant="root")
        amplitude = self.amplitude(root, directions)
        quantities = {"exchange": 2, "translation": 2, "mixed": 2, "diversity": 2, "cluster": 1, "rearrangement": 1}
        moves = [
            (mode, key)
            for mode, quantity in quantities.items()
            for index in range(quantity)
            if (key := self.collective(root, "both", mode=mode, variant=index)) is not None
        ]
        larger = [key for mode, key in moves if mode in ("diversity", "cluster", "rearrangement")]
        exchange = next((key for mode, key in moves if mode == "exchange"), None)
        choices = [key for mode, key in moves if mode in ("mixed", "translation")]
        for choice in (exchange, *larger[:2], *(amplitude if successors else ())):
            if choice and self.role in ("learning", "calibration"):
                self.mark_physical(self.actions[choice]["child_id"])
        if not choices:
            self.charge["missing_visit"] += 1
            return
        visited_key = min(choices, key=lambda key: draw_key("visit_selection", self.root, self.actions[key]["child_id"]))
        visited = self.actions[visited_key]["child_id"]
        self.states[visited]["visited_from"] = visited_key
        if self.role in ("learning", "calibration"):
            self.mark_physical(visited)
            next_edits = self.add_successors(visited_key, shortlist=successors)
            if self.role == "calibration":
                path = (root, visited)
                if next_edits:
                    path += (self.actions[next_edits[0]]["child_id"],)
                self.calibration_paths[self.root] = path
        if self.role != "calibration":
            self.matched_visits(root, visited, slots=4 if successors else 6)
        if successors:
            structural = next(iter(larger), visited_key)
            local = amplitude[-1] if amplitude else hold
            for first in dict.fromkeys((hold, local, structural, visited_key)):
                if first != visited_key:
                    self.mark_physical(self.actions[first]["child_id"])
                    self.add_successors(first, shortlist=True)
        if self.charge["edited"] - starting_edit_count > 40:
            raise ValueError(f"{self.root} exceeds the per-root allocation of 40 new edited layouts")


def build_plan(round5, round1, audit_inputs, *, max_edited=16_400, max_physical=8_000, technical_roots=None):
    roots, tasks, panel, compiler, normalization, inherited, origins, monitors = load_protocol(round5, round1)
    terminal = {row["base_id"] for row in panel["pairs"]}
    eligible = [row for root, row in roots.items() if row["population"] == "fit_protected" and root not in terminal]
    calibration = set(stratified_sample(eligible, 74, "physical_calibration"))
    learning = [row for row in eligible if row["base_id"] not in calibration]
    if len(learning) != 295:
        raise ValueError("The physical development split changed")
    internal = stratified_sample(learning, 30, "physical_internal_selection")
    successor_roots = set(sorted((row["base_id"] for row in learning), key=lambda key: draw_key("horizon", key))[:100])
    monitors = {
        "factual": monitors,
        "protected": stratified_sample(learning, 37, "teacher_monitor"),
        "physical_learning": internal,
        "calibration": stratified_sample([row for row in eligible if row["base_id"] in calibration], 7, "cal_monitor"),
        "internal": internal,
    }
    excluded = {input_key(row["re"], row["members"], unordered=True) for row in read_json(audit_inputs)}
    audit_count = len(excluded)
    rollout = Path(round5) / "additional_training/bank"
    for menu in iter_menus(rollout):
        for row in menu["candidates"]:
            if row["validation"] and row["members"] is not None:
                excluded.add(input_key(menu["re"], row["members"], unordered=True))
    for root in terminal:
        source = roots[root]
        # This terminal diagnostic uses every member and both signs, at the original fixed radius.
        candidates = np.asarray(source["members"], dtype=float)
        request = compiler.parse(tasks[root]["near"])
        guard = TransportGeometry.from_request(compiler, request, member_ids=source["member_ids"], free=source["free"])
        for member in range(source["count"]):
            for sign in (-1, 1):
                proposal = candidates.copy()
                proposal[member, 0] += sign * 0.03 * MEMBER_RANGE[0]
                excluded.add(input_key(source["reynolds"], proposal, unordered=True))
                accepted = guard.move(candidates, proposal, step_fraction=0.03).members
                if accepted is not None:
                    excluded.add(input_key(source["reynolds"], accepted, unordered=True))
    roles = {root: ("factual" if row["population"] == "fit_factual" else
                    "teacher_only" if root in terminal else "calibration" if root in calibration else "learning")
             for root, row in roots.items()}
    planner = DevelopmentPlanner(compiler, excluded, max_edited=max_edited, max_physical=max_physical)
    if technical_roots is not None:
        if technical_roots < 1:
            raise ValueError("Technical bank needs at least one eligible root per role")
        chosen = set()
        for role in ("factual", "teacher_only", "learning", "calibration"):
            priority = {
                "factual": set(monitors["factual"]), "teacher_only": terminal,
                "learning": successor_roots, "calibration": set(monitors["calibration"]),
            }
            order = sorted((root for root, value in roles.items() if value == role), key=lambda root: (
                root not in priority[role], "joint" not in tasks.get(root, ()), draw_key("technical", root)))
            chosen.update(order[:technical_roots])
    else:
        chosen = set(roots)
    directions = historical_directions(round5, {key: row for key, row in roots.items() if key in chosen}, tasks)
    for root, source in roots.items():
        if root not in chosen:
            continue
        planner.begin(source, roles[root])
        if roles[root] != "factual":
            planner.root_menu(successors=root in successor_roots, directions=directions.get(root, ()))
    return {
        "schema": SCHEMA,
        "seed": SEED,
        "round5": str(Path(round5).resolve()),
        "round1": str(Path(round1).resolve()),
        "teacher": inherited["teacher"],
        "normalization": normalization,
        "query_ids": compiler.query_ids,
        "positions": compiler.positions.tolist(),
        "cell_indices": compiler.cell_indices.tolist(),
        "terminal_ids": sorted(terminal),
        "roles": roles,
        "technical_roots_per_role": technical_roots,
        "monitor_ids": {name: [key for key in keys if key in chosen] for name, keys in monitors.items()},
        "witness_component": origins,
        "successor_roots": sorted(successor_roots & chosen),
        "tasks_by_root": {key: value for key, value in tasks.items() if key in chosen},
        "states": planner.states,
        "root_states": planner.root_states,
        "actions": planner.actions,
        "mixed": planner.mixed,
        "successors": planner.successors,
        "calibration_paths": planner.calibration_paths,
        "work": {
            **planner.charge,
            "inherited_roles": dict(Counter(roles.values())),
            "candidate_geometry_attempts": sum(len(row["attempts"]) for row in planner.actions.values()),
            "excluded_audit_inputs": audit_count,
            "excluded_audit_and_evaluation_inputs": len(excluded),
            "physical_inputs": len(planner.cases),
        },
        "cases": list(planner.cases.values()),
    }
