"""Index the shared FIT observations, direct motions and matched continuations for R7 fitting."""

from collections import Counter, defaultdict
from pathlib import Path
import json

import h5py
import numpy as np
import torch

from honf_inverse_core.assembly.multiregion_decisions import estimate_missing_cost
from honf_inverse_core.assembly.multiregion_support import fit_edit_covariance

from .multiregion_dataset import read_json, save_json
from .multiregion_inputs import MAX_MEMBERS, encode_members, encode_request, make_support
from .multiregion_operations import Band, CELLS, NAMES, Request, TARGET_MASK, XY, evaluate, extract
from .multiregion_requests import keyed
from .redesign_bank_arrays import take_npz_rows
from .redesign_metrics import layout_distances
from .transport_geometry import MEMBER_RANGE

TRIALS = 49  # hold and up to 48 direct trials
TEACHER_POOL = 48
GAPS = 8


def _stack(items):
    return {k: torch.from_numpy(np.stack([row[k] for row in items])) for k in items[0]}


def _captured(capture, physical, plan, norm):
    index = read_json(capture / "teacher.json")
    rows = index["state_rows"]
    if index["teacher"] != plan["teacher"]:
        raise ValueError("The frozen teacher identity changed")
    with h5py.File(capture / "teacher.h5", "r") as h:
        if h.attrs["completed"] != index["count"] or not np.array_equal(h["cells"][:], CELLS):
            raise ValueError("Incomplete teacher capture or incorrect native cell order")
        teacher = h["fields"][:]
        valid = h["valid"][:]
    reference = np.zeros_like(teacher)
    ref_valid = np.zeros_like(valid)
    level = np.full((len(teacher), len(NAMES)), np.nan)
    with h5py.File(physical, "r") as h:
        for key, idx in rows.items():
            state = plan["states"][key]
            if state["role"] not in ("internal", "learning") or state["root_id"] in plan["terminal_ids"]:
                raise ValueError("Unexpected assessment input in the training bank")
            case = state.get("physical_id")
            if case is None or state.get("quarantine"):
                continue
            group = h["cases"].get(case)
            if group is None:
                continue
            if group.attrs["reynolds"] != state["reynolds"] or not np.array_equal(group["members"][:], state["members"]):
                raise ValueError("Mismatched physical input")
            field, mask = extract(group)
            level[idx] = evaluate(field, mask)
            reference[idx] = field / norm["field"]
            ref_valid[idx] = mask & TARGET_MASK
    teacher /= np.asarray(norm["field"])
    teacher[~valid] = 0
    reference[~ref_valid] = 0
    return rows, dict(teacher=teacher, valid=valid, reference=reference, ref_valid=ref_valid, level=level)


def _inherit(plan, norm):
    """Original FIT-only public labels, no fabricated band observations."""
    path = Path(plan["round5"]) / "bank"
    roots = {key for key, role in plan["roles"].items() if role == "factual"}
    with (path / "base_attempts.jsonl").open() as stream:
        factual = [row for row in map(json.loads, stream)
                   if row["partition"] == "FIT" and row["base_id"] in roots]
    if len(factual) != 351 or len({r["geometry_group"] for r in factual}) != 205:
        raise ValueError("Factual source membership changed")
    columns = ("fields", "valid", "members", "module_mass", "environment_mass", "organization_available", "shares")
    base = take_npz_rows(path / "current_observations.npz", columns, [r["observation_row"] for r in factual])
    actions = defaultdict(list)
    with (path / "usable_edits.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["base_id"] in roots and row["family"] != "hold":
                actions[row["base_id"]].append(row)
    # One common deterministic set of eight inherited edits per base.
    chosen = []
    for row in factual:
        key = row["base_id"]
        group = sorted(actions[key], key=lambda a: keyed("inherited", a["edit_id"]))[:8]
        for item in group:
            item["offset"] = len(chosen)
            chosen.append(item)
        actions[key] = group
    labels = take_npz_rows(path / "edit_labels.npz", ("fields", "valid", "label_valid", "members"),
                           [a["label_row"] for a in chosen])
    size = len(factual) + len(chosen)
    values = np.zeros((size, len(CELLS), 5), np.float32)
    masks = np.zeros_like(values, bool)
    values[:len(factual), :32] = base["fields"] / norm["field"]
    masks[:len(factual), :32] = base["valid"]
    values[len(factual):, :32] = labels["fields"] / norm["field"]
    masks[len(factual):, :32] = labels["label_valid"] & labels["valid"]
    values[~masks] = 0
    arrays = dict(teacher=values, valid=masks, reference=np.zeros_like(values), ref_valid=np.zeros_like(masks),
                  level=np.full((size, len(NAMES)), np.nan))
    rows, reads, edges = {}, {}, {}
    for i, record in enumerate(factual):
        key = record["base_id"]
        state = plan["states"][key]
        n = len(state["members"])
        if not np.array_equal(base["members"][i, :n], state["members"]):
            raise ValueError("Inherited observation belongs to another layout")
        rows[key] = i
        mass = np.zeros((len(CELLS), 3), np.float32)
        shares = np.zeros((len(CELLS), MAX_MEMBERS), np.float32)
        mass[:32] = np.stack([base[c][i] for c in columns[3:6]], -1)
        shares[:32, :n] = base["shares"][i, :, :n]
        reads[key] = (mass, shares)
        edges[key] = []
        for item in actions[key]:
            child = item["edit_id"]
            rows[child] = len(factual) + item["offset"]
            plan["states"][child] = dict(state, members=labels["members"][item["offset"], :n].tolist())
            plan["actions"][child] = dict(base_id=key, child_id=child, kind="inherited",
                                           family=item["family"], action_id=child)
            edges[key].append(child)
    return rows, arrays, reads, edges


def direct_arms(actions):
    """Select the same number of physical labels. Remainder still contributes HONF labels."""
    local = [i for i, a in enumerate(actions, 1) if a["family"] == "local"]
    local += [i for i, a in enumerate(actions, 1)
              if i not in local and a["position_cap"] <= .06 and a["power_cap"] <= .06]
    others = [i for i in range(1, len(actions) + 1) if i not in local]
    medium = [i for i in others if actions[i - 1]["position_bin"] == 1]
    large = [i for i in others if actions[i - 1]["position_bin"] >= 2]
    resource = [i for i in others if actions[i - 1]["family"] in
                ("power_control", "power_exchange", "joint_position_power")]
    selected = local[:12]
    for group in (medium, large, resource):
        selected += [i for i in group if i not in selected][:4]
    selected += [i for i in others + local if i not in selected]
    count = min(24, len(local))
    return local[:count], selected[:count]


def _node_data(state, key, mass, shares):
    fields = encode_members(state["members"], state["reynolds"], state["free"], key, 0)
    orders = [encode_members(state["members"], state["reynolds"], state["free"], key, seed)["shuffle_index"]
              for seed in range(3)]
    return dict(fields, shuffle_index=np.stack(orders), mass=mass, shares=shares)


def _motions(plan, key, aids, rows, *, direct):
    parent = plan["states"][key]
    root = parent["root_id"]
    n = len(parent["members"])
    source = np.asarray(plan["states"][root]["members"])
    actions = [plan["actions"][a] for a in aids]
    children = [key] + [a["child_id"] for a in actions]
    idx = np.full(TRIALS, rows[key], np.int64)
    idx[:len(children)] = [rows[k] for k in children]
    eligible = np.arange(TRIALS) < len(children)
    family = np.zeros(TRIALS, np.int64)
    motion = np.zeros((TRIALS, MAX_MEMBERS, 3), np.float32)
    accepted = np.asarray([plan["states"][k]["members"] for k in children])
    actual = (accepted - accepted[0]) / MEMBER_RANGE
    motion[:len(children), :n] = actual
    distances = np.zeros(TRIALS)
    distances[:len(children)] = layout_distances(source, accepted)[:, 0]
    # Resource eligibility always uses the FP64 executed powers.
    fixed = np.zeros(TRIALS, bool)
    fixed[:len(children)] = np.abs(accepted[:, :, 2].sum(1) - source[:, 2].sum()) <= 1e-8
    wider = np.zeros(TRIALS, bool)
    wider[:len(children)] = (np.abs(actual[..., :2]).max((1, 2)) > .06 + 1e-10) | (
        np.abs(actual[..., 2]).max(1) > .06 + 1e-10
    )
    kinds = {}
    for i, action in enumerate(actions, 1):
        family[i] = kinds.setdefault(action["family"], len(kinds) + 1)
        if "motion" in action and not np.allclose(action["motion"], actual[i], rtol=0, atol=1e-12):
            raise ValueError("The training action differs from its serialized motion")
    local, mixed = eligible.copy(), eligible.copy()
    if direct and parent["role"] == "learning":
        local_ids, mixed_ids = direct_arms(actions)
        local[:] = mixed[:] = False
        local[local_ids] = True
        mixed[mixed_ids] = True
    rectangle = plan["rectangles"].get(root, {}).get("actions", [])
    valid_rectangle = direct and len(rectangle) == 3 and all(a in aids for a in rectangle)
    rect = np.zeros((1, 3), np.int64)
    if valid_rectangle:
        rect[0] = [aids.index(a) + 1 for a in rectangle]
        i, j, joint = rect[0]
        if not np.allclose(actual[i] + actual[j], actual[joint], rtol=0, atol=1e-10):
            raise ValueError("Missing rectangular closure")
    gaps = [i for i, a in enumerate(actions, 1)
            if a["kind"] in ("gap_relocation", "alternate_source", "two_disk_rearrangement")][:GAPS]
    gap_index = np.zeros(GAPS, np.int64)
    gap_index[:len(gaps)] = gaps
    return dict(child=idx, motion=motion, motion_valid=eligible, family=family, distance=distances.astype(np.float32),
                wider=wider, fixed=fixed, local=local, mixed=mixed, rectangles=rect,
                rectangle_valid=np.array([valid_rectangle]), gap_index=gap_index), distances


def _merit(request, measured, distances, norm):
    hit, margin = request.score(measured, norm["level"], distances)
    ok = np.isfinite(margin)
    cost = np.maximum(0, -margin)
    if request.floor:
        cost = np.maximum(cost, (request.floor - distances) / request.floor)
    return hit, np.where(ok, cost, 0.0), ok


def _continuations(plan, root, aids, rows, arrays):
    matches = []
    source = np.asarray(plan["states"][root]["members"])
    for block in plan["continuations"].get(root, ()):
        if block["first"] not in aids:
            continue
        children = [plan["actions"][a]["child_id"] for a in block["children"]]
        if len(children) != 3 or any(k not in rows for k in children) or len(set(children)) != 3:
            continue
        layouts = np.stack([plan["states"][k]["members"] for k in children])
        distance = layout_distances(source, layouts)[:, 0]
        fixed = np.abs(layouts[..., 2].sum(-1) - source[:, 2].sum()) <= 1e-8
        values = arrays["level"][[rows[k] for k in children]]
        matches.append((aids.index(block["first"]) + 1, values, distance, fixed))
    return matches


def _targets(request, norm, measures, distances, inputs, continuations):
    hit, cost, measured = _merit(request, measures, distances, norm)
    good = measured & inputs["motion_valid"]
    if request.fixed_total:
        good &= inputs["fixed"]
    harmful = np.zeros(TRIALS, bool)
    worse = harmful.copy()
    for b in request.terms:
        if not b.guard:
            continue
        x = measures[:, b.index]
        harmful |= b.test(x[0]) & ~b.test(x)
        deficit = np.maximum(0, -b.margin(x)) / norm["level"][b.index]
        worse |= deficit > deficit[0] + 1e-6

    cont = np.zeros(TRIALS, np.float32)
    cont_valid = np.zeros(TRIALS, bool)
    complete = np.zeros(TRIALS, np.int64)
    for j, values, distance, fixed in continuations:
        _, after, available = _merit(request, values, distance, norm)
        if not good[j] or not available.all() or request.fixed_total and not fixed.all():
            continue
        # Each trial has the cached first state and exactly three recorded continuations.
        cont[j] = min(cost[j], after.min())
        cont_valid[j] = True
        if cont[j] > cost[0] + 1e-6:
            complete[j] = 2
        elif after[0] < cost[j] - 1e-6 and after[0] <= after[1:].min() + 1e-6:
            complete[j] = 1
    near = np.flatnonzero(cont_valid & ~inputs["wider"])
    reference = int(near[0]) if len(near) else -1
    # Match counts before consulting measured outcomes. Keep holds out of signed scale labels.
    matched = np.zeros(TRIALS, bool)
    eligible = good & (np.arange(TRIALS) != 0)
    local, wide = [np.flatnonzero(eligible & (inputs["wider"] == flag)) for flag in (False, True)]
    paired = min(len(local), len(wide))
    matched[local[:paired]] = matched[wide[:paired]] = True
    gap = inputs["gap_index"]
    valid_gap = (gap > 0) & good[gap]
    return dict(
        current_cost=np.float32(cost[0]), current_cost_valid=good[0],
        candidate_cost=cost.astype(np.float32), candidate_cost_valid=good, candidate_hit=hit & good,
        guard_loss=harmful & good, guard_worse=worse & good, scale_menu=matched,
        continuation_cost=cont, continuation_valid=cont_valid, continuation_reference=np.int64(reference),
        completion=complete, completion_valid=cont_valid, gap_cost=cost[gap].astype(np.float32),
        gap_valid=valid_gap, gap_cost_valid=valid_gap,
    )


def _background(plan, key, rows):
    pool = plan["teacher_only"].get(key, [])
    n = len(plan["states"][key]["members"])
    idx = np.zeros(TEACHER_POOL, np.int64)
    motion = np.zeros((TEACHER_POOL, MAX_MEMBERS, 3), np.float32)
    for i, a in enumerate(pool):
        action = plan["actions"][a]
        idx[i] = rows[action["child_id"]]
        motion[i, :n] = action["motion"]
    return dict(extra_count=np.int64(len(pool)), extra_child=idx, extra_motion=motion)


def _panel_actions(plan, root):
    direct = plan["direct"][root]
    if plan["roles"][root] != "internal":
        return direct
    rect = plan["rectangles"][root]["actions"]
    groups = plan["difficulty"][root]
    ordered = [*rect]
    for rule in ("ordinary", "fixed_total"):
        for tag in ("local_menu", "witnesses"):
            group = groups[rule][tag]
            ordered.extend(sorted(group, key=lambda k: keyed("internal_probe", k))[:11])
    seen = set()
    result = []
    for aid in dict.fromkeys(ordered + direct):
        child = plan["actions"][aid]["child_id"]
        if child not in seen:
            result.append(aid)
            seen.add(child)
    return result[:TRIALS - 1]


def _base_groups(plan, root, inherited):
    if root in inherited:
        yield root, inherited[root], "factual", None
        return
    yield root, _panel_actions(plan, root), plan["roles"][root], None
    grouped, previous = defaultdict(list), {}
    for block in plan["continuations"].get(root, ()):
        base = plan["actions"][block["first"]]["child_id"]
        previous[base] = root
        for aid in block["children"]:
            if plan["actions"][aid]["child_id"] is not None:
                grouped[base].append(aid)
    for aid in plan["visited"].get(root, ()):
        edge = plan["actions"][aid]
        base = edge["base_id"]
        previous.setdefault(edge["child_id"], base)
        if base != root:
            grouped[base].append(aid)
    for key, group in grouped.items():
        yield key, group, "visited", previous[key]


def edit_statistics(fields, table, training, norm):
    """Fit the signed-edit control and the measured cost of a disappearing row on FIT only."""
    support = make_support(norm)
    changes, masks, weights = [], [], []
    for rows in torch.tensor(training).split(8):
        targets = table["child"][rows, 1:]
        sources = table["node"][rows, None]
        common = fields["ref_valid"][targets] & fields["ref_valid"][sources]
        delta = support.reduce_error(fields["reference"][targets], fields["reference"][sources], common)
        eligible = table["motion_valid"][rows, 1:] & delta.valid.any((-1, -2))
        changes.append(delta.values[eligible])
        masks.append(delta.valid[eligible])
        weights.append((1 / eligible.sum(-1, keepdim=True).clamp_min(1)).expand_as(eligible)[eligible])
    values, valid, weight = map(torch.cat, (changes, masks, weights))
    if not weight.numel() or not torch.isfinite(values).all():
        raise ValueError("No valid FIT coverage for edit statistics")
    return {
        "occlusion_cost": estimate_missing_cost(values, valid, weights=weight),
        "covariance": fit_edit_covariance(values.flatten(1), valid.flatten(1), weights=weight),
        "coverage": valid.sum(0),
    }


def pack_training(*, combined, capture, public, construction, visited, output):
    """One normalized case bank for all fits, containing only training and internal inputs."""
    combined, capture = Path(combined), Path(capture)
    plan = read_json(combined / "bank_plan.json")
    norm = read_json(public / "normalization.json")
    if list(NAMES) != norm["operations"]:
        raise ValueError("The saved Thermal operation order changed")
    rows, raw = _captured(capture, construction, plan, norm)
    print("Primary observations", len(rows), flush=True)
    extra, extra_arrays = _captured(combined, visited, plan, norm)
    old, fact, old_reads, inherited = _inherit(plan, norm)
    direct_count = len(raw["valid"])
    for k, i in extra.items():
        if k not in rows or (not raw["ref_valid"][rows[k]].any() and extra_arrays["ref_valid"][i].any()):
            rows[k] = i + direct_count
    rows.update({k: i + direct_count + len(extra_arrays["valid"]) for k, i in old.items()})
    arrays = {k: np.concatenate([v, extra_arrays[k], fact[k]]) for k, v in raw.items()}
    del extra_arrays, fact, raw
    requests = defaultdict(list)
    for role in ("learning", "internal"):
        for row in read_json(public / f"{role}.json"):
            request = Request.parse(row)
            if plan["roles"][request.base_id] != role or {b.index for b in request.terms} >= {3, 5, 6}:
                raise ValueError("Training role or task embargo failed")
            requests[request.base_id].append(request)

    inputs, goals, target, request_indices, lookup = [], [], [], defaultdict(list), {}
    records, bases, visits = [], defaultdict(list), defaultdict(list)
    with h5py.File(capture / "teacher.h5") as first, h5py.File(combined / "teacher.h5") as others:
        for root, role in plan["roles"].items():
            if role not in ("learning", "internal", "factual"):
                continue
            state = plan["states"][root]
            if role == "factual":
                # The historical teacher-only records have no independent changes.
                # This common prompt supplies a legacy contrast for teacher ranking only.
                ops = (Band("temperature_q15_q23", -1., 1.),)
                requests[root] = [Request("legacy_" + root, root, state["reynolds"],
                                          tuple(map(tuple, state["members"])), ops)]
            if not requests[root]:
                raise ValueError(f"No eligible training request for {root}")
            for req in requests[root]:
                request_indices[root].append(len(goals))
                goals.append(encode_request(req, norm))
            for key, aids, category, previous in _base_groups(plan, root, inherited):
                s = plan["states"][key]
                idx = rows[key]
                if role == "factual":
                    mass, shares = old_reads[key]
                else:
                    h, offset = (first, idx) if idx < direct_count else (others, idx - direct_count)
                    mass, shares = h["mass"][offset], h["shares"][offset]
                node = _node_data(s, key, mass, shares)
                motion, distance = _motions(plan, key, aids, rows, direct=key == root and role != "factual")
                cont = _continuations(plan, root, aids, rows, arrays) if key == root else []
                measures = arrays["level"][motion["child"]]
                begin = len(target)
                for req in requests[root]:
                    target.append(_targets(req, norm, measures, distance, motion, cont))
                index = len(inputs)
                lookup[key] = index
                if category == "visited":
                    visits[root].append(index)
                else:
                    bases[role].append(index)
                records.append(dict(base=key, root=root, role=category, previous=previous, actions=aids,
                                    requests=[r.request_id for r in requests[root]] if key == root else None))
                inputs.append(dict(**node, **motion, **_background(plan, key, rows),
                                   node=np.int64(idx), request_begin=np.int64(request_indices[root][0]),
                                   request_count=np.int64(len(requests[root])), target_begin=np.int64(begin),
                                   depth=np.int64(s["depth"])))
    for i, record in enumerate(records):
        previous = record["previous"]
        inputs[i]["previous"] = np.int64(lookup[previous] if previous else i)
        inputs[i]["visited"] = np.bool_(previous is not None)
    table = _stack(inputs)
    labels = _stack(target)
    for k in ("teacher", "reference"):
        if not np.isfinite(arrays[k]).all():
            raise ValueError(f"Nonfinite {k} values on available support")
    fields = {k: torch.from_numpy(v) for k, v in arrays.items() if k != "level"}
    monitor = plan["monitor_ids"]
    panel = dict(
        training=bases["learning"], factual=bases["factual"], monitoring=bases["internal"],
        training_diagnostic=[lookup[k] for k in monitor["training_scales"]],
        factual_diagnostic=[lookup[k] for k in monitor["factual"]],
        visited=[visits[records[i]["root"]] for i in bases["learning"]],
    )
    print("Base counts", {k: len(v) for k, v in panel.items()}, flush=True)
    metadata = dict(teacher=plan["teacher"], records=records, panel=panel, normalization=norm,
                    native_observation_count=direct_count, state_count=len(rows), source=str(combined),
                    motions=int(table["motion_valid"].sum()), requests=len(goals),
                    direct_local_counts=dict(Counter(table["local"][panel["training"]].sum(-1).tolist())),
                    direct_mixed_counts=dict(Counter(table["mixed"][panel["training"]].sum(-1).tolist())),
                    continuations=int(labels["continuation_valid"].sum()), visited_policy=plan["visit_policy"])
    output.mkdir(parents=True, exist_ok=True)
    statistics = edit_statistics(fields, table, panel["training"], norm)
    metadata["edit_distribution"] = dict(rank=8, shrinkage=0.1, fit="all direct FIT training movements",
                                         roots=len(panel["training"]), max_records=int(statistics["coverage"].max()))
    torch.save(statistics, output / "edit_statistics.pt")
    torch.save(dict(fields=fields, inputs=table, requests=_stack(goals), labels=labels), output / "tensors.pt")
    save_json(output / "bank.json", metadata)
    save_json(output / "normalization.json", norm)
    print({k: v for k, v in metadata.items() if k not in ("records", "panel", "teacher", "normalization", "visited_policy")})
