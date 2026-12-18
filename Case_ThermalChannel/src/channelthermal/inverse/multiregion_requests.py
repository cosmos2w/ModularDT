"""Construct FIT requests privately from role-specific, independently measured menus."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from zlib import crc32

import numpy as np

from .multiregion_operations import Band, NAMES, Request, XY, REQUIRED
from .redesign_metrics import layout_distances

TASK_SEED = 2026121707
ROLES = ("learning", "internal", "calibration", "terminal")
DIFFICULTIES = ("initial", "local", "difficult")
FAMILIES = ("anchor", "region", "transport", "held")
SCALE_FLOOR = 1e-6
REPEATABILITY = 1e-6


def keyed(*parts):
    return crc32(repr((TASK_SEED, *parts)).encode())


@lru_cache(maxsize=16384)
def _grid_owners(op, block):
    return tuple(np.random.default_rng(keyed("grid", op, block)).permutation(4))


def grid_center(value, spacing, op, role):
    """Nearest center in this role's quarter of the common operation grid."""
    start = int(np.floor(value / spacing)) // 4
    candidates = [
        4 * block + _grid_owners(op, block).index(ROLES.index(role))
        for block in range(start - 1, start + 2)
    ]
    return min(candidates, key=lambda k: abs(k * spacing - value)) * spacing


def subtypes(plan, roots):
    # Keep nearby count and Reynolds strata interleaved in every difficulty.
    ordered = sorted(roots, key=lambda k: (
        len(plan["states"][k]["members"]), plan["states"][k]["reynolds"], keyed("order", k)
    ))
    return {
        root: dict(anchor=(0,), region=((1, 2, 3)[i % 3],), transport=((5, 6)[i % 2],), held=(6, 5, 3),
                   trained_joint=((0, 3), (5, 4))[i % 2])
        for i, root in enumerate(ordered)
    }


def normalization(plan, levels):
    roots = [k for k, role in plan["roles"].items() if role == "learning"]
    population = np.array([levels[k] for k in roots])
    q25, med, q75 = np.nanpercentile(population, [25, 50, 75], axis=0)
    result = dict(field=plan["normalization"]["physical"]["field_std"],
                  level=np.maximum(q75 - q25, SCALE_FLOOR).tolist(), median=med.tolist(),
                  operations=NAMES, floor=SCALE_FLOOR, training_levels=len(roots),
                  eligible_level_counts=np.isfinite(population).sum(0).tolist())
    for key, rule in (("change", "ordinary"), ("fixed_change", "fixed_total")):
        maxima = []
        for root in plan["monitor_ids"]["training_scales"]:
            menu = plan["difficulty"][root][rule]["local_menu"]
            ids = [plan["actions"][a]["child_id"] for a in menu]
            delta = np.abs(np.stack([levels[k] for k in ids]) - levels[root])
            maxima.append(np.max(np.where(np.isfinite(delta), delta, -np.inf), axis=0))
        maxima = np.stack(maxima)
        result[key] = np.maximum(np.nanmedian(np.where(np.isfinite(maxima), maxima, np.nan), 0), SCALE_FLOOR).tolist()
        result[key + "_coverage"] = np.isfinite(maxima).sum(0).tolist()
    return result


def _request(state, key, bands, fixed, floor=0.):
    return Request(key, state["root_id"], state["reynolds"], tuple(map(tuple, state["members"])),
                   tuple(bands), fixed, floor, tuple(state["member_ids"]), tuple(map(tuple, state["free"])))


def historical_requests(plan):
    for row in plan["terminal_panel"]["schedule"]:
        bands = []
        for term in row["request"]["terms"]:
            left, right = [s["name"] for s in term["supports"]]
            name = f"{term['channel']}_{left}_{right}"
            bands.append(Band(name, term["lower"], term["upper"], term["lower_closed"], term["upper_closed"]))
        yield row["side"], _request(plan["states"][row["base_id"]], row["request_id"], bands, False)


def _guards(ops, current, change, level, role):
    guards = []
    for op in ops:
        center = grid_center(current[op], .1 * change[op], op, role)
        if op == 4:
            lo, hi = center - .5 * change[op], None
        else:
            radius = max(.5 * change[op], .1 * level[op])
            lo, hi = center - radius, center + radius
        guards.append(Band(NAMES[op], lo, hi, guard=True))
    return guards


def _intervals(values, op, change, role):
    spacing = .1 * change[op]
    indices = np.unique(np.rint(values[np.isfinite(values)] / spacing).astype(np.int64))
    grid = np.unique((indices[:, None] + np.arange(-5, 6)).ravel())
    owned = [k for k in grid if _grid_owners(op, int(k // 4))[k % 4] == ROLES.index(role)]
    centers = np.repeat(np.asarray(owned, dtype=float) * spacing, 2)
    half = np.tile(np.asarray([.25, .5]) * change[op], len(owned))
    return centers, half


def _eligibility(state, children, ops, fixed):
    members = np.asarray([s["members"] for s in children])
    # Both native bands are fluid by construction. Check the non-band public points.
    required = REQUIRED[list(ops), :32].any((0, 2))
    good = np.ones(len(members), bool)
    if required.any():
        offset = members[:, :, None, :2] - XY[:32][required]
        good &= (np.hypot(offset[..., 0], offset[..., 1]) >= .45001).all((1, 2))
    if fixed:
        total = np.sum(np.asarray(state["members"])[:, 2])
        good &= np.abs(members[:, :, 2].sum(1) - total) <= 1e-8
    return good


def menu_tasks(plan, levels, norm, root, family, ops, *, fixed, repetition=0, floor=0.):
    """Draw one exact interval per realizable tier. Never pass labels into the service."""
    state = plan["states"][root]
    role = state["role"]
    rule = "fixed_total" if fixed else "ordinary"
    op = ops[0]
    if role == "learning":
        trials = [plan["actions"][aid] for aid in plan["direct"][root]]
        local = [a["action_id"] for a in trials if a["position_bin"] == 0 and a["position_cap"] <= .06]
        wider = [a["action_id"] for a in trials if a["action_id"] not in local]
    else:
        bank = plan["difficulty"][root][rule]
        local, wider = bank["local_menu"], bank["witnesses"]
    keys = [root] + [plan["actions"][aid]["child_id"] for aid in local + wider]
    states = [plan["states"][k] for k in keys]
    x = np.stack([levels[k] for k in keys])
    change = np.array(norm["fixed_change" if fixed else "change"])
    scale = np.array(norm["level"])
    feasible = _eligibility(state, states, ops, fixed)
    measured = np.isfinite(x[:, list(ops)]).all(1)
    if not feasible[0] or not measured[0]:
        return {}
    guards = _guards(ops[1:], x[0], change, scale, role)
    distance = layout_distances(np.asarray(state["members"]), np.array([s["members"] for s in states]))[:, 0]
    eligible = feasible & measured
    if floor > 0:
        eligible &= distance > floor
    interior = eligible.copy()
    for guard in guards:
        i = guard.index
        eligible &= guard.test(x[:, i])
        interior &= guard.margin(x[:, i]) > REPEATABILITY * scale[i]
    centers, half = _intervals(x[eligible, op], op, change, role)
    if not len(centers):
        return {}
    margin = half[:, None] - np.abs(centers[:, None] - x[:, op])
    strict = (margin > REPEATABILITY * scale[op]) & interior
    met = (margin >= 0) & eligible
    stop = 1 + len(local)
    complete = not (feasible[:stop] & ~measured[:stop]).any()
    result = {}
    for tier, (a, b) in zip(DIFFICULTIES, ((0, 1), (1, stop), (stop, len(keys))), strict=True):
        if tier == "difficult" and not complete:
            continue
        valid = strict[:, a:b].any(-1) & ~met[:, :a].any(-1)
        if not valid.any():
            continue
        token = keyed(role, root, family, tier, ops, repetition, fixed, floor)
        rng = np.random.default_rng(token)
        row = int(rng.choice(np.flatnonzero(valid)))
        choices = np.flatnonzero(strict[row, a:b]) + a
        witness = int(rng.choice(choices))
        center, radius = centers[row], half[row]
        bands = [Band(NAMES[op], center - radius, center + radius), *guards]
        key = f"thermal_{token:08x}"
        request = _request(state, key, bands, fixed, floor)
        assert request.verify(states[witness]["members"], x[witness], scale)
        result[tier] = (request, dict(
            family=family, subtype=NAMES[op], difficulty=tier, power_rule=rule, width=float(2 * radius),
            base_id=root, witness=keys[witness], witness_distance=float(distance[witness]),
            witness_clearance=float(margin[row, witness]), initial_hit=bool(met[row, 0]),
            initial_deficit=float(max(0, -margin[row, 0]) / scale[op]),
            initial_signed_gap=float((center - x[0, op]) / scale[op]),
            local_opportunities=int(met[row, 1:stop].sum()), local_actions=int(feasible[1:stop].sum()),
            local_complete=complete, wider_opportunities=int(met[row, stop:].sum()), key=token,
            beyond_ten=[keys[i] for i in np.flatnonzero(strict[row] & (distance > .10))],
        ))
    return result


def learning_requests(plan, levels, norm, root):
    """Six requests for each family, including holds, difficult targets and signed alternatives."""
    state = plan["states"][root]
    schedule = {
        "anchor": [(0,)] * 6,
        "region": [(i,) for i in (1, 2, 3, 1, 2, 3)],
        "transport": [(i,) for i in (5, 6, 5, 6, 5, 6)],
        "trained_joint": [(0, 3), (5, 4)] * 3,
    }
    x = levels[root]
    for family, assignments in schedule.items():
        for i, ops in enumerate(assignments):
            primary = ops[0]
            fixed = (primary == 6 or primary != 5 and i >= 3)
            tier = ("initial", "local", "difficult", "local", "difficult", "difficult")[i]
            floor = .10 if i == 5 and family in ("anchor", "region") else 0.
            choices = menu_tasks(plan, levels, norm, root, family, ops, fixed=fixed, repetition=i, floor=floor)
            token = keyed("training", root, family, i)
            if tier in choices and not (i == 4 and token % 4 == 0):
                yield choices[tier]
                continue
            # Independent signs and magnitudes also yield out-of-menu demands.
            action = norm["fixed_change" if fixed else "change"]
            direction = 1 if token % 2 else -1
            location = x[primary] + direction * (1 + (token % 7) / 2) * action[primary]
            center = grid_center(location, .1 * action[primary], primary, "learning")
            half = (.25, .5)[token % 2] * action[primary]
            guards = _guards(ops[1:], x, action, norm["level"], "learning")
            terms = [Band(NAMES[primary], center - half, center + half), *guards]
            request = _request(state, f"training_{token:08x}", terms, fixed, floor)
            yield request, dict(family=family, subtype=NAMES[primary], difficulty="independent_draw",
                                base_id=root, key=token, witness=None)


def calibration_requests(plan, norm):
    """Use training statistics only. Nothing about the calibration solutions enters the targets."""
    roots = sorted(k for k, role in plan["roles"].items() if role == "calibration")
    for root, assignment in subtypes(plan, roots).items():
        for family in FAMILIES[:3]:
            token = keyed(root, family, "calibration")
            op = assignment[family][0]
            fixed = op == 6
            a = norm["fixed_change" if fixed else "change"][op]
            center = grid_center(norm["median"][op] + (1 if token % 2 else -1) * a, .1 * a, op, "calibration")
            half = (.25, .5)[(token // 2) % 2] * a
            request = _request(plan["states"][root], f"thermal_{token:08x}",
                               [Band(NAMES[op], center - half, center + half)], fixed)
            yield request, dict(family=family, subtype=NAMES[op], difficulty="calibration", base_id=root, key=token,
                                held=root in plan["monitor_ids"]["calibration"])


def audit_roles(panels):
    """Check equivalent physical intervals across roles even when used in a guard."""
    seen, collisions = {}, []
    for role, requests in panels.items():
        for record in requests:
            for term in record.terms:
                # Normalize signed pairs to a common orientation, swapping exact side closure too.
                key = (term.operation, term.lo, term.hi, term.lower_closed, term.upper_closed)
                if seen.setdefault(key, role) != role:
                    collisions.append((seen[key], role, key))
            if role != "terminal" and {b.index for b in record.terms} >= {3, 5, 6}:
                raise ValueError("Held composite entered a nonterminal task bank")
    if collisions:
        raise ValueError(f"Role overlap on {len(collisions)} terms, first {collisions[0]}")
    return dict(distinct_term_intervals=len(seen), cross_role_collisions=len(collisions))


def construct_panels(plan, levels, norm):
    panels, hidden, missing = defaultdict(list), {}, []
    def add(role, request, meta):
        if request.request_id in hidden:
            raise ValueError(f"Duplicate task key {request.request_id}")
        panels[role].append(request)
        hidden[request.request_id] = meta
    for root, role in plan["roles"].items():
        if role == "learning":
            for req, info in learning_requests(plan, levels, norm, root):
                add(role, req, info)
    for req, info in calibration_requests(plan, norm):
        add("calibration", req, info)
    for role in ("internal", "terminal"):
        roots = [k for k, part in plan["roles"].items() if part == role]
        assignments = subtypes(plan, roots)
        for root, types in assignments.items():
            families = FAMILIES if role == "terminal" else (*FAMILIES[:3], "trained_joint")
            primary = []
            for group in families:
                ops = types[group]
                tasks = menu_tasks(plan, levels, norm, root, group, ops, fixed=ops[0] == 6)
                for tier in DIFFICULTIES:
                    if tier not in tasks:
                        missing.append(dict(role=role, base_id=root, family=group, subtype=NAMES[ops[0]], difficulty=tier))
                        continue
                    req, info = tasks[tier]
                    add(role, req, info)
                    if tier == "difficult" and group != families[-1]:
                        primary.append(req)
            if not primary:
                missing.append(dict(role=role, base_id=root, family="fixed_state_control", difficulty="difficult"))
            else:
                chosen = sorted(primary, key=lambda q: keyed("preassigned", q.base_id, q.terms[0].operation))[0]
                record = hidden[chosen.request_id]
                record["preassigned"] = True
                if role == "terminal" and record["beyond_ten"]:
                    extra = replace(chosen, request_id=chosen.request_id + "_strict", floor=.10)
                    add(role, extra, dict(record, family="requested_new", twin=chosen.request_id,
                                          preassigned=False, witness=record["beyond_ten"][0]))
            if role == "terminal":
                for name, ops in (("protected_pair", (8, 9)), ("interior_pair", (10, 13)),
                                  ("regional_split", (7,))):
                    cases = menu_tasks(plan, levels, norm, root, name, ops, fixed=False)
                    if not cases:
                        missing.append(dict(role=role, base_id=root, family=name, difficulty="companion"))
                        continue
                    tier = next(k for k in ("difficult", "local", "initial") if k in cases)
                    add(role, *cases[tier])
    audit = audit_roles(panels)
    for side, req in historical_requests(plan):
        for floor in ((0.,) if side == "joint" else (0., .05, .10)):
            name = req.request_id if not floor else f"{req.request_id}_above_{round(floor * 100)}"
            item = replace(req, request_id=name, floor=floor)
            add("terminal", item, dict(family="requested_historical" if floor else "historical",
                                       subtype=side, difficulty="historical", base_id=req.base_id, twin=req.request_id))
    for role in panels:
        panels[role].sort(key=lambda req: keyed("dispatch", req.request_id))
    summary = {
        "role_counts": {role: len(rows) for role, rows in panels.items()},
        "counts": {role: dict(Counter(
            "/".join(hidden[q.request_id][k] for k in ("family", "subtype", "difficulty")) for q in items
        )) for role, items in panels.items()},
        "missing": missing, "audit": audit,
    }
    return panels, hidden, summary
