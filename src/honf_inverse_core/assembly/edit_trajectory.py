"""Cumulative, fixed-inventory design decisions using frozen forecasts only."""

from time import perf_counter

import numpy as np

from .field_editor import feasible_motion


class ForecastLayouts:
    """Cache readings and applied paths for one installation and one predictor."""

    def __init__(self, observer):
        self.observer = observer
        self.records = []
        self.slots = {}
        self.paths = {}
        self.dispatches = []
        root = np.zeros_like(observer.xy, dtype=float)
        self.slots[observer.physical_id(root)] = 0
        self.records.append(dict(layout=root))
        self.capture(0)

    def _read(self, layouts, paths):
        start = perf_counter()
        result = self.observer.read(layouts, paths=paths)
        event = dict(n=len(layouts), paths=paths, seconds=perf_counter()-start)
        if work := getattr(self.observer, "last_work", None):
            event["work"] = dict(work)
        self.dispatches.append(event)
        if len(result) != len(layouts) or any(not np.isfinite(r["values"]).all() for r in result):
            raise ValueError("Each layout needs one complete finite forecast")
        return result

    def capture(self, index):
        if index not in self.paths:
            record = self.records[index]
            observation, = self._read([record["layout"]], True)
            values = np.asarray(observation["values"], float)
            if "values" in record:
                error = float(np.max(np.abs(values - record["values"])))
                if error >= 3.e-4:
                    raise ValueError("Applied-path capture changed the original forecast")
                record["capture_error"] = error
            else:
                record["values"] = values.copy()
            self.paths[index] = dict(observation, values=record["values"])
        return self.paths[index]

    def forecast(self, layouts):
        keys = [self.observer.physical_id(x) for x in layouts]
        pending = {k: x for k, x in zip(keys, layouts, strict=True) if k not in self.slots}
        if pending:
            results = self._read(list(pending.values()), False)
            for (key, layout), result in zip(pending.items(), results, strict=True):
                self.slots[key] = len(self.records)
                self.records.append(dict(layout=layout.copy(), values=np.asarray(result["values"], float)))
        return [self.slots[k] for k in keys]


def _offer_batch(bank, editor, scene_at, limits, index, offset, slots, capture, *,
                 correction, proposal_limits, feature_route, slope_route, exact_offset=False):
    before = len(bank.dispatches)
    base = bank.records[index]["layout"]
    scene = scene_at(bank.capture(index), base)
    raw, detail = editor.propose(
        scene, limits if proposal_limits is None else proposal_limits, offset=offset,
        count=slots-int(capture), feature_route=feature_route, slope_route=slope_route,
        **({"exact_offset": True} if exact_offset else {}))
    if len(raw) > slots-int(capture):
        raise ValueError("Proposal exceeded its available slots")
    if len(raw) and np.any(raw[:, ~scene.allowed]):
        raise ValueError("Proposed a locked member")

    def legal(delta):
        return not np.any(delta[~scene.allowed]) and bank.observer.legal(base + delta)

    vectors = raw
    if len(raw) and correction != "direct":
        vectors = editor.correction(scene, limits, raw, legal, angle=0 if correction == "length" else 30)
        if vectors.shape != raw.shape or np.any((vectors != 0).any(-1) & ~(raw != 0).any(-1)):
            raise ValueError("Correction added a mover")
    realizations = [feasible_motion(vector, legal) for vector in vectors]
    moves = np.stack([move for move, _ in realizations]) if realizations else np.empty((0, *base.shape))
    factors = tuple(fraction for _, fraction in realizations)
    offers = bank.forecast([base + move for move in moves])
    actual = sum(dispatch["n"] for dispatch in bank.dispatches[before:])
    return dict(start=index, initial=raw, raw=vectors, moves=moves, factors=factors,
                offers=offers, capture=capture, actual_reads=actual,
                cache_hits=len(offers)+int(capture)-actual, **detail)


def edit_trajectory(bank, editor, scene_at, limits, *, correction="direct", proposal_limits=None,
                    feature_route=None, slope_route=None):
    """Issue six blocks with a four-read allowance. Charge shared reads to each path.

    The case supplies the physical layout observer and maps captured data to an
    EditorScene. Only proposal generation may see an exchanged request.
    """
    if correction not in ("direct", "length", "corrected"):
        raise ValueError("Unknown motion correction")
    start = perf_counter()
    steps, seen, offered = [], {}, {}
    primary, charged = 0, 1
    records = bank.records
    initial_dispatches = len(bank.dispatches)

    def gap(index):
        return float(limits.measure(records[index]["values"])["distance"])

    reason = "allowance"
    for _ in range(6):
        if gap(primary) <= 1.e-10:
            reason = "forecast compliance"
            break
        capture = primary != 0 and primary not in seen
        offset = seen.get(primary, 0)
        step = _offer_batch(bank, editor, scene_at, limits, primary, offset, 4, capture,
                            correction=correction, proposal_limits=proposal_limits,
                            feature_route=feature_route, slope_route=slope_route)
        indices = step["offers"]
        charged += len(indices) + int(capture)
        if not indices:
            reason = "no allowed group"
            if capture:
                steps.append(dict(step, chosen=primary, accepted=False, distance=gap(primary),
                                  charged=charged, elapsed=perf_counter()-start))
            break
        seen[primary] = offset + len(indices)
        chosen = min([primary, *indices], key=gap)
        steps.append(dict(step, chosen=chosen, accepted=chosen != primary,
                          distance=gap(chosen), charged=charged, elapsed=perf_counter()-start))
        offered.update(dict.fromkeys(indices))
        primary = chosen
    if gap(primary) <= 1.e-10:
        reason = "forecast compliance"
    alternatives = sorted((i for i in offered if i not in (0, primary)), key=gap)[:2]
    return dict(steps=steps, primary=primary, alternatives=alternatives, charged=charged,
                correction=correction, stop=reason, elapsed=perf_counter()-start,
                actual_reads=sum(d["n"] for d in bank.dispatches[initial_dispatches:]))


class ProtectedSelection:
    """Pick from saved forecasts using ordinary or buffered protected progress."""

    def __init__(self, records, limits, buffer):
        self.records = records
        self.limits = limits
        self.buffer = np.asarray(buffer, dtype=float)
        if (self.buffer.shape != limits.bound.shape or not np.isfinite(self.buffer).all()
                or (self.buffer < 0).any()):
            raise ValueError("Expected one nonnegative finite buffer per limit")
        self.root = limits.measure(records[0]["values"])["signed"][limits.protection]
        self.protected_buffer = self.buffer[limits.protection]

    def scores(self, indices):
        values = [self.records[index]["values"] for index in indices]
        measure = self.limits.measure(values)
        distance = measure["distance"]
        signed = measure["signed"][..., self.limits.protection]
        buffered = signed + self.protected_buffer
        increase = np.maximum(buffered, 0.) - np.maximum(self.root + self.protected_buffer, 0.)
        conservative = distance + np.linalg.norm(np.maximum(increase, 0.), axis=-1)
        breach = ((self.root <= 1.e-10) & (signed > 1.e-10)).any(axis=-1)
        compliant = (distance <= 1.e-10) & (buffered <= 0.).all(axis=-1)
        return dict(distance=distance, conservative=conservative, breach=breach, compliant=compliant)

    def retain(self, indices):
        scores = self.scores(indices)
        ordinary = int(np.argmin(scores["distance"]))
        conservative = int(np.argmin(scores["conservative"]))
        if ordinary != conservative:
            return [indices[ordinary], indices[conservative]]
        root_gap = self.limits.measure(self.records[0]["values"])["distance"]
        rivals = [i for i, index in enumerate(indices) if i != ordinary and index != 0
                  and not scores["breach"][i] and scores["distance"][i] < root_gap]
        if not rivals:
            return [indices[ordinary]]
        rival = min(rivals, key=lambda i: scores["conservative"][i])
        return [indices[ordinary], indices[rival]]

    def nominate(self, lineages):
        """Record three terminal choices and nominations from one identical pool."""
        indices = list(lineages)
        scores = self.scores(indices)
        distance = scores["distance"]
        ordinary = indices[int(np.argmin(distance))]
        veto = indices[int(np.argmin(np.where(scores["breach"], np.inf, distance)))]
        primary = indices[int(np.argmin(scores["conservative"]))]
        choices = [i for i in indices if i not in (0, primary)]
        qualified = [index for index, compliant in zip(indices, scores["compliant"], strict=True)
                     if compliant and index in choices]

        def layout(index):
            return self.records[index]["layout"]

        def movers(index):
            return tuple(np.flatnonzero(np.linalg.norm(layout(index), axis=1) > .05))

        def travel(index):
            chain = np.stack([layout(state) for state in lineages[index]])
            return float(np.linalg.norm(np.diff(chain, axis=0), axis=-1).sum())

        def margin(index):
            signed = self.limits.measure(self.records[index]["values"])["signed"][self.limits.protection]
            return float(-np.max(signed + self.protected_buffer, initial=-np.inf))

        nominations = []
        for purpose, quality in (("low travel", travel), ("high guard margin", lambda i: -margin(i))):
            references = [primary, *[row["index"] for row in nominations]]
            candidates = [index for index in qualified if index not in references]
            if candidates:
                def order(index):
                    distinct = all(movers(index) != movers(reference) for reference in references)
                    separation = min(np.linalg.norm(layout(index)-layout(reference), axis=1).max()
                                     for reference in references)
                    return not distinct, quality(index), -separation

                choice = min(candidates, key=order)
                nominations.append(dict(index=choice, purpose=purpose, status="compliant"))
            else:
                improving = [index for index, score, breach in
                             zip(indices, scores["conservative"], scores["breach"], strict=True)
                             if index not in (0, *references) and not breach
                             and score < scores["conservative"][indices.index(0)]]
                if improving:
                    choice = min(improving, key=lambda i: scores["conservative"][indices.index(i)])
                    nominations.append(dict(index=choice, purpose=purpose, status="partial"))
        for row in nominations:
            index = row["index"]
            row.update(lineage=lineages[index], cumulative_travel=travel(index), movers=movers(index))
        return dict(ordinary=ordinary, veto=veto, primary=primary,
                    primary_lineage=lineages[primary], primary_travel=travel(primary),
                    alternatives=[row["index"] for row in nominations], nominations=nominations)


def select_visited_layouts(records, steps, limits, buffer):
    """Replay terminal choices on the greedy pool, including rejected offers and holds."""
    selection = ProtectedSelection(records, limits, buffer)
    lineages = {0: (0,)}
    current = lineages[0]
    prefixes = [selection.nominate(lineages)]
    for step in steps:
        current_index = step["start"]
        if current[-1] != current_index:
            raise ValueError("Disconnected greedy trajectory")
        for index in step["offers"]:
            lineages.setdefault(index, (*current, index))
        if step["chosen"] != current_index:
            current = (*current, step["chosen"])
        prefixes.append(selection.nominate(lineages))
    return dict(prefixes[-1], prefixes=prefixes, visited=list(lineages))


def retain_two_trajectories(bank, editor, scene_at, limits, buffer, *, feature_route=None, slope_route=None):
    """Split the same four charges across two states; choose only from frozen forecasts."""
    started = perf_counter()
    initial_dispatches = len(bank.dispatches)
    selection = ProtectedSelection(bank.records, limits, buffer)
    live = {0: (0,)}
    visited = live.copy()
    offsets = {}
    steps = []
    prefixes = [selection.nominate(visited)]
    charged = 1
    reason = "allowance"
    for _ in range(6):
        if selection.scores([prefixes[-1]["primary"]])["compliant"][0]:
            reason = "conservative compliance"
            break
        candidates = live.copy()
        batches = []
        slots = 4 // len(live)
        for index, lineage in live.items():
            capture = index != 0 and index not in offsets
            offset = offsets.get(index, 0)
            batch = _offer_batch(bank, editor, scene_at, limits, index, offset, slots, capture,
                                 correction="direct", proposal_limits=None,
                                 feature_route=feature_route, slope_route=slope_route,
                                 exact_offset=bool(steps))
            offers = batch["offers"]
            charged += len(offers) + int(capture)
            offsets[index] = offset + len(offers)
            for offer in offers:
                candidates.setdefault(offer, (*lineage, offer))
                visited.setdefault(offer, (*lineage, offer))
            batches.append(dict(batch, lineage=lineage, offset=offset, slots=slots))
        retained = selection.retain(list(candidates))
        live = {index: candidates[index] for index in retained}
        steps.append(dict(branches=batches, retained=retained, charged=charged,
                          elapsed=perf_counter()-started))
        prefixes.append(selection.nominate(visited))
        if not any(any(batch["factors"]) for batch in batches):
            reason = "no admissible offers"
            break
    if selection.scores([prefixes[-1]["primary"]])["compliant"][0]:
        reason = "conservative compliance"
    result = prefixes[-1]
    return dict(result, steps=steps, prefixes=prefixes, visited=list(visited), charged=charged,
                correction="direct", stop=reason, elapsed=perf_counter()-started,
                actual_reads=sum(d["n"] for d in bank.dispatches[initial_dispatches:]))
