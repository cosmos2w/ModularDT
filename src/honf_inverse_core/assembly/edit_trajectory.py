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
        self.dispatches.append(dict(n=len(layouts), paths=paths, seconds=perf_counter()-start))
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
        before = len(bank.dispatches)
        base = records[primary]["layout"]
        scene = scene_at(bank.capture(primary), base)
        charged += int(capture)
        raw, detail = editor.propose(
            scene, limits if proposal_limits is None else proposal_limits, offset=offset,
            count=4-int(capture), feature_route=feature_route, slope_route=slope_route)
        if len(raw) > 4-int(capture):
            raise ValueError("Proposal exceeded its available slots")
        if not len(raw):
            reason = "no allowed group"
            break
        if np.any(raw[:, ~scene.allowed]):
            raise ValueError("Proposed a locked member")

        def legal(delta):
            return not np.any(delta[~scene.allowed]) and bank.observer.legal(base + delta)

        vectors = raw if correction == "direct" else editor.correction(
            scene, limits, raw, legal, angle=0 if correction == "length" else 30)
        if vectors.shape != raw.shape or np.any((vectors != 0).any(-1) & ~(raw != 0).any(-1)):
            raise ValueError("Correction added a mover")
        moves, fractions = zip(*(feasible_motion(vector, legal) for vector in vectors))
        layouts = [base + move for move in moves]
        indices = bank.forecast(layouts)
        charged += len(indices)
        seen[primary] = offset + len(indices)
        chosen = min([primary, *indices], key=gap)
        actual = sum(d["n"] for d in bank.dispatches[before:])
        steps.append(dict(start=primary, initial=raw, raw=vectors, moves=np.stack(moves),
                          factors=fractions, offers=indices, chosen=chosen, capture=capture,
                          accepted=chosen != primary, distance=gap(chosen), charged=charged,
                          actual_reads=actual, cache_hits=len(indices)+int(capture)-actual,
                          elapsed=perf_counter()-start, **detail))
        offered.update(dict.fromkeys(indices))
        primary = chosen
    if gap(primary) <= 1.e-10:
        reason = "forecast compliance"
    alternatives = sorted((i for i in offered if i not in (0, primary)), key=gap)[:2]
    return dict(steps=steps, primary=primary, alternatives=alternatives, charged=charged,
                correction=correction, stop=reason, elapsed=perf_counter()-start,
                actual_reads=sum(d["n"] for d in bank.dispatches[initial_dispatches:]))
