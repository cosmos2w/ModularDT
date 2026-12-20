"""Audit frozen HONF on the sealed independent Thermal intervention alternatives."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import json

import h5py
import numpy as np
import torch

from honf_inverse_core.assembly.spatial_conditions import canonical_row

from .inventory_bank import read_rows, write_json, write_rows
from .inventory_solver import physical_identity
from .joint_bank_labels import audit_intervals, interval_outcomes, qualified_order
from .joint_bank_teacher import JointTeacherReader, SEED
from .joint_panels import PRIMARY, goal
from .joint_verification import _digest
from .spatial_bank import family_scale
from .spatial_conditions import compile_condition, legacy_functional, linear_row
from .spatial_reader import SpatialCapture
from .spatial_verification import _physical


JOINT_TASKS = (*PRIMARY, "opposed_temperature", "moving_window")
SINGLE_TASKS = ("left_temperature", "right_temperature", "right_velocity", "temperature_difference",
                "flow", "pressure_drop")
BOOTSTRAP_SAMPLES = 2000


@lru_cache(maxsize=2)
def _named_key(name):
    return canonical_row(legacy_functional(name)).functional_key


def quantity(row):
    """Match only quantities and support measures represented by an empirical margin."""
    for name in ("flow", "pressure_drop"):
        if row.functional_key == _named_key(name):
            return name
    if row.dimension in ("temperature", "velocity") and len(row.terms) == 64:
        return row.dimension
    if (row.dimension in ("temperature", "velocity") and len(row.terms) == 128
            and sum(term.weight > 0 for term in row.terms) == 64):
        return row.dimension + "_difference"
    return "unknown"


def audit_packets(support, scales):
    """All audit questions come from the initial supports and fixed bands."""
    for name in ("flow", "pressure_drop"):
        scale = scales["operations"][name]
        row = replace(legacy_functional(name), low=-.5 * scale, high=.5 * scale, scale=scale, role="guard")
        yield name, 0, compile_condition([row])
    if not support["sites"]:
        return
    left, right = map(tuple, support["sites"])
    for orientation in (0, 1):
        band = (.5, 1.5) if orientation == 0 else (-1.5, -.5)
        for name, sites, factor, opposing in (
                ("left_temperature", left, 4, ()), ("right_temperature", right, 4, ()),
                ("right_velocity", right, 0, ()), ("temperature_difference", left, 4, right)):
            scale = family_scale(scales, "temperature" if factor == 4 else "velocity", 8, 8)
            row = linear_row(sites, factor, scale=scale, low=band[0] * scale, high=band[1] * scale,
                             opposing=opposing)
            yield name, orientation, compile_condition([row], left + right)
        for name in JOINT_TASKS:
            yield name, orientation, goal(name, orientation, support, scales).physical


def _maybe(value):
    return float(value) if value is not None and np.isfinite(value) else None


def condition_audit(packet, predicted_source, predicted_child, physical_source, physical_child, margins):
    names = [quantity(row) for row in packet.rows]
    radius = np.asarray([margins.get(name, np.nan) for name in names])
    unknown_margin = ~np.isfinite(radius)
    if predicted_source is None or predicted_child is None or physical_source is None or physical_child is None:
        return dict(known=False, unknown_margin=bool(unknown_margin.any()), teacher_change=[None] * len(names),
                    physical_change=[None] * len(names), signed_error=[None] * len(names), row_quantities=names,
                    row_radii=[_maybe(value) for value in radius], actual=False, nominal=False, guarded=False,
                    guarded_1_5=False, lower_violation=None, upper_violation=None, nominal_violation=None,
                    physical_violation=None, radius_1_5_lower=None, radius_1_5_upper=None, hold_violation=None)
    scored = audit_intervals(packet, predicted_source, predicted_child, physical_source, physical_child, radius)
    scales = np.asarray([row.scale for row in packet.rows])
    bounds = np.asarray([(-np.inf if row.low is None else row.low, np.inf if row.high is None else row.high)
                         for row in packet.rows]) / scales[:, None]
    closed = [(row.low_closed, row.high_closed) for row in packet.rows]
    _, hold, _ = interval_outcomes(np.zeros(len(names)), 0., bounds, closed)
    _, nominal, _ = interval_outcomes(scored["teacher_change"], 0., bounds, closed)
    _, physical, _ = interval_outcomes(scored["physical_change"], 0., bounds, closed)
    _, stress_lo, stress_hi = interval_outcomes(scored["teacher_change"], 1.5 * radius, bounds, closed)
    for key in ("teacher_change", "physical_change", "signed_error"):
        scored[key] = [_maybe(value) for value in scored[key]]
    scored.update(known=bool(scored["known"].all()), unknown_margin=bool(unknown_margin.any()), row_quantities=names,
                  row_radii=[_maybe(value) for value in radius], nominal_violation=_maybe(nominal),
                  physical_violation=_maybe(physical), radius_1_5_lower=_maybe(stress_lo),
                  radius_1_5_upper=_maybe(stress_hi), hold_violation=_maybe(hold))
    for key in ("lower_violation", "upper_violation"):
        scored[key] = _maybe(scored[key])
    return scored


def _observation(capture, source):
    field = capture[source["capture_id"]].field
    if not np.array_equal(field.members, source["members"]) or tuple(source["member_ids"]) != field.member_ids:
        raise ValueError("Independent source capture was recorded from a different physical input")
    return field.fields, field.valid


def _distance_band(distance):
    if distance is None:
        return "blocked"
    if distance == 0:
        return "zero"
    if distance < .04:
        return "below_0.04"
    if distance < .10:
        return "0.04_to_0.10"
    return "0.10_or_higher"


def score_children(entries, attempts, capture, predictions, archive, scales, margins):
    by_source = defaultdict(list)
    for row in attempts:
        by_source[row["ordinal"]].append(row)
    for entry in entries:
        ordinal, source, support = entry["ordinal"], entry["source"], entry["support"]
        observed = _observation(capture, source)
        base = _physical(archive, source["physical_id"], source["members"], source["reynolds"])
        packets = tuple(audit_packets(support, scales))
        for item in by_source[ordinal]:
            candidate = item.get("members")
            physical = (_physical(archive, item["solve_id"], candidate, item["reynolds"])
                        if item["legal"] else None)
            prediction = predictions.get(item["attempt_id"])
            questions = []
            for name, orientation, packet in packets:
                questions.append(dict(task=name, orientation=orientation,
                                      **condition_audit(packet, observed, prediction, base, physical, margins)))
            changed = np.asarray(item.get("executed_normalized_motion", []), dtype=np.float64)
            yield dict(ordinal=ordinal, family_id=source["family_id"], attempt_id=item["attempt_id"],
                       kind=item["kind"], mode=item["mode"], sign=item["sign"], amplitude=item["amplitude"],
                       legal=item["legal"], solver_reference=physical is not None, joint_support=support["sites"] is not None,
                       spatial_distance=item.get("executed_spatial_distance"),
                       distance_band=_distance_band(item.get("executed_spatial_distance")),
                       activity=(changed != 0).tolist(), rejections=item["rejections"], questions=questions)


def _preferred(first, second, lower, upper, hold):
    levels = [[[_value(result[key]) for result in actions] for actions in zip(first, second, strict=True)]
              for key in (lower, upper)]
    lo, hi = np.asarray(levels, dtype=np.float64)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.isfinite(hold).all()):
        return None
    return next((side for side in (0, 1) if qualified_order(lo, hi, hold, side, 1 - side)), -1)


def _value(number):
    return np.nan if number is None else number


def score_orders(children):
    groups = defaultdict(dict)
    for child in children:
        groups[child["ordinal"], child["kind"], child["mode"], child["amplitude"]][child["sign"]] = child
    for (ordinal, kind, mode, amplitude), signs in groups.items():
        if set(signs) != {-1, 1}:
            raise ValueError("Each audit intervention amplitude must record both attempted signs")
        first, second = (signs[sign] for sign in (-1, 1))
        one, two = ({(q["task"], q["orientation"]): q for q in item["questions"]} for item in (first, second))
        aligned = (first["legal"] and second["legal"] and first["activity"] == second["activity"]
                   and any(map(any, first["activity"])))
        distances = [item["spatial_distance"] for item in (first, second) if item["spatial_distance"] is not None]
        for family in (*JOINT_TASKS, *SINGLE_TASKS[:-2]):
            pairs = tuple((family, index) for index in (0, 1))
            record = dict(ordinal=ordinal, kind=kind, mode=mode, amplitude=amplitude, sign="paired",
                          distance_band=_distance_band(max(distances) if distances else None), task=family,
                          eligible=aligned, joint_support=first["joint_support"],
                          action_ids=[first["attempt_id"], second["attempt_id"]])
            if not aligned or any(key not in one or key not in two for key in pairs):
                yield dict(record, nominal=None, guarded=None, guarded_1_5=None, physical=None)
                continue
            first_predictions, second_predictions = ([items[key] for key in pairs] for items in (one, two))
            hold = np.asarray([_value(result["hold_violation"]) for result in first_predictions])
            compare = {
                "physical": ("physical_violation", "physical_violation"),
                "nominal": ("nominal_violation", "nominal_violation"),
                "guarded": ("lower_violation", "upper_violation"),
                "guarded_1_5": ("radius_1_5_lower", "radius_1_5_upper"),
            }
            values = {name: _preferred(first_predictions, second_predictions, *bounds, hold)
                      for name, bounds in compare.items()}
            yield dict(record, **values)


def _rate(numerator, denominator, weights):
    total = int(denominator.sum())
    count = int(numerator.sum())
    top, bottom = weights @ numerator, weights @ denominator
    boot = np.divide(top, bottom, where=bottom != 0, out=np.full(len(bottom), np.nan))
    interval = np.nanquantile(boot, [.025, .975]).tolist() if np.isfinite(boot).any() else None
    return dict(numerator=count, denominator=total, value=count / total if total else None, interval_95=interval)


def _counted(rows, rule, n_sources):
    indices = [row["ordinal"] for row in rows if rule(row)]
    return np.bincount(indices, minlength=n_sources)


def _binary_summary(rows, n_sources, weights, *, order):
    report = {}
    actual = "physical" if order else "actual"

    def has(row, key):
        return row[key] is not None and row[key] != -1 if order else row[key]

    def valid(row):
        return row[actual] is not None and row["nominal"] is not None if order else row["known"]

    known = _counted(rows, valid, n_sources)
    nominal = _counted(rows, lambda row: valid(row) and has(row, "nominal"), n_sources)
    total = _counted(rows, lambda row: True, n_sources)
    report["known"] = _rate(known, total, weights)
    if not order:
        unknown = _counted(rows, lambda row: row["unknown_margin"], n_sources)
        report["unknown_margin"] = _rate(unknown, total, weights)
    for policy in ("nominal", "guarded", "guarded_1_5"):
        selected = _counted(rows, lambda row: valid(row) and has(row, policy), n_sources)
        correct = _counted(rows, lambda row: valid(row) and has(row, policy) and has(row, actual)
                           and (not order or row[policy] == row[actual]), n_sources)
        eligible = _counted(rows, lambda row: valid(row) and has(row, actual), n_sources)
        known_nominal_correct = _counted(rows, lambda row: valid(row) and has(row, "nominal") and has(row, actual)
                                        and (not order or row["nominal"] == row[actual]), n_sources)
        excluded = _counted(rows, lambda row: valid(row) and has(row, "nominal") and has(row, actual)
                            and (not order or row["nominal"] == row[actual]) and not has(row, policy), n_sources)
        report[policy] = dict(selected=_rate(selected, known, weights), retained_from_nominal=_rate(selected, nominal, weights),
                              precision=_rate(correct, selected, weights), recall=_rate(correct, eligible, weights),
                              false_excluded_nominal=_rate(excluded, known_nominal_correct, weights))
    return report


def summarize(children, orders, source_ids):
    """Resample entire starts and preserve all dependent actions and questions together."""
    n_sources = len(source_ids)
    draws = np.random.default_rng([SEED, 41]).integers(n_sources, size=(BOOTSTRAP_SAMPLES, n_sources))
    weights = np.stack([np.bincount(indices, minlength=n_sources) for indices in draws])
    questions = [dict(q, **{key: child[key] for key in ("ordinal", "kind", "mode", "amplitude", "sign", "distance_band")})
                 for child in children for q in child["questions"]]
    trials, paired = defaultdict(list), defaultdict(list)
    for dataset, groups in ((questions, trials), (orders, paired)):
        for row in dataset:
            groups["all"].append(row)
            for key in ("kind", "mode", "amplitude", "sign", "distance_band", "task"):
                groups[f"{key}/{row[key]}"].append(row)
            groups[f"kind_and_amplitude/{row['kind']}/{row['amplitude']}"].append(row)
    error_rows = defaultdict(list)
    for row in questions:
        if row["task"] not in SINGLE_TASKS or row["orientation"] != 0:
            continue  # the opposite sign reuses the same scalar field measurement
        error, radius = row["signed_error"][0], row["row_radii"][0]
        if error is None:
            continue
        name = row["row_quantities"][0]
        for prefix in ("all", *(f"{key}/{row[key]}" for key in ("kind", "mode", "amplitude", "sign", "distance_band"))):
            error_rows[(prefix, name)].append((row["ordinal"], error, radius, row["teacher_change"][0],
                                               row["physical_change"][0]))
    quality = defaultdict(dict)
    for (key, quantity_name), rows in error_rows.items():
        source, error, radius, teacher, actual = map(np.asarray, zip(*rows, strict=True))
        source, radius = source.astype(np.int64), radius.astype(np.float64)
        known = np.isfinite(radius)
        absolute_error = np.abs(error)
        known_sign = known & (np.abs(teacher) > radius)
        match_sign = known_sign & (teacher * actual > 0)
        denominator = np.bincount(source[known], minlength=n_sources)
        signed_sums = np.bincount(source, weights=error, minlength=n_sources)
        ns = np.bincount(source, minlength=n_sources)
        top, bottom = weights @ signed_sums, weights @ ns
        signs_ci = np.nanquantile(np.divide(top, bottom, where=bottom > 0, out=np.full(len(top), np.nan)),
                                  [.025, .975]).tolist()
        quality[key][quantity_name] = dict(usable=len(rows), median_abs_error=float(np.median(absolute_error)),
                                           q90_abs_error=float(np.quantile(absolute_error, .90)),
                                           mean_signed_error=float(error.mean()), mean_signed_error_ci95=signs_ci,
                                           within_margin=_rate(np.bincount(source[known & (absolute_error <= radius)],
                                                                           minlength=n_sources), denominator, weights),
                                           confident_sign_precision=_rate(np.bincount(source[match_sign], minlength=n_sources),
                                               np.bincount(source[known_sign], minlength=n_sources), weights))
    return dict(sources=source_ids, cluster_bootstrap=BOOTSTRAP_SAMPLES, slots=len(children),
                legal=sum(row["legal"] for row in children), solved=sum(row["solver_reference"] for row in children),
                missing_joint_support_sources=sorted({row["ordinal"] for row in children if not row["joint_support"]}),
                static_refusals=dict(sum((Counter(row["rejections"]) for row in children), Counter())),
                interval_results={key: _binary_summary(rows, n_sources, weights, order=False) for key, rows in trials.items()},
                ordered_results={key: _binary_summary(rows, n_sources, weights, order=True) for key, rows in paired.items()},
                scaled_row_errors=quality)


def run(assessment, train_bank, r9, round1, *, device, batch_size=12):
    started = perf_counter()
    assessment, train_bank, r9 = map(Path, (assessment, train_bank, r9))
    private = assessment / "private"
    sealed = json.loads((private / "sealed.json").read_text())
    if sealed["sources"] != _digest(assessment / "fresh.jsonl") or not sealed["issued"]:
        raise ValueError("Teacher reliability requires the sealed independent comparison")
    output = assessment / "teacher_audit"
    output.mkdir(exist_ok=True)
    if (output / "summary.json").exists():
        raise FileExistsError(output / "summary.json")
    entries = read_rows(assessment / "fresh.jsonl")
    attempts = read_rows(private / "teacher.jsonl")
    capture = SpatialCapture(assessment / "capture")
    # Check the sealed starts and scheduled physical input IDs before creating observer work.
    layout_path = private / "layouts.jsonl"
    if sealed["solver_inputs"] != _digest(layout_path):
        raise ValueError("Independent solver layout receipt changed after sealing")
    authority = {physical_identity(row["members"], row["reynolds"]) for row in read_rows(layout_path)}
    if (len(entries) != 30 or len(attempts) != 16 * len(entries)
            or [row["ordinal"] for row in entries] != list(range(len(entries)))):
        raise ValueError("Teacher audit requires 16 prespecified attempts on the same 30-start panel")
    ids = set()
    for row in attempts:
        source = entries[row["ordinal"]]["source"]
        if row["family_id"] != source["family_id"] or row["reynolds"] != source["reynolds"]:
            raise ValueError("An audit alternative changed source identity or physical controls")
        if row["attempt_id"] in ids:
            raise ValueError("An audit alternative is duplicated")
        ids.add(row["attempt_id"])
        if row["legal"] and (row["solve_id"] != physical_identity(row["members"], row["reynolds"])
                             or row["solve_id"] not in authority):
            raise ValueError("An audit alternative is missing from the sealed solver inputs")
    margin_record = json.loads((train_bank / "teacher_margins.json").read_text())
    scales = json.loads((r9 / "bank/scales.json").read_text())
    if margin_record["teacher"] != capture.teacher:
        raise ValueError("Independent observer identity and frozen training margin teacher differ")
    source_ids = [entry["source"]["source_id"] for entry in entries]
    children, predictions = sorted((item for item in attempts if item["legal"]),
                                   key=lambda item: (len(item["members"]), item["attempt_id"])), {}
    reader = JointTeacherReader(round1, capture.teacher["checkpoint"], device=device, expected=capture.teacher,
                                ledger=output / "honf_attempts.jsonl", quota=2 * len(attempts))
    timing, work = Counter(), Counter()
    with h5py.File(private / "simulation/physical.h5") as archive:
        for index in range(0, len(children), batch_size):
            rows = children[index:index + batch_size]
            predictions.update(zip((row["attempt_id"] for row in rows), reader.observe(rows), strict=True))
            timing.update(reader.native.last_batch_timing)
            work.update(reader.native.last_batch_work)
        scored = list(score_children(entries, attempts, capture, predictions, archive, scales, margin_record["pooled_q90"]))
    orders = list(score_orders(scored))
    write_rows(output / "intervals.jsonl", scored)
    write_rows(output / "orders.jsonl", orders)
    report = summarize(scored, orders, source_ids)
    runtime = dict(device=device, torch=torch.__version__, cuda=torch.version.cuda)
    if reader.native.device.type == "cuda":
        device_props = torch.cuda.get_device_properties(reader.native.device)
        runtime.update(name=device_props.name, uuid=str(getattr(device_props, "uuid", "")))
    report.update(seconds=perf_counter() - started, teacher=capture.teacher, runtime=runtime,
                  observer_child_reads=len(predictions), observer_timing=dict(timing), observer_work=dict(work),
                  frozen_source_observations_reused=len(entries), radius_source=str(train_bank / "teacher_margins.json"))
    write_json(output / "summary.json", report)
    return {key: report[key] for key in ("slots", "legal", "solved", "observer_child_reads", "seconds")}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assessment", type=Path, required=True)
    parser.add_argument("--train-bank", type=Path, required=True)
    parser.add_argument("--r9", type=Path, required=True)
    parser.add_argument("--round1", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    print(json.dumps(run(args.assessment, args.train_bank, args.r9, args.round1,
                         device=args.device, batch_size=args.batch_size), indent=2))


if __name__ == "__main__":
    main()
