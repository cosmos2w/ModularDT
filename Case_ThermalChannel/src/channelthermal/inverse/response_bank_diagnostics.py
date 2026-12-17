"""Measure probe coverage and check the batched reader against dense verification."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
from tqdm import tqdm

from .assembly_bank import FIELD_CHANNELS
from .response_bank import FIELD_LABEL_MASK, OPERATION_SUPPORTS, response_scales
from .response_bank_probes import COUPLED_RADII, factual_base, plan_probes, start_probe
from .transport_geometry import MEMBER_RANGE
from .transport_observations import ThermalObservations

_RANK_TOLERANCES = (1e-8, 1e-6, 1e-4)
_MOTION_TOLERANCE = 1e-7
_PARITY_TOLERANCE = 1e-4
_SIGN_RESOLUTION = 1e-5


def _spectrum(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return {
        "singular_values": singular.tolist(),
        "rank": {str(tolerance): int(np.count_nonzero(singular > tolerance)) for tolerance in _RANK_TOLERANCES},
    }


def _rank(record, rows):
    free = np.asarray(record["free"], dtype=bool)
    dimension = int(free.sum())
    accepted, measured = {}, {}
    for row in rows:
        status = row.get("duplicate_outcome", row["status"])
        if status not in ("measured", "required_support_missing"):
            continue
        key = row.get("duplicate_of", row["edit_id"])
        motion = np.asarray(row["geometry"]["accepted_increment"]) / MEMBER_RANGE
        accepted[key] = motion
        if status == "measured":
            measured[key] = motion
    geometry = np.asarray(list(accepted.values())).reshape(-1, *free.shape)
    labelled = np.asarray(list(measured.values())).reshape(-1, *free.shape)
    by_power = labelled[:, free[:, 2], 2]
    changed = np.any(np.abs(labelled) > _MOTION_TOLERANCE, axis=0)
    power_rows = np.any(np.abs(by_power) > _MOTION_TOLERANCE, axis=1)
    sum_preserving = np.abs(by_power.sum(axis=1)) <= _MOTION_TOLERANCE
    isolated = Counter()
    choices = defaultdict(list)
    for row in rows:
        if row["axis"] is None:
            continue
        choices[row["pair_id"]].append(row)
        if row.get("duplicate_outcome", row["status"]) == "measured":
            isolated[f"{row['axis']}:{row['sign']:+d}"] += 1
    ray = Counter()
    for alternatives in choices.values():
        full = sum(row["ray_radius"] is None or row["ray_radius"] >= row["radius"] for row in alternatives)
        ray[("neither", "one", "both")[full]] += 1
    return {
        "free_dimension": dimension,
        "accepted_edits": len(geometry),
        "measured_edits": len(labelled),
        "accepted": _spectrum(geometry[:, free]),
        "measured": _spectrum(labelled[:, free]),
        "power": _spectrum(by_power),
        "sum_preserving_power": _spectrum(by_power[power_rows & sum_preserving]),
        "nonzero_power_moves": int(power_rows.sum()),
        "sum_changing_power_moves": int(np.count_nonzero(power_rows & ~sum_preserving)),
        "unexcited": [
            [record["member_ids"][member], ("x", "y", "power")[axis]] for member, axis in np.argwhere(free & ~changed)
        ],
        "measured_isolated_signs": dict(isolated),
        "feasible_full_radius_signs": dict(ray),
    }


def _even_response(edits, labels, diagnostic_ids, field_scales):
    ids = set(diagnostic_ids)
    by_pair, by_id = defaultdict(list), {row["edit_id"]: row for row in edits}
    for row in edits:
        if row["base_id"] in ids and row["pair_id"] is not None:
            by_pair[row["pair_id"]].append(row)
    totals = defaultdict(
        lambda: {
            "pairs": 0,
            "unequal_or_missing": 0,
            "even": np.zeros(len(FIELD_CHANNELS)),
            "odd": np.zeros(len(FIELD_CHANNELS)),
        }
    )
    for rows in by_pair.values():
        first = rows[0]
        entry = totals[f"{first['family']}:{first['radius']:.2f}"]
        canonical = [by_id[row.get("duplicate_of", row["edit_id"])] for row in rows]
        if len(canonical) != 2 or any(row["status"] != "measured" for row in canonical):
            entry["unequal_or_missing"] += 1
            continue
        negative, positive = (labels[row["label_row"]] for row in canonical)
        if not np.allclose(negative[1], -positive[1], atol=1e-8, rtol=0.0):
            entry["unequal_or_missing"] += 1
            continue
        common = negative[3] & positive[3]
        for sign, component in ((1, "even"), (-1, "odd")):
            scaled = 0.5 * (negative[2] + sign * positive[2]) / field_scales
            entry[component] += np.where(common, scaled**2, 0.0).sum(axis=0)
        entry["pairs"] += 1
    result = {}
    for key, totals_row in sorted(totals.items()):
        energy = totals_row["even"] + totals_row["odd"]
        result[key] = {
            "equal_opposite_pairs": totals_row["pairs"],
            "unequal_or_missing_pairs": totals_row["unequal_or_missing"],
            "even_scaled_sse": totals_row["even"].tolist(),
            "odd_scaled_sse": totals_row["odd"].tolist(),
            "fieldwise_even_fraction": [
                float(value / total) if total else None for value, total in zip(totals_row["even"], energy, strict=True)
            ],
            "pooled_even_fraction": float(totals_row["even"].sum() / energy.sum()) if energy.sum() else None,
        }
    return result


def preparation_diagnostics(bases, edits, labels, diagnostic_ids, field_scales):
    """Keep rank by actual accepted coordinate and support counts by population and edit family."""
    by_base = defaultdict(list)
    for row in edits:
        by_base[row["base_id"]].append(row)
    rank = []
    base_counts, edit_counts = defaultdict(Counter), defaultdict(Counter)
    field_counts, operation_counts = defaultdict(Counter), defaultdict(Counter)
    geometry_failures = Counter()
    for base in bases:
        population = base["population"]
        base_counts[population][base["status"]] += 1
        base_counts[population]["members"] += base["count"]
        if base["status"] != "measured":
            base_counts[population]["edits_unattempted_after_base_failure"] += (
                6 * base["count"] * len(base["axial_radii"]) + 8
            )
        new_edits = [row for row in by_base[base["base_id"]] if row["family"] not in ("hold", "reused_mixed")]
        rank.append(
            {
                "base_id": base["base_id"],
                "population": population,
                "status": base["status"],
                "all_radii": _rank(base, new_edits),
                "by_radius": {
                    str(radius): _rank(base, [row for row in new_edits if row["radius"] == radius])
                    for radius in sorted({*base["axial_radii"], *COUPLED_RADII})
                },
            }
        )
        for row in by_base[base["base_id"]]:
            key = f"{population}/{row['family']}"
            totals = edit_counts[key]
            totals[row["status"]] += 1
            if (radius := row.get("accepted_radius")) is not None and row["family"] != "hold":
                totals["reduced_radius"] += int(0.0 < radius < row["radius"] - _MOTION_TOLERANCE)
            if (failure := row.get("geometry", {}).get("failure")) is not None:
                geometry_failures[failure] += 1
            if row.get("label_row") is not None:
                totals["changed_ownership_edits"] += int(row["ownership_changed"] != 0)
                for field, count in zip(FIELD_CHANNELS, row["field_support_counts"], strict=True):
                    field_counts[key][field] += count
                for index, valid in enumerate(row["operation_support"]):
                    operation_counts[key][str(index)] += int(valid)
    return rank, {
        "bases_by_population": dict(base_counts),
        "edits_by_population_and_family": dict(edit_counts),
        "common_field_rows": dict(field_counts),
        "common_operation_rows": dict(operation_counts),
        "geometry_failures": dict(geometry_failures),
        "fit_diagnostic_even_response": _even_response(edits, labels, diagnostic_ids, field_scales),
    }


def _peak(values, mask):
    return float(np.abs(values[mask]).max(initial=0.0))


def _field_signs(sparse, dense, valid, scale):
    changed = valid & (np.sign(sparse) != np.sign(dense))
    resolved = valid & (np.minimum(np.abs(sparse), np.abs(dense)) > _SIGN_RESOLUTION * scale)
    return {
        "compared": int(valid.sum()),
        "near_zero": int((changed & ~resolved).sum()),
        "resolved": int((changed & resolved).sum()),
    }


def _snapshot_parity(batch, dense, scales):
    support = batch.valid & dense.valid
    valid_reads = batch.organization_available & dense.organization_available
    read_shapes = batch.environment_coefficients.shape == dense.environment_coefficients.shape
    return {
        "member_ids_equal": batch.member_ids == dense.member_ids,
        "members_equal": bool(np.array_equal(batch.members, dense.members)),
        "queries_equal": (
            batch.query_ids == dense.query_ids
            and np.array_equal(batch.positions, dense.positions)
            and np.array_equal(batch.cell_indices, dense.cell_indices)
        ),
        "environment_ids_equal": bool(np.array_equal(batch.environment_ids, dense.environment_ids)),
        "fluid_disagreements": int(np.count_nonzero(batch.fluid != dense.fluid)),
        "native_support_disagreements": int(np.count_nonzero(batch.native_support != dense.native_support)),
        "valid_disagreements": int(np.count_nonzero(batch.valid != dense.valid)),
        "read_availability_disagreements": int(
            np.count_nonzero(batch.organization_available != dense.organization_available)
        ),
        "scaled_field_error": _peak((batch.fields - dense.fields) / scales, support),
        "field_error_by_channel": _channel_error(batch.fields - dense.fields, support),
        "module_mass_error": float(np.abs(batch.module_mass - dense.module_mass).max(initial=0.0)),
        "environment_mass_error": float(np.abs(batch.environment_mass - dense.environment_mass).max(initial=0.0)),
        "share_error": _peak(batch.shares - dense.shares, valid_reads),
        "module_coefficient_error": _peak(
            batch.module_coefficients - dense.module_coefficients, batch.native_support & dense.native_support
        ),
        "environment_coefficient_error": _peak(
            batch.environment_coefficients - dense.environment_coefficients, batch.native_support & dense.native_support
        )
        if read_shapes
        else None,
    }


def _channel_error(values, support):
    return [_peak(values[:, channel], support[:, channel]) for channel in range(values.shape[-1])]


def _difference(observation, origin):
    values = observation.fields.astype(np.float64) - origin.fields.astype(np.float64)
    return values, observation.valid & origin.valid


def _change_parity(batch, dense, originals, field_scales, operation_scales):
    sparse, sparse_valid = _difference(batch, originals[0])
    full, full_valid = _difference(dense, originals[1])
    valid = sparse_valid & full_valid & FIELD_LABEL_MASK
    sparse_ops, full_ops, ops_valid = [], [], []
    for left, right, channel in OPERATION_SUPPORTS:
        sparse_ops.append(sparse[left, channel] - sparse[right, channel])
        full_ops.append(full[left, channel] - full[right, channel])
        ops_valid.append(valid[left, channel] and valid[right, channel])
    sparse_ops, full_ops, ops_valid = map(np.asarray, (sparse_ops, full_ops, ops_valid))
    return {
        "scaled_field_change_error": _peak((sparse - full) / field_scales, valid),
        "field_change_error_by_channel": _channel_error(sparse - full, valid),
        "scaled_operation_change_error": _peak((sparse_ops - full_ops) / operation_scales, ops_valid),
        "operation_change_error_by_operation": np.where(ops_valid, np.abs(sparse_ops - full_ops), 0.0).tolist(),
        "field_sign_disagreements": _field_signs(sparse, full, valid, field_scales),
        "operation_sign_disagreements": _field_signs(sparse_ops, full_ops, ops_valid, operation_scales),
    }


def _request_parity(observer, requests, batch, dense, originals, reference=None):
    totals, distance_error, gain_error, value_error = Counter(), 0.0, 0.0, 0.0
    for index, request in enumerate(requests):
        sparse = observer.measure(request, batch)
        full = observer.measure(request, dense)
        totals.update(
            requests=1,
            request_pass_disagreements=int(sparse.success != full.success),
            request_support_disagreements=int(sparse.measurable != full.measurable),
        )
        for first, second in zip(sparse.terms, full.terms, strict=True):
            left, right = first["value"], second["value"]
            totals.update(
                terms=1,
                term_pass_disagreements=int(first["met"] != second["met"]),
                term_support_disagreements=int((left is None) != (right is None)),
            )
            if left is not None and right is not None:
                totals["jointly_measured_terms"] += 1
                value_error = max(value_error, abs(left - right) / first["scale"])
        if sparse.measurable and full.measurable:
            distance_error = max(distance_error, abs(sparse.worst_normalized_miss - full.worst_normalized_miss))
            if reference is not None:
                a, b = reference[index]
                if a.measurable and b.measurable:
                    sparse_gain = a.worst_normalized_miss - sparse.worst_normalized_miss
                    full_gain = b.worst_normalized_miss - full.worst_normalized_miss
                    gain_error = max(gain_error, abs(sparse_gain - full_gain))
    if originals is None:
        reference = [(observer.measure(request, batch), observer.measure(request, dense)) for request in requests]
    return {
        **totals,
        "scaled_distance_error": distance_error,
        "scaled_gain_error": gain_error,
        "scaled_operation_value_error": value_error,
    }, reference


def _parity_menu(base, geometry, members, alternate_sign):
    chosen = {}
    for probe in plan_probes(base, geometry, members):
        candidate = probe.movement.members
        if candidate is not None and not probe.movement.zero:
            current = chosen.get(probe.family)
            if current is None or (current.sign != alternate_sign and probe.sign == alternate_sign):
                chosen[probe.family] = probe
    return [
        (base.base_id, "base", members),
        *[(probe.edit_id, probe.family, probe.movement.members) for probe in chosen.values()],
    ]


def compare_batch_dense(data, reader, *, limit=None, batch_size=32, progress=True):
    """Compare the fixed FIT diagnostic starts and at most four preset edits per start."""
    started = perf_counter()
    identity = reader.identity
    observer = ThermalObservations(data.compiler, data.normalization)
    field_scales, operation_scales, _ = response_scales(data.normalization)
    requests_by_controls = defaultdict(dict)
    for entries in data.fit_requests.values():
        for row in entries:
            request = row.request
            requests_by_controls[request.count, request.re][row.key] = request
    reads, work, results = Counter(), Counter(), []
    for index, state in enumerate(
        tqdm(data.diagnostic_states[:limit], desc="Thermal batch and dense parity", unit="base", disable=not progress)
    ):
        base = factual_base(state, "FIT")
        geometry = base.geometry(data.compiler)
        members, trace = start_probe(base, geometry)
        if members is None:
            results.append({"base_id": base.base_id, "status": "geometry_failed", "geometry": trace})
            continue
        menu = _parity_menu(base, geometry, members, 1 if index % 2 else -1)
        case_keys = [f"round5:parity:{edit_id}" for edit_id, _, _ in menu]
        requests = tuple(requests_by_controls[base.count, base.reynolds].values())
        batch_reads = []
        for offset in range(0, len(menu), batch_size):
            selected = menu[offset : offset + batch_size]
            batch_reads.extend(
                reader.read_batch(
                    [row[2] for row in selected],
                    [base.reynolds] * len(selected),
                    member_ids=[geometry.member_ids] * len(selected),
                    case_keys=case_keys[offset : offset + len(selected)],
                    organization=True,
                )
            )
            reads.update(batched_scenes=len(selected), batches=1)
            work.update({f"batched_{key}": value for key, value in reader.last_batch_work.items()})
        originals, reference = None, None
        for (edit_id, family, candidate), key, batch in zip(menu, case_keys, batch_reads, strict=True):
            dense, receipt, _ = reader.read_dense(
                candidate, base.reynolds, member_ids=geometry.member_ids, case_key=key, organization=True
            )
            reads["dense_attempts"] += 1
            work.update({f"dense_{name}": value for name, value in receipt["work"].items()})
            record = {"base_id": base.base_id, "edit_id": edit_id, "family": family, "status": "compared"}
            if batch is None or dense is None:
                results.append(
                    {
                        **record,
                        "status": "reader_missing",
                        "dense_missing": dense is None,
                        "batch_missing": batch is None,
                    }
                )
                continue
            record.update(_snapshot_parity(batch, dense, field_scales))
            if (
                batch.identity != identity
                or dense.identity != identity
                or dense.member_ids != geometry.member_ids
                or not np.array_equal(dense.members, candidate)
            ):
                raise ValueError(f"Parity compared a different physical scene or teacher at {edit_id}")
            record["requests"], reference = _request_parity(observer, requests, batch, dense, originals, reference)
            if family == "base":
                originals = (batch, dense)
            elif originals is not None:
                record.update(_change_parity(batch, dense, originals, field_scales, operation_scales))
            results.append(record)
    peaks, disagreements, signs = defaultdict(float), Counter(), defaultdict(Counter)
    for record in results:
        if record["status"] != "compared":
            continue
        for row in (record, record["requests"]):
            for key, value in row.items():
                if key.endswith("_error") and isinstance(value, (float, int)):
                    peaks[key] = max(peaks[key], value)
                elif key.endswith("_equal"):
                    disagreements[key] += int(not value)
                elif key.endswith("_disagreements") and isinstance(value, int):
                    disagreements[key] += value
                elif key.endswith("_sign_disagreements"):
                    signs[key].update(value)
        if record["environment_coefficient_error"] is None:
            disagreements["environment_coefficient_shape_disagreements"] += 1
    status = Counter(row["status"] for row in results)
    passed = (
        status["compared"] > 0
        and status["reader_missing"] == 0
        and not any(disagreements.values())
        and all(row["resolved"] == 0 for row in signs.values())
        and max(peaks.values(), default=0.0) <= _PARITY_TOLERANCE
    )
    return {
        "passed": passed,
        "teacher": identity,
        "absolute_read_and_scaled_field_tolerance": _PARITY_TOLERANCE,
        "scaled_change_sign_resolution": _SIGN_RESOLUTION,
        "status_counts": dict(status),
        "read_counts": dict(reads),
        "work": dict(work),
        "maximum_errors": dict(peaks),
        "disagreements": dict(disagreements),
        "sign_disagreements": dict(signs),
        "elapsed_seconds": perf_counter() - started,
        "test_payload_reads": 0,
        "canonical_validation_payload_reads": 0,
        "records": results,
    }
