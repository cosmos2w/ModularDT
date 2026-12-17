"""Offline prediction, fixed-action decisions and signed-response diagnostics. Never used by a live draw."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .response_model import predict_change
from .response_motion_terms import compile_response_terms


def rank_menu(distance, motion):
    return np.lexsort((np.arange(len(motion)), np.square(motion).sum(axis=(1, 2)), distance))


def conditional_gain(costs, choices):
    common = (costs[0] + costs[1]).min()
    gap = common - costs.min(axis=1).sum()
    gain = common - costs[np.arange(2), choices].sum()
    return {
        "opportunity": float(gap),
        "gain": float(gain),
        "shared_best": bool(gap <= 1e-9),
        "same_action": bool(choices[0] == choices[1]),
        "swapped_penalty": float(costs[np.arange(2), choices[::-1]].sum() - costs[np.arange(2), choices].sum()),
    }


def _pass(values, terms):
    passed = np.ones(len(values), dtype=bool)
    for row, term in zip(values.T, terms, strict=True):
        if term.value is not None:
            passed &= np.abs(row - term.value) <= term.tolerance
        if term.lower is not None:
            passed &= row >= term.lower if term.lower_closed else row > term.lower
        if term.upper is not None:
            passed &= row <= term.upper if term.upper_closed else row < term.upper
    return passed


def _decision(terms, request, edits, prediction, actual, motion, subset):
    exact = terms.exact
    ids = np.flatnonzero(subset)
    pred = prediction[ids] + terms.values
    truth = actual[ids] + terms.values
    cost, predicted = (np.linalg.norm(exact.violation(v), axis=1) for v in (truth, pred))
    error = np.linalg.norm((truth - pred) / exact.scales, axis=1)
    real_order, order = (rank_menu(x, motion[ids]) for x in (cost, predicted))
    best, chosen = real_order[0], order[0]
    (hold,) = [i for i, index in enumerate(ids) if edits[index].family == "hold"]
    passes, predicted_passes = (_pass(v, request.terms) for v in (truth, pred))
    opportunity = cost[hold] - cost[best]
    regret = cost[chosen] - cost[best]
    predicted_gain = predicted[hold] - predicted[chosen]
    gain = cost[hold] - cost[chosen]
    if regret > error[chosen] + error[best] + 1e-8 or abs(gain - predicted_gain) > error[chosen] + 1e-8:
        raise ArithmeticError("A finite-change menu bound failed")
    return (
        {
            "size": len(ids),
            "hold": cost[hold],
            "best": cost[best],
            "predicted_best": predicted[chosen],
            "opportunity": opportunity,
            "regret": regret,
            "realized_gain": gain,
            "predicted_gain": predicted_gain,
            "selected_error": error[chosen],
            "random_regret": cost.mean() - cost[best],
            "random_success": passes.mean(),
            "success": bool(passes[chosen]),
            "reachable": bool(passes.any()),
            "predicted_reachable": bool(predicted_passes.any()),
            "hold_success": bool(passes[hold]),
            "selected": edits[ids[chosen]].edit_id,
            "oracle": edits[ids[best]].edit_id,
            "attainable": np.stack([truth.min(0), truth.max(0)]).tolist(),
            "predicted_range": np.stack([pred.min(0), pred.max(0)]).tolist(),
            "best_ties": int((cost <= cost[best] + 1e-9).sum()),
            "top_three": [edits[ids[i]].edit_id for i in order[:3]],
            "actual_three": [edits[ids[i]].edit_id for i in real_order[:3]],
            "top_three_regret": [float(cost[i] - cost[best]) for i in order[:3]],
        },
        cost,
        chosen,
    )


def decisions(model, bank, base, edits, predicted_fields):
    families = np.array([e.family for e in edits])
    motion = np.stack([e.normalized_motion for e in edits])
    tables = {}
    for key in base.request_ids:
        request = model.observations.compiler.parse(bank.requests[key])
        terms = compile_response_terms(model.observations, request, base.fields, base.valid)
        if not terms.measurable:
            continue
        channels = np.any(terms.rows != 0, axis=0)
        valid = np.array([edit.label_valid[channels].all() for edit in edits])
        matrix = terms.rows[:, channels]
        prediction = predicted_fields[:, channels] @ matrix.T
        truth = np.stack([e.field_delta[channels] for e in edits]) @ matrix.T
        for label, subset in (
            ("isolated", valid & np.isin(families, ("position", "power", "hold"))),
            ("all", valid & (families != "reused_mixed")),
        ):
            result, cost, chosen = _decision(terms, request, edits, prediction, truth, motion, subset)
            tables.setdefault(label, []).append((key, result, cost, chosen))
    output = {}
    for name, entries in tables.items():
        output[name] = {"choices": {key: row for key, row, _, _ in entries}}
        if base.population == "dev_magnitude" and len(entries) == 2:
            output[name]["conditional"] = conditional_gain(np.stack([e[2] for e in entries]), [e[3] for e in entries])
    return output


def _permute(base, model, coeff):
    obs = base.observation
    order = np.arange(len(base.members))[::-1].copy()
    permuted = replace(
        obs, members=obs.members[order], shares=obs.shares[:, order], member_ids=tuple(obs.member_ids[i] for i in order)
    )
    output = model.predict(permuted, base.reynolds, base.free[order])
    restored = output[..., np.argsort(order), :]
    delta = np.abs(restored - coeff) / model.observations.scale[None, None, :, None, None]
    return float(delta.max()), restored


def evaluate_menus(bank, model, *, interventions=False, include_fit=True):
    """Compress all policies' comparisons to corresponding edits with no term double-counting."""
    records, arrays = [], defaultdict(list)
    for base in bank.bases:
        diagnostic = base.population == "fit_factual" and base.base_id in bank.fit_diagnostic_ids
        if base.partition != "DEV" and not (include_fit and diagnostic):
            continue
        edits = bank.edits_by_base[base.base_id]
        motions = np.stack([edit.normalized_motion for edit in edits])
        original = model.predict(base.observation, base.reynolds, base.free)
        perm_error, restored = _permute(base, model, original)
        treatments = {"aligned": original, "zero": original * 0.0}
        if interventions and base.partition == "DEV":
            treatments.update(
                {
                    key: model.predict(base.observation, base.reynolds, base.free, intervention=key)
                    for key in ("mask", "shift", "uniform")
                }
            )
            treatments["permuted"] = restored
        for kind, coeff in treatments.items():
            prediction = predict_change(coeff, motions)
            label = {
                "base_id": base.base_id,
                "population": base.population,
                "intervention": kind,
                "permutation_error": perm_error,
                "coefficient_difference": float(np.abs(coeff - original).max()),
                "edit_count": len(edits),
                "offset": sum(len(x) for x in arrays[kind]),
            }
            arrays[kind].append(prediction)
            if base.population in ("dev_magnitude", "dev_joint"):
                label["menus"] = decisions(model, bank, base, edits, prediction)
            records.append(label)
    return records, {key: np.concatenate(value) for key, value in arrays.items()}


def summarize_errors(actual, prediction, scale, parity=0.0):
    actual = np.asarray(actual)
    prediction = np.asarray(prediction)
    error = np.abs(prediction - actual)
    if not len(error):
        return {"n": 0}
    threshold = max(0.01 * scale, 4 * parity)
    neutral = np.abs(actual) <= threshold
    resolved = ~neutral
    confusion = []
    for x in (actual, prediction):
        confusion.append(np.where(np.abs(x) <= threshold, 1, 1 + np.sign(x)).astype(int))
    table = np.bincount(confusion[0] * 3 + confusion[1], minlength=9).reshape(3, 3)
    balanced = None
    if np.all(table.sum(1)[[0, 2]] > 0):
        balanced = float(np.mean(table.diagonal()[[0, 2]] / table.sum(1)[[0, 2]]))
    variance = np.square(prediction - prediction.mean()).sum()
    return {
        "n": len(error),
        "mae": error.mean(),
        "normalized_mae": error.mean() / scale,
        "rmse": np.sqrt(np.square(error).mean()),
        "p90": np.quantile(error, 0.90),
        "sign_threshold": threshold,
        "confusion": table.tolist(),
        "balanced_accuracy": balanced,
        "neutral": int(neutral.sum()),
        "resolvable": int(resolved.sum()),
        "false_motion": int(table[1, [0, 2]].sum()),
        "calibration_slope": float(np.dot(prediction - prediction.mean(), actual - actual.mean()) / variance)
        if variance > 0
        else None,
    }


def opposite_decomposition(edits, prediction, scales):
    """For equal opposite probes, decompose error into odd and even terms before aggregation."""
    grouped = defaultdict(list)
    for i, edit in enumerate(edits):
        if edit.pair_id:
            grouped[edit.pair_id].append(i)
    results = []
    for indices in grouped.values():
        if len(indices) != 2:
            continue
        first, second = (edits[i] for i in indices)
        if np.abs(first.normalized_motion + second.normalized_motion).max() > 1e-10:
            continue
        valid = first.operation_valid & second.operation_valid
        labels = np.stack([first.operation_delta, second.operation_delta])
        errors = (prediction[indices] - labels)[:, valid] / scales[valid]
        if not valid.any():
            continue
        even = np.square(errors.mean(0)).sum()
        odd = np.square((errors[0] - errors[1]) / 2.0).sum()
        total = np.square(errors).sum() / 2.0
        if not np.isclose(even + odd, total, rtol=1e-10, atol=1e-12):
            raise ArithmeticError("Opposite-edit decomposition failed")
        results.append(
            {
                "radius": first.radius,
                "axis": first.axis or first.family,
                "terms": int(valid.sum()),
                "even": even,
                "odd": odd,
                "total": total,
            }
        )
    return results
