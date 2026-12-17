"""Aggregate perturbations within physical families, bases and owner geometries."""

from collections import defaultdict

import numpy as np

from .assembly_bank import FIELD_CHANNELS
from .response_bank import OPERATION_SUPPORTS
from .response_menu import opposite_decomposition, summarize_errors


def by_owner(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        for owner in row["owners"]:
            grouped[owner].append(row[field])
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def interval(rows, field):
    values = np.array(list(by_owner(rows, field).values()))
    if not len(values):
        return None
    sample = np.random.default_rng(20261220).choice(values, size=(2000, len(values)))
    return {
        "owners": len(values),
        "mean": float(values.mean()),
        "interval": np.quantile(sample.mean(1), [0.025, 0.975]).tolist(),
        "request_mean": float(np.mean([row[field] for row in rows])),
    }


def paired_difference(reference, candidate, key):
    if [row["base_id"] for row in candidate] != [row["base_id"] for row in reference]:
        raise ValueError("Paired response diagnostics do not share ordered bases")
    rows = [
        {"owners": row["owners"], "delta": ref[key] - row[key]} for ref, row in zip(reference, candidate, strict=True)
    ]
    delta = np.array([row["delta"] for row in rows])
    return dict(
        interval(rows, "delta"),
        wins=int((delta > 1e-9).sum()),
        losses=int((delta < -1e-9).sum()),
        ties=int((np.abs(delta) <= 1e-9).sum()),
        owners_improved=sum(x > 1e-9 for x in by_owner(rows, "delta").values()),
    )


def _menu_summary(rows, menu):
    choices = [action for row in rows for action in row[menu]["choices"].values()]
    conditional = [row[menu]["conditional"] for row in rows if "conditional" in row[menu]]

    def summarize(group):
        if not group:
            return {"n": 0}
        total = sum(item["opportunity"] for item in group)
        return dict(
            n=len(group),
            **{
                key: float(np.mean([item[key] for item in group]))
                for key in (
                    "regret",
                    "opportunity",
                    "realized_gain",
                    "predicted_gain",
                    "random_regret",
                    "random_success",
                    "selected_error",
                    "best",
                    "hold",
                )
            },
            captured=sum(item["realized_gain"] for item in group) / total if total else None,
            near_best=sum(bool(item["regret"] <= 0.01) for item in group),
            tied=sum(item["best_ties"] > 1 for item in group),
            top_three=sum(min(item["top_three_regret"]) <= 0.01 for item in group),
            **{
                key: sum(item[key] for item in group)
                for key in ("success", "reachable", "predicted_reachable", "hold_success")
            },
            false_reachable=sum(item["predicted_reachable"] and not item["reachable"] for item in group),
            missed_reachable=sum(item["reachable"] and not item["predicted_reachable"] for item in group),
        )

    informative = [c for c in conditional if c["opportunity"] > 0.01]
    opportunity = sum(c["opportunity"] for c in informative)
    gain = sum(c["gain"] for c in informative)
    return {
        "all": summarize(choices),
        "opportunity": summarize([item for item in choices if item["opportunity"] > 0.01]),
        "conditional": {
            "informative": len(informative),
            "shared": sum(c["shared_best"] for c in conditional),
            "same_action": sum(c["same_action"] for c in conditional),
            "wins": sum(c["gain"] > 1e-9 for c in informative),
            "losses": sum(c["gain"] < -1e-9 for c in informative),
            "gain": gain,
            "opportunity": opportunity,
            "captured": gain / opportunity if opportunity else None,
            "swapped_penalty": sum(c["swapped_penalty"] for c in conditional),
        },
    }


def _signed(groups, parity, scales):
    summary = {}
    for label, values in groups.items():
        if not values:
            summary[label] = {"n": 0}
            continue
        truth, predicted, indices = np.array(values).T
        indices = indices.astype(int)
        sizes = scales[indices]
        result = summarize_errors(truth / sizes, predicted / sizes, 1.0, np.max(parity[indices] / sizes))
        if len(np.unique(indices)) == 1:
            i = indices[0]
            result["physical"] = summarize_errors(truth, predicted, scales[i], parity[i])
        summary[label] = result
    return summary


def review_menus(bank, records, arrays, parity):
    """The primary error counts each physical operation only once before evaluating target bands."""
    pair_for = {r["base_id"]: r for r in bank.dev_pairs}
    parity = np.asarray(parity)
    output = {}
    for kind, predictions in arrays.items():
        signed, fields, decisions, even = (defaultdict(list) for _ in range(4))
        primary = []
        for row in records:
            if row["intervention"] != kind:
                continue
            base = bank.base_by_id[row["base_id"]]
            edits = bank.edits_by_base[base.base_id]
            start = row["offset"]
            prediction = predictions[start : start + len(edits)]
            operations = prediction.reshape(len(edits), -1) @ bank.operation_matrix.reshape(6, -1).T
            section = base.population
            if section == "fit_factual":
                for entry in opposite_decomposition(edits, operations, bank.operation_scales):
                    for key in ("all", str(entry["radius"]), entry["axis"]):
                        even[key].append(entry)
            if "menus" in row:
                decisions[section].append(row["menus"])
            measured = np.array([e.family != "hold" for e in edits])
            actual = np.stack([e.operation_delta for e in edits])
            valid = np.stack([e.operation_valid for e in edits]) & measured[:, None]
            field_mask = np.stack([e.label_valid for e in edits]) & measured[:, None, None]
            field_delta = np.stack([e.field_delta for e in edits])
            for i, channel in enumerate(FIELD_CHANNELS):
                mask = field_mask[..., i]
                fields[f"{section}/{channel}"].append((field_delta[..., i][mask], prediction[..., i][mask], i))
            for i in range(6):
                signed[f"{section}/all_valid_operations/{i}"].extend(
                    (actual[j, i], operations[j, i], i) for j in np.flatnonzero(valid[:, i])
                )
            if section != "dev_magnitude":
                continue
            pair = pair_for[base.base_id]
            i = pair["stencil"]
            channel = FIELD_CHANNELS[OPERATION_SUPPORTS[i][-1]]
            norm = bank.operation_scales[i]
            grouped = defaultdict(list)
            for j in np.flatnonzero(valid[:, i]):
                edit = edits[j]
                for key in (
                    "primary",
                    channel,
                    f"operation/{i}",
                    f"axis/{edit.axis or edit.family}",
                    f"radius/{edit.radius}",
                    f"operation/{i}/{edit.axis or edit.family}",
                ):
                    signed[key].append((actual[j, i], operations[j, i], i))
                grouped[edit.family].append(abs(actual[j, i] - operations[j, i]) / norm)
            actions = list(row["menus"]["all"]["choices"].values())
            primary.append(
                {
                    "base_id": base.base_id,
                    "owners": pair["held_groups"],
                    "channel": channel,
                    "stencil": i,
                    "mae": float(np.mean([np.mean(v) for v in grouped.values()])),
                    "regret": float(np.mean([a["regret"] for a in actions])),
                    "chosen": [a["selected"] for a in actions],
                    "opportunity": float(np.mean([a["opportunity"] for a in actions])),
                    "conditional": row["menus"]["all"]["conditional"],
                }
            )
        errors = {}
        for key, values in fields.items():
            truth, predicted, indices = zip(*values)
            errors[key] = summarize_errors(
                np.concatenate(truth), np.concatenate(predicted), bank.field_scales[indices[0]]
            )
        energy = {}
        for label, values in even.items():
            total = sum(r["total"] for r in values)
            partial = sum(r["even"] for r in values)
            energy[label] = {
                "pairs": len(values),
                "terms": sum(r["terms"] for r in values),
                "even": partial,
                "total": total,
                "fraction": partial / total if total else None,
            }
        output[kind] = {
            "primary": primary,
            "mae": interval(primary, "mae"),
            "regret": interval(primary, "regret"),
            "by_channel": {
                name: interval([r for r in primary if r["channel"] == name], "mae")
                for name in {r["channel"] for r in primary}
            },
            "signed": _signed(signed, parity, bank.operation_scales),
            "fields": errors,
            "even": energy,
            "decisions": {
                pop: {key: _menu_summary(rows, key) for key in ("all", "isolated")} for pop, rows in decisions.items()
            },
            "max_tensor_difference": max(r["coefficient_difference"] for r in records if r["intervention"] == kind),
        }
    return output
