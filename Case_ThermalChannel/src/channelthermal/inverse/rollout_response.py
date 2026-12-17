"""Adapt the matched rollout probes to the original signed-response loss."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from .response_bank import ResponseBank, response_labels
from .response_inputs import stack_batch, training_row
from .transport_geometry import MEMBER_RANGE


def _observed(observation, record):
    """Reconstruct only the field-only public state. Never reuse the source's member reads."""
    fields = np.asarray(record["fields"], dtype=np.float64)
    valid = np.asarray(record["valid"], dtype=bool) & np.isfinite(fields)
    return replace(
        observation,
        members=np.asarray(record["members"], dtype=np.float64),
        fields=fields,
        valid=valid,
        fluid=valid.any(-1),
        native_support=valid.any(-1),
        shares=None,
        module_mass=None,
        environment_mass=None,
        organization_available=None,
    )


def matched_row(bank, menu, physical, width, *, validation=False):
    """Identical family reduction for source and visited states on their common measured support."""
    original = bank.base_by_id[menu["base_id"]]
    if original.population != "fit_protected" or original.reynolds != menu["re"]:
        raise ValueError("Expected a matching protected FIT root")
    base = replace(original, observation=_observed(original.observation, menu["state"]))
    edits = []
    for candidate in menu["candidates"]:
        hold = candidate["kind"] == "hold"
        if not hold and (not candidate["matched"] or bool(candidate["validation"]) != validation):
            continue
        child = _observed(base.observation, candidate)
        target, valid, operation, available = response_labels(base, child)
        if not hold:
            valid &= np.asarray(candidate["response_valid"], dtype=bool)
            available &= np.asarray(candidate["response_operation_valid"], dtype=bool)
        motion = (child.members - base.members) / MEMBER_RANGE
        if hold and (motion.any() or target.any()):
            raise ValueError("A hold must preserve both geometry and observed fields")
        edits.append(
            SimpleNamespace(
                family=candidate["family"],
                normalized_motion=motion,
                label_valid=valid,
                operation_valid=available,
                field_delta=target,
                operation_delta=operation,
            )
        )
    if len(edits) > width:
        raise ValueError("Probe menu exceeds declared tensor width")
    adapter = SimpleNamespace(
        requests=bank.requests,
        operation_matrix=bank.operation_matrix,
        field_scales=bank.field_scales,
        operation_scales=bank.operation_scales,
        edits_by_base={base.base_id: edits},
    )
    pair = dict(zip(("near", "far"), menu["pair"], strict=True))
    if tuple(menu["pair"]) != original.request_ids:
        raise ValueError("Probe bands must match the original FIT source")
    row = training_row(adapter, base, pair, physical, width)
    return row


def pack_rollout_response(original_path, bank_path, physical, configuration, device):
    """Train on inherited FIT + one matched group. Withhold the same actions from every child."""
    from .rollout_bank import iter_menus

    bank = ResponseBank.load(original_path)
    pairs = {pair["base_id"]: pair for pair in bank.fit_pairs}
    menus = [menu for menu in iter_menus(bank_path) if menu["response_group"] in ("root", "visited")]
    groups = {
        group: sorted((m for m in menus if m["response_group"] == group), key=lambda m: m["base_id"])
        for group in ("root", "visited")
    }
    roots = [m["base_id"] for m in groups["root"]]
    if not roots or roots != [m["base_id"] for m in groups["visited"]]:
        raise ValueError("Unpaired root and visited probe records")
    width = max(
        max(len(bank.edits_by_base[key]) for key in pairs),
        max(len(bank.edits_by_base[base.base_id]) for base in bank.bases if base.population == "fit_factual"),
        max(len(menu["candidates"]) for menu in menus),
    )
    factual, paired = [], []
    for base in bank.bases:
        if base.population == "fit_factual":
            factual.append(training_row(bank, base, None, physical, width))
        elif base.population == "fit_protected":
            paired.append(training_row(bank, base, pairs[base.base_id], physical, width))
    if (len(factual), len(paired)) != (351, 410):
        raise ValueError("Original response membership changed")
    if configuration == "Response_Original_Replay_Control":
        paired.extend(training_row(bank, bank.base_by_id[key], pairs[key], physical, width) for key in roots)
    else:
        treatment = "root" if configuration == "Response_Root_Probe_Control" else "visited"
        paired.extend(matched_row(bank, menu, physical, width) for menu in groups[treatment])
    if not all(item["bands_eligible"] for item in paired[-len(roots) :]):
        raise ValueError("Auxiliary slot is missing its pair")
    # Keep the same first/second source decomposition in the diagnostic. Field and operation
    # errors have equal source weight. The two-band diagnostic concerns visited states.
    held = []
    for name, group in groups.items():
        rows = [matched_row(bank, menu, physical, width, validation=True) for menu in group]
        if name == "root":
            for row in rows:
                row["bands_eligible"] = False
                row["band_available"][:] = False
        if not any(row["field_eligible"] for row in rows):
            raise ValueError(f"No held-out response probes for {name}")
        held.append(stack_batch(rows, device))
    train = tuple(stack_batch(rows, device) for rows in (factual, paired))
    masks = tuple({key: rows[key + "_eligible"] for key in ("field", "operation", "bands")} for rows in train)
    receipt = {
        "factual": len(factual),
        "paired_original": len(pairs),
        "extra_slots": len(roots),
        "extra_root_counts": dict(Counter(roots)),
        "max_width": width,
        "held_source": "FIT root",
        "held_paired": "FIT visited",
        "held_eligible": [int(rows["field_eligible"].sum().item()) for rows in held],
    }
    return train, tuple(held), masks, receipt
