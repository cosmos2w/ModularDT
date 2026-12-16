#!/usr/bin/env python3
"""Summarize a matched Thermal review using saved outcomes and measured process times."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "Case_ThermalChannel/src")]

from channelthermal.inverse.transport_data import TransportData
from channelthermal.inverse.transport_metrics import (
    assessment_method,
    compare_assessment,
    load_assessment_records,
    summarize_assessment,
)
from channelthermal.inverse.transport_panels import prepare_panels
from channelthermal.inverse.transport_service import service_profiles, stage_response

from honf_inverse_core.assembly.transport_network import CONFIGURATIONS
from honf_runtime.training_output import _atomic_json


def summarize(data, directory, epoch):
    panels = prepare_panels(data)
    files = sorted(directory.glob("*/shard_*.jsonl.gz"))
    if not files:
        raise ValueError("No dense assessment outcomes found")
    receipts = []
    for file in files:
        receipt = json.loads(file.with_suffix(".receipt.json").read_text())
        if receipt["rows"] != receipt["shard_scheduled"] or receipt["epoch"] != epoch:
            raise ValueError(f"Wrong review age or incomplete shard at {file}")
        receipts.append(receipt)
    records = load_assessment_records(files)
    if len(records) != sum(row["rows"] for row in receipts):
        raise ValueError("Assessment records do not match the declared receipts")
    results = summarize_assessment(panels, records, epoch, data=data)
    labels = [f"{name}/transport" for name in CONFIGURATIONS]
    measured = results["methods"]
    results["comparisons"] = []
    for reference, candidate in combinations(labels, 2):
        if candidate not in measured or reference not in measured:
            continue
        comparisons = ["primary"] if epoch == 100 else ["primary", "magnitude", "joint", "reversal"]
        if epoch == 1000:
            comparisons += ["reserved"]
        for panel in comparisons:
            results["comparisons"].append(compare_assessment(results, candidate, reference, panel))
    if epoch == 1000:
        results["service"] = service_profiles(panels, records)
    summaries = {}
    for label in labels:
        if label not in measured:
            continue
        rows = [
            row
            for row in records
            if assessment_method(row) == label
            and row["draw"] == 0
            and row["family"] in ("broad", "magnitude", "joint", "reserved")
        ]
        first = measured[label]["budgets"]["terminal_first"]
        overview = {name: table["hits"] for name, table in first.items() if "hits" in table}
        overview.update(
            initial=first["primary"]["initial_passes"],
            broken=first["primary"]["passes_lost"],
            rescued=first["primary"]["misses_rescued"],
            calls=sum(row["calls"] for row in rows),
        )
        if epoch >= 500:
            overview.update(
                pairs=first["magnitude"]["pairs"]["both_passed"], reversals=first["reversal"]["both_passed"]
            )
        summaries[label] = overview
        details = stage_response(rows, data.scales.field_std)
        if details:
            _atomic_json(directory / f"{measured[label]['configuration']}_responses.json", details, indent=None)
    results["policy_overview"] = summaries
    results["costs"] = {
        field: sum(row[field] for row in receipts)
        for field in ("rows", "calls", "elapsed_seconds", "cpu_seconds", "model_loading_seconds")
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("round1-root", "round2-support-root", "round3-root", "directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--epoch", choices=(100, 500, 1000), type=int, required=True)
    args = parser.parse_args()
    data = TransportData(args.round1_root, args.round2_support_root, args.round3_root)
    result = summarize(data, args.directory, args.epoch)
    _atomic_json(args.directory / "summary.json", result, indent=None)
    print(json.dumps({k: result[k] for k in ("policy_overview", "costs")}, indent=2))


if __name__ == "__main__":
    main()
