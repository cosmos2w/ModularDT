"""Capture the qualified full-access reader at explicitly permitted training inputs."""

import argparse
import json
from pathlib import Path

from channelthermal.inverse.multiregion_capture import capture_states, fit_states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--ledger", required=True, type=Path)
    p.add_argument("--quota", type=int, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--visited-only", action="store_true")
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    keys = fit_states(plan) if not args.visited_only else [
        key for key, state in plan["states"].items()
        if state["role"] == "learning" and "visited" in key and "quarantine" not in state
    ]
    print(capture_states(plan, keys, args.output, device=args.device, ledger=args.ledger,
                         quota=args.quota, batch_size=args.batch_size))


if __name__ == "__main__":
    main()
