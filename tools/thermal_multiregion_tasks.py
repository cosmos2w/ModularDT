"""Construct requests offline, keeping witnesses out of the public inference payload."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

from channelthermal.inverse.multiregion_dataset import create_ledgers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "physical", "public", "private"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = create_ledgers(**vars(args))
    print(result["role_counts"], result["blocks"], result["audit"])
