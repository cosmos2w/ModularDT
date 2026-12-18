"""Create one training and internal-monitor tensor table for all R7 configurations."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

from channelthermal.inverse.multiregion_training_bank import pack_training

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("combined", "capture", "public", "construction", "visited", "output"):
        parser.add_argument(key, type=Path)
    pack_training(**vars(parser.parse_args()))
