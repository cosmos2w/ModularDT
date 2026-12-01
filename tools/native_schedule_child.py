#!/usr/bin/env python3
"""Initialize a native reader continuation from a supported epoch-1000 state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .relation_anchored_train import build, engine_for
except ImportError:
    from relation_anchored_train import build, engine_for

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.native_schedule_child import (
    child_recipe, initialize_native_schedule_child, validate_source,
)
from honf_runtime.run_layout import RunLayout
from honf_runtime.state_response_storage import prepare_state_response_storage
from honf_runtime.unified_training import _atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Literal supported epoch_1000_model.pt')
    parser.add_argument('--output', type=Path, required=True, help='New empty child run location')
    parser.add_argument('--reader-policy', choices=('sampled_equal_probability', 'dual'), required=True)
    parser.add_argument('--total-epochs', type=int, required=True,
                        help='Execution horizon: 2000 for TRAIN150 or 1100 for the conditional TRAIN600 child')
    parser.add_argument('--name', help='Descriptive child identity; defaults to the output directory name')
    parser.add_argument('--storage-root', type=Path, help='Shared DATA2 output-budget root; defaults to output parent')
    parser.add_argument('--formal-alias', action=argparse.BooleanOptionalAction, default=None,
                        help='Override formal forward-run alias for a TRAIN600 child')
    args = parser.parse_args(argv)
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    validate_source(source_path, source, args.total_epochs)
    recipe = child_recipe(source, args.output, args.reader_policy, name=args.name,
                          storage_root=args.storage_root, formal_alias=args.formal_alias)
    model, provider = build(recipe, device='cpu', resume_payload=source)
    engine = engine_for(recipe, device='cpu', execution_horizon=args.total_epochs)
    provider._round6_sampling_epoch_limit = engine.config.total_epochs
    snapshot = prepare_state_response_storage(recipe, args.output, model, completed_epoch=0,
        stop_after=args.total_epochs, checkpoint_epochs=engine.config.checkpoint_epochs)
    receipt = initialize_native_schedule_child(source_path, args.output, recipe, model, provider, engine)
    _atomic_json(RunLayout(args.output.resolve()).write_path('storage_preparation.json', category='logs'), snapshot)
    print(json.dumps({'output': str(args.output.resolve()), **receipt}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
