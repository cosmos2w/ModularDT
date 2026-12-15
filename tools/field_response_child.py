#!/usr/bin/env python3
"""Initialize an independent continuation of a stopped active field-response run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .relation_anchored_train import build, engine_for
except ImportError:
    from relation_anchored_train import build, engine_for

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.field_response_child import child_recipe, initialize_field_response_child, validate_source
from honf_runtime.run_layout import RunLayout
from honf_runtime.state_response_storage import prepare_state_response_storage
from honf_runtime.unified_training import _atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Stopped checkpoint within the saved source run')
    parser.add_argument('--output', type=Path, required=True, help='New empty child run location')
    parser.add_argument('--difference-multiplier', type=float, choices=(0., 1.), required=True)
    parser.add_argument('--total-epochs', type=int, required=True, help='Child execution horizon')
    parser.add_argument('--name', help='Descriptive child name; defaults to the output directory name')
    parser.add_argument('--storage-root', type=Path, help='Budgeted output root; defaults to output parent')
    parser.add_argument('--query-tile-size', type=int, help='Optional separately qualified execution setting')
    parser.add_argument('--formal-alias', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    validate_source(source_path, source, args.total_epochs)
    recipe = child_recipe(source, args.output, args.difference_multiplier, name=args.name,
                          storage_root=args.storage_root, formal_alias=args.formal_alias,
                          query_tile_size=args.query_tile_size)
    model, provider = build(recipe, device='cpu', resume_payload=source)
    engine = engine_for(recipe, device='cpu', execution_horizon=args.total_epochs)
    provider._round6_sampling_epoch_limit = engine.config.total_epochs
    snapshot = prepare_state_response_storage(recipe, args.output, model, completed_epoch=source['epoch'],
        stop_after=args.total_epochs, checkpoint_epochs=engine.config.checkpoint_epochs, fresh_namespace=True)
    receipt = initialize_field_response_child(source_path, args.output, recipe, model, provider, engine)
    _atomic_json(RunLayout(args.output.resolve()).write_path('storage_preparation.json', category='logs'), snapshot)
    print(json.dumps({'output': str(args.output.resolve()), **receipt}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
