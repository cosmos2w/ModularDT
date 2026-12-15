#!/usr/bin/env python3
"""Fork an independent raw-state field-response child without fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .relation_anchored_train import build, engine_for
except ImportError:
    from relation_anchored_train import build, engine_for

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.run_layout import RunLayout
from honf_runtime.scientific_child import (initialize_scientific_child,
    scientific_child_recipe, validate_scientific_child_source)
from honf_runtime.state_response_storage import prepare_state_response_storage
from honf_runtime.unified_training import _atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--total-epochs', type=int, required=True)
    parser.add_argument('--supported-response', type=Path, help='Explicit new scientific attachment JSON')
    parser.add_argument('--name', help='Descriptive scientific identity; defaults to the output directory name')
    args = parser.parse_args(argv)
    source_path = args.source.expanduser().resolve(strict=True)
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    validate_scientific_child_source(source_path, source, args.total_epochs)
    attachment = json.loads(args.supported_response.read_text()) if args.supported_response else None
    recipe = scientific_child_recipe(source, args.output, storage_root=args.storage_root,
                                     supported_response=attachment, name=args.name)
    model, provider = build(recipe, device='cpu', resume_payload=source)
    engine = engine_for(recipe, device='cpu', execution_horizon=args.total_epochs)
    provider._round6_sampling_epoch_limit = engine.config.total_epochs
    storage = prepare_state_response_storage(recipe, args.output, model, completed_epoch=source['epoch'],
        stop_after=args.total_epochs, checkpoint_epochs=engine.config.checkpoint_epochs, fresh_namespace=True)
    receipt = initialize_scientific_child(source_path, args.output, recipe, model, provider, engine)
    _atomic_json(RunLayout(args.output.resolve()).write_path('storage_preparation.json', category='logs'), storage)
    print(json.dumps({'output': str(args.output.resolve()), **receipt}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
