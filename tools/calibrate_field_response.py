#!/usr/bin/env python3
"""Calibrate paired field losses once from a completed fresh native prefix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .relation_anchored_train import build
except ImportError:
    from relation_anchored_train import build
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.native_prefix_branch import validate_native_prefix_recipes
from honf_runtime.unified_training import _atomic_json, restore_rng_state


def calibrate(recipe, source_path, output_path, *, device):
    source_path = Path(source_path).expanduser().resolve(strict=True)
    output_path = Path(output_path).expanduser().resolve()
    if source_path.name != 'epoch_0010_model.pt':
        raise ValueError('Calibrate from the literal epoch_0010_model.pt checkpoint.')
    if output_path.exists():
        raise FileExistsError('The shared calibration already exists; retain it for both children.')
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    if source.get('epoch') != 10:
        raise ValueError('Calibration requires a completed epoch-ten native prefix.')
    validate_native_prefix_recipes(source['experiment_identity']['recipe'], recipe)
    if source.get('provider_training_state', {}).get('field_response', {}).get('calibration') is not None:
        raise ValueError('The native prefix must have no previous field-response calibration.')
    model, provider = build(recipe, device=device, resume_payload=source)
    model.load_state_dict(source['model_state_dict'], strict=True)
    provider.load_training_state_dict(source['provider_training_state'])
    restore_rng_state(source['rng_state'], device=device)
    calibration = provider.calibrate_common_prefix(model, epoch=10)
    calibration['source_checkpoint'] = str(source_path)
    _atomic_json(output_path, calibration)
    return calibration


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True, help='Paired child recipe')
    parser.add_argument('--source', type=Path, required=True, help='Literal epoch-ten native checkpoint')
    parser.add_argument('--output', type=Path, required=True, help='New shared calibration JSON')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    result = calibrate(json.loads(args.recipe.read_text()), args.source, args.output, device=args.device)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
