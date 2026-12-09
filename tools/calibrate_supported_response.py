#!/usr/bin/env python3
"""Measure one shared TRAIN response budget at a literal raw source state."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

try:
    from .relation_anchored_train import build
except ImportError:
    from relation_anchored_train import build
from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.coupled_initialization import _same
from honf_runtime.supported_response_task import semantic_json_digest
from honf_runtime.unified_training import _atomic_json, restore_rng_state


def calibrate(recipe, source_path, output_path, *, device):
    source_path = Path(source_path).expanduser().resolve(strict=True)
    output_path = Path(output_path).expanduser().resolve()
    if output_path.exists():
        raise FileExistsError('Preserve the existing shared TRAIN calibration; use it in every matched child.')
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    source = load_trusted_checkpoint(source_path, map_location='cpu')
    spec = recipe['supported_response']
    epoch = spec.get('calibration_epoch', spec.get('warm_start_epoch') or 10)
    if source.get('epoch') != epoch:
        raise ValueError('Calibrate at the literal completed raw state declared by the supported-response recipe.')
    native = copy.deepcopy(recipe)
    native.pop('supported_response')
    parent = copy.deepcopy(source['experiment_identity']['recipe'])
    parent.pop('supported_response', None)
    for key in ('name', 'storage'):
        if key in parent:
            native[key] = copy.deepcopy(parent[key])
        else:
            native.pop(key, None)
    if native != parent:
        raise ValueError('Shared calibration must preserve the complete source native scientific recipe.')
    model, provider = build(recipe, device=device, resume_payload=source)
    model.load_state_dict(source['model_state_dict'], strict=True)
    provider.load_training_state_dict(source['provider_training_state'])
    restore_rng_state(source['rng_state'], device=device)
    record = provider.calibrate_supported_response(model)
    source_native_state = source['provider_training_state']
    if 'supported_response' in source_native_state:
        source_native_state = source_native_state['native']
    if (not _same(provider.training_state_dict()['native'], source_native_state)
            or not _same({key: value.detach().cpu() for key, value in model.state_dict().items()}, source['model_state_dict'])):
        raise AssertionError('TRAIN gradient calibration changed the protected native/model state.')
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_hash:
        raise AssertionError('The protected source checkpoint changed during calibration.')
    record.update(source_checkpoint=str(source_path), source_sha256=source_hash)
    _atomic_json(output_path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    record = calibrate(json.loads(args.recipe.read_text()), args.source, args.output, device=args.device)
    print(json.dumps({'output': str(args.output), 'source_epoch': record['epoch'],
        'semantic_content_sha256': semantic_json_digest(record),
        'example_ids': record['example_ids'], 'elapsed_seconds': record['elapsed_seconds'],
        'coefficients_by_method': record['coefficients_by_method']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
