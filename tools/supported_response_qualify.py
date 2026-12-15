#!/usr/bin/env python3
"""Construct and qualify a compact TRAIN-only supported-response deck on CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import shutil
import subprocess
import time

try:
    from .relation_anchored_train import build
except ImportError:
    from relation_anchored_train import build

from honf_runtime.supported_response_bindings import build_train_deck, build_supported_response_binding
from honf_runtime.supported_response_qualification import qualify_deck, add_supported_virtual_inputs
from honf_runtime.unified_training import _atomic_json
from honf_runtime.paths import PROJECT_ROOT
from honf_runtime.reproducibility import source_state_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-count', type=int, default=128)
    parser.add_argument('--seed', type=int, default=19)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    output = args.output.expanduser().resolve()
    root = Path('/data2').resolve()
    if not output.is_relative_to(root) or not root.is_mount():
        raise ValueError('Round numerical evidence must use the mounted DATA2 filesystem.')
    free = shutil.disk_usage(root).free
    budget, temporary, headroom = 256 * 1024**2, 64 * 1024**2, 100 * 1024**3
    if free - budget < headroom:
        raise ValueError('Insufficient DATA2 headroom for the bounded support evidence.')
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'supported_response_deck.json').exists():
        raise FileExistsError('Retain the existing exposure deck; choose a new output for a scientific revision.')
    _atomic_json(output / 'storage_preparation.json', dict(free_bytes_before=free,
        hard_new_bytes_budget=budget, included_peak_temporary_bytes=temporary,
        minimum_free_headroom_bytes=headroom, payloads='compact input-only deck and numeric qualification metrics; no native field copies'))
    recipe = json.loads(args.recipe.read_text())
    _, provider = build(recipe, device='cpu')
    built = time.perf_counter()
    deck = build_train_deck(provider, sample_count=args.sample_count, seed=args.seed)
    deck['artifact_path'] = str(output / 'supported_response_deck.json')
    binding = build_supported_response_binding(provider, deck)
    print(json.dumps(dict(stage='inputs_discovered', sources=len(deck['inputs']),
        factual_examples=len(deck['factual_examples']), repeated_inputs=len(deck['repeated_input_examples']))), flush=True)
    result = qualify_deck(binding, deck, seed=args.seed,
        progress=lambda row: print(json.dumps(dict(stage='grouped_cross_fit', **row)), flush=True))
    add_supported_virtual_inputs(binding, deck, result)
    result['cost'] = dict(provider_build_seconds=built - started, total_elapsed_seconds=time.perf_counter() - started,
        process_cpu_seconds=time.process_time(), maximum_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        device='CPU only; no predictor inference or optimizer update')
    result['source_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    result['source_state'] = source_state_snapshot(PROJECT_ROOT)
    snapshot = output / 'source_snapshot'
    for relative in ('src/honf_runtime/supported_response_bindings.py',
                     'src/honf_runtime/supported_response_estimator.py',
                     'src/honf_runtime/supported_response_qualification.py',
                     'tools/supported_response_qualify.py'):
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / relative, destination)
    result['source_snapshot'] = str(snapshot)
    _atomic_json(output / 'support_qualification.json', result)
    _atomic_json(output / 'supported_response_deck.json', deck)
    files = [path for path in output.iterdir() if path.is_file()]
    _atomic_json(output / 'storage_receipt.json', dict(retained_files=[dict(name=path.name, bytes=path.stat().st_size) for path in files],
        retained_bytes=sum(path.stat().st_size for path in files), free_bytes_after=shutil.disk_usage(root).free,
        temporary_files_created=0, removed_files=0, removed_bytes=0))
    print(json.dumps(dict(stage='complete', deck=str(output / 'supported_response_deck.json'),
        summaries=result['summaries'], supported_requests=result['supported_pseudo_requests'],
        retained_estimates=result['retained_estimated_examples'], elapsed_seconds=result['cost']['total_elapsed_seconds'])), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
