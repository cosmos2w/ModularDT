#!/usr/bin/env python3
"""Fit a small optional operating component using the checkpoint's TRAIN reader on CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from relation_anchored_train import build, provider_identity_matches_for_inference

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.operating_component import fit_operating_component
from honf_runtime.unified_training import _atomic_json


def fit_from_checkpoint(checkpoint, *, check_groups=None):
    saved = load_trusted_checkpoint(checkpoint, map_location='cpu')
    recipe = saved['experiment_identity']['recipe']
    if 'factual_response' not in recipe or not recipe['factual_response'].get('enabled', True):
        raise ValueError('Use a checkpoint configured for factual field training.')
    _, provider = build(recipe, device='cpu', resume_payload=saved)
    if not provider_identity_matches_for_inference(
            recipe, saved['experiment_identity']['provider_identity'], dict(provider.identity_payload())):
        raise ValueError('The TRAIN reader differs from the saved checkpoint.')
    binding = getattr(provider, 'factual_observations', None)
    if binding is None:
        return dict(mode='native', reason='No factual TRAIN comparisons.', recipe=recipe['name'])
    fit = fit_operating_component(binding, check_groups=check_groups)
    fit.update(recipe=recipe['name'], binding=binding.identity_payload())
    if fit['mode'] == 'affine_operating':
        qualify = getattr(provider, 'qualify_operating_component', None)
        if qualify is None:
            fit.update(mode='native', reason='No compatible input and output transformation.')
        else:
            qualify(fit, binding.deck['factual_examples'])
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-groups', type=Path,
                        help='Optional JSON list of independent TRAIN groups reserved for checking.')
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error('Use a new path for the fitted component.')
    groups = None if args.check_groups is None else json.loads(args.check_groups.read_text())
    if groups is not None and not isinstance(groups, list):
        parser.error('Expected a JSON list of TRAIN groups.')
    fit = fit_from_checkpoint(args.checkpoint, check_groups=groups)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.output, fit)
    print(fit['mode'], fit.get('reason', fit.get('selected_basis')), args.output)


if __name__ == '__main__':
    main()
