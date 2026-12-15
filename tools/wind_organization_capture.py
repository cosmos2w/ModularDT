#!/usr/bin/env python3
"""Capture one admitted Wind scene's actual organization and query reads.

The source evidence retains the complete three-dimensional geometry, directed
context stages, prepared E-address access and final query trace. A separately
labeled XY layer is exported for the current two-dimensional plotting API; it
is a partial slice and never represents the complete 3D organization.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for relative in ('src', 'Case_ThermalChannel/src', 'Case_WindFarm/src', 'tools'):
    sys.path.insert(0, str(ROOT / relative))

import numpy as np
import torch

from honf_forward_core.interaction_reused_member_routing.organization_response import (
    capture_applied_relationships, contextual_coefficients_trace_request,
)
from thermal_organization_response_diagnostic import _flatten
from thermal_state_response_evaluate import restore_model
from wind_field_response_evaluate import admitted_rows
from windfarm.organization_capture import make_plotter_slice


def _capture_root():
    """Resolve the managed evidence volume separately from the capture layout."""
    data2 = Path('/data2')
    if not data2.is_dir() or not os.path.ismount(data2):
        raise RuntimeError('The /data2 filesystem must be mounted for organization evidence.')
    return (data2 / 'wanglz/ModularDT').resolve()


def _output_paths(output):
    output = Path(output).expanduser().resolve(strict=False)
    if not output.is_relative_to(_capture_root()):
        raise ValueError('Wind organization evidence must remain under the ModularDT DATA2 storage root.')
    if output.suffix != '.json':
        raise ValueError('Use a new .json path for the 3D capture metadata.')
    capture_npz = output.with_suffix('.npz')
    slice_npz = output.with_name(output.stem + '_xy_slice.npz')
    slice_json = slice_npz.with_suffix('.json')
    if any(path.exists() or path.is_symlink() for path in (output, capture_npz, slice_npz, slice_json)):
        raise FileExistsError('Choose new capture and slice output paths; existing evidence is protected.')
    return output, capture_npz, slice_npz, slice_json


def capture(recipe, run, checkpoint, *, device, weights, split, row, queries, z_layer, output):
    """Capture a single selected scene from prescribed inputs and coordinates."""
    if recipe.get('dataset') != 'wind':
        raise ValueError('Wind organization capture requires a Wind recipe.')
    if split not in ('train', 'validation'):
        raise ValueError('Choose an admitted TRAIN or validation row.')
    paths = _output_paths(output)
    requested = np.asarray(queries, dtype=np.float64)
    if (requested.ndim != 2 or requested.shape[1] != 3 or not 1 <= len(requested) <= 64
            or not np.isfinite(requested).all()):
        raise ValueError('Supply 1–64 finite prescribed query positions in rotor diameters.')
    started = time.perf_counter()
    model, provider, saved, checkpoint_path = restore_model(recipe, run, checkpoint, device, weights=weights)
    admitted_rows(provider, recipe, split, (int(row),))
    case = provider.view.run(int(row))
    # This checks support from geometry only and does not request saved fields.
    case.geometry_for_queries(requested)
    model.eval()
    parameter = next(model.parameters())
    if len(requested) > model.core.query_tile_size:
        raise ValueError('A saved query trace must fit within one declared reader tile.')
    with torch.no_grad():
        scene = model.make_scene(case)
        coordinates = torch.as_tensor(requested, device=parameter.device, dtype=parameter.dtype)
        query = model.make_query(scene, coordinates)
        prepared = model.core.prepare(scene, trace_request=contextual_coefficients_trace_request(model.core))
        relationships = capture_applied_relationships(model.core, prepared)
        prediction = model.core.decode(prepared, query, intervention={'read_mode': 'full'}, return_trace=True)
    if parameter.device.type == 'cuda':
        torch.cuda.synchronize(parameter.device)
    if not prediction.trace or any(name not in prediction.trace for name in
                                    ('member_weights_M', 'member_weights_E', 'original_module_ids',
                                     'original_environment_ids')):
        raise ValueError('The reader did not return actual query contributions and original IDs.')
    slice_arrays, slice_metadata = make_plotter_slice(scene, relationships, z_layer=z_layer)
    geometry_names = ('module_coordinates', 'module_ids', 'module_mask', 'module_measure', 'module_features',
                      'module_characteristic_lengths',
                      'environment_coordinates', 'environment_ids', 'environment_mask', 'environment_measure',
                      'environment_features', 'environment_characteristic_lengths', 'operating_features',
                      'coordinate_origin', 'coordinate_scale')
    geometry = {name: getattr(scene, name).detach().clone() for name in geometry_names}
    geometry['query_coordinates'] = query.coordinates.detach().clone()
    geometry['query_ids'] = query.query_ids.detach().clone()
    arrays = {}
    evidence = _flatten({'geometry': geometry, 'context_and_prepared_access': relationships,
                         'final_query_trace': prediction.trace}, arrays)
    output, capture_npz, slice_npz, slice_json = paths
    metadata = {'schema': 'wind_organization_capture_v1', 'case': str(case.case), 'row': int(row),
                'layout_index': int(case.layout_index), 'wind_direction_deg': float(case.wind_direction_deg),
                'partition': split, 'checkpoint': str(Path(checkpoint_path).resolve()),
                'epoch': int(saved['epoch']), 'inference_weights': weights, 'read_mode': 'full',
                'device': str(parameter.device), 'coordinate_units': 'rotor diameters',
                'coordinate_frame': 'wind-relative downstream, crosswind, vertical',
                'rotor_diameter_m': float(case.diameter_m),
                'query_selection': 'Explicit prescribed physical positions; no field-reference selection.',
                'queries_D': requested.tolist(), 'context_relation_direction': 'receiver <- donor',
                'separate_quantities': ['actual contextual gates and per-head coefficients by stage',
                                        'prepared original-member E-address access',
                                        'final original-member query contributions'],
                'physical_targets_used_in_scene_or_query': False, 'fitting_epochs': 0, 'new_solver_calls': 0,
                'prepare_work': dict(prepared.work_counts), 'query_work': dict(prediction.work_counts),
                'capture_arrays': capture_npz.name, 'capture': evidence,
                'plotter_slice': slice_npz.name, 'plotter_slice_metadata': slice_json.name,
                'elapsed_process_seconds': time.perf_counter() - started,
                'interpretation': 'Computational relationships and access, not physical causality. '
                                  'The separate 2D slice omits other E layers.'}
    slice_metadata.update({'case': str(case.case), 'row': int(row), 'partition': split,
                           'epoch': int(saved['epoch']), 'checkpoint': str(Path(checkpoint_path).resolve()),
                           'inference_weights': weights, 'coordinate_units': 'rotor diameters',
                           'capture_source': os.path.relpath(output, slice_json.parent),
                           'directory_provenance': 'Subset of actual prepared E-address rows and original members; '
                                                   'omitted vertical E members are recorded, not renormalized.'})
    output.parent.mkdir(parents=True, exist_ok=True)
    with capture_npz.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    with slice_npz.open('xb') as stream:
        np.savez_compressed(stream, **slice_arrays)
    with slice_json.open('x', encoding='utf-8') as stream:
        json.dump(slice_metadata, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with output.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--checkpoint', default='latest')
    parser.add_argument('--weights', choices=('raw', 'averaged'), default='raw')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--split', choices=('train', 'validation'), required=True)
    parser.add_argument('--row', type=int, required=True, help='One input-selected admitted Wind row')
    parser.add_argument('--query', type=float, nargs=3, action='append', required=True,
                        metavar=('X_D', 'Y_D', 'Z_D'), help='Explicit wind-relative physical query')
    parser.add_argument('--z-layer', type=int, required=True, help='Zero-based E-centre height layer for the XY slice')
    parser.add_argument('--output', type=Path, required=True, help='New 3D capture metadata JSON under DATA2')
    args = parser.parse_args(argv)
    result = capture(json.loads(args.recipe.read_text()), args.run, args.checkpoint,
                     device=args.device, weights=args.weights, split=args.split, row=args.row,
                     queries=args.query, z_layer=args.z_layer, output=args.output)
    print(json.dumps({'row': result['row'], 'epoch': result['epoch'], 'weights': args.weights,
                      'capture': str(args.output), 'xy_slice': result['plotter_slice']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
