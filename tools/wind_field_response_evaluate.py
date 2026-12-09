#!/usr/bin/env python3
"""Evaluate admitted Wind rows and compatible layout differences in physical units."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time

try:
    from .thermal_state_response_evaluate import restore_model
except ImportError:
    from thermal_state_response_evaluate import restore_model

import numpy as np
import torch

from honf_runtime.unified_training import _atomic_json
from windfarm.training.field_response import WindFieldResponseObjective


def bind_test_assessment(provider, *, catalogue_cache=None):
    """Use the sealed source TEST membership with the native evaluation stream.

    A shallow inference-only copy leaves the fit provider's partitions and its
    prebuilt TRAIN/VALID geometry policy intact. Callers evaluating several
    frozen checkpoints can pass the same bounded in-memory TEST geometry cache.
    """
    from windfarm.workflows.joint_forward import NativeRoleCatalogueCache

    rows = tuple(map(int, provider.manifest['test_row_indices']))
    layouts = provider.view.metadata['layout_index']
    train_valid = set(map(int, provider.train_rows)) | set(map(int, provider.validation_rows))
    test_layouts = {int(layouts[i]) for i in rows}
    if (len(rows) != 90 or len(set(rows)) != len(rows) or len(test_layouts) != 30
            or any(sum(layouts[i] == layout for i in rows) != 3 for layout in test_layouts)
            or set(rows) & train_valid or test_layouts & {int(layouts[i]) for i in train_valid}):
        raise ValueError('TEST requires the original 90 distinct rows in 30 disjoint layout groups.')
    bound = copy.copy(provider)
    bound.validation_rows = np.asarray(rows, dtype=np.int64)
    bound.evaluation_validation_rows = rows
    bound._validation_row_set = frozenset(rows)
    bound.catalogue_cache = (catalogue_cache if catalogue_cache is not None else
                             NativeRoleCatalogueCache(max_cached_bytes=24 * 1024**3))
    return bound, rows


def admitted_rows(provider, recipe, split, requested=None, *, all_validation=False):
    if split not in ('train', 'validation'):
        raise ValueError('TRAIN/VALID row selection requires a declared native split.')
    available = tuple(map(int, provider.train_rows if split == 'train' else provider.validation_rows))
    configured = recipe.get('evaluation_train_rows' if split == 'train' else 'evaluation_validation_rows')
    if all_validation and (split != 'validation' or requested is not None):
        raise ValueError('Complete validation requires the validation split and no explicit rows.')
    full_validation = split == 'validation' and (all_validation or recipe.get('validation_membership') == 'full')
    limit = 9 if split == 'train' and len(available) == 72 else math.ceil(.1 * len(available))
    default = available if full_validation else (configured if configured is not None else available[:limit])
    rows = tuple(map(int, requested if requested is not None else default))
    if (not rows or len(set(rows)) != len(rows) or not set(rows) <= set(available)
            or (not full_validation and len(rows) > limit)):
        raise ValueError('Declare a unique approximately 10% input-selected panel within the source split.')
    if not full_validation and configured is not None and not set(rows) <= set(map(int, configured)):
        raise ValueError('Requested rows exceed the saved profile evaluation panel.')
    return rows


def pair_summary(evidence):
    mask = np.asarray(evidence['shared_valid'], dtype=bool)
    mass = np.asarray(evidence['normalized_mass'], dtype=np.float64)
    reference = np.asarray(evidence['references_mps'], dtype=np.float64)
    change = np.where(mask, np.where(mask, reference[1], 0.) - np.where(mask, reference[0], 0.), 0.)
    zero_rmse = np.sqrt(np.sum(change ** 2 * mass, axis=0))
    channels = {}
    for index, name in enumerate(('Ux', 'Uy', 'Uz')):
        valid = bool(mask[:, index].any())
        channels[name] = {'available': valid, 'valid_positions': int(mask[:, index].sum()), 'unit': 'm/s'}
        if valid:
            channels[name].update(
                original_state_rmse_mps=float(evidence['state_rmse_mps'][0, index]),
                changed_state_rmse_mps=float(evidence['state_rmse_mps'][1, index]),
                change_rmse_mps=float(evidence['change_rmse_mps'][index]),
                zero_change_rmse_mps=float(zero_rmse[index]))
    return {'pair': list(evidence['pair']), 'positions': int(evidence['positions']),
            'channels': channels, 'absolute_normalized_mse': evidence['absolute_normalized'],
            'difference_normalized_mse': evidence['difference_normalized'],
            'neural_queries': evidence['neural_queries'], 'interpolation_terms': evidence['interpolation_terms'],
            'frame': evidence['frame'], 'physical_reference': evidence['physical_reference'],
            'interpretation': 'Same-direction natural layout differences; all changed layout inputs are retained. This does not isolate a turbine displacement.'}


def evaluate(recipe, run, checkpoint, *, device, weights, split, rows=None, pairs=(), output,
             export_row=None, export_pair=None, response_only=False, all_validation=False, test_cache=None):
    started = time.perf_counter()
    model, provider, saved, path = restore_model(recipe, run, checkpoint, device, weights=weights)
    if recipe.get('dataset') != 'wind':
        raise ValueError('This evaluator requires a Wind profile.')
    native_split = split
    if split == 'test':
        if recipe.get('protocol') != 'full_train1000' or rows is not None or all_validation:
            raise ValueError('Source TEST assessment uses the entire original full-protocol split.')
        provider, selected = bind_test_assessment(provider, catalogue_cache=test_cache)
        native_split = 'validation'  # same Q4096 role law and case-keyed observation stream
    else:
        selected = admitted_rows(provider, recipe, split, rows, all_validation=all_validation)
    if all_validation and hasattr(provider, 'evaluation_validation_rows'):
        # This is an inference-only provider. Keep the saved recipe and its
        # historical training/selector records untouched.
        provider.evaluation_validation_rows = tuple(map(int, provider.validation_rows))
    pairs = tuple(tuple(map(int, pair)) for pair in pairs)
    if any(len(pair) != 2 or not set(pair) <= set(selected) for pair in pairs) or len(set(pairs)) != len(pairs):
        raise ValueError('Response pairs must be unique and lie within the admitted panel.')
    if response_only and not pairs:
        raise ValueError('Response-only evaluation requires at least one admitted pair.')
    if response_only and export_row is not None:
        raise ValueError('Response-only evaluation cannot export a native row.')
    if export_row is not None and export_row not in selected:
        raise ValueError('The exported row must belong to the admitted panel.')
    if export_pair is not None and tuple(export_pair) not in pairs:
        raise ValueError('The exported pair must belong to the admitted response pairs.')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    companions = []
    if export_row is not None:
        companions.append(output.with_name(output.stem + f'_row_{export_row}.npz'))
    if export_pair is not None:
        companions.append(output.with_name(output.stem + f'_pair_{export_pair[0]}_{export_pair[1]}.npz'))
    for file in companions:
        if file.exists():
            raise FileExistsError(file)
    parameter_device = next(model.parameters()).device
    if parameter_device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(parameter_device)
    # Historical profiles retain their original producer. Only native panel
    # evaluation needs the declared Q4096 and batch4 workload.
    if not response_only:
        provider.validation_query_count = 4096
        provider.validation_microbatch_cases = 4
        provider.primary_queries = 4096
    records, exports = [], []
    model.eval()
    native = None
    if not response_only:
        with torch.no_grad():
            for batch in provider.native_evaluation_batches(native_split, selected, microbatch_size=4):
                scene = provider.make_scene(batch.scene_inputs)
                predictions, auxiliary = provider.predict_native(model, scene, batch.receivers,
                    model.architecture, 'joint', epoch=saved['epoch'])
                records.append(provider.validation_metrics(predictions, batch.targets, auxiliary))
                if export_row is not None and export_row in batch.case_keys:
                    index = tuple(batch.case_keys).index(export_row)
                    file = output.with_name(output.stem + f'_row_{export_row}.npz')
                    reference = np.asarray(batch.targets.velocity_mps)[index]
                    np.savez_compressed(file,
                        coordinates_D=batch.receivers.coordinates_D[index],
                        prediction_mps=predictions.main_mps[index].cpu().numpy(),
                        reference_mps=reference,
                        finite_reference_mask=np.isfinite(reference),
                        role_ids=predictions.role_ids[index].cpu().numpy(),
                        native_ids=batch.receivers.flat_indices[index],
                        module_ids=batch.scene_inputs[index].module_ids,
                        module_centers_D=batch.scene_inputs[index].module_centers_D)
                    exports.append(str(file))
        native = dict(provider.reduce_native_metrics(records, expected_rows=selected))
        for role, metrics in native['roles'].items():
            values = np.asarray([row['roles'][role]['vector_rmse_mps'] for row in native['rows']])
            metrics['vector_rmse_mps_p90'] = float(np.quantile(values, .9))
    objective = None if split == 'test' else getattr(provider, 'wind_field_response_objective', None)
    if pairs and objective is None:
        objective = WindFieldResponseObjective(provider)
    natural = []
    for pair in pairs:
        evidence = objective.evaluate_pair(model, pair)
        summary = pair_summary(evidence)
        summary['prescribed_inputs'] = []
        for row in pair:
            case = provider.view.run(row)
            native_scene = model.make_scene(case)
            summary['prescribed_inputs'].append(
                {'row': row, 'layout_index': case.layout_index,
                 'wind_direction_deg': case.wind_direction_deg,
                 'module_ids': native_scene.module_ids[0].detach().cpu().tolist(),
                 'module_present': case.module_present.tolist(),
                 'module_centers_D': case.module_centers.tolist(),
                 'module_features': case.module_features.tolist(),
                 'prescribed_operating_features': case.global_context.tolist()})
        natural.append(summary)
        if export_pair is not None and pair == tuple(export_pair):
            file = output.with_name(output.stem + f'_pair_{pair[0]}_{pair[1]}.npz')
            np.savez_compressed(file, **{key: evidence[key] for key in (
                'coordinates_m', 'predictions_mps', 'references_mps', 'source_valid', 'shared_valid', 'normalized_mass')})
            exports.append(str(file))
    if parameter_device.type == 'cuda':
        torch.cuda.synchronize(parameter_device)
    result = {'checkpoint': str(path), 'epoch': saved['epoch'], 'inference_weights': weights,
              'split': split, 'panel_rows': list(selected), 'query_count_per_row': 0 if response_only else 4096,
              'native_evaluated': not response_only,
              'native_query_count': 0 if response_only else len(selected) * 4096,
              'evaluation_batch_size': None if response_only else 4, 'native': native, 'natural_response': natural,
              'exports': exports, 'elapsed_process_seconds': time.perf_counter()-started,
              'device': str(parameter_device), 'physical_reference': 'saved CFD velocity fields; no new solves',
              'sampling': ('Admitted rows and declared pairs; finite shared valid positions with saved volume weights; no native-role sampling'
                           if response_only else
                           ('Complete declared validation membership; ' if len(selected) == len(provider.validation_rows)
                            and split == 'validation' else 'Input-selected evaluation rows; ')
                           + 'native five-role weighted draws with replacement'),
              'design': 'No Wind design-success claim or new design search'}
    if split == 'test':
        result.update(test_geometry_cache=provider.catalogue_cache.summary(),
                      sampling='Complete disjoint source TEST90, original coordinates, native Q4096 five-role validation draws.',
                      inference_partition='test')
    if export_row is not None:
        result['native_row_export_validity'] = {
            'array': 'finite_reference_mask',
            'definition': 'Per-draw, per-component np.isfinite(reference_mps); native sampling rejects nonfinite sampled targets.',
            'separate_solid_fluid_mask': 'Not supplied by the native sampled-row export.',
        }
    if parameter_device.type == 'cuda':
        result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(parameter_device)
        result['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(parameter_device)
    _atomic_json(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--checkpoint', default='latest')
    parser.add_argument('--weights', choices=('raw', 'averaged'), default='raw')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--split', choices=('train', 'validation', 'test'), default='validation',
                        help='Use test only after TRAIN/VALID nominations and assessment prescriptions are fixed.')
    parser.add_argument('--rows', type=int, nargs='+')
    parser.add_argument('--all-validation', action='store_true',
                        help='Evaluate the complete declared validation membership, including for historical narrow-panel runs.')
    parser.add_argument('--pair', type=int, nargs=2, action='append', default=[])
    parser.add_argument('--export-row', type=int)
    parser.add_argument('--export-pair', type=int, nargs=2)
    parser.add_argument('--response-only', action='store_true',
                        help='Evaluate declared pairs without repeating native panel predictions.')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    result = evaluate(json.loads(args.recipe.read_text()), args.run, args.checkpoint, device=args.device,
        weights=args.weights, split=args.split, rows=args.rows, pairs=args.pair, output=args.output,
        export_row=args.export_row, export_pair=args.export_pair, response_only=args.response_only,
        all_validation=args.all_validation)
    print(json.dumps({'output': str(args.output), 'epoch': result['epoch'],
                      'inference_weights': args.weights,
                      'field_score': None if result['native'] is None else result['native']['field_score']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
