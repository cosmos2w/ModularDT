"""Inference-only identity handling for replayed full Wind cache bindings."""
import copy

import pytest

from honf_runtime.unified_training import _resume_identity_amendment
from tools.relation_anchored_train import provider_identity_matches_for_inference


def replayed_identity(fingerprint):
    train = list(range(420))
    original = 'a' * 64
    train_hash = 'b' * 64
    manifest_hash = 'c' * 64
    transform = {'mode': 'explicit_saved_transform_exact_full_train_replay',
                 'dataset_fingerprint': fingerprint, 'saved_dataset_fingerprint': original,
                 'cache_file_sha256': 'd' * 64, 'source_rows': 420, 'samples_per_row': 8192,
                 'training_rows_sha256': train_hash, 'cache_file': '/verified/transform.json'}
    scales = {'mode': 'explicit_saved_calibration_exact_train_panel_replay',
              'dataset_fingerprint': fingerprint, 'saved_dataset_fingerprint': original,
              'cache_file_sha256': 'e' * 64, 'cache_file': '/verified/scales.json',
              'all_other_cache_key_fields_equal': True, 'all_nonvolatile_calibration_fields_equal': True}
    return {'dataset': 'WindFarm', 'train_rows': train, 'validation_rows': list(range(420, 510)),
            'train_row_indices_sha256': train_hash, 'subset_manifest_sha256': manifest_hash,
            'normalizer_and_background_source': {'transform_cache_binding': transform,
                                                  'normalizer': {'mean': [1]},
                                                  'background_profile': {'mean': [2]}},
            'objective': {'scale_cache_identity': scales, 'component_scales_mps': {'volume': [1, 2, 3]},
                          'scale_calibration': {'training_rows_sha256': train_hash,
                                                'training_fingerprint': manifest_hash,
                                                'calibration_row_indices': [1, 2, 3],
                                                'target_sample_sha256': 'f' * 64}},
            'other_identity': {'native_sampling': 'same'}}


def test_replayed_fingerprint_change_is_inference_only_and_does_not_mutate_identity():
    recipe = {'dataset': 'wind', 'schema': 'wind_relation_anchored_r15_2_v2', 'protocol': 'full_train1000'}
    old, new = replayed_identity('1' * 64), replayed_identity('2' * 64)
    snapshots = copy.deepcopy((old, new))
    assert provider_identity_matches_for_inference(recipe, old, new)
    assert (old, new) == snapshots
    with pytest.raises(ValueError, match='Checkpoint identity'):
        _resume_identity_amendment({'provider_identity': old}, {'provider_identity': new})
    assert provider_identity_matches_for_inference({**recipe, 'schema': 'wind_relation_anchored_v1'}, old, new)
    assert not provider_identity_matches_for_inference({**recipe, 'protocol': 'development'}, old, new)


@pytest.mark.parametrize('field', [
    'one_fingerprint', 'source_fingerprint', 'transform_cache', 'scale_cache', 'transform_value',
    'scale_value', 'calibration', 'manifest', 'membership', 'transform_replay', 'scale_replay', 'extra_change',
])
def test_fingerprint_allowance_rejects_changed_data_and_missing_replay_evidence(field):
    recipe = {'dataset': 'wind', 'schema': 'wind_relation_anchored_v1', 'protocol': 'full_train1000'}
    old, new = replayed_identity('1' * 64), replayed_identity('2' * 64)
    transform = new['normalizer_and_background_source']['transform_cache_binding']
    objective = new['objective']
    scales = objective['scale_cache_identity']
    if field == 'one_fingerprint':
        scales['dataset_fingerprint'] = '3' * 64
    elif field == 'source_fingerprint':
        transform['saved_dataset_fingerprint'] = scales['saved_dataset_fingerprint'] = '3' * 64
    elif field == 'transform_cache':
        transform['cache_file_sha256'] = '3' * 64
    elif field == 'scale_cache':
        scales['cache_file_sha256'] = '3' * 64
    elif field == 'transform_value':
        new['normalizer_and_background_source']['normalizer']['mean'][0] = 9
    elif field == 'scale_value':
        objective['component_scales_mps']['volume'][0] = 9
    elif field == 'calibration':
        objective['scale_calibration']['target_sample_sha256'] = '3' * 64
    elif field == 'manifest':
        new['subset_manifest_sha256'] = '3' * 64
    elif field == 'membership':
        new['train_rows'][0] = 600
    elif field == 'transform_replay':
        transform['mode'] = 'unverified'
    elif field == 'scale_replay':
        scales['all_nonvolatile_calibration_fields_equal'] = False
    elif field == 'extra_change':
        new['other_identity']['native_sampling'] = 'changed'
    assert not provider_identity_matches_for_inference(recipe, old, new)
