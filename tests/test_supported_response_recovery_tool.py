"""Qualification comparisons separate timing from scientific scalar values."""
import json

import pytest

from honf_runtime.supported_response_task import semantic_json_digest
from verify_supported_response_recovery import _compare_supported_rows, _reformat_json_artifact


def test_real_json_reformat_keeps_content_identity_and_scientific_list_order(tmp_path):
    value = {'second_key': {'value': 3.}, 'first_key': [{'field': 'ordered_one'}, {'field': 'ordered_two'}]}
    path = tmp_path / 'qualified_deck.json'
    path.write_text(json.dumps(value))
    receipt = _reformat_json_artifact(path)
    assert receipt['bytes_changed'] and receipt['scientific_content_unchanged']
    assert receipt['scientific_content_sha256'] == semantic_json_digest(value)
    assert json.loads(path.read_text())['first_key'] == value['first_key']


def test_record_comparator_ignores_elapsed_time_and_checks_actual_added_raw_losses():
    original = [{'epoch': '2001', 'train_seconds': '1.2', 'train_losses.supported_response/absolute': '.1',
        'work_counts.supported_response_presentation_seconds': '.01',
        'work_counts.supported_response_raw_observed_difference': '.2',
        'work_counts.supported_response_source_groups': '12'}]
    resumed = [dict(original[0], train_seconds='1.5')]
    resumed[0]['work_counts.supported_response_presentation_seconds'] = '.02'
    failures, _, volatile = _compare_supported_rows(original, resumed, source_epoch=2000)
    assert not failures and len(volatile) == 2
    resumed[0]['work_counts.supported_response_raw_observed_difference'] = '.25'
    failures, _, _ = _compare_supported_rows(original, resumed, source_epoch=2000)
    assert len(failures) == 1 and failures[0]['column'].endswith('raw_observed_difference')
    resumed[0]['work_counts.supported_response_source_groups'] = '11'
    with pytest.raises(AssertionError, match='Structural work count'):
        _compare_supported_rows(original, resumed, source_epoch=2000)
