"""Observed TRAIN scenes with both changed member positions and changed loads."""
import pytest

from honf_runtime.supported_response_estimator import discover_joint_pairs, discover_operating_pairs
from honf_runtime.supported_response_task import SupportedResponseSampler

POSITIONS = ('member_x', 'member_y')
LOADS = ('member_heat_power',)


def scene(key, *, offset=0., count=2, controls=(100., .01), compatibility='same domain', group=None):
    return {
        'id': key, 'native_key': key, 'group_id': group or f'layout_{key}', 'assembly_id': f'assembly_{key}',
        'source_partition': 'train', 'compatibility': compatibility,
        'record_columns': [*POSITIONS, *LOADS], 'record_units': ['length', 'length', 'power'],
        'member_ids': list(range(count)),
        'records': [[offset + index, float(index), offset + index + 1.] for index in range(count)],
        'numeric_control_names': ['flow.re', 'material_parameters.nu'], 'numeric_controls': list(controls),
        'numeric_control_units': ['dimensionless', 'kinematic viscosity'],
        'action_name': 'Reynolds_operating_control', 'action_kind': 'continuous', 'action_unit': 'dimensionless',
        'action_value': controls[0], 'changed_input_names': ['flow.re', 'material_parameters.nu'],
        'held_input_names': ['original module positions and heat powers', 'domain'],
    }


def joint(*rows):
    return discover_joint_pairs({row['id']: row for row in rows}, position_columns=POSITIONS, load_columns=LOADS)


@pytest.mark.parametrize('partition', ['validation', 'test', None])
def test_only_explicit_training_scenes_are_accepted_even_if_unpaired(partition):
    other = scene('held_out', count=3)
    if partition is None:
        del other['source_partition']
    else:
        other['source_partition'] = partition
    with pytest.raises(ValueError, match='(?i)train'):
        joint(scene('original'), scene('modified', offset=2.), other)


@pytest.mark.parametrize('positions, loads', [
    ((), LOADS), (POSITIONS, ()), (POSITIONS, ('missing_column',)),
    (POSITIONS, ('member_x',)), (('member_x', 'member_x'), LOADS), (('member_x',), LOADS),
])
def test_invalid_input_columns_are_rejected(positions, loads):
    inputs = {'original': scene('original'), 'modified': scene('modified', offset=2.)}
    with pytest.raises(ValueError):
        discover_joint_pairs(inputs, position_columns=positions, load_columns=loads)


@pytest.mark.parametrize('difference', [
    {'compatibility': 'other domain'}, {'controls': (101., .01)}, {'controls': (100., .02)},
    {'count': 3}, {'group': 'layout_original'},
])
def test_both_scenes_must_share_settings_and_count_but_come_from_distinct_families(difference):
    assert joint(scene('original'), scene('modified', offset=2., **difference)) == []


@pytest.mark.parametrize('records', [
    [[1., 1., 2.], [0., 0., 1.]],  # Reordered original rows.
    [[1., 1., 3.], [0., 0., 4.]],  # Changed loads at the original positions.
    [[2., 1., 2.], [3., 0., 1.]],  # Changed positions with the same loads in reverse order.
])
def test_both_position_and_load_multisets_must_change(records):
    other = scene('modified')
    other['records'] = records
    assert joint(scene('original'), other) == []


def test_position_tuples_and_repeated_loads_retain_their_meaning():
    original, other = scene('original', count=3), scene('modified', count=3)
    original['records'] = [[0., 0., 1.], [1., 1., 2.], [2., 2., 2.]]
    other['records'] = [[0., 1., 1.], [1., 0., 1.], [2., 2., 2.]]
    pair, = joint(original, other)
    assert {pair['left'], pair['right']} == {'original', 'modified'}
    assert set(pair['endpoint_groups']) == {'layout_original', 'layout_modified'}
    assert pair['source_kind'] == 'observed' and pair['reliability'] == 1.
    assert pair['changed_inputs'] == [*POSITIONS, *LOADS]
    assert set(original['numeric_control_names']).issubset(pair['held_inputs'])


def test_order_independent_selection_groups_alternatives_by_settings_and_member_count():
    strata = {'standard': {}, 'other_control': {'controls': (200., .005)},
              'other_domain': {'compatibility': 'other domain'}, 'larger': {'count': 3}}
    rows = [scene(f'{name}_{index}', offset=index, **settings)
            for name, settings in strata.items() for index in range(4)]
    pairs = joint(*rows)
    assert pairs == joint(*reversed(rows))
    assert len({pair['id'] for pair in pairs}) == len(pairs)
    groups = {}
    for pair in pairs:
        stratum = pair['left'].rsplit('_', 1)[0]
        assert pair['right'].rsplit('_', 1)[0] == stratum
        groups.setdefault(stratum, []).append(pair['group_id'])
    assert groups.keys() == strata.keys()
    assert all(len(ids) >= 2 and len(set(ids)) == 1 for ids in groups.values())
    assert len({ids[0] for ids in groups.values()}) == len(groups)


def test_mixed_operating_and_joint_groups_resume_the_same_draws():
    rows = [scene(f'train_{index}', offset=index) for index in range(4)]
    higher_flow = scene('higher_flow', controls=(200., .005), group=rows[0]['group_id'])
    higher_flow['assembly_id'] = rows[0]['assembly_id']
    rows.append(higher_flow)
    operating, _ = discover_operating_pairs({row['id']: row for row in rows})
    examples = operating + joint(*rows)
    sampler = SupportedResponseSampler(examples, seed=19)
    assert len(operating) == 1 and len(sampler.groups) == 2
    first = sampler.draw(1)
    restored = SupportedResponseSampler(reversed(examples), seed=19, state=sampler.state_dict())
    following = sampler.draw(9)
    assert operating[0]['id'] in first + following[:1]
    assert restored.draw(9) == following
    assert restored.state_dict() == sampler.state_dict()
