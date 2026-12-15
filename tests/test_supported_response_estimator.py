"""Scientifically material donor exclusion, correspondence and support checks."""
import copy

import numpy as np

from honf_runtime.supported_response_estimator import (apply_donor_weights, discover_operating_pairs,
    fit_prescribed_scales, grouped_folds, solve_donor_estimate)


def input_fixture(member_count=3):
    inputs = {}
    for group in range(7):
        for endpoint, control in enumerate((0., 1.)):
            key = f'group_{group}_state_{endpoint}'
            inputs[key] = dict(id=key, group_id=f'family_{group}', assembly_id=f'assembly_{group}',
                compatibility='same original physical settings',
                record_columns=['unrelated_position', 'unrelated_prescribed_attribute'],
                records=[[float(index) + group * .01, float(index) * .3] for index in range(member_count)],
                member_ids=[f'original_{index}' for index in range(member_count)],
                numeric_control_names=['unrelated_control'], numeric_controls=[control],
                action_name='Prescribed_Control_Change', action_kind='continuous', action_unit='native control unit',
                action_value=control, changed_input_names=['unrelated_control'], held_input_names=['original records'])
    return inputs


def test_group_folds_do_not_transitively_merge_and_exclude_both_target_endpoints():
    inputs = input_fixture()
    pairs, _ = discover_operating_pairs(inputs)
    folds = grouped_folds(inputs, count=5)
    assert len(folds) == 7
    target = pairs[0]
    estimate = solve_donor_estimate(target, pairs, inputs, fit_prescribed_scales(inputs),
                                    excluded_groups=['family_1'])
    assert estimate.supported
    assert {pairs[index]['group_id'] for index in estimate.donor_indices}.isdisjoint({'family_0', 'family_1'})
    assert np.isclose(estimate.coefficients.sum(), 1.)
    assert (estimate.coefficients >= 0).all()


def test_original_record_permutation_is_invariant_for_ragged_member_counts():
    for count in (1, 4, 9):
        inputs = input_fixture(count)
        pairs, _ = discover_operating_pairs(inputs)
        scales = fit_prescribed_scales(inputs)
        original = solve_donor_estimate(pairs[0], pairs, inputs, scales)
        permuted = copy.deepcopy(inputs)
        for index, row in enumerate(permuted.values()):
            order = np.random.default_rng(index).permutation(count)
            row['member_ids'] = np.asarray(row['member_ids'])[order].tolist()
            row['records'] = np.asarray(row['records'])[order].tolist()
        other = solve_donor_estimate(pairs[0], pairs, permuted, scales)
        assert original.supported and other.supported
        assert original.donor_indices == other.donor_indices
        np.testing.assert_allclose(original.coefficients, other.coefficients, atol=1e-8, rtol=0)


def test_every_held_input_is_screened_before_averaging_opposing_nuisance_changes():
    inputs = input_fixture()
    pairs, _ = discover_operating_pairs(inputs)
    for pair in pairs[1:]:
        values = np.asarray(inputs[pair['right']]['records'])
        values[:, 0] += 10 if int(pair['group_id'].split('_')[-1]) % 2 else -10
        inputs[pair['right']]['records'] = values.tolist()
    estimate = solve_donor_estimate(pairs[0], pairs, inputs, fit_prescribed_scales(inputs),
                                    locality_radius=100., action_radius=.01)
    assert not estimate.supported
    assert not estimate.donor_indices


def test_arbitrary_field_order_mask_and_zero_coefficients_preserve_operator():
    values = np.array([[[1., 2., 3.], [4., 5., 6.]], [[3., 4., 5.], [6., 7., 8.]],
                       [[float('nan')] * 3] * 2])
    valid = np.isfinite(values)
    coefficients = np.array([.25, .75, 0.])
    predicted, mask = apply_donor_weights(values, valid, coefficients)
    assert mask.all()
    np.testing.assert_allclose(predicted, .25 * values[0] + .75 * values[1])
    reordered, _ = apply_donor_weights(values[..., ::-1], valid[..., ::-1], coefficients)
    np.testing.assert_array_equal(reordered, predicted[..., ::-1])
    valid[1, 0, 1] = False
    _, mask = apply_donor_weights(values, valid, coefficients)
    assert not mask[0, 1] and mask[1].all()


def test_identical_prescribed_inputs_are_not_informative_action_pairs():
    inputs = input_fixture()
    inputs['group_0_state_1']['action_value'] = 0.
    inputs['group_0_state_1']['numeric_controls'] = [0.]
    pairs, repeats = discover_operating_pairs(inputs)
    assert len(pairs) == 6 and len(repeats) == 1
    assert repeats[0]['changed_inputs'] == []


def test_a_missing_request_cannot_extrapolate_a_shorter_observed_amplitude():
    inputs = input_fixture()
    pairs, _ = discover_operating_pairs(inputs)
    target = copy.deepcopy(pairs[0])
    virtual = copy.deepcopy(inputs[target['right']])
    virtual.update(id='missing_control_state', numeric_controls=[2.], action_value=2.)
    inputs['missing_control_state'] = virtual
    target.update(right='missing_control_state', action_value_after=2.)
    estimate = solve_donor_estimate(target, pairs, inputs, fit_prescribed_scales(inputs),
                                    locality_radius=100., action_radius=100.)
    assert not estimate.supported
    assert 'outside local donor range' in estimate.reason


def test_mixed_donor_amplitudes_reproduce_the_requested_finite_increment():
    inputs = input_fixture()
    for group in (2, 4, 6):
        inputs[f'group_{group}_state_1'].update(action_value=3., numeric_controls=[3.])
    pairs, _ = discover_operating_pairs(inputs)
    target = copy.deepcopy(pairs[0])
    virtual = copy.deepcopy(inputs[target['right']])
    virtual.update(id='missing_control_state', numeric_controls=[2.], action_value=2.)
    inputs['missing_control_state'] = virtual
    target.update(right='missing_control_state', action_value_after=2.)
    estimate = solve_donor_estimate(target, pairs, inputs, fit_prescribed_scales(inputs),
                                    locality_radius=100., action_radius=100.)
    assert estimate.supported
    increments = np.array([pairs[index]['action_value_after'] - pairs[index]['action_value_before']
                           for index in estimate.donor_indices])
    assert abs(estimate.coefficients @ increments - 2.) < 1e-9
