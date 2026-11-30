"""Fresh native-only states skip unused objectives without relaxing recovery."""
import copy

import pytest

from honf_runtime.coupled_initialization import _same, apply_epoch_zero, prepare_epoch_zero
from honf_runtime.unified_training import capture_rng_state
from tests.test_coupled_native_integration import key, recipe
from tools import relation_anchored_train as cli


def _build(*, finite=False, variant='native_control'):
    config = recipe(variant)
    config['training_profile'] = 'observation_response'
    config['observation_response'].pop('calibration')
    config['observation_response']['reader_policy'] = 'sampled_equal_probability'
    config['observation_response']['full_reader_probability'] = .5
    if finite:
        config['finite_observations'] = {'variant': 'disabled', 'native_sampling': 'coupled_native',
                                         'calibration_case_ids': ['fixture_0', 'fixture_1']}
    model, provider = cli.build(config, device='cpu')
    return config, model, provider, cli.engine_for(config, device='cpu')


@pytest.mark.parametrize('finite', [False, True])
def test_native_only_initialization_preserves_states_and_never_calibrates(finite, monkeypatch):
    config, model, provider, engine = _build(finite=finite)
    before = copy.deepcopy((model.state_dict(), provider.training_state_dict(), capture_rng_state()))

    def forbidden(*args, **kwargs):
        raise AssertionError('An unused calibration executed.')

    monkeypatch.setattr(provider, 'calibrate_coupled_native', forbidden)
    if finite:
        monkeypatch.setattr(provider, 'calibrate_finite_observations', forbidden)
    initial = prepare_epoch_zero(model, provider, engine, skip_unused_calibration=True)
    assert initial['calibration'] is None and initial['unused_calibration_skipped']
    assert _same(before, (model.state_dict(), provider.training_state_dict(), capture_rng_state()))
    other_model, other = cli.build(config, device='cpu')
    optimizer = apply_epoch_zero(other_model, other, engine, initial)
    assert _same(optimizer, initial['optimizer_state_by_name'])
    assert _same(model.state_dict(), other_model.state_dict())
    assert _same(provider.training_state_dict(), other.training_state_dict())
    pair = ('fixture_0', 'fixture_1')
    assert _same(provider.make_batch(pair, key(provider)).receivers,
                 other.make_batch(pair, key(other)).receivers)


def test_skipped_calibration_cannot_seed_an_enabled_auxiliary_objective():
    _, model, provider, engine = _build()
    initial = prepare_epoch_zero(model, provider, engine, skip_unused_calibration=True)
    _, response_model, response, response_engine = _build(variant='observed_response')
    with pytest.raises(ValueError, match='native-control'):
        prepare_epoch_zero(response_model, response, response_engine, skip_unused_calibration=True)
    with pytest.raises(ValueError, match='native-control'):
        apply_epoch_zero(response_model, response, response_engine, initial)


def test_fresh_state_rejects_changed_model_semantics():
    _, model, provider, engine = _build()
    initial = prepare_epoch_zero(model, provider, engine, skip_unused_calibration=True)
    identity = provider.identity_payload()
    identity['model_semantics'] = {'environment_read_statistic': 'access_prior_agreement'}
    provider.identity_payload = lambda: copy.deepcopy(identity)
    with pytest.raises(ValueError, match='model, objective'):
        apply_epoch_zero(model, provider, engine, initial)


def test_removing_disabled_finite_attachment_preserves_native_order_and_draws():
    _, _, plain, _ = _build()
    _, _, attached, _ = _build(finite=True)
    cases = tuple(plain.epoch_cases(1, plain.seed))
    assert tuple(attached.epoch_cases(1, attached.seed)) == cases
    assert plain.reorder_epoch_cases(cases, epoch=1, seed=plain.seed) == attached.reorder_epoch_cases(
        cases, epoch=1, seed=attached.seed)
    pair = ('fixture_0', 'fixture_1')
    assert _same(plain.make_batch(pair, key(plain)).receivers,
                 attached.make_batch(pair, key(attached)).receivers)
    for index in range(4):
        plain.begin_native_update(epoch=1, update_index=index, update_count=4)
        attached.begin_native_update(epoch=1, update_index=index, update_count=4)
        assert plain.coupled_native_reader_mode == attached.coupled_native_reader_mode
    assert tuple(plain.loss_metadata()) == tuple(attached.loss_metadata())
