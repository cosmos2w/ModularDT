import numpy as np
import pytest
import torch

from channelthermal.training.thermal_field_response import sample_thermal_field_observations


def test_common_measure_keeps_duplicate_masses_and_fixed_denominators():
    field = np.arange(3 * 3 * 5, dtype=np.float64).reshape(3, 3, 5)
    rows = np.array([[.5, .5], [.5, .5], [1.5, 1.5], [1., 1.]], dtype=np.float64)
    groups = [dict(steady_field=field, module_mask=np.zeros((3, 3), bool),
                   sampled_points=rows, sampled_point_weights=np.array([1., 2., 3., 4.])),
              dict(steady_field=field + 2, module_mask=np.zeros((3, 3), bool),
                   sampled_points=rows, sampled_point_weights=np.array([1., 2., 3., 4.]))]
    observation = sample_thermal_field_observations(groups, (3., 3.), seed=12, sample_per_side=4)
    assert observation.eligible_counts == (4, 4)
    assert observation.coordinates.dtype == torch.float64
    torch.testing.assert_close(observation.references[1] - observation.references[0],
                               torch.full((8, 5), 2., dtype=torch.float64))
    torch.testing.assert_close(observation.masses.sum(0), torch.ones(5, dtype=torch.float64))
    assert (observation.coordinates == torch.tensor([.5, .5])).all(-1).sum() == 4


def test_missing_channel_and_nonzero_corner_geometry():
    field = np.ones((3, 3, 5), dtype=np.float64)
    other = field.copy()
    other[..., 2] = np.nan
    mask = np.zeros((3, 3), dtype=bool)
    mask[1, 1] = True
    rows = np.array([[.5, .5], [1., 1.], [2.5, 2.5]])
    groups = [dict(steady_field=field, module_mask=np.zeros_like(mask), sampled_points=rows),
              dict(steady_field=other, module_mask=mask, sampled_points=rows)]
    observation = sample_thermal_field_observations(groups, (3., 3.), seed=0)
    assert observation.eligible_counts == (2, 2)
    assert not observation.mask[:, 2].any()
    assert not observation.masses[:, 2].any()
    assert not (observation.coordinates == torch.tensor([1., 1.])).all(-1).any()


def test_field_only_matches_full_roles_and_interpolates_off_centre_curl():
    from test_thermal_content_hypergraph_v2 import _model, _receivers, _structure
    from channelthermal.native_observations import interpolate_native, native_cell_center_stencil

    model = _model()
    fluid, _ = _receivers()
    field = model.prepare_native(_structure(), fluid, ntheta=16, scene_key=('test',), field_only=True)
    full = model.prepare_native(_structure(), fluid, ntheta=16, scene_key=('test',))
    assert set(field.stencils) == {'fluid'}
    def extract(prepared):
        xy = prepared.union.grid_coordinates
        flow = torch.stack((xy[..., 0] * .1, xy[..., 1] * .2, xy[..., 0] + xy[..., 1]), -1)
        temperature = (xy[..., 0] - xy[..., 1])[..., None]
        return model._extract_native_roles(prepared, temperature, flow)['pred_field']
    dense = extract(full)
    torch.testing.assert_close(extract(field), dense)
    offcentre = torch.tensor([[[2.3, 2.1], [7.1, 4.2], [2.3, 2.1]]])
    sparse = model.prepare_native(_structure(), offcentre, ntheta=16, scene_key=('test',), field_only=True)
    stencil = native_cell_center_stencil(offcentre, torch.tensor([[12., 6.]]), nx=8, ny=6)
    torch.testing.assert_close(extract(sparse), interpolate_native(dense, stencil), rtol=1e-5, atol=1e-5)


def test_calibration_counts_overlapping_pair_scenes_once(monkeypatch):
    from types import SimpleNamespace
    from channelthermal.training import thermal_field_response as thermal
    from channelthermal.training import thermal_native_pair_task as native
    from honf_runtime import gradient_diagnostics as diagnostics
    from honf_runtime.unified_training import LossTerm, SamplingKey

    used = []
    model = torch.nn.Linear(1, 1)
    model.architecture = 'joint'
    model.core = SimpleNamespace(_ANCHOR_COUNT_KEYS=())

    class Objective:
        def __init__(self, provider, *, seed):
            self.scales = self.weights = torch.ones(1)

        def components(self, model, pair, *, epoch):
            return {'absolute': model.weight.sum(), 'difference': model.weight.sum()}, {}

    def make_batch(case_ids, key):
        used.extend(case_ids)
        return SimpleNamespace(scene_inputs=None, receivers=None, targets=None)

    provider = SimpleNamespace(training_case_ids=[f'{n:04d}' for n in range(150)],
        validation_case_ids=['v0', 'v1'], training_history_columns=lambda: (),
        training_column_definitions=lambda: {}, identity_payload=lambda: {},
        training_state_dict=lambda: {}, load_training_state_dict=lambda state: None,
        loss_metadata=lambda: {}, seed=0, sampling_version=SamplingKey.CASE_EPOCH_VERSION,
        sampling_dataset_id='test', recipe={'training': {}}, training_samples=0, device=torch.device('cpu'),
        make_batch=make_batch,
        predict_native=lambda current, *args, **kwargs: (current.weight.sum(), {}),
        loss_terms=lambda prediction, *args: {'native': LossTerm(prediction, 1, 1.)},
        loss_denominators=lambda *args, **kwargs: {'native': 1})
    monkeypatch.setattr(native, 'build_thermal_native_pair_task',
                        lambda *args, **kwargs: (model, provider))
    monkeypatch.setattr(thermal, 'ThermalFieldResponseObjective', Objective)
    def measure(current, functions, **kwargs):
        list(functions['native']())
        return {'groups': {'global': {'norms': {'native': 2., 'absolute': 1., 'difference': 1.}}}}
    monkeypatch.setattr(diagnostics, 'gradient_diagnostics', measure)
    spec = {'variant': 'field_response', 'pairs': [['0000', '0001'], ['0001', '0002'], ['0002', '0003']],
            'validation_pairs': [['v0', 'v1']]}
    _, actual = thermal.build_thermal_field_response_task({'thermal_field_response': spec})
    result = actual.calibrate_common_prefix(model)
    assert len(used) == len(set(used)) == 4
    assert tuple(used) == result['native_case_ids']
    assert result['coefficients'] == {'absolute': .5, 'difference': .2}


def test_difference_contribution_preserves_calibration_and_validation_observations(monkeypatch):
    from types import SimpleNamespace
    from honf_runtime.state_response import field_response_losses
    from tests.test_field_response_runtime import _ragged_field_pairs
    from channelthermal.training import thermal_field_response as thermal
    from channelthermal.training import thermal_native_pair_task as native

    calls = []
    calibration = {'epoch': 10, 'pairs': [('0000', '0001')],
                   'coefficients': {'absolute': .73, 'difference': .37}}

    class RaggedObjective:
        def __init__(self, provider, *, seed):
            self.scales = torch.tensor([1., 2.])
            self.weights = torch.tensor([2., 3.])

        def components(self, model, pair, *, epoch):
            _, _, observations = _ragged_field_pairs(model.weight)
            calls.append((pair, epoch, [(item.mask, item.masses) for item in observations]))
            values = field_response_losses(observations, self.scales, self.weights)
            return {key: values[key] for key in ('absolute', 'difference')}, {'field_response_pairs': 1}

    def build_base(recipe, *, device, resume_payload, _field_response_base):
        model = SimpleNamespace(weight=torch.nn.Parameter(torch.tensor([.8, 1.2])), architecture='joint',
                                core=SimpleNamespace(_ANCHOR_COUNT_KEYS=()))
        provider = SimpleNamespace(training_case_ids=[f'{value:04d}' for value in range(150)],
                                   validation_case_ids=['v0', 'v1', 'v2', 'v3'],
                                   training_history_columns=lambda: ('epoch',),
                                   training_column_definitions=lambda: {}, identity_payload=lambda: {'native': 1},
                                   training_state_dict=lambda: {'saved': 7},
                                   load_training_state_dict=lambda state: None, loss_metadata=lambda: {})
        return model, provider

    monkeypatch.setattr(native, 'build_thermal_native_pair_task', build_base)
    monkeypatch.setattr(thermal, 'ThermalFieldResponseObjective', RaggedObjective)
    spec = {'variant': 'field_response', 'pairs': [['0000', '0001'], ['0002', '0003'], ['0004', '0005']],
            'validation_pairs': [['v0', 'v1'], ['v2', 'v3']], 'calibration': calibration}
    providers = []
    for value in (None, 1., 0.):
        settings = dict(spec)
        if value is not None:
            settings['difference_contribution_multiplier'] = value
        model, provider = thermal.build_thermal_field_response_task({'thermal_field_response': settings})
        assert provider.training_state_dict()['field_response']['calibration'] == calibration
        provider.load_training_state_dict(provider.training_state_dict())
        assert provider.training_state_dict()['field_response']['calibration'] == calibration
        providers.append((model, provider))

    train_results, validation_results, exposure = [], [], []
    for model, provider in providers:
        calls.clear()
        train = list(provider.auxiliary_update_terms(model, epoch=50, update_index=0, update_count=1))
        train_results.append(train)
        validation = provider.validation_auxiliary_terms(model, epoch=50, arm='joint')
        validation_results.append(validation)
        exposure.append(list(calls))
    assert exposure[0] == exposure[1] == exposure[2]
    for first, second, third in zip(*train_results):
        first_terms, _ = first
        second_terms, second_work = second
        third_terms, third_work = third
        for name in ('field_response/absolute', 'field_response/difference'):
            assert torch.equal(first_terms[name].numerator, second_terms[name].numerator)
            assert torch.equal(first_terms[name].numerator, third_terms[name].numerator)
        assert first_terms['field_response/absolute'].weight == second_terms['field_response/absolute'].weight == third_terms['field_response/absolute'].weight
        assert first_terms['field_response/difference'].weight == second_terms['field_response/difference'].weight
        assert third_terms['field_response/difference'].weight == 0.
        assert second_work['field_response_difference_raw'] == third_work['field_response_difference_raw'] > 0.
    for name in ('field_response/absolute', 'field_response/difference'):
        assert torch.equal(validation_results[0][name].numerator, validation_results[1][name].numerator)
        assert torch.equal(validation_results[0][name].numerator, validation_results[2][name].numerator)
        assert validation_results[0][name].weight == validation_results[1][name].weight
    assert validation_results[0]['field_response/absolute'].weight == validation_results[2]['field_response/absolute'].weight
    assert validation_results[2]['field_response/difference'].weight == 0.
    assert not hasattr(providers[0][1], 'validation_auxiliary_diagnostic_values')
    raw = [provider.validation_auxiliary_diagnostic_values(terms)['field_response_difference_raw']
           for (_, provider), terms in zip(providers[1:], validation_results[1:])]
    assert raw[0] == raw[1] > 0.
    assert 'work_counts.field_response_difference_raw' not in providers[0][1].training_history_columns()
    for value, (_, provider) in zip((1., 0.), providers[1:]):
        assert provider.identity_payload()['field_response']['difference_contribution_multiplier'] == value
        definition = provider.training_column_definitions()['work_counts.field_response_difference_raw']
        assert definition['dtype'] == 'float' and definition['unit'] == 'scaled squared error'
        assert 'before calibration, ramp and difference contribution multiplier' in definition['meaning']

    # Exercise the shared evaluator with the real case hook, without extra predictions.
    from honf_runtime.unified_training import EngineConfig, TrainingEngine
    from tests.test_unified_training import _ToyProvider
    toy = _ToyProvider()
    toy.validation_auxiliary_terms = providers[2][1].validation_auxiliary_terms
    toy.validation_auxiliary_diagnostic_values = providers[2][1].validation_auxiliary_diagnostic_values
    model = torch.nn.Linear(1, 1)
    model.architecture = 'joint'
    engine = TrainingEngine(EngineConfig(seed=0, microbatch_cases=2, effective_cases=4,
                                         total_epochs=50, training_mode='joint'), device='cpu')
    calls.clear()
    evaluated = engine._evaluate(model, toy, 'joint', 'joint', 50)
    assert len(calls) == 2
    assert evaluated['validation_loss_terms']['field_response/difference'] == 0.
    assert evaluated['validation_diagnostics']['field_response_difference_raw'] > 0.
    assert set(evaluated['validation_loss_terms']) == {'field_response/absolute', 'field_response/difference'}


@pytest.mark.parametrize('variant,value', [('field_anchors', 1.), ('field_only', 0.),
                                           ('field_response', -1.), ('field_response', True)])
def test_invalid_thermal_difference_contribution_fails_before_build(variant, value):
    from channelthermal.training.thermal_field_response import build_thermal_field_response_task
    with pytest.raises(ValueError, match='multiplier'):
        build_thermal_field_response_task({'thermal_field_response': {
            'variant': variant, 'difference_contribution_multiplier': value}})
