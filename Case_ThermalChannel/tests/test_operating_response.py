"""Synthetic CPU checks of canonical operating inputs and physical extraction."""
from functools import partial
from io import BytesIO
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from honf_runtime.operating_component import predict_with_component
from channelthermal.flow_curl import build_native_curl_read_stencil
from channelthermal.native_observations import native_cell_center_stencil
from channelthermal.training.content_hypergraph_task import (
    ThermalContentPredictions, ThermalContentReceivers, ThermalContentSceneInputs,
)
from channelthermal.training.operating_response import (
    check_outside_temperature_invariance, predict_operating_fields,
)


def fit():
    fields = ('flow/u', 'flow/v', 'flow/p', 'flow/omega', 'temperature/fluid',
              'temperature/material', 'temperature/surface', 'q_proxy')
    coefficients = {key: [0.] for key in fields}
    coefficients['flow/p'] = [1., -2., 3.]
    return dict(mode='affine_operating', control_names=['flow.re', 'material_parameters.nu'],
                reference_controls=[20., .1], observed_controls=[[20., .1], [40., .05]],
                control_index=1, coefficients=coefficients)


@pytest.fixture
def request_fields():
    structure = dict(re=torch.tensor([[20.], [40.]]), u_in=torch.ones(2, 1),
                     material_params=torch.tensor([[.1, 1., 2., 3., 4., .4], [.05, 1., 2., 3., 4., .4]]),
                     module_centers=torch.tensor([[[1.5, .5]], [[1.5, .5]]]), module_present=torch.ones(2, 1))
    scene = ThermalContentSceneInputs(structure, case_ids=('first', 'second'))
    xy = torch.tensor([[[2.5, .5], [.5, 1.5], [1.5, .5], [2.5, .5]]]).expand(2, -1, -1)
    receivers = ThermalContentReceivers(xy, torch.zeros(2, 1, 2), torch.tensor([[5.], [8.]]))
    lengths = torch.tensor([[3., 2.], [3., 2.]])
    solid = torch.zeros(2, 2, 3, dtype=torch.bool)
    solid[:, 0, 1] = True
    prepared = SimpleNamespace(
        stencils={'fluid': native_cell_center_stencil(xy, lengths, nx=3, ny=2)},
        curl_stencil=build_native_curl_read_stencil(xy, lengths, solid, nx=3, ny=2))
    native = dict(pred_field=torch.ones(2, 4, 5), pred_outside_temperature=torch.ones(2, 1, 64),
                  pred_interface=torch.ones(2, 1, 64, 2), pred_internal_temperature=torch.ones(2, 1, 1, 1))
    original = ThermalContentPredictions(prepared, native)
    calls = []

    def predict(model, current, requested, mode, phase, *, epoch):
        assert (mode, phase, epoch) == ('full', 'joint', 500) and requested is receivers
        calls.append(current)
        return original, {'work': 1}

    model = SimpleNamespace(training=False)
    provider = SimpleNamespace(predict_native=predict)

    def run(config):
        return predict_operating_fields(provider, model, scene, receivers, 'full', 'joint', epoch=500, fit=config)

    return run, model, scene, original, calls


@pytest.mark.parametrize('index,delta', [(0, 20.), (1, -.05)])
def test_single_evaluation_preserves_assembly_and_native_roles(request_fields, index, delta):
    run, _, scene, original, calls = request_fields
    result, aux = run({**fit(), 'control_index': index})
    assert len(calls) == 1 and aux == {'work': 1, 'operating_component_used': True}
    canonical = calls[0]
    assert canonical.case_ids == scene.case_ids
    for key in ('u_in', 'module_centers', 'module_present'):
        assert canonical.structure[key] is scene.structure[key]
    assert torch.equal(canonical.structure['re'], torch.tensor([[20.], [20.]]))
    assert torch.equal(canonical.structure['material_params'], scene.structure['material_params'][:1].expand(2, -1))
    assert scene.structure['re'][1].item() == 40. and scene.structure['material_params'][1, 0] == .05
    assert result.native_prepared is original.native_prepared
    for name in ('pred_interface', 'pred_internal_temperature', 'pred_outside_temperature'):
        assert result.native_main[name] is original.native_main[name]
    expected = torch.ones(2, 4, 5)
    # The third position is solid and the last repeats the first.
    expected[1, :, 2] += delta * torch.tensor([-2.5, 4.5, 0., -2.5])
    torch.testing.assert_close(result.native_main['pred_field'], expected)
    assert torch.all(original.native_main['pred_field'] == 1.)


def test_native_and_invalid_requests(request_fields):
    run, model, scene, original, calls = request_fields
    assert run({'mode': 'native'})[0] is original and calls[0] is scene
    for override in [dict(mode='unrecognized'), dict(reference_controls=[20., .05]), dict(control_index=True)]:
        with pytest.raises(ValueError):
            run({**fit(), **override})
    with pytest.raises(ValueError, match='Split the batch'):
        run({**fit(), 'observed_controls': [[20., .1], [40., .1]]})
    model.training = True
    with pytest.raises(ValueError, match='evaluation'):
        run(fit())
    assert len(calls) == 1


@pytest.mark.parametrize('re,nu,used', [(40., .05, True), (200., .01, False), (20., .05, False)])
def test_single_scene_keeps_unmatched_controls_on_native_path(re, nu, used):
    scene = ThermalContentSceneInputs(dict(re=torch.tensor([[re]]),
        material_params=torch.tensor([[nu, 1., 2., 3., 4., .4]])), case_ids=('original',))
    receivers = ThermalContentReceivers(torch.tensor([[[.5, 1.5]]]), torch.zeros(1, 1, 2), torch.ones(1, 1))
    prepared = SimpleNamespace(stencils={'fluid': SimpleNamespace(valid=torch.ones(1, 1, dtype=torch.bool))},
                               curl_stencil=SimpleNamespace(solid_nodes=torch.zeros(1, 1, 5, dtype=torch.bool)))
    original = ThermalContentPredictions(prepared, {'pred_field': torch.zeros(1, 1, 5)})
    calls = []

    def predict(model, current, requested, mode, phase, *, epoch):
        calls.append(current)
        assert requested is receivers
        return original, {'work': 1}

    binding = dict(observation={'frame': 'physical cell centres'}, fields=['flow/p'])
    provider = SimpleNamespace(recipe={'name': 'sensor_check'}, predict_native=predict,
                               factual_observations=SimpleNamespace(identity_payload=lambda: binding))
    provider.predict_operating_fields = partial(predict_operating_fields, provider)
    result, aux = predict_with_component(provider, SimpleNamespace(training=False), scene, receivers,
        'full', 'joint', epoch=500, fit=dict(fit(), recipe='sensor_check', binding=binding))
    assert len(calls) == 1 and aux == {'work': 1, 'operating_component_used': used}
    if used:
        assert calls[0].structure['re'].item() == 20.
        assert result.native_main['pred_field'][0, 0, 2] == pytest.approx(-.225)
    else:
        assert calls[0] is scene and result is original


@pytest.mark.parametrize('field', ['flow/u', 'flow/v', 'flow/omega', 'temperature/fluid',
                                   'temperature/material', 'temperature/surface', 'q_proxy'])
def test_reject_independent_changes_to_coupled_extractions(request_fields, field):
    config = fit()
    config['coefficients'][field] = [1., 0., 0.]
    with pytest.raises(ValueError, match='coupled'):
        request_fields[0](config)
    assert not request_fields[-1]


def test_raw_outside_check_tracks_all_active_member_angles():
    source = BytesIO()
    with h5py.File(source, 'w') as data:
        data['interface_condition_feature_names'] = np.asarray(['T_outside', 'normal_x', 'theta', 'normal_y'], 'S')
        for key in ('first', 'second'):
            group = data.create_group('cases/' + key)
            group.attrs['split'] = 'train'
            group['module_present'] = [1, 0]
            group['module_centers'] = [[1., 2.], [0., 0.]]
            group['heat_powers'] = [4., 0.]
            group['interface_condition_valid_mask'] = np.zeros((2, 64))
            values = np.ones((2, 64, 4))
            values[1] = np.nan
            group['interface_condition'] = values
    pairs = [dict(left='first', right='second', source_kind='observed')]
    result = check_outside_temperature_invariance(source, pairs)
    assert result == dict(pairs=1, members=1, positions=64, compared=64, nonfinite=0, changed=0,
                          max_abs_change=0., invariant=True)
    with h5py.File(source, 'r+') as data:
        data['cases/second/interface_condition'][0, 0, 0] = np.nan
        data['cases/second/interface_condition'][0, 63, 0] = 5.
    result = check_outside_temperature_invariance(source, [('first', 'second')])
    assert not result['invariant'] and result['changed'] == result['nonfinite'] == 1
    assert result['max_abs_change'] == 4.
    with h5py.File(source, 'r+') as data:
        data['cases/second'].attrs['split'] = 'validation'
    with pytest.raises(ValueError, match='TRAIN'):
        check_outside_temperature_invariance(source, pairs)
