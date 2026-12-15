"""Wind finite-population objective, real extraction and inference behavior."""
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_runtime.parameter_averaging import ParameterAveraging, load_inference_weights
from honf_runtime.state_response import attach_field_response
from windfarm.data import WindFarmNativeView
from windfarm.splits import make_group_split
from windfarm.training.field_response import WindFieldPopulation, WindFieldResponseObjective, _finite_coefficients
from test_relation_anchored_wind import _adapter, _case


def test_sampled_mass_is_unbiased_for_full_shared_valid_population():
    valid = np.ones((2, 4, 3), dtype=bool)
    valid[0, 1, 0] = False
    valid[1, 2, 1] = False
    valid[:, :, 2] = False
    population = WindFieldPopulation(np.zeros((4, 3)), np.array([1., 2., 3., 4.]),
        np.zeros((2, 4, 3)), valid, (np.zeros((4, 8)),) * 2, (np.zeros((4, 8)),) * 2)
    squared_errors = np.array([[1., 3., 99.], [4., 2., 99.], [9., 5., 99.], [16., 7., 99.]])
    mask, full_mass = _finite_coefficients(population, np.arange(4))
    expected = (squared_errors * full_mass).sum(axis=0)
    estimates = []
    for selected in combinations(range(4), 2):
        chosen_mask, mass = _finite_coefficients(population, selected)
        assert np.array_equal(chosen_mask, mask[list(selected)])
        estimates.append((squared_errors[list(selected)] * mass).sum(axis=0))
        assert np.all(mass[~chosen_mask] == 0)
    np.testing.assert_allclose(np.mean(estimates, axis=0), expected, atol=1.e-14)
    assert full_mass[:, 2].sum() == 0
    with pytest.raises(ValueError, match='distinct'):
        _finite_coefficients(population, [1, 1])


def test_real_wind_population_extraction_full_reader_and_gradient():
    source = Path(__file__).resolve().parents[1] / 'Dataset/links/wind_farm'
    if not (source / 'family_volume/run_shape.npy').is_file():
        pytest.skip('The separately stored Wind source dataset is unavailable.')
    view = WindFarmNativeView(source)
    split = make_group_split(np.asarray(view.metadata['layout_index']), seed=42)
    model = _adapter((2, 2, 2)).float()
    provider = SimpleNamespace(view=view, train_rows=split.train, validation_rows=split.validation,
                               seed=42, adapter=SimpleNamespace(normalizer=model.transforms.normalizer))
    objective = WindFieldResponseObjective(provider, seed=0, population_size=12, sample_count=5, cache_bytes=100000)
    pair = objective.binding.training_pairs()[0]
    population = objective.population(pair)
    block, = objective.binding.observation_blocks(pair)
    np.testing.assert_allclose(population.coordinates_m / view.diameter_m, block.coordinates, atol=0, rtol=0)
    np.testing.assert_allclose(population.references, block.references, rtol=1.e-14, atol=1.e-14)
    assert np.array_equal(population.source_valid, block.absolute_mask)
    assert objective.population(pair) is population and objective.cached_bytes <= objective.cache_bytes
    assert np.array_equal(objective.selected_indices(pair, 12, population),
                          objective.selected_indices(pair, 12, population))
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model.train()
        values, work = objective.components(model, pair, epoch=12)
        (values['absolute'] + values['difference']).backward()
        assert values['absolute'].dtype == values['difference'].dtype == torch.float64
        assert all(torch.isfinite(value) for value in values.values())
        assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        assert work['field_response_scene_preparations'] == 2 and work['field_response_positions'] == 5
        # The two prescriptions execute the very same physical observations;
        # only the contribution of the difference term changes.
        exposures = []
        for multiplier in (0., 1.):
            task = SimpleNamespace()
            attach_field_response(task, pairs=[pair], count=1, seed=0,
                component_names=('absolute', 'difference'), components=objective.components,
                calibration=lambda: {'absolute': .3, 'difference': .2}, ramp=lambda epoch: 1.,
                difference_contribution_multiplier=multiplier,
                difference_diagnostic_name='field_response_difference_raw')
            exposures.append(next(task.auxiliary_update_terms(model, epoch=12, update_index=0, update_count=1)))
        anchored, response = exposures
        assert anchored[1] == response[1]
        for name in ('absolute', 'difference'):
            torch.testing.assert_close(anchored[0]['field_response/' + name].numerator,
                                       response[0]['field_response/' + name].numerator, rtol=0, atol=0)
        assert anchored[0]['field_response/absolute'].weight == response[0]['field_response/absolute'].weight
        assert anchored[0]['field_response/difference'].weight == 0
        assert response[0]['field_response/difference'].weight > 0
        model.eval()
        result = objective.evaluate_pair(model, pair)
        assert result['scene_preparations'] == 2
        with torch.no_grad():
            for side, row in enumerate(pair):
                original = []
                for start in range(0, population.size, objective.sample_count):
                    selected = np.arange(start, min(start + objective.sample_count, population.size))
                    extracted, _, _ = objective._predict_scene(model, row, population, selected, side)
                    original.append(extracted.cpu().numpy())
                np.testing.assert_array_equal(result['predictions_mps'][side], np.concatenate(original))
    finally:
        torch.set_num_threads(previous_threads)
    assert result['predictions_mps'].shape == (2, 12, 3)
    assert result['positions'] == 12 and result['predictions_mps'].dtype == np.float64
    assert np.array_equal(result['source_valid'], population.source_valid)
    assert np.isfinite(result['absolute_normalized']) and np.isfinite(result['difference_normalized'])


def test_raw_and_average_prepare_their_own_wind_organization():
    torch.manual_seed(90)
    model = _adapter((2, 2, 2)).float()
    averaging = ParameterAveraging({'start_epoch': 1, 'half_life_epochs': 1})
    averaging.completed_epoch(model, 1)
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.add_(0.01 * torch.sin(torch.arange(parameter.numel(), dtype=parameter.dtype)
                                           .reshape_as(parameter) + index))
    averaging.completed_epoch(model, 2)
    checkpoint = {'epoch': 2, 'model_state_dict': {key: value.detach().clone() for key, value in model.state_dict().items()},
                  'parameter_averaging_state': averaging.state_dict()}
    raw, average = _adapter((2, 2, 2)).float(), _adapter((2, 2, 2)).float()
    load_inference_weights(raw, checkpoint, weights='raw')
    load_inference_weights(average, checkpoint, weights='averaged')
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.no_grad():
            outputs, organizations = [], []
            for candidate in (raw, average):
                scene = candidate.make_scene(_case())
                query = candidate.make_query(scene, torch.tensor([[[.5, .6, .8], [1.1, 1.0, .9]]]))
                prepared = candidate.core.prepare(scene)
                organizations.append(prepared)
                outputs.append(candidate.core.decode(prepared, query).joint_fields)
    finally:
        torch.set_num_threads(previous_threads)
    assert organizations[0].model_owner != organizations[1].model_owner
    assert not torch.equal(organizations[0].module_states, organizations[1].module_states)
    assert not torch.equal(outputs[0], outputs[1])
    for name, buffer in raw.named_buffers():
        torch.testing.assert_close(buffer, checkpoint['model_state_dict'][name], rtol=0, atol=0)
        torch.testing.assert_close(dict(average.named_buffers())[name], buffer, rtol=0, atol=0)


def test_new_wind_evaluation_panels_use_fixed_queries_for_both_splits():
    from windfarm.training.relation_anchored_task import WindRelationAnchoredTask
    task = object.__new__(WindRelationAnchoredTask)
    task.evaluation_train_rows, task.evaluation_validation_rows = (1, 2, 3), (6, 7)
    task.validation_microbatch_cases, task.validation_query_count = 2, 4096
    task.validation_samples = 0
    task.seed, task.sampling_version, task.sampling_dataset_id = 42, 'case_epoch_v1', 'fixture'
    seen = []
    def make_batch(rows, key, **kwargs):
        seen.append((tuple(rows), kwargs))
        return SimpleNamespace(case_keys=tuple(rows))
    task._make_batch = make_batch
    assert [batch.case_keys for batch in task.native_evaluation_batches('train')] == [(1, 2), (3,)]
    assert [batch.case_keys for batch in task.native_evaluation_batches('validation')] == [(6, 7)]
    assert task.validation_samples == 0
    assert [batch.case_keys for batch in task.validation_batches()] == [(6, 7)]
    assert task.validation_samples == 2
    assert all(item[1]['query_count'] == 4096 and item[1]['stream_validation'] for item in seen)
    with pytest.raises(ValueError, match='explicit admitted panel'):
        list(task.native_evaluation_batches('validation', [8]))
