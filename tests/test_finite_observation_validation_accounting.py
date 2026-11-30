"""Scene-normalized anchors and explicitly weighted validation pair records."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from honf_runtime.finite_observation_task import attach_finite_observation_task
from honf_runtime.finite_observations import FiniteObservationFamily, FiniteObservationScene
from honf_runtime.observation_blocks import FieldComponent, LinearExtraction, QueryDependency


class ScalarObservationBinding:
    """One exact scalar observation per scene, with known prediction errors."""

    def __init__(self, validation_pairs):
        self.pairs = validation_pairs
        self.residuals = {'train_0': 0., 'train_1': 1.,
                          'validation_0': 1., 'validation_1': 3.,
                          'validation_2': 6., 'validation_3': 10.}

    def training_pairs(self):
        return (('train_0', 'train_1'),)

    def validation_pairs(self):
        return self.pairs

    def calibration_case_ids(self):
        return ('train_0', 'train_1')

    def validate_pair(self, pair):
        assert len(pair) == 2 and pair[0] != pair[1]

    def finite_observation_family_weights(self):
        return {'scalar': 1.}

    def finite_observation_scene(self, case_id, *, count, seed):
        dependency = QueryDependency(case_id, 'world', 'steady', 'row', (0.,))
        extraction = LinearExtraction((dependency,), np.array([0]), np.array([0]),
                                      np.array([0]), np.array([0]), np.array([1.]))
        family = FiniteObservationFamily('scalar', FieldComponent('scalar', 'unit', 0, 1.),
            'support', None, 'steady', 'direct', 1., ('row',), np.array([[0.]]),
            np.array([1.]), np.array([0.]), extraction)
        return FiniteObservationScene(case_id, (family,))

    def field_request(self, *args):
        raise AssertionError('The scalar fixture uses the batched dependency callback.')

    def execute_finite_observation_dependencies(self, model, case_ids, dependencies, **kwargs):
        # Full and restricted reading share these exact analytic values.
        return {case: torch.full((2, 1, 1), self.residuals[case], dtype=torch.float64)
                for case in case_ids}, {}


@pytest.mark.parametrize(('pairs', 'expected_contrast'), [
    ((('validation_0', 'validation_1'), ('validation_2', 'validation_3')), 10.),
    ((('validation_0', 'validation_1'), ('validation_1', 'validation_2')), 6.5),
    ((('validation_0', 'validation_1'), ('validation_0', 'validation_1'),
      ('validation_1', 'validation_2')), 17. / 3.),
    ((('validation_0', 'validation_1'), ('validation_1', 'validation_0'),
      ('validation_1', 'validation_2')), 17. / 3.),
], ids=('disjoint', 'overlapping_with_unpaired_scene', 'duplicate_pair_weight', 'reversed_pair_weight'))
def test_validation_counts_each_scene_once_and_each_declared_pair_once(pairs, expected_contrast):
    model = SimpleNamespace(architecture='relation_anchored')
    provider = SimpleNamespace(seed=7, epoch_cases=lambda epoch, seed: ('train_0', 'train_1'),
        validation_case_ids=tuple(f'validation_{index}' for index in range(4)),
        identity_payload=lambda: {}, training_history_columns=lambda: (), loss_metadata=lambda: {})
    recipe = {'finite_observations': {'variant': 'contrasts', 'basis': 'constant',
        'calibration': {'coefficients': {'anchor': .4, 'contrast': .2}}}}
    attach_finite_observation_task(recipe, model, provider, ScalarObservationBinding(pairs))
    terms = provider.validation_auxiliary_terms(model, epoch=25, arm=model.architecture)
    anchor, contrast = terms['finite_observations/anchor'], terms['finite_observations/contrast']
    # Absolute residuals 1, 3, 6 and 10 belong to four unique scenes, regardless
    # of pair degree. Repeated pair records retain one contribution each.
    assert float(anchor.numerator) == 146.
    assert anchor.denominator == 4
    assert anchor.weight == .2
    assert float(contrast.numerator) / contrast.denominator == pytest.approx(expected_contrast)
    assert contrast.denominator == len(pairs)
    assert contrast.weight == .1
