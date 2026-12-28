"""The interval move and the executable edit must use the same coordinate chart."""

from types import SimpleNamespace

import numpy as np
import pytest

from channelthermal.inverse.field_interval import chart_constraints, retreat
from channelthermal.inverse.inventory_encoding import SLOTS
from channelthermal.inverse.joint_chart import chart
from honf_inverse_core.assembly.field_interval import solve_interval


@pytest.mark.parametrize('law', ['fixed', 'bounded'])
def test_interval_realizes_the_anchor_before_the_extra_motion(law):
    current = np.array([[1.6, 2., 1.1], [6., 3., 1.3]])
    source = dict(members=current, member_ids=['left', 'right'], reynolds=200.,
                  power_bounds=[2.4, 2.4 if law == 'fixed' else 2.45], power_mode=law,
                  allowed_counts=[2], locked_survival=[True, True],
                  locked_axes=[[False, True, False], [False, False, False]])
    scales = np.broadcast_to([1., .2, .4], (SLOTS, 3))
    final = np.arange(SLOTS) < 2
    active = np.zeros_like(scales, bool)
    active[final] = ~np.array(source['locked_axes'])
    reference, projector = chart(source, final, active, scales)
    binding = SimpleNamespace(reference=reference[:2], projector=projector[:6, :6], source=source,
                              scales=scales[:2], padded_scales=scales)
    request = SimpleNamespace(hard=SimpleNamespace(required_sites=[]))
    direction = np.array([[-1., 0., 0.], [0., 0., 0.]])
    initial = retreat(binding, request, current, direction, 0)['initial']
    assert initial['legal']
    anchor = np.asarray(initial['members'])
    assert anchor[0, 0] == 1.45
    # Target only the inward displacement. The prior also asks for more total power.
    result = solve_interval(np.eye(6)[:, :1], [0.], [[.3, .5]], [False],
                            prior=[0., .1, .1, 0., 0., .1], **chart_constraints(binding, anchor))
    assert result.success
    chosen = retreat(binding, request, anchor, result.offset, 0)
    stage = chosen['initial']
    assert stage['legal'] and stage['members'][0][0] > 1.45
    assert stage['members'][0][1] == current[0, 1]
    np.testing.assert_allclose((stage['members'] - anchor) / scales[:2], result.offset.reshape(2, 3), atol=1.e-10)
    assert stage['power_total'] == pytest.approx(source['power_bounds'][1], abs=1.e-10)


def test_incremental_features_use_pair_disagreement_and_admissible_matching():
    from channelthermal.inverse.field_interval_search import correction_features

    members = np.array([[1.6, 2., 1.1], [6., 3., 1.3]])
    source = dict(members=members, member_ids=['left', 'right'], locked_survival=[False, False],
                  locked_axes=[[False] * 3] * 2)
    first = dict(members=members, features=[.3, 0., -.1], forecast=[1., 2.], linear=[.9, .8])
    other = dict(members=members[::-1], features=[.2, .1, .1], forecast=[4., 6.], linear=[3.9, 5.])
    features = correction_features(source, first, other)
    np.testing.assert_allclose(features, [.2, .1, -.1, .2, 0., 5., .3, .1, -.1], atol=1.e-9)
    source['locked_survival'][0] = True
    assert correction_features(source, first, other)[4] > 0.
