"""Physical units, location identity, missing data and coupled demand controls."""
from dataclasses import replace

import numpy as np
import pytest

from channelthermal.inverse.field_transport import (
    rotated_directions, soft_temperature_request, transport_request, transport_support,
)
from channelthermal.inverse.spatial_conditions import FACTOR_MASK, XY, condition_values, legacy_functional
from honf_inverse_core.assembly.field_encoding import FieldObservation
from honf_inverse_core.assembly.field_feedback_goals import FieldSupportUnavailable, remaining_field_request


SCALES = {"families": {"temperature|mean|8x8": 4.}, "field_mean": [3.], "field_std": [4.],
          "operations": {"flow": 6.}}


def test_product_cross_term_and_remaining_bounds():
    source = {"members": [[2., 1., 1.], [4., 2., 1.], [6., 3., 1.], [8., 4., 1.], [10., 5., 1.]]}
    support = transport_support(source)
    assert support["sites"] and support == transport_support({"members": source["members"][::-1]})
    request = transport_request(support, SCALES, 0, 2)
    other = transport_request(support, SCALES, 0, 2, temperature=True)
    guards = lambda x: [row for row in x.hard.rows if row.role == "guard"]
    assert guards(request) == guards(other)
    start = np.zeros(FACTOR_MASK.shape)
    start[:, 0] = 2.
    start[:, 4] = legacy_functional("transport").terms[0].reference + 3.
    end = start.copy()
    group = list(support["sites"][0])
    end[group, 0] += 1.
    end[group, 4] += 2.
    initial = FieldObservation(start, FACTOR_MASK, XY, np.ones(len(XY)), tuple(range(len(XY))), "physical", ())
    current = replace(initial, values=end)
    residual = remaining_field_request(request, initial, current)
    values = condition_values(request.hard, end, initial=start)
    expected = {128: 9/np.sqrt(2), 192: 9/np.sqrt(6)}
    for row, value in zip(request.hard.rows, values, strict=True):
        if row.role == "demand":
            assert row.scale * abs(row.physical_multiplier) == pytest.approx(10.)
            assert value * row.physical_multiplier == pytest.approx(expected[len(row.terms)])
        remaining = next(x for x in residual.hard.rows if x.functional_key == row.functional_key)
        assert remaining.low / remaining.scale == pytest.approx((row.low - value) / row.scale)
    for factor in (0, 4):
        valid = FACTOR_MASK.copy()
        valid[group[0], factor] = False
        with pytest.raises(FieldSupportUnavailable):
            remaining_field_request(request, initial, replace(current, valid=valid))
    directions = rotated_directions(2)
    np.testing.assert_allclose(directions.T @ directions, 1.5 * np.eye(2), atol=1.e-14)
    soft = soft_temperature_request(support, SCALES, 0, 2).preferences[0]
    desired = dict(zip(soft.sites, soft.desired, strict=True))
    assert desired[group[0]] == pytest.approx(2 * (directions[0, 0]/np.sqrt(2) + directions[0, 1]/np.sqrt(6)))
    assert transport_request({"sites": None}, SCALES, 0, 2) is None
