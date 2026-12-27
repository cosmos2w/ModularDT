"""Transport simultaneous residuals only on available Thermal supports."""
from types import SimpleNamespace

import numpy as np

from channelthermal.inverse.field_verification import residual_draws


def test_common_residuals_require_complete_pair_and_distinct_owners():
    request = SimpleNamespace(hard=SimpleNamespace(required_factors=((0, 0), (0, 4))))
    valid = np.ones((18, 1, 4), dtype=bool)
    bank = dict(valid=valid, disagreement=np.arange(18), median=9., owners=np.arange(18) // 2)
    # Neither side of the disagreement split contains eight distinct owners.
    selected = residual_draws(bank, request)
    np.testing.assert_array_equal(selected, np.arange(0, 18, 2))
    valid[0, 0, 3] = False
    assert residual_draws(bank, request)[0] == 1
    valid[:4, 0, 0] = False
    assert not len(residual_draws(bank, request))


def test_product_risk_retains_joint_errors_and_never_changes_public_values():
    from channelthermal.inverse.field_bank_diagnostics import physical_observation
    from channelthermal.inverse.field_feedback import ThermalFeedbackGoal
    from channelthermal.inverse.field_verification import risk_adjusted_progress
    from honf_inverse_core.assembly.field_encoding import FieldRequest
    from honf_inverse_core.assembly.spatial_conditions import SpatialRow, SpatialTerm, compile_rows

    raw = np.ones((8192, 5))
    root = physical_observation(raw, np.ones_like(raw, bool), {"reynolds": 100.})
    demand = SpatialRow((SpatialTerm(0, (0, 4), 1.),), "velocity temperature", 1., 3., None)
    request = FieldRequest(compile_rows((demand,)))
    goal = ThermalFeedbackGoal("fit", 0, {}, request)
    hold = goal.evaluate(root, root)
    residual = np.zeros((16, 1, 4))
    residual[8:, :, 0] = 1.
    residual[8:, :, 3] = 1.
    bank = dict(valid=np.ones_like(residual, dtype=bool), owners=np.arange(16), median=8.,
                disagreement=np.arange(16), residual=residual)
    low = risk_adjusted_progress(goal, root, root, hold, hold, bank, request, 0.)
    high = risk_adjusted_progress(goal, root, root, hold, hold, bank, request, 9.)
    assert low == (0., 16)
    assert high == (1., 16)
    np.testing.assert_array_equal(root.values, raw)
