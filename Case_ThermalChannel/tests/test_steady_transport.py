import numpy as np
import pytest

from channelthermal.inverse.steady_transport import stationary_temperature


def test_heterogeneous_balance_and_mirror():
    rng = np.random.default_rng(47)
    heat = np.zeros((11, 17))
    heat[5:7, 4:7] = 2.
    flow = rng.normal(size=(*heat.shape, 2))
    flow[heat > 0] = 0.
    alpha = np.where(heat > 0, .01, .02)
    h = .08
    temp = stationary_temperature(flow, alpha, heat, spacing=h)
    np.testing.assert_allclose(temp[:, -1], temp[:, -2], atol=1e-10)
    np.testing.assert_allclose(temp[[0, -1]], 0., atol=1e-10)
    np.testing.assert_allclose(temp[:, 0], 0., atol=1e-10)
    assert np.min(temp) > -1e-10
    for j in range(1, 10):
        for i in range(1, 16):
            u, v = flow[j, i]
            residual = heat[j, i]
            for y, x in [(j-1, i), (j+1, i), (j, i-1), (j, i+1)]:
                residual += (.5 * (alpha[j, i] + alpha[y, x]) / h**2
                             + max(0., u*(i-x)+v*(j-y)) / h) * (temp[y, x] - temp[j, i])
            assert abs(residual) < 1e-10
    mirror = stationary_temperature(flow[::-1] * [1, -1], alpha[::-1], heat[::-1], spacing=h)
    np.testing.assert_allclose(temp, mirror[::-1], atol=1e-10)


def test_zero_load_and_invalid_inputs():
    heat = np.zeros((6, 8))
    flow = np.ones((*heat.shape, 2))
    alpha = np.full_like(heat, .02)
    assert not stationary_temperature(flow, alpha, heat, spacing=.5).any()
    with pytest.raises(ValueError):
        stationary_temperature(flow, -alpha, heat, spacing=.5)
    heat[1, -1] = 1.
    with pytest.raises(ValueError):
        stationary_temperature(flow, alpha, heat, spacing=.5)


@pytest.mark.parametrize("refined", [False, True])
def test_intake_uses_candidate_flow_and_preserves_identity(refined):
    from channelthermal.inverse.steady_transport import screen_intake

    members = np.array([[2., 2., 1.4], [5., 2., 1.2], [8., 3., 1.8], [6., 4., 1.1]])
    flow = np.zeros((64, 128, 2), dtype=np.float32)
    flow[..., 0] = 1.
    first = screen_intake(members, [0, 1], flow, refined=refined)
    swapped = screen_intake(members, [1, 0], flow, refined=refined)
    assert first.shape == (19,) and (first > 0.).all()
    np.testing.assert_allclose(swapped, first[[*range(16), 17, 16, 18]])
    np.testing.assert_allclose(first[8:16], 1.)
    assert first[-1] == pytest.approx(6.)
    assert (flow[..., 0] == 1.).all()
    with pytest.raises(ValueError):
        screen_intake(members, [1, 0], flow[:, :, 0], refined=refined)
