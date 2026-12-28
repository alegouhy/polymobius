import numpy as np
import pytest

from conftest import randn

from polymobius.metrics import METRICS, cc, cc2, mse

D = float


def data(*shape):
    return randn(*shape), randn(*shape)


def test_cc_residual_is_correlation():
    a, b = data(20, 37)
    m = np.ones((20, 37), dtype=bool)
    r, conf = cc(a, b, m)
    ref = np.stack([np.corrcoef(np.stack([x, y]))[0, 1] for x, y in zip(a, b)])
    assert np.allclose((r ** 2).sum(-1), 2 * (1 - ref), atol=1e-12)
    assert np.allclose(conf, ref.clip(min=0), atol=1e-12)


def test_invariances():
    a = randn(5, 37)
    m = np.ones((5, 37), dtype=bool)
    r, conf = cc(a, 3 * a + 2, m)
    assert abs(r).max() < 1e-12 and np.allclose(conf, np.ones((5), dtype=D))
    assert cc(a, -2 * a + 1, m)[1].max() == 0
    r, conf = cc2(a, -2 * a + 1, m)
    assert abs(r).max() < 1e-12 and np.allclose(conf, np.ones((5), dtype=D))
    r, conf = mse(a, a, m)
    assert abs(r).max() == 0 and np.allclose(conf, np.ones((5), dtype=D))
    assert np.allclose((mse(a, a + 1, m)[0] ** 2).sum(-1), 37)


@pytest.mark.parametrize('f', METRICS.values())
def test_mask(f):
    a, b = data(4, 37)
    m = np.ones((4, 37), dtype=bool)
    m[:, 31:] = False
    r, conf = f(a, b, m)
    a2, b2 = a.copy(), b.copy()
    a2[:, 31:], b2[:, 31:] = 100.0, -50.0
    r2, conf2 = f(a2, b2, m)
    assert (r[:, 31:] == 0).all() and np.allclose(r, r2) and np.allclose(conf, conf2)
    assert np.allclose(r[:, :31], f(a[:, :31], b[:, :31], m[:, :31])[0])


def test_channels_and_batch():
    a, b = data(6, 11, 37, 2)
    m = np.ones((6, 11, 37), dtype=bool)
    r, conf = cc(a, b, m, weights=[3.0, 1.0])
    assert r.shape == (6, 11, 74) and conf.shape == (6, 11)
    c0, c1 = cc(a[..., 0], b[..., 0], m)[1], cc(a[..., 1], b[..., 1], m)[1]
    one = cc(a[..., 0], b[..., 0], m)[0]
    assert np.allclose(1 - 0.5 * (r ** 2).sum(-1), 0.75 * (1 - 0.5 * (one ** 2).sum(-1)) + 0.25 * (1 - 0.5 * (cc(a[..., 1], b[..., 1], m)[0] ** 2).sum(-1)))
    assert (conf <= np.maximum(c0, c1) + 1e-12).all()
