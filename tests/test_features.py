import numpy as np
from conftest import randn

from polymobius import features
from polymobius.features import curv, hull_depth, patch_correlation, sulc, wese
from polymobius.mesh import adjacency, icosphere, rings
from polymobius.mobius import apply, expm


def test_curvature_of_a_sphere():
    s = icosphere(5)
    for R in (1.0, 50.0):
        H = curv(s.V * R, s.F)
        assert np.allclose(H, np.full_like(H, -1 / R), rtol=0.01)


def test_sulc_of_a_sphere_is_flat_and_scale_invariant():
    s = icosphere(5)
    assert abs(sulc(s.V, s.F)).max() < 1e-3
    bump = s.V * (1 - 0.1 * np.exp(-((s.V - np.array([0.0, 0, 1], dtype=s.V.dtype)) ** 2).sum(1, keepdims=True) / 0.05))
    d1, d50 = sulc(bump, s.F), sulc(50 * bump, s.F)
    top = s.V[:, 2].argmax()
    assert d1[top] > 0 and d1[top] > np.quantile(d1, 0.99) * 0.99
    assert np.allclose(d50, 50 * d1, rtol=1e-6, atol=1e-9)


def test_dents_have_positive_curvature():
    s = icosphere(5)
    dent = s.V * (1 - 0.1 * np.exp(-((s.V - np.array([0.0, 0, 1], dtype=s.V.dtype)) ** 2).sum(1, keepdims=True) / 0.02))
    H = curv(dent, s.F)
    assert H[s.V[:, 2].argmax()] > 0 and H[s.V[:, 2].argmin()] < 0


def test_hull_depth():
    s = icosphere(5)
    assert abs(hull_depth(s.V, s.F)).max() < 1e-6
    r = 1 - 0.3 * np.exp(-(np.linalg.norm((s.V - np.array([1.0, 0, 0], dtype=s.V.dtype)), axis=1) / 0.3) ** 2)
    d, d50 = hull_depth(3 * r[:, None] * s.V, s.F), hull_depth(150 * r[:, None] * s.V, s.F)
    pole, far = s.V[:, 0].argmax(), s.V[:, 0] < -0.5
    assert 0.1 < d[pole] < 0.3 and d[far].max() < 1e-3 and np.allclose(d, d50)


def test_area_change_gradient():
    s = icosphere(6)
    c, t = np.array([0, 0, 0.3], dtype=float), np.tanh(0.3)
    g, d, w = features.area_change_gradient(100 * s.V, s.F, apply(expm(np.zeros(3, dtype=float), c), s.V))
    z = s.V[:, 2]
    e = abs(g - 0.02 * t * np.sqrt((1 - z ** 2).clip(min=0)) / (1 + t * z)) / g.max()   # log det J = constant - 2 log(1 + t z)
    assert np.median(e) < 1e-3 and np.quantile(e, 0.99) < 0.04 and e.max() < 0.1   # largest along the edges of the icosahedron
    assert abs(features.area_change_gradient(100 * s.V, s.F, apply(expm(c, np.zeros(3, dtype=float)), s.V))[0]).max() < 1e-12
    assert np.allclose(features.area_change(s.V, s.F, 2 * s.V), np.full((s.n,), np.log(4), dtype=float))


def test_patch_correlation():
    s = icosphere(3)
    a, b = randn(s.n), randn(s.n)
    b[:30] = 2.0   # constant there
    used = s.V[:, 2] > -0.5
    S, inside = rings(adjacency(s.F, s.n), np.arange(s.n), 2)
    for on in (None, used):
        r = patch_correlation(s.F, a, b, 2, on, chunk=100)
        for i in range(s.n):
            j = S[i][inside[i]]
            j = j if on is None else j[on[j]]
            if (on is None or on[i]) and np.ptp(b[j]) > 0:
                assert abs(r[i] - np.corrcoef(a[j], b[j])[0, 1]) < 1e-10
            else:
                assert np.isnan(r[i])


def test_wese():
    s = icosphere(4)
    dent = np.exp(-((s.V - s.V[0]) ** 2).sum(1) / 0.05)
    V = s.V * (1 - 0.2 * dent[:, None])
    d = wese(V, s.F)
    assert d.min() >= 0 and d.argmax() == 0 and d[s.V @ s.V[0] < 0].max() < 1e-6
    assert np.allclose(wese(3 * V + 1, s.F), 3 * d, atol=1e-9)
