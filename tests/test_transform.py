import numpy as np
import pytest

from conftest import randn

from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm, xi
from polymobius.transform import PolyField, Transform, flow, velocity

D = float


def random_field(k=3, sigma=0.35, scale=0.3, **kw):
    n = icosphere(k).V
    return PolyField(n, sigma, L=scale * randn(n.shape[0], 6), **kw)


def dense_generators(f, X):
    d = 2 * np.arcsin((np.linalg.norm((X[:, None] - f.anchors[None]), axis=-1) / 2).clip(max=1))
    K = np.exp(-d ** 2 / (2 * f.sigma ** 2))
    return (K / (K.sum(1, keepdims=True) + f.bg)) @ f.L


def test_uniform_field_is_mobius():
    w, c, X = np.array([0.4, -0.9, 0.3], dtype=D), np.array([0.5, 0.2, -0.6], dtype=D), icosphere(4).V
    f = PolyField(icosphere(3).V, 0.3, bg=1e-12, L=np.concatenate([w, c]) + np.zeros((642, 1)))
    assert np.allclose(flow(X, [f], steps=32), apply(expm(w, c), X), atol=1e-6)


def test_compact_matches_dense():
    f, X = random_field(), icosphere(4).V
    full = PolyField(f.anchors, f.sigma, f.bg, f.L, cutoff=100.0)
    assert np.allclose(full.generators(X), dense_generators(f, X), atol=1e-12)
    assert abs((f.generators(X) - dense_generators(f, X))).max() < 0.05 * abs(f.L).max()


def test_linear_in_generators():
    f1, f2, X = random_field(), random_field(), icosphere(4).V
    s = PolyField(f1.anchors, f1.sigma, f1.bg, f1.L + f2.L)
    assert np.allclose(velocity(X, [s]), velocity(X, [f1]) + velocity(X, [f2]), atol=1e-12)
    g = s.generators(X)
    assert np.allclose(velocity(X, [s]), xi(g[:, :3], g[:, 3:], X))


def test_gradcheck_generators():
    torch = pytest.importorskip('torch')
    f, X = random_field(1, sigma=0.6), icosphere(1).V[:12]
    A, X = torch.as_tensor(f.anchors), torch.as_tensor(X)
    L = torch.as_tensor(f.L).requires_grad_()
    def run(L):
        return flow(X, [PolyField(A, f.sigma, f.bg, L)], steps=2)
    assert torch.autograd.gradcheck(run, (L,), fast_mode=True)


def test_inverse_consistency_and_global():
    G = expm(np.array([0.2, 0.5, -0.1], dtype=D), np.array([0.1, 0.0, 0.2], dtype=D))
    T = Transform(G, [random_field(3), random_field(4, sigma=0.2, scale=0.2)], steps=8)
    X = icosphere(4).V
    assert np.linalg.norm(T.inverse(T(X)) - X, axis=1).max() < 1e-8
    assert np.linalg.norm(T(T.inverse(X)) - X, axis=1).max() < 1e-8


def test_kernel_smooth_at_cutoff():
    from polymobius.sampling import kernel
    sig, d = 0.1, np.linspace(0, 0.35, 3501, dtype=D)
    K = kernel((2 * np.sin(d / 2)) ** 2, sig)
    assert abs(K[d >= 0.3]).max() < 1e-12 and np.allclose(K[d <= 0.2], np.exp(-d[d <= 0.2] ** 2 / (2 * sig ** 2)))
    assert abs(K[1:] - K[:-1]).max() < 2e-3


def test_fold_free():
    T, s = Transform(None, [random_field(3, sigma=0.3, scale=1.0)], steps=16), icosphere(4)
    Y = T(s.V)
    assert (np.linalg.det(Y[s.F]) > 0).all()


def test_save_load(tmp_path):
    T = Transform(expm(randn(3), np.zeros(3, dtype=D)), [random_field(2), random_field(3)], steps=6, order=2)
    T.save(tmp_path / 't.npz')
    U, X = Transform.load(tmp_path / 't.npz'), icosphere(3).V
    assert np.allclose(T(X), U(X), atol=1e-12) and U.steps == 6 and U.order == 2


def test_midpoint_close_to_rk4():
    f, X = random_field(3, scale=0.5), icosphere(4).V
    assert np.linalg.norm((flow(X, [f], steps=4, order=2) - flow(X, [f], steps=32)), axis=1).max() < 5e-3


def test_pre_map(tmp_path):
    G, H = expm(np.array([0.2, 0.5, -0.1], dtype=D), np.zeros(3, dtype=D)), expm(np.array([-0.3, 0.1, 0.4], dtype=D), np.zeros(3, dtype=D))
    f, X = random_field(3), icosphere(4).V
    T = Transform(G, [f], steps=8, pre=H)
    assert np.allclose(T(X), apply(G, flow(apply(H, X), [f], steps=8)))
    assert np.linalg.norm(T.inverse(T(X)) - X, axis=1).max() < 1e-8
    T.save(tmp_path / 't.npz')
    assert np.allclose(Transform.load(tmp_path / 't.npz')(X), T(X), atol=1e-12)


def test_to_and_load(tmp_path):
    T = Transform(expm(randn(3), np.zeros(3, dtype=D)), [random_field(2)], steps=6)
    X = icosphere(3).V
    assert np.allclose(T.to(dtype='float32')(X.astype('float32')), T(X), atol=1e-5)
