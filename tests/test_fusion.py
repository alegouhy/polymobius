import numpy as np
import pytest
from conftest import rand, randn

from polymobius.fusion import BlockKernel, fuse, update_norm, welsch
from polymobius.mesh import icosphere, spacing
from polymobius.mobius import frames, theta_to_generator
from polymobius.sampling import kernel

D = float


def setup(k=3):
    n = icosphere(k).V
    return n, spacing(k)


def test_block_kernel_matches_dense():
    n, h = setup()
    L, lam = randn(n.shape[0], 6), rand(n.shape[0])
    K = kernel(((n[:, None] - n[None]) ** 2).sum(-1), 0.6 * h) * lam
    ref = (K @ L) / (K.sum(1) + 0.05)[:, None]
    assert np.allclose(BlockKernel(n, 0.6 * h)(L, lam, 0.05), ref, atol=1e-12)


def test_constant_and_fade():
    n, h = setup()
    L = np.array([0.1, -0.2, 0.3, 0.05, 0.0, -0.1], dtype=D) + np.zeros((n.shape[0], 1))
    B = BlockKernel(n, 0.6 * h)
    assert np.allclose(B(L), L, atol=1e-12)
    lam = (n[:, 2] > 0).astype(D)
    out = B(L, lam, 0.05)
    assert np.allclose(out[n[:, 2] < -3 * 0.6 * h], np.zeros(6, dtype=D))
    inside = n[:, 2] > 3 * 0.6 * h
    assert (np.linalg.norm(out[inside] - L[inside], axis=1) < 0.03 * np.linalg.norm(L[0])).all()


def test_welsch_rejects_outlier():
    n, h = setup()
    base = np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.0], dtype=D)
    L = base + 0.03 * randn(n.shape[0], 6)
    i = 100
    L[i] = np.array([-2.0, 1.0, 0.5, 0.3, 0.0, 0.0], dtype=D)
    nb = (np.linalg.norm(n - n[i], axis=1) < 1.2 * h) & (np.arange(n.shape[0]) != i)
    lam = np.ones(n.shape[0], dtype=D)
    B = BlockKernel(n, 0.6 * h)
    plain = B(L, lam, 0.05)
    out, w = fuse(B, L, lam)
    assert w[i] < 1e-6 and np.median(w) > 0.8
    err = lambda X: np.linalg.norm(X - base, axis=-1)
    assert err(out[i]) < 0.2 * err(plain[i]) and err(out[nb]).mean() < 0.3 * err(plain[nb]).mean()
    assert np.allclose(welsch(L, L, lam), lam)


def test_update_norm_is_the_motion_of_the_centres():
    n, _ = setup(2)
    th = np.concatenate([0.1 * randn(n.shape[0], 2), randn(n.shape[0], 2)], 1)
    L = np.concatenate(theta_to_generator(th, frames(n)), 1)
    assert np.allclose(update_norm(n, L), np.linalg.norm(th[:, :2], axis=1), atol=1e-12)


def test_neighbourhoods_are_icosphere_rings():
    from polymobius.fusion import neighbourhoods
    from polymobius.mesh import adjacency, rings
    W = icosphere(2)
    S, m = neighbourhoods(W.V)
    R, mr = rings(adjacency(W.F, W.V.shape[0]), np.arange(W.V.shape[0]), 1)
    assert np.array_equal(np.sort(np.where(m, S, -1), 1), np.sort(np.where(mr, R, -1), 1))


@pytest.mark.parametrize('seed', [0, 1])
def test_fit_mobius_recovers_transform(seed):
    torch = pytest.importorskip('torch')
    from polymobius.mobius import apply, expm, unit
    from polymobius.torch_engine import _omega_beta, fit_mobius
    g = np.random.default_rng(seed)
    n = unit(g.standard_normal((5, 3,)))
    X = unit(n[:, None] + 0.2 * g.standard_normal((5, 40, 3,)))
    X, n, p = (torch.as_tensor(x) for x in (X, n, 0.1 * g.standard_normal((5, 4))))
    Q = apply(expm(*_omega_beta(p, n)), X)
    q, e = fit_mobius(X, Q, torch.ones(5, 40, dtype=torch.float64), n, iters=3)
    assert np.allclose(q, p, atol=1e-8) and e.max() < 1e-16
