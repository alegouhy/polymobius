import math

import pytest
import scipy.spatial
import numpy as np
from conftest import jittered

from conftest import randn

from polymobius import io
from polymobius.mesh import icosphere
from polymobius.sampling import Locator, Neighbors, gaussian, interp, sample


def points(n):
    y = randn(n, 3)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def brute(V, F, y):
    T = V[F]
    raw = np.stack([y @ np.cross(T[:, (i + 1) % 3], T[:, (i + 2) % 3]).T for i in range(3)], -1)
    s = raw.sum(-1)
    return np.where(s > 0, raw.min(-1) / s, -np.inf).argmax(1)


@pytest.mark.parametrize('mesh', ['ico', 'jittered'])
def test_locator_contains(mesh):
    V, F = (icosphere(4).V, icosphere(4).F) if mesh == 'ico' else jittered(4)
    assert (np.linalg.det(V[F]) > 0).all()
    y = points(2000)
    f, lam = Locator(V, F).locate(y)
    assert np.array_equal(f, brute(V, F, y))
    assert lam.min() > -1e-12 and np.allclose(lam.sum(1), np.ones(len(y), dtype=y.dtype))
    p = (lam[..., None] * V[F[f]]).sum(1)
    assert np.allclose(p / np.linalg.norm(p, axis=1, keepdims=True), y, atol=1e-12)


def test_interp_linear_exact():
    V, F = jittered(4)
    loc, a, y = Locator(V, F), np.array([0.3, -1.2, 0.7], dtype=float), points(3000)
    vals = np.stack([V @ a + 0.5, V[:, 2]], 1)
    f, lam = loc.locate(y)
    p = (lam[..., None] * V[F[f]]).sum(1)
    assert np.allclose(interp(vals, F, f, lam), np.stack([p @ a + 0.5, p[:, 2]], 1), atol=1e-12)
    assert np.allclose(sample(loc, vals[:, 0], y), p @ a + 0.5, atol=1e-12)


def test_interp_gradcheck():
    torch = pytest.importorskip('torch')
    s = icosphere(3, torch.zeros(1, dtype=torch.float64))
    loc, vals = Locator(s.V, s.F), torch.as_tensor(randn(s.n))
    g = s.V[s.F].mean(1)[:20]
    y = (g / g.norm(dim=1, keepdim=True)).requires_grad_()
    assert torch.autograd.gradcheck(lambda q: sample(loc, vals, q), (y,))


def test_neighbors_complete():
    V, F = jittered(4)
    X = icosphere(2).V
    r = 0.2
    q, j, _ = Neighbors(V, r).pairs(X)
    d = np.arccos((X @ V.T).clip(-1, 1))
    for i in range(X.shape[0]):
        assert set(j[q == i].tolist()) == set(np.flatnonzero(d[i] <= r + 1e-12))


def test_constant_preserved():
    V, F = jittered(5)
    X = icosphere(3).V
    assert np.allclose(gaussian(V, F, np.full((V.shape[0],), 2.5, dtype=V.dtype), X, 0.05), np.full((X.shape[0],), 2.5, dtype=V.dtype))


def test_smooth_field_and_channels():
    V, F = jittered(6)
    X = icosphere(4).V
    vals = np.stack([V[:, 2], V[:, 0] * V[:, 1]], 1)
    out = gaussian(V, F, vals, X, 0.03)
    assert out.shape == (X.shape[0], 2)
    assert abs((out[:, 0] - X[:, 2])).max() < 2e-3
    assert abs((out[:, 1] - X[:, 0] * X[:, 1])).max() < 5e-3


def test_area_weighting_removes_density_bias():
    s = icosphere(5)
    dense = s.V[:, 2] > 0.6
    extra = s.V[dense] + 0.004 * randn(int(dense.sum()), 3)
    V = np.concatenate([s.V, extra / np.linalg.norm(extra, axis=1, keepdims=True)])
    F = scipy.spatial.ConvexHull(V).simplices.astype(int)
    F = np.where((np.linalg.det(V[F]) < 0)[:, None], F[:, [0, 2, 1]], F)
    vals = ((V[:, 2] > 0.6)).astype(float)
    x = np.array([[math.sqrt(1 - 0.6 ** 2), 0, 0.6]], dtype=V.dtype)
    out = gaussian(V, F, vals, x, 0.1)
    assert abs(out.item() - 0.5) < 0.05


def test_fsaverage5_sulc(fsaverage5):
    s = io.load(fsaverage5 / 'lh.sphere', data={'sulc': fsaverage5 / 'lh.sulc'}).unit()
    X = icosphere(4).V
    out = gaussian(s.V, s.F, s.data['sulc'], X, 0.02)
    assert np.isfinite(out).all()
    assert np.corrcoef(np.stack([out, gaussian(s.V, s.F, s.data['sulc'], X, 0.03)]))[0, 1] > 0.95


def test_gaussian_falls_back_where_kernel_is_empty():
    s, X = icosphere(2), icosphere(5).V
    vals = np.stack([s.V[:, 0], s.V[:, 1] ** 2], 1)
    out = gaussian(s.V, s.F, vals, X, 0.01)
    assert np.isfinite(out).all()
    near = np.linalg.norm((X[:, None] - s.V[None]), axis=-1).min(1) < 1e-9
    assert np.allclose(out[near], vals[np.linalg.norm((X[near][:, None] - s.V[None]), axis=-1).argmin(1)])
    far = ~near
    assert np.allclose(out[far], sample(Locator(s.V, s.F), vals, X[far]))
    assert np.isfinite(gaussian(s.V, s.F, s.V[:, 2], X, 0.01)).all()


def test_hinted_faces_match_search():
    s = icosphere(5)
    loc = Locator(s.V, s.F, tiled=True)
    y = np.concatenate([points(4000), s.V[:2000], s.V[s.F[:500]].mean(1)])
    y = y / np.linalg.norm(y, axis=1, keepdims=True)
    f = loc.faces(y)
    moved = 0.01 * randn(*y.shape)
    for hint in (f, loc.faces((y + moved) / np.linalg.norm(y + moved, axis=1, keepdims=True)), np.random.default_rng(0).integers(0, s.F.shape[0], f.shape)):
        assert np.array_equal(loc.faces(y, hint=hint), f)
    prev = loc.faces(y, prev=f)
    assert np.array_equal(prev, Locator(s.V, s.F).faces(y, prev=f))
