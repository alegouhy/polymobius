import numpy as np
from conftest import randn

from polymobius.mesh import icosphere, vertex_areas
from polymobius.spherify import _Distortion, conformal, min_distortion, unfold

D = float


def shape_distortion(Vs, Vt, F):
    """log2 ratio of the principal stretches of the piecewise linear map Vs -> Vt (0 where it is conformal)."""
    edges = lambda V: np.stack([V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]], -1)
    Es, Et = edges(Vs), edges(Vt)
    L = np.linalg.cholesky(Es.swapaxes(-1, -2) @ Es)
    C = np.linalg.solve(L, np.linalg.solve(L, Et.swapaxes(-1, -2) @ Et).swapaxes(-1, -2))
    ev = np.linalg.eigvalsh(0.5 * (C + C.swapaxes(-1, -2))).clip(min=1e-300)
    return 0.5 * np.log2(ev[:, 1] / ev[:, 0])


def test_ellipsoid_is_mapped_conformally():
    s = icosphere(5)
    V = s.V * np.array([3.0, 1.0, 0.7], dtype=D)
    X = conformal(V, s.F)
    d, r = shape_distortion(V, X, s.F), shape_distortion(V, V / np.linalg.norm(V, axis=1, keepdims=True), s.F)
    assert np.allclose(np.linalg.norm(X, axis=1), np.ones(s.n, dtype=D))
    assert (np.linalg.det(X[s.F]) > 0).all()
    assert np.median(d) < 0.1 and np.quantile(d, 0.99) < 0.25 and np.median(d) < 0.2 * np.median(r)
    A = vertex_areas(V, s.F)
    assert np.linalg.norm(((A[:, None] * X).sum(0) / A.sum())) < 1e-8


def test_minimal_distortion():
    from polymobius.features import area_distortion, shape_distortion as shape
    s = icosphere(4)
    size = lambda V, X: (area_distortion(V, s.F, X) ** 2).mean() + (shape(V, s.F, X) ** 2).mean()
    X, seen = s.V.copy(), []
    assert size(X, min_distortion(X, s.F)) < 1e-6     # the sphere is its own best map
    V = s.V * (1 + 0.25 * np.sin(6 * s.V[:, :1]) * np.cos(5 * s.V[:, 1:2])) * np.array([2.5, 1.0, 0.8], dtype=D)
    X = min_distortion(V, s.F, progress=seen.append)
    assert np.allclose(np.linalg.norm(X, axis=1), np.ones(s.n, dtype=D)) and (np.linalg.det(X[s.F]) > 0).all()
    assert seen == list(range(len(seen))) and 5 < len(seen) < 100
    assert size(V, X) < 0.6 * min(size(V, conformal(V, s.F)), size(V, V / np.linalg.norm(V, axis=1, keepdims=True)))
    E = _Distortion(V, s.F)
    d = randn(s.n, 3)
    Y, d = s.V, d - (d * s.V).sum(1, keepdims=True) * s.V
    assert abs((E.gradient(Y) * d).sum() - (E(Y + 1e-6 * d) - E(Y - 1e-6 * d)) / 2e-6) < 1e-6 * np.linalg.norm(E.gradient(Y)) * np.linalg.norm(d)


def test_unfold_repairs_flips():
    s = icosphere(4)
    X = s.V.copy()
    i = 100
    j = int(s.F[(s.F == i).any(1)][0][s.F[(s.F == i).any(1)][0] != i][0])
    X[i] = X[i] + 2.5 * (X[j] - X[i])
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    assert (np.linalg.det(X[s.F]) <= 0).any()
    Y = unfold(X, s.F)
    assert (np.linalg.det(Y[s.F]) > 0).all() and (np.linalg.norm(Y - X, axis=1) > 1e-12).sum() < 100


def _torus(m=12, k=8):
    i, j = np.meshgrid(np.arange(m), np.arange(k), indexing='ij')
    a, b, c, d = i * k + j, ((i + 1) % m) * k + j, ((i + 1) % m) * k + (j + 1) % k, i * k + (j + 1) % k
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]), m * k


def test_check_surface():
    import pytest
    from polymobius.mesh import icosphere
    from polymobius.spherify import check_surface
    s = icosphere(3)
    n, F = s.V.shape[0], s.F
    check_surface(F, n)
    cases = {'not closed': F[1:],
             'genus 1': _torus(),
             'connected components': np.concatenate([F, F + n]),
             'consistently oriented': np.concatenate([F[:1][:, ::-1], F[1:]]),
             'degenerate': np.concatenate([F, np.array([[0, 0, 1]])]),
             'no triangle': F}
    for msg, G in cases.items():
        G, m = G if isinstance(G, tuple) else (G, 2 * n if msg == 'connected components' else n + 1 if msg == 'no triangle' else n)
        with pytest.raises(ValueError, match=msg):
            check_surface(G, m)


def test_orient():
    from polymobius.spherify import check_surface, orient
    s = icosphere(3)
    n, F = s.V.shape[0], s.F
    assert orient(F)[1] == 0
    bad = F.copy()
    turned = np.array([0, 1, 2, 3, 70, 500, 501])
    bad[turned] = bad[turned][:, ::-1]
    G, k = orient(bad)
    check_surface(G, n)
    assert k == len(turned) and (np.linalg.det(s.V[G]) > 0).all()
    assert orient(F[1:])[1] == 0
