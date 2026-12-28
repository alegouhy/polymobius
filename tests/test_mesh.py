import math

import numpy as np
import pytest

from polymobius.mesh import adjacency, count, edges, faces, icosphere, rings, vertex_areas


@pytest.mark.parametrize('k', range(6))
def test_counts_and_euler(k):
    s = icosphere(k)
    assert s.n == count(k) and s.F.shape[0] == 20 * 4 ** k
    assert s.n - edges(s.F).shape[0] + s.F.shape[0] == 2
    assert np.allclose(np.linalg.norm(s.V, axis=1), np.ones(s.n, dtype=s.V.dtype))


@pytest.mark.parametrize('k', range(1, 6))
def test_nested(k):
    assert np.array_equal(icosphere(k).V[:count(k - 1)], icosphere(k - 1).V)


def test_outward_and_regular():
    s = icosphere(5)
    assert (np.linalg.det(s.V[s.F]) > 0).all()
    E = edges(s.F)
    L = np.linalg.norm((s.V[E[:, 0]] - s.V[E[:, 1]]), axis=1)
    assert L.max() / L.min() < 1.25


def test_children_inside_parent():
    s, Fs = icosphere(4), faces(4)
    for parent, child in zip(Fs[:-1], Fs[1:]):
        g = s.V[child].mean(1)
        p = parent[np.arange(child.shape[0]) // 4]
        assert (np.stack([np.linalg.det(np.stack([g, s.V[p[:, (i + 1) % 3]], s.V[p[:, (i + 2) % 3]]], 1)) for i in range(3)], 1) > 0).all()


def test_areas():
    s = icosphere(6)
    assert abs(vertex_areas(s.V, s.F).sum() / (4 * math.pi) - 1) < 2e-3


def test_adjacency_and_rings():
    s = icosphere(4)
    A = adjacency(s.F, s.n)
    deg = (A >= 0).sum(1)
    assert (deg[:12] == 5).all() and (deg[12:] == 6).all()
    idx, mask = rings(A, np.arange(s.n), 3)
    q = mask.sum(1)
    pidx, pmask = rings(A, np.arange(12), 3)
    near = np.zeros(s.n, dtype=bool)
    near[pidx[pmask]] = True
    assert (q[:12] == 31).all() and (q[~near] == 37).all() and ((q >= 31) & (q <= 37)).all()
    assert (idx[mask] < s.n).all()
    i = 100
    ring = set(idx[i][mask[i]].tolist())
    assert i in ring and set(A[i][A[i] >= 0].tolist()) <= ring
