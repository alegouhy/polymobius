import numpy as np
import pytest


from polymobius import carry, io, places, remesh
from polymobius.cli import main
from polymobius.mesh import icosphere
from polymobius.remesh import quality
from polymobius.spherify import check_surface
from polymobius.surface import Surface


def _bad(k=4):
    """Bumpy ellipsoid with thin triangles."""
    s = icosphere(k)
    a = 1.5 * s.V[:, 0]
    X = np.stack([s.V[:, 0], s.V[:, 1] * np.cos(a) - s.V[:, 2] * np.sin(a), s.V[:, 1] * np.sin(a) + s.V[:, 2] * np.cos(a)], 1)   # twisted: the same sphere, sheared triangles
    return Surface(X * np.array([3., 2, 1.5], dtype=X.dtype) * (1 + 0.1 * np.sin(4 * X[:, :1])), s.F)


@pytest.mark.parametrize('n', [None, 1000, 5000])
def test_even_triangles(n):
    s = _bad()
    V, F, (f, lam), d = remesh(s.V, s.F, n)
    check_surface(F, len(V))
    assert abs(len(V) / (n or s.n) - 1) < 0.05
    assert np.percentile(quality(s.V, s.F), 1) < 18 and np.percentile(quality(V, F), 1) > 30 and quality(V, F).min() > 20
    assert d[0] <= d[1] < 0.1 and np.allclose(carry(s.V, s.F, (f, lam)), V, atol=1e-9)   # on the original surface
    volume = lambda V, F: np.linalg.det(V[F]).sum() / 6
    assert abs(volume(V, F) / volume(s.V, s.F) - 1) < 0.02


def test_same_every_time_and_places():
    s = _bad(3)
    a, b = remesh(s.V, s.F), remesh(s.V, s.F)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    V, F, place, d = a
    assert np.linalg.norm((carry(V, F, places(s.V, s.F, V, F)) - s.V), axis=1).max() <= d[1] + 1e-9
    labels = ((s.V[:, 0] > 0)).astype(int)
    x = carry(labels, s.F, place, labels=True)
    assert ((x == (V[:, 0] > 0))).astype(float).mean() > 0.97 and set(x.tolist()) == {0, 1}


def test_flat_blade_is_kept():   # two sheets that touch, joined at their rims
    s = icosphere(4)
    V = s.V * np.array([3., 3, 1e-3], dtype=s.V.dtype)
    X, F, (f, _), d = remesh(V, s.F)
    assert d[1] < 0.3 and X[:, 0].max() > 2.8
    side = lambda V, F: np.sign(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2])
    up = np.bincount(F.ravel(), np.repeat(side(X, F), 3), len(X))
    inner = (abs(up) > 4.5) & (np.linalg.norm(X[:, :2], axis=1) < 2.5)
    assert inner.sum() > 500 and ((side(V, s.F)[f][inner] == np.sign(up[inner]))).astype(float).mean() > 0.99   # values are read on the right side


def test_refused():
    s = icosphere(3)
    with pytest.raises(ValueError, match='not closed'):
        remesh(s.V, s.F[1:])
    with pytest.raises(ValueError, match='vertices'):
        remesh(s.V, s.F, 10)


def test_command(tmp_path, capsys):
    s = _bad(3)
    io.save(tmp_path / 'a.ply', s); io.save_data(tmp_path / 'x.txt', s.V[:, 0])
    main(['remesh', '-i', str(tmp_path / 'a.ply'), '-o', str(tmp_path / 'out' / 'b.ply'), '--vertices', '1000', '-map', str(tmp_path / 'x.txt'), str(tmp_path / 'y.txt')])
    t, y = io.load(tmp_path / 'out' / 'b.ply'), io.load_data(tmp_path / 'y.txt')
    assert abs(t.n - 1000) < 50 and abs((y - t.V[:, 0])).max() < 1e-4 and 'at most' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='values for'):
        main(['remesh', '-i', str(tmp_path / 'a.ply'), '-o', str(tmp_path / 'c.ply'), '-map', str(tmp_path / 'y.txt'), str(tmp_path / 'z.txt')])
