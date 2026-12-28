import math
from types import SimpleNamespace

import numpy as np
import pytest

from polymobius.arrays import to_numpy
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm, frames, inverse, theta_to_generator, unit
from polymobius.sampling import gaussian
from polymobius.search import Match, candidates, contrast, hexgrid
from polymobius.transform import PolyField, flow

D = float
Z = np.zeros(3, dtype=D)


def blocks(engine, work, k):
    """Blocks of the engine, with NumPy arrays outside."""
    a = engine.array(np.zeros(1))
    P = engine.Blocks(icosphere(work, a), k)
    N = SimpleNamespace(n=P.n, h=P.h, **{x: to_numpy(getattr(P, x)) for x in ('V', 'P', 'mask', 'idx', 'centres')}, frames=frames(to_numpy(P.centres)))
    N.generators, N.points = (lambda th, f=f: to_numpy(f(engine.array(th))) for f in (P.generators, P.points))
    maps = lambda D: engine.array(D if D.ndim == 2 else D[:, None])
    N.reference = lambda R: to_numpy(P.reference(maps(R)))
    N.match = lambda R, M, r, *b, **kw: Match(*(to_numpy(x) for x in vars(P.match(maps(R), maps(M), r, *b, **kw)).values()))
    return N


def f(X):
    return np.sin(9 * X[:, 0]) * np.cos(7 * X[:, 1]) + np.sin(11 * X[:, 2] + 3 * X[:, 0])


def geo(x, y):
    return 2 * np.arcsin((np.linalg.norm(x - y, axis=-1) / 2).clip(max=1))


def axis(seed):
    g = np.random.default_rng(seed)
    return unit(g.standard_normal((3,)))


def theta(w, fr):
    """Block parameters (translation in the tangent plane, spin) of the rotation w at the centres of frames fr."""
    t = np.cross(w[None], fr[:, 2])
    return np.stack([(t * fr[:, 0]).sum(1), (t * fr[:, 1]).sum(1), (w * fr[:, 2]).sum(1)], 1)


def rotated(P, w, values=f):
    W = P.V
    return values(W), values(apply(inverse(expm(w, Z)), W)), theta(w, P.frames)


@pytest.fixture(scope='module')
def P(engine):
    return blocks(engine, 4, 2)


def test_hexgrid_and_candidates():
    H = hexgrid(0.3)
    d = np.linalg.norm((H[:, None] - H[None]), axis=-1) + 10 * np.eye(len(H), dtype=D)
    assert H.shape == (37, 2) and np.isclose(np.linalg.norm(H, axis=1).max(), np.array(0.3, dtype=D))
    assert np.allclose(d.min(1), np.full((37,), 0.1, dtype=D))
    c = candidates(0.3, (0, -20, 20))
    assert c.shape == (111, 3) and (c == 0).all(1).sum() == 1
    assert np.allclose(np.unique(c[:, 2]), np.radians(np.array([-20.0, 0, 20], dtype=D)))


def test_blocks(P):
    assert P.idx.shape == (162, 37)
    assert dict(zip(*np.unique(P.mask.sum(1), return_counts=True))) == {31: 12, 37: 150}
    assert ((P.idx == np.arange(162)[:, None]) & P.mask).any(1).all()
    assert np.allclose(P.centres, icosphere(2).V, atol=1e-15)
    assert geo(P.P, P.centres[:, None]).max() < 0.95 * P.h


def test_contrast(P):
    Rw = f(P.V)
    Rw[P.V[:, 2] > 0.5] = 1.0
    keep = contrast(P.reference(Rw), P.mask)
    assert not keep[P.centres[:, 2] > 0.8].any() and (keep[P.centres[:, 2] < 0.3]).astype(float).mean() > 0.9


def test_theta_meaning(P):
    w = 0.3 * axis(4)
    th = theta(w, P.frames)
    assert np.allclose(P.generators(th), np.concatenate([np.tile(w, (P.n, 1)), np.zeros((P.n, 3))], 1), atol=1e-12)
    assert np.allclose(P.points(th), apply(expm(w, Z), P.P), atol=1e-12)


@pytest.mark.parametrize('gain', [1.0, 2.5])
def test_rotation_recovered(P, gain):
    Rw, Mw, true = rotated(P, 0.6 * P.h * axis(0))
    m = P.match(Rw, gain * Mw + 1.0, P.h, spins=(0, -20, 20))
    assert m.theta.shape == (P.n, 3) and np.median(m.conf) > 0.99 and not m.boxed.any()
    err = (geo(P.points(m.theta), P.points(true)) * P.mask).sum(1) / P.mask.sum(1)
    assert np.median(err) < 0.02 * P.h and np.quantile(err, 0.9) < 0.05 * P.h
    assert np.median(abs((m.theta[:, 2] - true[:, 2]))) < math.radians(0.5)


def test_channels(P):
    g = lambda X: np.stack([f(X), np.cos(8 * X[:, 1] - 5 * X[:, 2])], 1)
    Rw, Mw, true = rotated(P, 0.6 * P.h * axis(0), g)
    m = P.match(Rw, Mw, P.h, spins=(0, -20, 20), weights=[0.7, 0.3])
    err = (geo(P.points(m.theta), P.points(true)) * P.mask).sum(1) / P.mask.sum(1)
    assert np.median(err) < 0.02 * P.h and np.median(m.conf) > 0.99


def test_lm_only_and_box(P):
    Rw, Mw, true = rotated(P, 0.2 * P.h * axis(1))
    m = P.match(Rw, Mw, 0.4 * P.h)
    assert np.median(np.linalg.norm((m.theta[:, :2] - true[:, :2]), axis=1)) < 0.02 * P.h
    Rw, Mw, true = rotated(P, 2.5 * P.h * axis(1))
    m = P.match(Rw, Mw, 0.5 * P.h)
    far = np.linalg.norm(true[:, :2], axis=1) > 1.5 * P.h
    assert m.boxed[far].astype(float).mean() > 0.3
    assert np.allclose(m.weight[m.boxed], 0.5 * m.conf[m.boxed] * contrast(P.reference(Rw), P.mask)[m.boxed])


@pytest.fixture(scope='module')
def level1(sd_sulc, engine):
    P = blocks(engine, 5, 3)
    s = sd_sulc
    resample = lambda X: gaussian(s.V, s.F, s.data['sulc'], X, 0.35 * P.h)
    return P, resample, resample(P.V)


@pytest.mark.parametrize('deg', [None, 20.0])
def test_rotation_on_sulc(level1, deg):
    P, resample, Rw = level1
    w = (0.8 * P.h if deg is None else math.radians(deg)) * unit(np.array([0.7092, -0.4042, -0.5776]))
    true = theta(w, P.frames)
    Mw = resample(apply(inverse(expm(w, Z)), P.V))
    sel = np.linalg.norm(true[:, :2], axis=1) < 0.9 * P.h
    err = {}
    for spins in [(0,), (0, -20, 20)]:
        m = P.match(Rw, Mw, P.h, spins=spins)
        ok = sel & (m.weight > 0)
        err[spins] = (np.linalg.norm((m.theta[:, :2] - true[:, :2]), axis=1)[ok] / P.h, np.degrees(abs((m.theta[:, 2] - true[:, 2]))[ok]))
    t, a = err[(0, -20, 20)]
    assert np.median(t) < 0.03 and np.quantile(t, 0.9) < 0.06 and np.quantile(a, 0.9) < 2
    if deg is not None:
        wrong = {k: (e[1] > 5).astype(float).mean() for k, e in err.items()}   # without spin candidates some blocks are trapped
        assert wrong[(0,)] > 0.05 and wrong[(0, -20, 20)] < 0.02


def test_smooth_warp_on_sulc(level1):
    P, resample, Rw = level1
    g = np.random.default_rng(3)
    n = icosphere(1).V
    th = np.concatenate([P.h * g.standard_normal((n.shape[0], 2,)), math.radians(15) * g.standard_normal((n.shape[0], 1,)),
                    0.05 * g.standard_normal((n.shape[0], 1,))], 1)
    u = PolyField(n, 0.8 * 4 * P.h, L=np.concatenate(theta_to_generator(th, frames(n)), 1))
    psi = flow(P.P.reshape(-1, 3), [u]).reshape(P.P.shape)
    err = lambda Y: (geo(Y, psi) * P.mask).sum(1) / P.mask.sum(1) / P.h
    m = P.match(Rw, resample(flow(P.V, [u], -1.0)), P.h, spins=(0, -20, 20))
    e0, e = err(P.P), err(P.points(m.theta))[m.weight > 0.5]
    assert np.median(e0) > 0.4 and np.median(e) < 0.15 and np.quantile(e, 0.9) < 0.3
