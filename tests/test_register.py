import math

import numpy as np
import pytest
from conftest import randn

from polymobius import engines
from polymobius.arrays import to_numpy
from polymobius.mesh import icosphere, spacing
from polymobius.mobius import apply, expm, frames, inverse, theta_to_generator, unit
from polymobius.register import Frame, run
from polymobius.sampling import gaussian
from polymobius.surface import Surface
from polymobius.transform import PolyField, Transform, flow

D = float


def f(X):
    return np.sin(9 * X[:, 0]) * np.cos(7 * X[:, 1]) + np.sin(11 * X[:, 2] + 3 * X[:, 0])


def geo(x, y):
    return 2 * np.arcsin((np.linalg.norm(x - y, axis=-1) / 2).clip(max=1))


def warp(kn, h, amp, spin, seed):
    g = np.random.default_rng(seed)
    n = icosphere(kn).V
    th = np.concatenate([amp * h * g.standard_normal((n.shape[0], 2,)), math.radians(spin) * g.standard_normal((n.shape[0], 1,)),
                    0.05 * g.standard_normal((n.shape[0], 1,))], 1)
    return PolyField(n, 0.8 * spacing(kn), L=np.concatenate(theta_to_generator(th, frames(n)), 1))


def level(engine, Rw, Mw, W, k, G=None, frozen=(), sigma=0.6, symmetric=False, **kw):
    """One local level on its own (variant A without the fold guard unless asked)."""
    from types import SimpleNamespace
    kw = dict(dict(variant='A', fade=0.05), **kw)
    a = engine.array
    P = engine.Blocks(Surface(a(W.V), a(W.F)), k)
    fld = engine.Field(P.centres, sigma * P.h)
    frame = Frame(None if G is None else a(G), [*(engine.Field(a(u.anchors), u.sigma, u.bg, a(u.L)) for u in frozen), fld], symmetric)
    if 'guard' in kw:
        kw['guard'] = [(a(V), a(F), m) for V, F, m in kw['guard']]
    history = run(engine, P, a(Rw[:, None]), a(Mw[:, None]), frame, fld, **kw)
    return SimpleNamespace(field=PolyField(to_numpy(fld.anchors), fld.sigma, fld.bg, to_numpy(fld.L)), blocks=P, history=history)


def errors(out, u, X):
    phi = Transform(None, [out.field], 8, 4)(X)
    return geo(X, flow(X, [u])) / out.blocks.h, geo(phi, flow(X, [u])) / out.blocks.h


def test_synthetic_coarse_warp(engine):
    W, k = icosphere(4), 2
    u = warp(0, spacing(k), 0.8, 15, 3)
    out = level(engine, f(W.V), f(flow(W.V, [u], -1.0)), W, k, spins=(0, -20, 20))
    e0, e = errors(out, u, W.V)
    cc = [r['cc'] for r in out.history]
    assert np.median(e0) > 0.3 and np.median(e) < 0.03 and np.quantile(e, 0.9) < 0.06
    assert cc[-1] > 0.999 and all(b > a - 1e-3 for a, b in zip(cc, cc[1:]))
    assert len(out.history) <= 6


def test_frozen_and_global_are_composed(engine):
    W, k = icosphere(4), 2
    u = warp(0, spacing(k), 0.6, 10, 1)
    G = expm(0.1 * np.array([0.3, -0.5, 0.8], dtype=D), np.zeros(3, dtype=D))
    Mw = f(flow(apply(inverse(G), W.V), [u], -1.0))
    out = level(engine, f(W.V), Mw, W, k, G=G, frozen=[u])
    assert len(out.history) <= 3 and out.history[0]['cc'] > 0.999
    assert np.linalg.norm((Transform(G, [u, out.field], 8, 4)(W.V) - apply(G, flow(W.V, [u]))), axis=1).max() < 0.02 * out.blocks.h


@pytest.fixture(scope='module')
def level1(sd_sulc):
    s, W, k = sd_sulc, icosphere(5), 3
    resample = lambda X: gaussian(s.V, s.F, s.data['sulc'], X, 0.35 * spacing(k))
    return W, k, resample, resample(W.V)


def test_coarse_warp_on_sulc(level1, engine):
    W, k, resample, Rw = level1
    u = warp(1, spacing(k), 1.0, 15, 3)
    out = level(engine, Rw, resample(flow(W.V, [u], -1.0)), W, k, spins=(0, -20, 20))
    e0, e = errors(out, u, W.V)
    assert np.median(e0) > 0.4 and np.median(e) < 0.03 and np.quantile(e, 0.9) < 0.06
    assert out.history[0]['cc'] < 0.8 and out.history[-1]['cc'] > 0.998


def test_level_scale_warp_on_sulc(level1, engine):
    W, k, resample, Rw = level1
    u = warp(k, spacing(k), 0.5, 5, 4)
    out = level(engine, Rw, resample(flow(W.V, [u], -1.0)), W, k, spins=(0, -20, 20), sigma_elastic=0.3)
    e0, e = errors(out, u, W.V)
    assert np.median(e) < 0.35 * np.median(e0) and np.quantile(e, 0.9) < 0.45 * np.quantile(e0, 0.9)
    assert out.history[-1]['cc'] > 0.99


def small_cfg(symmetric, max_angle=30.0, variant='B'):
    from polymobius import config
    c = config.load()
    c['symmetric'], c['variant'] = symmetric, variant
    c['init'] = dict(search=True, max_angle=max_angle, stages=[[10.0, 8.0, 3], [3.0, 4.0, 4]])
    c['levels'] = [dict(centres=1, work=3, spins=[0, -20, 20], iterations=5, **{'global': True}),
                   dict(centres=2, work=4, spins=[0, -20, 20], iterations=6)]
    return c


def synthetic_pair(G, u):
    s = icosphere(6)
    A = Surface(s.V, s.F, {'sulc': f(s.V)})
    return A, Surface(s.V, s.F, {'sulc': f(flow(apply(inverse(G), s.V), [u], -1.0))})


def test_rotation_helpers():
    from polymobius.register import half, rotation, rotation_log
    w = np.array([0.4, -1.1, 0.7], dtype=D)
    assert np.allclose(rotation_log(rotation(w)), w, atol=1e-12)
    assert np.allclose(half(rotation(w)) @ half(rotation(w)), rotation(w), atol=1e-12)
    assert np.allclose(half(inverse(rotation(w))), inverse(half(rotation(w))), atol=1e-12)


@pytest.mark.parametrize('symmetric', [False, True])
def test_global_step(symmetric, engine):
    from polymobius.register import register, rotation_log
    G = expm(math.radians(15) * unit(np.array([0.3, -0.7, 0.5], dtype=D)), np.zeros(3, dtype=D))
    A, B = synthetic_pair(G, PolyField(icosphere(0).V, 1.0))
    seen = []
    its = []
    T = register(A, B, engine=engines.name(engine), config=small_cfg(symmetric), levels=1, callback=lambda n, t, i: seen.append((n, t)), progress=lambda i, k, n, t: its.append((i, k, n, t(A.V)))).transform
    assert [a[:2] for a in its] == [(0, k) for k in range(len(its))] and its[-1][1] <= its[-1][2] and np.allclose(its[-1][3], T(A.V))
    assert [n for n, _ in seen] == ['init', 'level 0'] and np.array_equal(seen[-1][1](A.V), T(A.V))
    Gf = to_numpy(T.G if T.pre is None else T.G @ T.pre)
    assert np.linalg.norm(rotation_log(Gf @ inverse(G))) < 0.01 * spacing(1)


@pytest.mark.parametrize('metric, change', [('cc', lambda x: 3 * x + 2), ('cc2', lambda x: 2 - 3 * x), ('mse', lambda x: x)])
def test_metrics(metric, change, engine):
    from polymobius.register import register
    k = 2
    G, u = expm(0.1 * np.array([0.3, -0.5, 0.8], dtype=D), np.zeros(3, dtype=D)), warp(k, spacing(k), 0.6, 5, 1)
    A, B = synthetic_pair(G, u)
    B.data['sulc'] = change(B.data['sulc'])
    cfg = small_cfg(True)
    cfg['init']['search'] = False
    r = register(A, B, engine=engines.name(engine), config=cfg, metric=metric)
    e = lambda Y: np.linalg.norm((Y - apply(G, flow(A.V, [u]))), axis=1).mean()
    assert r.metric == metric and e(r.transform(A.V)) < 0.4 * e(A.V) and r.levels[-1]['history'][-1]['cc'] > 0.9
    with pytest.raises(ValueError, match='unknown metric'):
        register(A, B, engine=engines.name(engine), config=cfg, metric='x')


@pytest.mark.parametrize('symmetric', [False, True])
@pytest.mark.parametrize('metric, change', [('cc', lambda x: 3 * x + 2), ('cc2', lambda x: 2 - 3 * x), ('mse', lambda x: x)])
def test_rotation_search_large_angle(metric, change, symmetric, engine):
    from polymobius.register import register, rotation_log
    G = expm(math.radians(120) * unit(np.array([0.6, 0.2, -0.7], dtype=D)), np.zeros(3, dtype=D))
    A, B = synthetic_pair(G, PolyField(icosphere(0).V, 1.0))
    g = lambda X: f(X) + X[:, 0] * X[:, 1] + X[:, 2] ** 2   # f is odd: cc2 cannot tell it from its antipodal copy
    A.data['sulc'], B.data['sulc'] = g(A.V), change(g(apply(inverse(G), B.V)))
    r = register(A, B, engine=engines.name(engine), config=small_cfg(symmetric, 180.0), levels=1, metric=metric)
    T = r.transform
    assert abs(r.init['angle'] - 120) < 3 and r.init['cc'] > 0.9
    assert np.linalg.norm(rotation_log(to_numpy(T.G if T.pre is None else T.G @ T.pre) @ inverse(G))) < 0.02 * spacing(1)


def test_symmetric_swap_is_inverse(engine):
    from polymobius.register import register
    G = expm(math.radians(10) * unit(np.array([0.3, -0.7, 0.5], dtype=D)), np.zeros(3, dtype=D))
    A, B = synthetic_pair(G, warp(0, spacing(2), 0.6, 10, 5))
    ab, ba = register(A, B, engine=engines.name(engine), config=small_cfg(True)), register(B, A, engine=engines.name(engine), config=small_cfg(True))
    X = icosphere(4).V
    assert geo(X, ab.transform(X)).max() > math.radians(5)
    assert geo(ba.transform(X), ab.transform.inverse(X)).max() < 1e-8
    assert geo(ba.transform(ab.transform(X)), X).max() < 1e-7
    assert ab.levels[-1]['history'][-1]['cc'] > 0.99


def test_symmetric_swap_on_sulc_pair(sd_pair, engine):
    from polymobius import config
    from polymobius.register import register
    A, B = sd_pair
    c = small_cfg(True)
    c['levels'] = config.load()['levels'][:1]
    ab, ba = register(A, B, engine=engines.name(engine), config=c), register(B, A, engine=engines.name(engine), config=c)
    X = icosphere(4).V
    assert geo(ba.transform(X), ab.transform.inverse(X)).max() < 1e-8
    assert abs(ab.init['angle'] - 12) < 3 and ab.levels[0]['history'][-1]['cc'] > 0.73


@pytest.mark.parametrize('variant', ['A', 'B'])
@pytest.mark.parametrize('symmetric', [False, True])
def test_variants(variant, symmetric, engine):
    from polymobius.register import register
    G = expm(math.radians(8) * unit(np.array([0.3, -0.7, 0.5], dtype=D)), np.zeros(3, dtype=D))
    A, B = synthetic_pair(G, warp(0, spacing(2), 0.6, 10, 6))
    r = register(A, B, engine=engines.name(engine), variant=variant, symmetric=symmetric, config=small_cfg(not symmetric, variant='A' if variant == 'B' else 'B'))
    assert r.variant == variant and r.symmetric == symmetric and (r.transform.pre is not None) == symmetric
    assert r.levels[-1]['history'][-1]['cc'] > 0.99
    X = icosphere(4).V
    truth = apply(G, flow(X, [warp(0, spacing(2), 0.6, 10, 6)]))
    assert np.median(geo(r.transform(X), truth)) < 0.05 * spacing(2)


def test_resample_coarse_native_mesh(engine):
    from polymobius.register import resample
    def resample(S, D, W, s, engine, f=resample):
        a = engine.array
        return to_numpy(f(Surface(a(S.V), a(S.F)), a(D), Surface(a(W.V), a(W.F)), s, engine))
    s, W = icosphere(2), icosphere(6)
    S, D = s, f(s.V)[:, None]
    out = resample(S, D, W, math.radians(0.7), engine)
    assert np.isfinite(out).all() and out.shape == (W.V.shape[0], 1)
    fine = Surface(icosphere(6).V, icosphere(6).F)
    assert np.allclose(resample(fine, f(fine.V)[:, None], icosphere(4), 0.05, engine), gaussian(fine.V, fine.F, f(fine.V)[:, None], icosphere(4).V, 0.05))


def test_cap_spin_and_fold_guard():
    from polymobius.register import Guard, cap_spin
    folds = lambda frame, meshes: sum(int(b.sum()) for b in Guard(frame, [(V, F, False) for V, F in meshes]).base)
    n = icosphere(2).V
    L = randn(n.shape[0], 6)
    C = cap_spin(L, n, 0.1)
    s = (C[:, :3] * n).sum(1)
    assert abs(s).max() <= 0.1 + 1e-12 and np.allclose(C[:, 3:], L[:, 3:])
    t0, t1 = L[:, :3] - (L[:, :3] * n).sum(1, keepdims=True) * n, C[:, :3] - s[:, None] * n
    assert np.allclose(t0, t1)
    W = icosphere(4)
    f = PolyField(n, 0.15)
    frame = Frame(None, [f])
    assert folds(frame, [(W.V, W.F)]) == 0
    f.L = np.zeros((n.shape[0], 6))
    f.L[:, :3] = 25.0 * n * np.sign(randn(n.shape[0], 1))
    assert folds(frame, [(W.V, W.F)]) > 0


def test_guard_leaves_no_new_fold(engine):
    W, k = icosphere(4), 2
    u = warp(0, spacing(k), 1.5, 40, 3)
    g = np.random.default_rng(0)
    N = icosphere(3)
    V = N.V + 0.2 * spacing(3) * g.standard_normal(N.V.shape)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    mesh = [(V, N.F, False)]
    base = np.linalg.det(V[N.F]) <= 0
    new = lambda out: int(((np.linalg.det(Transform(None, [out.field], 8, 4)(V)[N.F]) <= 0) & ~base).sum())
    Rw, Mw = f(W.V), f(flow(W.V, [u], -1.0))
    free = level(engine, Rw, Mw, W, k, sigma=0.2, sigma_fusion=0.6, spins=(0, -20, 20))
    held = level(engine, Rw, Mw, W, k, sigma=0.2, sigma_fusion=0.6, spins=(0, -20, 20), guard=mesh)
    assert new(free) > 0 and new(held) == 0
    assert held.history[-1]['cc'] > 0.9 * free.history[-1]['cc'] and any(h.get('halved', 0) for h in held.history)


@pytest.mark.parametrize('symmetric', [False, True])
def test_variant_b(symmetric, engine):
    W, k = icosphere(4), 2
    u = warp(0, spacing(k), 0.8, 15, 3)
    out = level(engine, f(W.V), f(flow(W.V, [u], -1.0)), W, k, spins=(0, -20, 20), variant='B', sigma_fusion=0.6, symmetric=symmetric)
    e0, e = errors(out, u, W.V)
    assert np.median(e0) > 0.3 and np.median(e) < 0.03 and out.history[-1]['cc'] > 0.995


def test_memo_maps_are_exact():
    from polymobius.register import Frame, Guard
    W, n = icosphere(4), icosphere(2).V
    f, g = PolyField(n, 0.3, L=0.1 * randn(n.shape[0], 6)), PolyField(n, 0.2)
    frame = Frame(expm(np.array([0.1, 0.2, -0.1], dtype=D), np.zeros(3, dtype=D)), [f, g], symmetric=True)
    gd = Guard(frame, [(W.V, W.F, False), (W.V.copy(), W.F, True)], 0.0, 8, 4)
    T, plain = frame.transform(), Transform(frame.transform().G, [f], 8, 4, pre=frame.transform().pre)
    assert len(frame.memo.items) == 2 and np.array_equal(T(W.V), gd.Y[0]) and np.array_equal(T(W.V), plain(W.V))
    assert np.array_equal(T.inverse(W.V), plain.inverse(W.V))
    g.L = 0.05 * randn(n.shape[0], 6)
    assert not np.array_equal(T(W.V), gd.Y[0]) and np.allclose(T.inverse(T(W.V)), W.V, atol=1e-6)


def test_feature_errors(engine):
    from polymobius.register import register
    s = icosphere(3)
    A = Surface(s.V, s.F, {'sulc': f(s.V)})
    with pytest.raises(KeyError):
        register(A, A, engine=engines.name(engine), features=['curv'])
    with pytest.raises(ValueError):
        register(A, A, engine=engines.name(engine), features=['sulc'], weights=[1.0, 2.0])
