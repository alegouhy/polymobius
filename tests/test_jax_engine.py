"""The JAX engine against the PyTorch one."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import rand, randn

torch = pytest.importorskip('torch')
pytest.importorskip('jax')
import polymobius as pm
from polymobius import jax_engine as je
from polymobius import metrics
from polymobius import torch_engine as te
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm, unit
from polymobius.search import Match
from polymobius.transform import flow

jnp = je.jnp
NUDGE = np.array([1.1e-6, 0.7e-6, -0.9e-6])   # no point exactly on an edge, where either triangle is valid


def smooth(X, seed=0, n=40):
    g = np.random.default_rng(seed)
    return np.sin(X @ (7 * g.standard_normal((n, 3))).T + 6 * g.random(n)).mean(1) * 4


def pair(k=5, maps=1):
    s = icosphere(k)
    Y = apply(expm(np.array([0.12, -0.05, 0.1]), np.array([0.05, 0.03, -0.04])), s.V)
    a, b = ({f'm{i}': smooth(X, i) for i in range(maps)} for X in (Y, s.V))
    return pm.Surface(s.V, s.F, a), pm.Surface(s.V, s.F, b)


@pytest.fixture
def nudged(monkeypatch):
    lm, jlm = te.Blocks.lm, je._lm
    monkeypatch.setattr(te.Blocks, 'lm', lambda s, a, M, t, *k, **q: lm(s, a, M, t + torch.tensor(NUDGE), *k, **q))
    monkeypatch.setattr(je, '_lm', lambda *a: jlm(*a[:-2], a[-2] + NUDGE, a[-1]))


def test_point_location_and_sampling():
    W, y = icosphere(4), unit(randn(5000, 3))
    D = randn(W.V.shape[0], 2)
    ref = te.sample(*(te.array(x) for x in (W.V, W.F, D, y))).numpy()
    m = je.Mesh(W.V, W.F)
    assert np.allclose(je._sample(m.data, m.values(D), y), ref, atol=1e-12)
    assert np.allclose(je.sample(W.V, W.F, D, y), ref, atol=1e-12)


@pytest.mark.parametrize('name', ['cc', 'cc2', 'mse'])
@pytest.mark.parametrize('channels', [1, 3])
def test_similarities(name, channels):
    a, b, mask = randn(6, 37, channels), randn(6, 37, channels), rand(6, 37) > 0.1
    w, db = np.arange(1.0, channels + 1), np.random.default_rng(0).normal(size=(6, 37, channels, 3))
    f = metrics.METRICS[name]
    for x, y in zip(f(*(jnp.asarray(x) for x in (a, b, mask)), w), f(*(torch.as_tensor(x) for x in (a, b, mask)), list(w))):
        assert np.allclose(x, y, atol=1e-12)
    J = [jnp.asarray(x) for x in (a, b, db, mask, w)]
    for x, y in zip(je.normal(f, *J), je.normal(lambda *k: f(*k), *J)):   # by hand, and automatic
        assert np.allclose(x, y, atol=1e-11)


@pytest.mark.parametrize('order, steps', [(2, 4), (4, 8)])
def test_flow(order, steps):
    P, X = icosphere(2).V, unit(randn(3000, 3))
    L = [0.2 * randn(len(P), 6) for _ in range(2)]
    ra, rb = [], []
    a = flow(te.array(X), [te.Field(te.array(P), s, L=te.array(l)) for s, l in zip((0.3, 0.15), L)], 0.5, steps, order, ra)
    b = flow(X, [je.Field(P, s, L=l) for s, l in zip((0.3, 0.15), L)], 0.5, steps, order, rb)
    assert abs(a.numpy() - b).max() < 1e-10 and np.allclose(torch.stack(ra), np.stack(rb), atol=1e-10)


@pytest.mark.parametrize('name', ['cc', 'cc2', 'mse'])
def test_blocks_and_neighbourhoods(name, nudged):
    R, M = pair(4, 2)
    D = [np.stack(list(s.data.values()), 1) for s in (R, M)]
    p, q = te.Blocks(icosphere(4, te.array(np.zeros(1))), 2, metric=name), je.Blocks(icosphere(4), 2, metric=name)
    a, b = (x.match(*map(e.array, D), p.h, (0, -20, 20), weights=[1.0, 2.0]) for e, x in ((te, p), (je, q)))
    a = Match(*(x.numpy() for x in vars(a).values()))
    assert abs(a.theta - b.theta).max() < 1e-6 and abs(a.weight - b.weight).max() < 1e-6
    for x, y in zip(te.Neighbourhoods(p.centres)(p, Match(*map(te.array, vars(a).values()))), je.Neighbourhoods(q.centres)(q, a)):
        assert abs(x.numpy() - y).max() < 1e-7


@pytest.mark.parametrize('variant, symmetric, metric', [('B', True, 'cc'), ('A', True, 'cc2'), ('B', False, 'mse')])
def test_register(variant, symmetric, metric, nudged):
    R, M = pair()
    a, b = (pm.register(R, M, features=['m0'], levels=2, variant=variant, symmetric=symmetric, metric=metric, engine=e) for e in ('torch', 'jax'))
    assert np.linalg.norm(a.transform(R.V) - b.transform(R.V), axis=1).max() < 1e-5
    assert np.linalg.norm(b.transform.inverse(b.transform(R.V)) - R.V, axis=1).max() < 1e-4
    assert b.cc['m0']['after'] > 0.99


def test_similarity_given_as_a_function(nudged):
    R, M = pair()
    def f(a, b, mask, weights=None):
        r = ((a - b) * mask[..., None])[..., 0]
        return r, jnp.exp(-(r ** 2).mean(-1))
    def g(a, b, mask, weights=None):
        r = ((a - b) * mask[..., None])[..., 0]
        return r, torch.exp(-(r ** 2).mean(-1))
    a, b = pm.register(R, M, features=['m0'], levels=2, metric=g, engine='torch'), pm.register(R, M, features=['m0'], levels=2, metric=f, engine='jax')
    assert a.metric == 'g' and b.cc['m0']['after'] > 0.99
    assert np.linalg.norm(a.transform(R.V) - b.transform(R.V), axis=1).max() < 1e-5


@pytest.mark.parametrize('a, b', [('jax', 'torch'), ('torch', 'jax')])
def test_saved_by_one_read_by_the_other(tmp_path, a, b):
    R, M = pair(4)
    T = pm.register(R, M, features=['m0'], levels=2, engine=a).transform
    T.save(tmp_path / 't.npz')
    U = pm.Transform.load(tmp_path / 't.npz', b)
    assert isinstance(U.G, torch.Tensor) == (b == 'torch') and abs(U(R.V) - T(R.V)).max() < 1e-9 and abs(U.inverse(R.V) - T.inverse(R.V)).max() < 1e-9
    assert abs(U(torch.as_tensor(R.V)).numpy() - U(R.V)).max() < 1e-14   # the points may be of either kind


def test_wrong_engine():
    R, M = pair(3)
    with pytest.raises(ValueError, match='expected'):
        pm.register(R, M, features=['m0'], engine='numpy')


def test_single_precision():
    R, M = pair()
    a, b = (pm.register(R, M, features=['m0'], levels=2, engine='jax', dtype=d) for d in ('float64', 'float32'))
    assert b.dtype == 'float32' and b.cc['m0']['after'] > 0.99
    assert np.degrees(np.median(np.linalg.norm(a.transform(R.V) - b.transform(R.V), axis=1))) < 0.05


def test_the_slices_of_a_gpu(monkeypatch):
    R, M = pair(4)
    a = pm.register(R, M, features=['m0'], levels=2, engine='jax')
    cpu = je.jax.devices('cpu')[0]

    @contextmanager
    def on(dtype):
        with je._x64(dtype == np.float64), je.jax.default_device(cpu):
            yield
    monkeypatch.setattr(je, '_device', lambda dtype: SimpleNamespace(platform='cuda'))   # its slices, computed on the CPU
    monkeypatch.setattr(je, 'on', on)
    b = pm.register(R, M, features=['m0'], levels=2, engine='jax')
    assert np.linalg.norm(a.transform(R.V) - b.transform(R.V), axis=1).max() < 1e-6
