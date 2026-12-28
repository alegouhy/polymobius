import numpy as np
import pytest

from polymobius import engines
from polymobius.masks import INSIDE, check, fill, used
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm, inverse
from polymobius.register import register
from polymobius.sampling import Locator
from polymobius.surface import Surface

from conftest import randn
from test_register import f, small_cfg


def test_fill():
    s = icosphere(4)
    known = s.V[:, 2] > -0.3
    x = np.stack([np.where(known, s.V[:, 0], 9), np.where(known, 2.0, 9)], 1)
    y = fill(s.F, known, x)
    assert np.array_equal(y[known], x[known]) and np.allclose(y[:, 1], 2) and abs(y[~known, 0]).max() < 1
    assert fill(s.F, np.ones(s.n, bool), x) is x
    with pytest.raises(ValueError, match='nothing to use'):
        fill(s.F, np.zeros(s.n, bool), x)


def test_check_and_used():
    s = icosphere(3)
    assert check(None, 5) is None and check(np.ones(5), 5) is None and check([0, 2, 1], 3).tolist() == [False, True, True]
    for bad, said in ((np.zeros(5), 'keeps no vertex'), (np.ones(4), 'has 4 values for 5')):
        with pytest.raises(ValueError, match=said):
            check(bad, 5)
    a, b, at = s.V[:, 2] > 0, s.V[:, 0] > 0, Locator(s.V, s.F)
    assert used(None, None, at, s.V) is None and np.array_equal(used(a, None, at, s.V), a) and np.array_equal(used(a, b, at, s.V), a & b)
    assert INSIDE < 1


def pair(noise=0.0, k=5):
    s, G = icosphere(k), expm(np.array([0.1, -0.05, 0.08]), np.array([0.03, 0.02, -0.03]))
    V = apply(G, s.V)
    ms = [X[:, 2] > -0.6 for X in (s.V, V)]
    return [Surface(s.V, s.F, {'sulc': np.where(m, f(X), noise * randn(s.n))}) for X, m in zip((s.V, V), ms)], ms, G


@pytest.mark.parametrize('symmetric', [False, True])
def test_what_is_outside_does_not_count(symmetric, engine):
    name, cfg = engines.name(engine), small_cfg(symmetric)
    (R, M), ms, G = pair()
    (A, B), _, _ = pair(50.0)
    r, n = (register(*x, config=cfg, engine=name, masks=ms) for x in ((R, M), (A, B)))
    Y = r.transform(R.V)
    assert np.array_equal(Y, n.transform(R.V)) and r.cc['sulc'] == pytest.approx(n.cc['sulc']) and r.cc['sulc']['after'] > 0.99
    d = np.linalg.norm(Y - apply(inverse(G), R.V), axis=1)
    assert np.median(d[ms[0]]) < 0.005 and d.max() < 0.3
    assert (np.linalg.det(Y[R.F]) > 0).all()


def test_one_mask_and_the_exchange(engine):
    name, cfg = engines.name(engine), small_cfg(True)
    (R, M), ms, _ = pair()
    a = register(R, M, config=cfg, engine=name, masks=(ms[0], None)).transform
    b = register(M, R, config=cfg, engine=name, masks=(None, ms[0])).transform
    assert np.linalg.norm(a(R.V) - b.inverse(R.V), axis=1).max() < 1e-4
    full, plain = (register(R, M, config=cfg, engine=name, masks=m).transform(R.V) for m in ((np.ones(R.n), None), None))
    assert np.array_equal(full, plain)


def test_masks_that_do_not_meet(engine):
    (R, M), _, _ = pair(k=4)
    cfg = small_cfg(True, max_angle=5.0)
    with pytest.raises(ValueError, match='do not overlap'):
        register(R, M, config=cfg, engine=engines.name(engine), masks=(R.V[:, 2] > 0.5, M.V[:, 2] < -0.5))
    with pytest.raises(ValueError, match='mask of the moving sphere has 3 values'):
        register(R, M, config=cfg, engine=engines.name(engine), masks=(None, [1, 0, 1]))
