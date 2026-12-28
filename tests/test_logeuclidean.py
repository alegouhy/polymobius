from pathlib import Path

import numpy as np
import pytest

from polymobius.cli import main
from polymobius.logeuclidean import Velocity, combine, load_transform, mobius_log
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm
from polymobius.transform import PolyField, Transform

D = float
X = icosphere(4).V


def vec(*x):
    return np.array(x, dtype=D)


def transform(seed, symmetric=True, w=(0.1, -0.2, 0.15), c=(0.03, 0.02, -0.04)):
    g = np.random.default_rng(seed)
    n = icosphere(2).V
    f = PolyField(n, 0.2, L=0.15 * g.standard_normal((len(n), 6,)))
    H = expm(vec(*w), vec(*c))
    return Transform(H, [f], pre=H if symmetric else None)


def err(a, b):
    return np.linalg.norm(a - b, axis=1).max()


def test_mobius_log():
    x = vec(0.5, -1.9, 1.2, 0.3, 0.1, -0.6)
    assert np.allclose(mobius_log(expm(x[:3], x[3:])), x, atol=1e-9)
    with pytest.raises(ValueError, match='180'):
        mobius_log(np.diag(vec(1, -1, -1, 1)) @ np.diag(vec(1, 1, 1, -1)))


@pytest.mark.parametrize('symmetric', [True, False])
def test_velocity_gives_the_transform_and_its_inverse(symmetric):
    T = transform(0, symmetric)
    v = Velocity.from_transform(T)
    assert err(T(X), X) > 0.1
    assert err(v(X), T(X)) < 2e-4 and err(v.inverse(X), T.inverse(X)) < 2e-4
    assert err(v.inverse(v(X)), X) < 1e-5
    i = v.inverted()
    assert err(i(X), T.inverse(X)) < 2e-4 and err(i.inverse(X), T(X)) < 2e-4


def test_linear_operations():
    a, b = (Velocity.from_transform(transform(s)) for s in (1, 2))
    a.steps = b.steps = 32      # compares integrations with different numbers of steps
    assert err((0 * a)(X), X) < 1e-12
    assert err(combine([a, a, a], mean=True)(X), a(X)) < 1e-9
    assert err(combine([a, b], [3, 1], mean=True)(X), (0.75 * a + b / 4)(X)) < 1e-6
    assert err(combine([a, b], [1, -1])(X), (a - b)(X)) < 1e-5
    local = Velocity(0 * a.xi, a.v, a.steps)
    assert err((0.5 * local)((0.5 * local)(X)), local(X)) < 1e-5
    for w in ([1], [1, 2, 3]):
        with pytest.raises(ValueError):
            combine([a, b], w)
    with pytest.raises(ValueError, match='zero'):
        combine([a, b], [1, -1], mean=True)


def test_global_only():
    H = expm(vec(0.3, 0.1, 0.0), vec(0.0, 0.1, 0.0))
    v = Velocity.from_transform(Transform(H, pre=H))
    assert err(v(X), Transform(H, pre=H)(X)) < 1e-9
    assert err((0.5 * v)(X), Transform(H)(X)) < 1e-9


def test_command_line(tmp_path):
    from polymobius import io
    from polymobius.surface import Surface
    p = lambda n: str(tmp_path / n)
    T, U = transform(1), transform(2)
    T.save(p('t.npz')); a, b = Velocity.from_transform(T), Velocity.from_transform(U)
    a.save(p('a.npz')); b.save(p('b.npz'))
    main(['logeuclidean', '-i', p('a.npz'), p('b.npz'), '--mean', '-w', '1', '3', '-o', p('m.npz')])
    assert err(load_transform(p('m.npz'))(X), (0.25 * a + 0.75 * b)(X)) < 1e-5
    main(['logeuclidean', '-i', p('t.npz'), '--inverse', '-o', p('i.npz')])
    main(['logeuclidean', '-i', p('a.npz'), '--scale', '-0.5', '-o', p('s.npz')])
    assert err(load_transform(p('s.npz'))(X), (-0.5 * a)(X)) < 1e-5
    io.save(tmp_path / 's.vtk', Surface(X, icosphere(4).F))
    main(['transform', '-t', p('i.npz'), '-i', p('s.vtk'), '-o', p('o.vtk')])
    assert err(io.load(tmp_path / 'o.vtk').V / 100, T.inverse(X)) < 3e-4
    for bad in (['a.npz', 'b.npz', '--inverse'], ['a.npz', 'b.npz', '--sum', '-w', '1']):
        with pytest.raises(SystemExit, match='logeuclidean'):
            main(['logeuclidean', '-o', p('x.npz'), '-i'] + [p(x) if x.endswith('.npz') else x for x in bad])


def test_exponentiate(tmp_path):
    from polymobius.logeuclidean import exponentiate
    T = transform(3)
    v = Velocity.from_transform(T)
    E = exponentiate(v)
    assert E.flipped() == (0, 0)
    Z = apply(expm(vec(0.3, 0.2, 0.1), vec(0, 0, 0)), X)      # away from the vertices of the icospheres
    coarse = exponentiate(Velocity.from_transform(T, 6))
    for f in (lambda t: t(Z), lambda t: t.inverse(Z)):
        e6, e7 = err(f(coarse), f(T)), err(f(E), f(T))
        assert e7 < 1e-3 and e7 < e6 / 2.5                    # second order in the spacing of the icosphere
    v.save(tmp_path / 'v.npz')
    main(['exponentiate', '-i', str(tmp_path / 'v.npz'), '-o', str(tmp_path / 'e.npz')])
    assert err(load_transform(tmp_path / 'e.npz')(X), E(X)) < 1e-5
    with pytest.raises(ValueError, match='no velocity'):
        Velocity.from_transform(E)
    with pytest.raises(SystemExit, match='already'):
        main(['exponentiate', '-i', str(tmp_path / 'e.npz'), '-o', str(tmp_path / 'x.npz')])


@pytest.mark.parametrize('name', ['transform', 'velocity', 'sampled'])
def test_files_of_version_1(name):   # .pt, also written by the website
    d = Path(__file__).parent / 'data'
    assert err(load_transform(d / f'{name}.pt')(icosphere(1).V), np.load(d / 'expected.npz')[name]) < 1e-7


def test_not_a_transformation(tmp_path):
    import pickle
    import zipfile
    (tmp_path / 'a.npz').write_text('hello')
    with pytest.raises(ValueError, match='not a transformation'):
        load_transform(tmp_path / 'a.npz')
    with zipfile.ZipFile(tmp_path / 'b.pt', 'w') as z:
        z.writestr('b/data.pkl', pickle.dumps(print))
    with pytest.raises(pickle.UnpicklingError, match='unexpected content'):
        load_transform(tmp_path / 'b.pt')
