import json
import math

import numpy as np
import pytest

from polymobius import engines, io
from polymobius.cli import main
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm, inverse, unit
from polymobius.surface import Surface
from polymobius.transform import Transform

registers = pytest.mark.skipif(not engines.available(), reason='needs PyTorch or JAX')

SMALL = '''
[init]
max_angle = 30.0
stages = [[10.0, 8.0, 3], [3.0, 4.0, 4]]

[[levels]]
centres = 1
work = 3
spins = [0, -20, 20]
iterations = 5
global = true

[[levels]]
centres = 2
work = 4
spins = [0, -20, 20]
iterations = 6
'''


def f(X):
    return np.sin(9 * X[:, 0]) * np.cos(7 * X[:, 1]) + np.sin(11 * X[:, 2] + 3 * X[:, 0])


def test_register_apply_spherify(tmp_path, engine):
    s = icosphere(5)
    G = expm(math.radians(10) * unit(np.array([0.3, -0.7, 0.5], dtype=float)),
             np.zeros(3, dtype=float))
    Gi = expm(-math.radians(10) * unit(np.array([0.3, -0.7, 0.5], dtype=float)),
              np.zeros(3, dtype=float))
    io.save(tmp_path / 'a.vtk', Surface(s.V, s.F))
    io.save(tmp_path / 'b.vtk', Surface(s.V, s.F))
    io.save_data(tmp_path / 'a.txt', f(s.V))
    io.save_data(tmp_path / 'b.txt', f(s.V @ Gi[:3, :3].T))
    (tmp_path / 'small.toml').write_text(SMALL)
    out = tmp_path / 'out'
    main(['register', '-r', str(tmp_path / 'a.vtk'), '-m', str(tmp_path / 'b.vtk'), '-o', str(out),
          '-rf', str(tmp_path / 'a.txt'), '-mf', str(tmp_path / 'b.txt'), '--config', str(tmp_path / 'small.toml'), '--variant', 'A', '--metric', 'mse', '-q', '--engine', engines.name(engine)])
    info = json.loads((out / 'registration.json').read_text())
    assert info['engine'] == engines.name(engine) and info['variant'] == 'A' and info['metric'] == 'mse' and info['symmetric'] and info['levels'][-1]['history'][-1]['cc'] > 0.99
    assert info['cc']['a']['after'] > 0.99 > info['cc']['a']['before']
    Y = io.load(out / 'ref_on_mov.vtk').V / 100
    assert np.linalg.norm((Y - s.V @ G[:3, :3].T), axis=1).max() < 0.01
    assert np.linalg.norm((io.load(out / 'mov_on_ref.vtk').V / 100 - s.V @ Gi[:3, :3].T), axis=1).max() < 0.01
    T = Transform.load(out / 'transform.npz')
    assert np.allclose(T(s.V), Y, atol=1e-6)
    assert abs(io.load_data(out / 'mov_b_on_ref.txt') - f(s.V)).max() < 0.1
    main(['transform', '-t', str(out / 'transform.npz'), '-i', str(out / 'ref_on_mov.vtk'), '-o', str(tmp_path / 'back.vtk'), '--inverse'])
    assert np.linalg.norm(io.load(tmp_path / 'back.vtk').V / 100 - s.V, axis=1).max() < 1e-5
    io.save(tmp_path / 'ell.vtk', Surface(s.V * np.array([2.0, 1.0, 0.8], dtype=float), s.F))
    main(['spherify', '-i', str(tmp_path / 'ell.vtk'), '-o', str(tmp_path / 'ell_sphere.vtk'), '-sulc', str(tmp_path / 'ell.sulc'),
          '-curv', str(tmp_path / 'ell.curv.gii'), '-hull', str(tmp_path / 'ell.hull.txt'), '-q'])
    X = io.load(tmp_path / 'ell_sphere.vtk').V
    assert np.allclose(np.linalg.norm(X, axis=1), np.full((len(X),), 100, dtype=X.dtype), atol=1e-3) and (np.linalg.det(X[s.F]) > 0).all()
    main(['spherify', '-i', str(tmp_path / 'ell.vtk'), '-o', str(tmp_path / 'ell_sphere2.vtk'), '--method', 'min_distortion', '--radius', '1', '-q'])
    Y = io.load(tmp_path / 'ell_sphere2.vtk').V
    assert (np.linalg.det(Y[s.F]) > 0).all() and np.linalg.norm(Y - X / 100, axis=1).max() > 0.01 and abs(np.linalg.norm(Y[0]) - 1) < 1e-5
    assert io.load_data(tmp_path / 'ell.sulc').shape == (len(X),) and io.load_data(tmp_path / 'ell.curv.gii').shape == (len(X),)
    assert abs(io.load_data(tmp_path / 'ell.hull.txt')).max() < 1e-3   # an ellipsoid is convex


@registers
def test_mobius_and_rigid_only(tmp_path):
    from polymobius.mobius import inverse
    s = icosphere(5)
    G = expm(0.15 * unit(np.array([0.3, -0.7, 0.5], dtype=float)),
             0.1 * np.array([0.2, 0.5, -0.4], dtype=float))
    io.save(tmp_path / 'a.vtk', Surface(s.V, s.F))
    io.save_data(tmp_path / 'a.txt', f(s.V))
    io.save_data(tmp_path / 'b.txt', f(apply(inverse(G), s.V)))
    (tmp_path / 'small.toml').write_text(SMALL)
    for mode in ('--mobius', '--rigid'):
        out = tmp_path / mode[2:]
        main(['register', '-r', str(tmp_path / 'a.vtk'), '-m', str(tmp_path / 'a.vtk'), '-o', str(out),
              '-rf', str(tmp_path / 'a.txt'), '-mf', str(tmp_path / 'b.txt'), '--config', str(tmp_path / 'small.toml'), mode, '-q'])
        T = Transform.load(out / 'transform.npz')
        info = json.loads((out / 'registration.json').read_text())
        assert not T.fields and len(info['levels']) == (1 if mode == '--mobius' else 0)
        err = np.linalg.norm((T(s.V) - apply(G, s.V)), axis=1).max()
        assert err < 0.01 if mode == '--mobius' else err > 0.02
        assert (out / 'rotation.npz').exists() and (out / 'mobius.npz').exists() == (mode == '--mobius')


@registers
def test_rotation_and_mobius_of_a_full_registration(tmp_path):
    s = icosphere(5)
    G = expm(np.array([0.05, -0.1, 0.08], dtype=float), np.array([0.02, 0.05, -0.04], dtype=float))
    io.save(tmp_path / 'a.vtk', Surface(s.V, s.F))
    io.save_data(tmp_path / 'a.txt', f(s.V))
    io.save_data(tmp_path / 'b.txt', f(apply(G, s.V)))
    (tmp_path / 'small.toml').write_text(SMALL)
    for direction in ('--symmetric', '--forward'):
        for name, mode in (('full', []), ('mobius', ['--mobius']), ('rotation', ['--rigid'])):
            main(['register', '-r', str(tmp_path / 'a.vtk'), '-m', str(tmp_path / 'a.vtk'), '-o', str(tmp_path / name), direction, *mode,
                  '-rf', str(tmp_path / 'a.txt'), '-mf', str(tmp_path / 'b.txt'), '--config', str(tmp_path / 'small.toml'), '-q'])
        info = json.loads((tmp_path / 'full' / 'registration.json').read_text())
        assert Transform.load(tmp_path / 'full' / 'transform.npz').fields
        for name in ('mobius', 'rotation'):
            part = Transform.load(tmp_path / 'full' / f'{name}.npz')
            assert np.allclose(part(s.V), Transform.load(tmp_path / name / 'transform.npz')(s.V), atol=1e-9)
            M = np.array(info[name], dtype=float)
            assert M.shape == ((4, 4) if name == 'mobius' else (3, 3)) and np.array_equal(M, part.G[:len(M), :len(M)])
        main(['transform', '-t', str(tmp_path / 'full' / 'mobius.npz'), '-i', str(tmp_path / 'a.vtk'), '-o', str(tmp_path / 'm.vtk')])
        main(['logeuclidean', '-i', str(tmp_path / 'full' / 'mobius.npz'), '--scale', '0.5', '-o', str(tmp_path / 'half.npz')])


def _rotated(tmp_path):
    """Two different meshes of the sphere and a transform that is a rotation of 0.3 rad about z."""
    ref, mov = icosphere(4), icosphere(5)
    G = expm(np.array([0, 0, 0.3], dtype=float), np.zeros(3, dtype=float))
    io.save(tmp_path / 'ref.vtk', Surface(ref.V, ref.F))
    io.save(tmp_path / 'mov.vtk', Surface(mov.V, mov.F))
    Transform(G).save(tmp_path / 't.npz')
    return ref, mov, G[:3, :3], ['transform', '-t', str(tmp_path / 't.npz'), '-r', str(tmp_path / 'ref.vtk'), '-m', str(tmp_path / 'mov.vtk')]


def test_apply_resamples_maps_both_ways(tmp_path):
    ref, mov, Q, cmd = _rotated(tmp_path)
    for flag, src, dst, A in (('-mf', mov, ref, Q), ('-rf', ref, mov, Q.T)):
        for k in range(3):
            io.save_data(tmp_path / 'x.txt', src.V[:, k])
            main(cmd + [flag, str(tmp_path / 'x.txt'), '-o', str(tmp_path / 'y.func.gii')])
            assert abs((io.load_data(tmp_path / 'y.func.gii') - (dst.V @ A.T)[:, k])).max() < 0.01


def test_apply_keeps_labels_and_their_names(tmp_path):
    import nibabel.freesurfer as fs
    ref, mov, Q, cmd = _rotated(tmp_path)
    lab = ((mov.V[:, 0] > 0)).astype(int) * 2
    ctab = np.array([[10, 20, 30, 0], [40, 50, 60, 0], [70, 80, 90, 0]])
    fs.write_annot(str(tmp_path / 'a.annot'), lab.astype(np.int32), ctab, ['u', 'v', 'w'], fill_ctab=True)
    main(cmd + ['-mf', str(tmp_path / 'a.annot'), '-o', str(tmp_path / 'b.annot')])
    out, _, names = io.read_annot(tmp_path / 'b.annot')
    x = (ref.V @ Q.T)[:, 0]
    sure = abs(x) > 0.05
    assert names == ['u', 'v', 'w'] and set(out.astype(int).tolist()) == {0, 2}
    assert (out.astype(int) == (x > 0).astype(int) * 2)[sure].all()
    io.save_data(tmp_path / 'l.txt', lab)
    main(cmd + ['-mf', str(tmp_path / 'l.txt'), '--labels', '-o', str(tmp_path / 'm.txt')])
    assert np.array_equal((io.load_data(tmp_path / 'm.txt')).astype(int), out.astype(int))


def test_apply_errors(tmp_path):
    ref, mov, Q, cmd = _rotated(tmp_path)
    io.save_data(tmp_path / 'x.txt', ref.V[:, 0])
    for bad in (cmd + ['-mf', str(tmp_path / 'x.txt'), '-o', str(tmp_path / 'y.txt')],
                cmd[:3] + ['-mf', str(tmp_path / 'x.txt'), '-o', str(tmp_path / 'y.txt')],
                cmd + ['-rf', str(tmp_path / 'x.txt'), '--inverse', '-o', str(tmp_path / 'y.txt')]):
        with pytest.raises(SystemExit, match='polymobius transform'):
            main(bad)


@registers
def test_no_gpu_is_a_clean_error(tmp_path, monkeypatch):
    monkeypatch.setattr(engines.get(), 'gpu', lambda: None)
    for device in ('gpu', 'cuda'):
        with pytest.raises(SystemExit, match='no usable GPU'):
            main(['register', '-r', 'a.vtk', '-m', 'b.vtk', '-rf', 'a.txt', '-mf', 'b.txt', '-o', str(tmp_path / 'out'), '--device', device])


def test_masks(tmp_path, engine):
    s = icosphere(5)
    G = expm(np.array([0.1, -0.05, 0.08]), np.zeros(3))
    out = lambda X: X[:, 2] < -0.6
    for x, X in (('a', s.V), ('b', apply(G, s.V))):
        io.save(tmp_path / f'{x}.vtk', s)
        io.save_data(tmp_path / f'{x}.txt', np.where(out(X), 5, f(X)))
    kept = np.flatnonzero(~out(s.V))
    (tmp_path / 'cortex.label').write_text(f'#!ascii label\n{len(kept)}\n' + ''.join(f'{i}  0 0 0 0\n' for i in kept))
    io.save_data(tmp_path / 'b.mask.txt', (~out(apply(G, s.V))).astype(float))
    (tmp_path / 'small.toml').write_text(SMALL)
    run = lambda *more: main(['register', '-r', str(tmp_path / 'a.vtk'), '-m', str(tmp_path / 'b.vtk'), '-rf', str(tmp_path / 'a.txt'), '-mf', str(tmp_path / 'b.txt'), '-o', str(tmp_path / 'out'),
                              '-c', str(tmp_path / 'small.toml'), '-q', '--engine', engines.name(engine), *more])
    run('-rmask', str(tmp_path / 'cortex.label'), '-mmask', str(tmp_path / 'b.mask.txt'))
    info = json.loads((tmp_path / 'out' / 'registration.json').read_text())
    assert info['masks'] == dict(reference=str(tmp_path / 'cortex.label'), moving=str(tmp_path / 'b.mask.txt')) and info['cc']['a']['after'] > 0.99
    d = np.linalg.norm(Transform.load(tmp_path / 'out' / 'transform.npz')(s.V) - apply(inverse(G), s.V), axis=1)
    assert np.median(d[kept]) < 0.01
    io.save_data(tmp_path / 'none.txt', np.zeros(s.n))
    with pytest.raises(SystemExit, match='none.txt keeps no vertex'):
        run('-rmask', str(tmp_path / 'none.txt'))
    (tmp_path / 'far.label').write_text('#!ascii label\n1\n99999 0 0 0 0\n')
    with pytest.raises(SystemExit, match='vertex 99999'):
        run('-rmask', str(tmp_path / 'far.label'))
