import numpy as np
import pytest

from conftest import rand, randn

from polymobius import io
from polymobius.mesh import icosphere


@pytest.fixture
def surf():
    s = icosphere(3)
    s.V = 100 * s.V
    s.data['sulc'] = randn(s.n)
    s.data['myelin'] = rand(s.n)
    return s


@pytest.mark.parametrize('ext', ['.vtk', '.vtp'])
def test_vtk_roundtrip(tmp_path, surf, ext):
    io.save(tmp_path / f'm{ext}', surf)
    r = io.load(tmp_path / f'm{ext}')
    assert np.array_equal(r.F, surf.F)
    assert np.allclose(r.V, surf.V)
    assert set(r.data) == {'sulc', 'myelin'}
    assert all(np.allclose(r.data[k], surf.data[k]) for k in surf.data)


def test_gifti_roundtrip(tmp_path, surf):
    io.save(tmp_path / 'm.surf.gii', surf)
    io.save_data(tmp_path / 'sulc.shape.gii', surf.data['sulc'])
    io.save_data(tmp_path / 'two.func.gii', np.stack([surf.data['sulc'], surf.data['myelin']], 1))
    r = io.load(tmp_path / 'm.surf.gii', data={'sulc': tmp_path / 'sulc.shape.gii'})
    assert np.array_equal(r.F, surf.F)
    assert np.allclose(r.V, surf.V, atol=1e-4)
    assert np.allclose(r.data['sulc'], surf.data['sulc'], atol=1e-6)
    assert io.load_data(tmp_path / 'two.func.gii').shape == (surf.n, 2)
    assert [(tmp_path / f).read_text().count('<CoordinateSystemTransformMatrix') for f in ('m.surf.gii', 'two.func.gii')] == [1, 0]   # of the points only


def test_freesurfer_roundtrip(tmp_path, surf):
    io.save(tmp_path / 'lh.sphere', surf)
    io.save_data(tmp_path / 'lh.sulc', surf.data['sulc'])
    r = io.load(tmp_path / 'lh.sphere', data={'sulc': tmp_path / 'lh.sulc'})
    assert np.array_equal(r.F, surf.F)
    assert np.allclose(r.V, surf.V, atol=1e-4)
    assert np.allclose(r.data['sulc'], surf.data['sulc'], atol=1e-6)


def test_obj_roundtrip(tmp_path, surf):
    surf.data['color'] = rand(surf.n)
    io.save(tmp_path / 'm.obj', surf)
    r = io.load(tmp_path / 'm.obj')
    assert np.allclose(r.V, surf.V, atol=1e-6) and np.array_equal(r.F, surf.F) and np.allclose(r.data['color'], surf.data['color'], atol=1e-6)


def test_text_data(tmp_path, surf):
    io.save_data(tmp_path / 'curv.txt.gz', surf.data['sulc'])
    assert np.allclose(io.load_data(tmp_path / 'curv.txt.gz'), surf.data['sulc'])


def test_unit_and_to(surf):
    u = surf.unit()
    assert np.allclose(np.linalg.norm(u.V, axis=1), np.ones(u.n, dtype=u.V.dtype))
    f = u.to(dtype='float32')
    assert f.V.dtype == 'float32' and f.F.dtype == np.int64 and f.data['sulc'].dtype == 'float32'


def test_fsaverage5(fsaverage5):
    s = io.load(fsaverage5 / 'lh.sphere', data={'sulc': fsaverage5 / 'lh.sulc'})
    assert s.n == 10242 and s.F.shape == (20480, 3) and s.data['sulc'].shape == (10242,)
    assert np.allclose(np.linalg.norm(s.V, axis=1), np.full((s.n,), 100.0, dtype=s.V.dtype), rtol=1e-3)


def test_text_with_header(tmp_path):
    p = tmp_path / 'c.txt'
    p.write_text('3 1 3\n0.5\n-1.0\n2.0\n')
    assert np.array_equal(io.load_data(p), np.array([0.5, -1.0, 2.0], dtype=float))


def test_ply(tmp_path):
    s = icosphere(2)
    io.save(tmp_path / 'a.ply', s)
    r = io.load(tmp_path / 'a.ply')
    assert np.allclose(r.V, s.V, atol=1e-6) and np.array_equal(r.F, s.F)


@pytest.mark.parametrize('name', ['a.ply', 'a.vtk', 'a.vtp', 'a.obj', 'a.surf.gii', 'a'])
def test_unreadable(tmp_path, name):
    from polymobius.cli import main
    f = tmp_path / name
    run = lambda: main(['spherify', '-i', str(f), '-o', str(tmp_path / 'o.vtk')])
    with pytest.raises(SystemExit, match='no such file'):
        run()
    for text in ('', 'hello'):
        f.write_text(text)
        with pytest.raises(SystemExit, match=f'spherify: {f}: '):
            run()
