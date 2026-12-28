import io as stdio
import json
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pytest
from nibabel import freesurfer as fs
from scipy.spatial import cKDTree

from polymobius import engines, io, transfer
from polymobius.config import load as load_config
from polymobius.gui.server import make_server
from polymobius.gui.session import Session, _sides, map_name
from polymobius.logeuclidean import load_transform
from polymobius.mesh import icosphere
from polymobius.mobius import apply, expm
from polymobius.surface import Surface

from test_cli import SMALL, f

registers = pytest.mark.skipif(not engines.available(), reason='needs JAX or PyTorch')


class Client:
    def __init__(self, session):
        self.server = make_server(session=session)
        self.url, self.token, self.session = f'http://127.0.0.1:{self.server.server_address[1]}', self.server.token, session
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def raw(self, path, body=None, token=None):
        r = urllib.request.Request(self.url + path, body, {'X-Token': self.token if token is None else token})
        with urllib.request.urlopen(r) as a:
            return a.read()

    def get(self, path):
        return json.loads(self.raw(path))

    def post(self, url, /, **a):
        s = json.loads(self.raw(url, json.dumps(a).encode()))
        if s['job'] and s['job']['running']:
            self.session.thread.join()
            s = self.get('/api/state')
        return s

    def error(self, path, body=None, token=None):
        with pytest.raises(urllib.error.HTTPError) as e:
            self.raw(path, body, token)
        return e.value.code, json.loads(e.value.read())['error']

    def array(self, query, dtype=np.float32):
        return np.frombuffer(self.raw('/api/array?' + query), dtype)


@pytest.fixture
def client(tmp_path):
    (tmp_path / 'small.toml').write_text(SMALL)
    c = Client(Session(load_config(tmp_path / 'small.toml')))
    yield c
    c.server.shutdown(); c.server.server_close()


def _pair(d):
    s = icosphere(5)
    G = expm(np.array([0.05, -0.1, 0.08], dtype=float), np.array([0.02, 0.05, -0.04], dtype=float))
    io.save(d / 'a.vtk', Surface(s.V, s.F)); io.save(d / 'b.vtk', Surface(50 * s.V, s.F))
    io.save_data(d / 'a.sulc.txt', f(s.V)); io.save_data(d / 'b.sulc.txt', f(apply(G, s.V)))
    return s


def test_map_names():
    assert [map_name(n) for n in ('lh.sulc', 's1.sulc', 'sulc_lh.txt', 'sub-1.sulc.shape.gii', 'lh.custom', 'custom.txt')] == ['sulc'] * 4 + ['custom'] * 2


def test_needs_the_token(client):
    assert b'polym' in client.raw('/', token='')
    page = client.raw('/', token='').decode()
    ids = re.findall(r'\sid="([^"]+)"', page)
    assert len(ids) == len(set(ids)) and set(re.findall(r"\$\('#([\w-]+)'\)", client.raw('/app.js', token='').decode())) <= set(ids)
    for name in set(re.findall(r'(?:src|href)="([^":]+)"', page)):   # every file the page uses is served
        assert len(client.raw('/' + name, token='')) > 100, name
    for path in ('/api/state', '/api/files?path=/', '/api/download?what=reference'):
        assert client.error(path, token='')[0] == 403 and client.error(path, token='wrong')[0] == 403
    assert client.error('/api/open', b'{}', token='')[0] == 403
    assert client.error('/../server.py', token='')[0] == 403 and client.error('/../server.py')[0] == 404


def test_files(client, tmp_path):
    s, tmp_path = icosphere(2), tmp_path / 'data'
    tmp_path.mkdir()
    io.save(tmp_path / 'lh.white', s); io.save_data(tmp_path / 'lh.sulc', s.V[:, 0]); io.save(tmp_path / 'a.vtk', s)
    (tmp_path / 'sub').mkdir(); (tmp_path / '.hidden').write_text('')
    get = lambda p: json.loads(client.raw('/api/files?path=' + urllib.parse.quote(str(p))))
    d = get(tmp_path)
    assert [(x['name'], x['folder'], x['head']) for x in d['items']] == [('sub', True, ''), ('a.vtk', False, ''), ('lh.sulc', False, 'ffffff'), ('lh.white', False, 'fffffe')]
    assert d['crumbs'][-1] == [tmp_path.name, str(tmp_path)] and d['items'][1]['size'] > 0 and d['file'] == ''
    assert get(tmp_path / 'a.vtk') == d | dict(file='a.vtk')
    assert 'no such file' in client.error('/api/files?path=' + urllib.parse.quote(str(tmp_path / 'none')))[1]


@registers
def test_register_and_inspect(client, tmp_path):
    s = _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        st = client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        assert st['subjects'][role]['sphere']
        client.raw(f'/api/upload?role={role}&kind=map&name={x}.sulc.txt', (tmp_path / f'{x}.sulc.txt').read_bytes())
    lab = ((s.V[:, 2] > 0)).astype(int) + 1
    io.save_labels(tmp_path / 'lab.txt', lab)
    for r in ('reference', 'moving'):
        client.session.subjects[r].labels, client.session.subjects[r].legend = lab, {1: ['low', [1, 2, 3]], 2: ['high', [4, 5, 6]]}
        client.session.subjects[r].table = '.annot', np.array([[0, 0, 0, 0], [1, 2, 3, 0], [4, 5, 6, 0]], np.int32), ['', 'low', 'high']
    st = client.post('/api/register', maps=['sulc'])
    q = st['result']
    assert st['job']['error'] is None and q['stages'] == ['before', 'rotation', 'mobius', 'full']
    cc = [q['cc'][k]['sulc'] for k in q['stages']]
    assert cc[0] < cc[1] < cc[2] and cc[3] > 0.99 and all(v == 0 for v in q['flips'].values())
    assert all(0.8 < d <= 1 for d in q['dice'].values())
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result')))
    assert {'transform.npz', 'velocity.npz', 'rotation.npz', 'mobius.npz', 'registration.json'} | {n for a, b in (('ref', 'mov'), ('mov', 'ref')) for n in (
            f'{a}_on_{b}.vtk', f'{a}_sulc_on_{b}.txt', f'{a}_regions_on_{b}.annot', f'{a}_surf_on_{b}_vertices.vtk', f'{a}_logdetJ.txt', f'{a}_grad_logdetJ.txt', f'{a}_surf_area_change.txt', f'{a}_sulc_patch_corr_k3.txt')} == set(z.namelist())
    z.extractall(tmp_path / 'out')
    info = json.loads((tmp_path / 'out' / 'registration.json').read_text())
    assert info['features'] == ['sulc'] and info['reference'] == 'a.vtk' and len(info['mobius']) == 4
    T, n = load_transform(tmp_path / 'out' / 'transform.npz'), s.n
    ref, mov = io.load(tmp_path / 'a.vtk'), io.load(tmp_path / 'b.vtk')
    same = lambda a, b: np.allclose(a, b, atol=1e-4)
    assert np.array_equal(client.array('what=faces&role=moving', np.uint32).reshape(-1, 3), s.F)
    assert same(client.array('what=moved&role=moving&stage=full').reshape(n, 3), T.inverse(s.V))
    d = client.array('what=match&role=reference&stage=full').reshape(n, 3) / 50 - T(s.V)   # on the triangles, not on the sphere
    assert np.abs(d).max() < 2e-3
    assert same(client.array('what=values&role=reference&stage=full&show=other&map=sulc'), transfer(T, io.load_data(tmp_path / 'b.sulc.txt'), ref, mov))
    assert same(client.array('what=values&role=moving&stage=full&show=other&map=sulc'),
                transfer(T, io.load_data(tmp_path / 'a.sulc.txt'), ref, mov, inverse=True))
    st = client.post('/api/open', role='reference', kind='transform', path=str(tmp_path / 'out' / 'transform.npz'))   # reopened
    assert st['result']['stages'] == q['stages'] and abs(st['result']['cc']['full']['sulc'] - cc[3]) < 1e-6 and not st['result']['saved']
    st = client.post('/api/rename', role='moving', old='sulc', new='depth')
    assert st['subjects']['moving']['maps'] == ['depth'] and st['result']['cc'] == {}
    assert 'not available on both' in client.error('/api/register', b'{"maps": ["sulc"]}')[1]
    assert client.post('/api/open', role='moving', kind='surface', path=str(tmp_path / 'b.vtk'))['result'] is None


def test_spherify_and_errors(client, tmp_path):
    s = icosphere(4)
    io.save(tmp_path / 'ell.vtk', Surface(s.V * np.array([2.0, 1.0, 0.8], dtype=float), s.F))
    io.save(tmp_path / 'open.vtk', Surface(s.V, s.F[1:]))
    io.save_data(tmp_path / 'short.txt', s.V[:10, 0])
    opened = lambda kind, name: client.error('/api/open', json.dumps(dict(role='moving', kind=kind, path=str(tmp_path / name))).encode())[1]
    assert 'load the moving surface first' in opened('map', 'short.txt')
    assert 'not closed' in opened('surface', 'open.vtk') and 'no such file' in opened('surface', 'none.vtk')
    st = client.post('/api/open', role='moving', kind='surface', path=str(tmp_path / 'ell.vtk'))
    assert not st['subjects']['moving']['sphere'] and 'values but the surface has' in opened('map', 'short.txt')
    assert 'not a sphere' in opened('sphere', 'ell.vtk')
    st = client.post('/api/spherify', roles=['moving'])['subjects']['moving']
    assert st['sphere'] and st['report']['flips'] == 0 and st['maps'] == ['sulc', 'curv']
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=moving')))
    assert set(z.namelist()) == {'sphere.vtk', 'sulc.txt', 'curv.txt'}


@registers
def test_stop(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    started = client.session._log
    client.session._log = lambda line: (client.session.cancel(), started(line))
    st = client.post('/api/register', maps=['sulc'])
    assert [x['state'] for x in st['job']['steps']][-1] == 'waiting' and st['job']['error'] == 'Stopped.' and st['result'] is None and not st['job']['running']


def test_spherify_options_and_frame(client, tmp_path):
    s = icosphere(4)
    V = s.V * np.array([2.0, 1.0, 0.8], dtype=float)
    Q = expm(np.array([0.0, 2.5, 0.0], dtype=float), np.zeros(3, dtype=float))[:3, :3]
    io.save(tmp_path / 'ell.vtk', Surface(V, s.F)); io.save(tmp_path / 'turned.vtk', Surface(s.V @ Q.T, s.F))
    client.post('/api/open', role='reference', kind='surface', path=str(tmp_path / 'ell.vtk'))
    st = client.post('/api/open', role='reference', kind='sphere', path=str(tmp_path / 'turned.vtk'))['subjects']['reference']
    assert np.allclose(np.reshape(st['frame'], (3, 3)), Q.T, atol=1e-3) and st['folder'] == tmp_path.name
    compute = lambda **a: client.post('/api/spherify', roles=['reference'], **a)['subjects']['reference']
    refused = lambda **a: client.error('/api/spherify', json.dumps(dict(roles=['reference'], **a)).encode())[1]
    st = compute(maps=['curv'])
    assert st['report']['origin'] == 'loaded' and st['maps'] == ['curv']   # only what is missing
    assert 'nothing to compute' in refused(maps=['curv']) and 'unknown map' in refused(maps=['area']) and 'between' in refused(curv_ring=9)
    before = client.session.subjects['reference'].maps['curv']
    st = compute(maps=['curv'], curv_time=1e-2, replace=True)
    assert st['report']['origin'] == 'computed' and not np.allclose(before, client.session.subjects['reference'].maps['curv'])
    V = client.session.subjects['reference'].sphere
    assert st['radius'] == 100 and compute(maps=['curv'], radius=50)['radius'] == 50 and client.session.subjects['reference'].sphere is V   # not computed again
    assert 'nothing to compute' in refused(maps=['curv'], radius=50) and 'radius' in refused(radius=0)
    assert compute(maps=[], radius=5, replace=True)['radius'] == 5 and compute(maps=[], replace=True)['radius'] == 5


@registers
def test_settings(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    s = client.get('/api/state')['settings']
    assert set(s['levels']) == {'A', 'B'} and 'sigma_elastic' not in s['levels']['B'][0] and 'sigma_elastic' in s['levels']['B'][1]
    refused = lambda **a: client.error('/api/register', json.dumps(dict(maps=['sulc'], **a)).encode())[1]
    assert 'iterations at level 0' in refused(settings=dict(levels=[dict(iterations=0)])) and 'unknown setting' in refused(settings=dict(levels=[dict(x=1)]))
    assert 'at least one transformation' in refused(transforms=[]) and 'at least one' in refused(transforms=['affine'])
    assert s['levels']['B'][0]['ring'] == 3 and 'ring at level 1' in refused(settings=dict(levels=[{}, dict(ring=9)]))
    config = json.dumps(client.session.config)
    first = []
    for k in (3, 2):
        assert client.post('/api/register', maps=['sulc'], transforms=['mobius'], settings=dict(levels=[dict(iterations=1, ring=k)]))['job']['error'] is None
        first.append(client.session.result['registration'].levels[0]['history'][0]['cc'])
    assert first[0] != first[1]   # blocks of another size
    st = client.post('/api/register', maps=['sulc'], transforms=['mobius', 'polymobius'], settings=dict(levels=[dict(iterations=1)], max_angle=s['max_angle'], fold_guard=False))
    assert st['job']['error'] is None and st['result']['stages'] == ['before', 'mobius', 'full'] and [(x['name'], x['state'], x['done'], x['total']) for x in st['job']['steps']][:2] == [('Möbius', 'done', 1, 1), ('Polymöbius, level 1', 'done', st['job']['steps'][1]['done'], st['job']['steps'][1]['total'])]
    assert len(client.session.result['registration'].levels[0]['history']) == 2 and json.dumps(client.session.config) == config
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result')))
    assert json.loads(z.read('registration.json'))['changed_settings'] == {'level 0': {'iterations': 1}, 'fold_guard': False}


def test_sphere_methods(client, tmp_path):
    s = icosphere(4)
    io.save(tmp_path / 'ell.vtk', Surface(s.V * np.array([2.5, 1.0, 0.8], dtype=float), s.F))
    client.post('/api/open', role='reference', kind='surface', path=str(tmp_path / 'ell.vtk'))
    compute = lambda **a: client.post('/api/spherify', roles=['reference'], maps=[], **a)['subjects']['reference']['report']
    a = compute(); b = compute(method='min_distortion')     # the other method: computed again
    assert (a['method'], b['method']) == ('conformal', 'min_distortion') and b['distortion'] < a['distortion'] and b['shape'] > a['shape'] and a['flips'] == b['flips'] == 0
    assert 'pm.min_distortion(ref_surface.V, ref_surface.F)' in client.session.script()
    body = lambda **a: json.dumps(dict(roles=['reference'], maps=[], **a)).encode()
    assert 'nothing to compute' in client.error('/api/spherify', body(method='min_distortion'))[1] and 'unknown method' in client.error('/api/spherify', body(method='other'))[1]


def test_left_right_axis():
    V = icosphere(4).V
    half = V * np.array([0.5, 1.4, 1.0]) + 0.3 * np.stack([V[:, 1] * V[:, 2], V[:, 0] * V[:, 2] ** 2, V[:, 0] * V[:, 1]], 1)
    whole = np.stack([V[:, 0] * 1.5 + 0.4 * V[:, 2] ** 2, V[:, 1], V[:, 2] + 0.4 * V[:, 0] ** 2], 1)   # symmetric about y = 0
    assert _sides(V) == 'x' and _sides(half) == 'x' and _sides(whole) == 'y' and _sides(whole[:, [1, 0, 2]]) == 'x'


@registers
def test_chosen_transformations(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    for symmetric in (True, False):
        for chosen in (['rotation'], ['mobius'], ['polymobius'], ['rotation', 'polymobius']):
            st = client.post('/api/register', maps=['sulc'], transforms=chosen, symmetric=symmetric)
            cc = st['result']['cc']
            assert st['job']['error'] is None and st['result']['stages'] == ['before'] + ['full' if c == 'polymobius' else c for c in chosen]
            assert all(cc[s]['sulc'] > cc['before']['sulc'] for s in st['result']['stages'][1:])
            files = set(zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result'))).namelist())
            assert {f'{n}.npz' for n in ('rotation', 'mobius') if n in chosen} == files & {'rotation.npz', 'mobius.npz'}


@registers
def test_chosen_levels(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    cfg = client.session.config
    cfg['levels'].append(dict(cfg['levels'][1], centres=3, work=5, iterations=2))
    refused = lambda **a: client.error('/api/register', json.dumps(dict(maps=['sulc'], **a)).encode())[1]
    assert 'at least one polymöbius level among 1, 2' in refused(levels=[]) and 'among 1, 2' in refused(levels=[0]) and 'among 1, 2' in refused(levels=[1, 3])
    for chosen, transforms in (([1], ['mobius', 'polymobius']), ([2], ['polymobius']), (None, ['polymobius']), ([], ['mobius'])):
        st = client.post('/api/register', maps=['sulc'], transforms=transforms, levels=chosen)
        ran = [1, 2] if chosen is None else chosen
        assert st['job']['error'] is None and st['result']['levels'] == ran
        assert [x['name'] for x in st['job']['steps']] == ['Möbius'] * ('mobius' in transforms) + [f'Polymöbius, level {i}' for i in ran] + ['Final checks']
        info = json.loads(zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result'))).read('registration.json'))
        assert info['polymobius_levels'] == ran and [(x['level'], x['centres']) for x in info['levels']] == [(i, i + 1) for i in [0] * ('mobius' in transforms) + ran]
        assert [int(m[1]) for m in (re.match(r'level (\d+)', line) for line in st['job']['log']) if m] == [0] * ('mobius' in transforms) + ran


def _repeat(client, folder, files=()):
    """Run the script of the session in a new folder, and compare its outputs with those of the interface."""
    folder.mkdir()
    for x in files:
        shutil.copy(x, folder)
    (folder / 'registration.py').write_bytes(client.raw('/api/download?what=script'))
    p = subprocess.run([sys.executable, 'registration.py'], cwd=folder, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result')))
    names = set(z.namelist()) - {'registration.json'}
    z.extractall(folder / 'gui')
    assert names <= {x.name for x in (folder / 'registration').iterdir()}
    for n in names:
        a, b = folder / 'gui' / n, folder / 'registration' / n
        if n == 'velocity.npz':
            continue
        X = icosphere(3).V
        read = (lambda x: load_transform(x)(X)) if n.endswith('.npz') else io.load_data if n.endswith('.txt') else (lambda x: io.load_labels(x)[0]) if n.endswith('.annot') else lambda x: io.load(x).V
        if 'hull_depth_patch' not in n:   # rounding errors on a convex surface
            assert np.allclose(read(a), read(b), atol=1e-6, equal_nan=True), n
    return (folder / 'registration.py').read_text(encoding='utf-8'), {x.name for x in (folder / 'registration').iterdir()} - names


@registers
def test_script(client, tmp_path):
    assert 'load a surface first' in client.error('/api/download?what=script')[1]
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    client.post('/api/register', maps=['sulc'], weights=[2], symmetric=False, transforms=['rotation', 'polymobius'], settings=dict(levels=[{}, dict(iterations=2, ring=2)], max_angle=20), metric='mse')
    text, more = _repeat(client, tmp_path / 'files')
    assert str(tmp_path / 'a.sulc.txt') in text and "cfg['levels'][1].update(iterations=2, ring=2)" in text and "metric='mse'" in text and not more
    # files chosen in the browser, spheres and maps computed, maps renamed and added after the registration
    s = icosphere(4)
    for x, d in (('a', (2.0, 1.0, 0.8)), ('b', (1.9, 1.1, 0.8))):
        V = s.V * np.array(d, dtype=float)
        io.save(tmp_path / f'{x}.ply', Surface(V, s.F)); io.save_data(tmp_path / f"{x}'s map.txt", f(s.V))
    for role, x in (('reference', 'a'), ('moving', 'b')):
        for kind, name in (('surface', f'{x}.ply'), ('map', f"{x}'s map.txt")):
            client.raw(f'/api/upload?role={role}&kind={kind}&name=' + urllib.parse.quote(name), (tmp_path / name).read_bytes())
        client.post('/api/rename', role=role, old=f"{x}'s map", new="my 'map'")
    client.post('/api/spherify', maps=['curv', 'hull_depth'], curv_time=1e-2)
    client.session.config = load_config()
    st = client.post('/api/register', maps=["my 'map'", 'curv'], transforms=['mobius'], settings=dict(levels=[dict(iterations=1)], fold_guard=False))
    assert st['job']['error'] is None
    text, more = _repeat(client, tmp_path / 'browser', [tmp_path / f'{x}{e}' for x in 'ab' for e in ('.ply', "'s map.txt")])
    assert "folder = Path('.')" in text and 'config.load()' in text and 'ring=2, time=0.01)' in text and "level['fold_guard'] = False" in text
    assert more == {f'{r}_{n}' for r in ('reference', 'moving') for n in ('sphere.ply', 'curv.txt', 'hull_depth.txt')}
    client.post('/api/rename', role='moving', old="my 'map'", new='other')
    assert client.raw('/api/download?what=script').decode() == text


@registers
def test_live(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.session.load(role, 'surface', str(tmp_path / f'{x}.vtk'))
        client.session.load(role, 'map', str(tmp_path / f'{x}.sulc.txt'))
    seen, S = [], client.session

    class Watch(type(S)):
        def __setattr__(self, k, v):
            super().__setattr__(k, v)
            if k == 'live' and v:
                st = self.state()['live']
                seen.append((st['stage'], st['level'], st['iteration'], self.array('moved', 'moving', 'live')))
    S.__class__ = Watch
    st = client.post('/api/register', maps=['sulc'])
    assert st['job']['error'] is None and st['live'] is None
    n = [len(x['history']) - 1 for x in S.result['registration'].levels]
    assert [x[:3] for x in seen] == [('before', None, 0), ('rotation', None, 0)] + [('mobius', 0, k + 1) for k in range(n[0])] + [('full', 1, k + 1) for k in range(n[1])]
    assert np.abs(seen[0][3] - S.array('moved', 'moving', 'before')).max() < 1e-6 and np.abs(seen[-1][3] - S.array('moved', 'moving', 'full')).max() < 0.01
    assert 'no such registration stage' in client.error('/api/array?what=moved&role=moving&stage=live')[1]


@registers
def test_compare(client, tmp_path):
    s = _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    G = expm(np.array([0.05, -0.1, 0.08], dtype=float), np.array([0.02, 0.05, -0.04], dtype=float))
    for d in ('msm', 'fs'):
        (tmp_path / d / 'pair').mkdir(parents=True)
        io.save(tmp_path / d / 'pair' / 'lh.sphere.reg', Surface(100 * apply(G, s.V), s.F))   # the moving vertices at their places on the reference sphere
    st = client.post('/api/open', role='reference', kind='result', path=str(tmp_path / 'msm' / 'pair' / 'lh.sphere.reg'))
    assert [(c['id'], c['name'], c['direction'], c['ambiguous']) for c in st['compared']] == [('c1', 'pair', 'moving', True)]
    c, before = st['comparison']['c1'], st['comparison']['before']
    assert c['cc']['sulc'] > 0.99 > before['cc']['sulc'] and c['flips'] == before['flips'] == 0 and 0 < c['area_sd'] < c['area_p99'] and before['area_sd'] < 1e-9 and 0 < c['grad_p95'] and before['grad_p95'] < 1e-9
    n, inv = s.n, apply(np.linalg.inv(G), s.V)
    assert np.abs(client.array('what=moved&role=moving&stage=c1').reshape(n, 3) - apply(G, s.V)).max() < 1e-6
    assert np.abs(client.array('what=moved&role=reference&stage=c1').reshape(n, 3) - inv).max() < 2e-3
    assert client.post('/api/open', role='reference', kind='result', path=str(tmp_path / 'fs' / 'pair' / 'lh.sphere.reg'))['compared'][0]['name'] == 'msm'
    st = client.post('/api/compared', id='c1', reverse=True)
    assert st['compared'][0]['direction'] == 'reference' and st['comparison']['c1']['cc']['sulc'] < 0.99 and st['comparison']['c2'] == c
    assert np.abs(client.array('what=moved&role=reference&stage=c1').reshape(n, 3) - apply(G, s.V)).max() < 1e-6
    st = client.post('/api/compared', id='c1', reverse=True)
    assert st['comparison']['c1'] == c
    st = client.post('/api/compared', id='c2', name=' FreeSurfer ')
    assert [x['name'] for x in st['compared']] == ['msm', 'FreeSurfer']
    st = client.post('/api/compared', id='c2', remove=True)
    assert [x['name'] for x in st['compared']] == ['pair'] and set(st['comparison']) == {'before', 'c1'}
    st = client.post('/api/register', maps=['sulc'])
    assert set(st['comparison']) == {'before', 'result', 'c1'} and st['comparison']['c1'] == c
    zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result'))).extractall(tmp_path / 'out')
    st = client.post('/api/open', role='reference', kind='result', path=str(tmp_path / 'out' / 'transform.npz'))
    a, b = st['comparison']['result'], st['comparison']['c3']
    assert st['compared'][-1]['name'] == 'out' and st['compared'][-1]['direction'] == 'both' and a['flips'] == b['flips'] and abs(a['cc']['sulc'] - b['cc']['sulc']) < 1e-6
    io.save(tmp_path / 'small.vtk', icosphere(3)); io.save(tmp_path / 'flat.vtk', Surface(s.V * np.array([1, 1, 0.5], dtype=float), s.F))
    assert 'has 642 vertices' in client.error('/api/open', json.dumps(dict(role='reference', kind='result', path=str(tmp_path / 'small.vtk'))).encode())[1]
    assert 'not a sphere' in client.error('/api/open', json.dumps(dict(role='reference', kind='result', path=str(tmp_path / 'flat.vtk'))).encode())[1]
    assert 'no such result' in client.error('/api/compared', b'{"id": "c9", "remove": true}')[1]
    st = client.post('/api/open', role='moving', kind='surface', path=str(tmp_path / 'b.vtk'))
    assert st['compared'] == [] and st['comparison'] == {}


@registers
def test_formats(client, tmp_path):
    s = _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        st = client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    offered, sulc = st['settings']['formats'], io.load_data(tmp_path / 'b.sulc.txt')
    assert st['subjects']['moving']['formats'] == dict(mesh='.vtk', map='.txt')
    get = lambda what, **chosen: client.raw(f'/api/download?what={what}&formats=' + urllib.parse.quote(json.dumps(chosen)))

    def unzip(d, what, **chosen):
        z = zipfile.ZipFile(stdio.BytesIO(get(what, **chosen)))
        z.extractall(tmp_path / d)
        return set(z.namelist())
    pairs = [(m, v) for m in offered['mesh'] for v in offered['map']]
    for i, (m, v) in enumerate(pairs):
        assert unzip(f'm{i}', 'moving', moving=dict(mesh=m, map=v), reference=dict(mesh='.obj')) == {f'sphere{m}', f'sulc{v}'}
        S = io.load(tmp_path / f'm{i}' / f'sphere{m}')
        assert np.abs(S.V / 100 - s.V).max() < 1e-5 and np.array_equal(S.F, s.F)
        assert np.abs(io.load_data(tmp_path / f'm{i}' / f'sulc{v}') - sulc).max() < 1e-5
    assert unzip('default', 'moving') == {'sphere.vtk', 'sulc.txt'} and unzip('half', 'moving', moving=dict(map='')) == {'sphere.vtk', 'sulc'}
    client.post('/api/register', maps=['sulc'])
    names = {'mov_on_ref.surf.gii', 'ref_on_mov.surf.gii', 'mov_sulc_on_ref.func.gii'}
    chosen = dict(result=dict(mesh='.surf.gii', map='.func.gii'))
    assert names <= unzip('result', 'result', **chosen)
    text = get('script', **chosen).decode()
    assert all(n in text for n in names) and '.vtk\'), pm.Surface' not in text
    (tmp_path / 'registration.py').write_text(text, encoding='utf-8')
    p = subprocess.run([sys.executable, 'registration.py'], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    for n in names:
        read = io.load_data if 'sulc' in n else lambda x: io.load(x).V
        assert np.allclose(read(tmp_path / 'result' / n), read(tmp_path / 'registration' / n), atol=1e-3), n
    client.post('/api/spherify', roles=['reference'], maps=[], radius=50); client.post('/api/spherify', roles=['moving'], maps=[], radius=20)
    assert client.session.result is not None   # only the files change
    for what, files in (('moving', {'sphere.vtk': 20.0}), ('result', {'mov_on_ref.vtk': 50.0, 'ref_on_mov.vtk': 20.0})):
        zipfile.ZipFile(stdio.BytesIO(client.raw(f'/api/download?what={what}'))).extractall(tmp_path / 'r100')
        assert all(np.allclose(np.linalg.norm((io.load(tmp_path / 'r100' / f).V).astype(float), axis=1), np.array(r).astype(float), atol=1e-3) for f, r in files.items())
    (tmp_path / 'registration.py').write_bytes(client.raw('/api/download?what=script'))
    p = subprocess.run([sys.executable, 'registration.py'], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    for n in ('mov_on_ref.vtk', 'ref_on_mov.vtk'):
        assert np.allclose(io.load(tmp_path / 'r100' / n).V, io.load(tmp_path / 'registration' / n).V, atol=1e-3), n
    q = urllib.parse.quote(json.dumps(dict(moving=dict(mesh='.exe'))))
    assert 'unknown format' in client.error('/api/download?what=moving&formats=' + q)[1]


def test_exchange(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    s = client.session if hasattr(client, 'session') else client.server.session
    s._set_result({})
    assert s.result
    st = client.post('/api/swap')
    assert [st['subjects'][r]['name'] for r in ('reference', 'moving')] == ['b.vtk', 'a.vtk'] and st['result'] is None
    assert st['subjects']['moving']['maps'] == ['sulc'] and st['subjects']['moving']['computed'] == []


@registers
def test_runs(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        st = client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    assert st['subjects']['moving']['files'] == [['surface', str(tmp_path / 'b.vtk')], ['map', str(tmp_path / 'b.sulc.txt')]]
    first = client.post('/api/register', maps=['sulc'], transforms=['rotation'])
    assert first['result']['run'] == 1 and first['compared'] == [] and first['result']['transformations'] == ['rotation']
    st = client.post('/api/register', maps=['sulc'], transforms=['rotation', 'mobius'], metric='cc2', settings=dict(max_angle=90))
    r, (old,) = st['result'], st['compared']
    assert (r['run'], r['metric'], r['changed']) == (2, 'cc2', {'max_angle': 90.0}) and (old['run'], old['name'], old['metric']) == (1, 'Run 1', 'cc')
    assert st['comparison'][old['id']] == first['comparison']['result'] and set(st['comparison']) == {'before', 'result', old['id']}
    st = client.post('/api/compared', id='result', name='squared')
    assert st['result']['name'] == 'squared'
    client.post('/api/compared', id=old['id'], name='plain')
    st = client.post('/api/compared', id=old['id'], current=True)
    assert (st['result']['run'], st['result']['name'], st['result']['stages'], st['result']['cc']) == (1, 'plain', ['before', 'rotation'], first['result']['cc'])
    assert [c['name'] for c in st['compared']] == ['squared'] and st['comparison']['result'] == first['comparison']['result']
    assert 'no such result' in client.error('/api/compared', json.dumps(dict(id=old['id'], current=True)).encode())[1]
    assert client.post('/api/swap')['compared'] == []


@registers
def test_save_in_a_folder(client, tmp_path):
    _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    client.post('/api/register', maps=['sulc'], transforms=['rotation'])
    out, what = tmp_path / 'new' / 'here', ['reference', 'moving', 'result', 'script']
    r = json.loads(client.raw('/api/save', json.dumps(dict(folder=str(out), what=what)).encode()))
    files = {str(f.relative_to(out)) for f in out.rglob('*') if f.is_file()}
    assert r == dict(folder=str(out), files=len(files)) and {'registration.py', 'reference/sphere.vtk', 'moving/sulc.txt', 'registration/transform.npz'} <= files
    assert set(zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=' + ','.join(what)))).namelist()) == files
    alone = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result')))
    assert alone.read('mov_on_ref.vtk') == (out / 'registration' / 'mov_on_ref.vtk').read_bytes()
    save = lambda **a: json.dumps(dict(dict(folder=str(out), what=['script']), **a)).encode()
    script = out / 'registration.py'
    script.write_text('mine')
    assert 'already exists' in client.error('/api/save', save(folder=str(script)))[1] and script.read_text() == 'mine'
    client.raw('/api/save', save(folder=str(script), replace=True))
    assert 'import polymobius' in script.read_text(encoding='utf-8')
    assert json.loads(client.raw('/api/save', save(folder=str(tmp_path / 'one'), what=['moving']))) == dict(folder=str(tmp_path / 'one'), files=2)
    assert {f.name for f in (tmp_path / 'one').iterdir()} == {'sphere.vtk', 'sulc.txt'}   # one item alone, directly in the folder
    assert '2 of these files already exist' in client.error('/api/save', save(folder=str(tmp_path / 'one'), what=['moving']))[1]
    assert 'full path' in client.error('/api/save', save(folder='here'))[1] and 'choose what' in client.error('/api/save', save(what=[]))[1]


@registers
def test_reset(client, tmp_path):
    _pair(tmp_path)
    client.post('/api/open', role='reference', kind='surface', path=str(tmp_path / 'a.vtk'))
    client.post('/api/open', role='reference', kind='map', path=str(tmp_path / 'a.sulc.txt'))
    loaded = client.array('what=values&role=reference&map=sulc')
    st = client.post('/api/spherify', roles=['reference'], maps=['sulc', 'curv'], replace=True, radius=50)   # one surface alone
    s = st['subjects']['reference']
    assert st['job']['error'] is None and st['subjects']['moving'] is None and set(s['made']) == {'sphere', 'sulc', 'curv'} and s['radius'] == 50
    assert np.abs(client.array('what=values&role=reference&map=sulc') - loaded).max() > 1e-3
    client.post('/api/rename', role='reference', old='sulc', new='depth')
    st = client.post('/api/reset', what='spherify', role='reference')
    s = st['subjects']['reference']
    assert st['job'] is None and s['made'] == s['computed'] == [] and s['maps'] == ['depth'] and s['radius'] == 100 and s['report']['origin'] == 'loaded'
    assert np.array_equal(client.array('what=values&role=reference&map=depth'), loaded)
    client.post('/api/rename', role='reference', old='depth', new='sulc')
    for kind, x in (('surface', 'b.vtk'), ('map', 'b.sulc.txt')):
        client.post('/api/open', role='moving', kind=kind, path=str(tmp_path / x))
    for _ in range(2):
        st = client.post('/api/register', maps=['sulc'], transforms=['rotation'])
    assert st['result']['run'] == 2 and len(st['compared']) == 1
    client.post('/api/spherify', roles=['moving'], sphere=False, maps=['curv'])
    assert client.post('/api/reset', what='spherify', role='moving')['result']['run'] == 2   # only a map
    st = client.post('/api/reset', what='register')
    assert st['result'] is None and st['compared'] == [] and st['comparison'] == {} and st['job'] is None and all(st['subjects'].values())
    st = client.post('/api/reset', what='load', role='moving')
    assert st['subjects']['moving'] is None and st['subjects']['reference']['maps'] == ['sulc']


@registers
def test_everything_carried(client, tmp_path):
    s = _pair(tmp_path)
    ctab, names = np.array([[25, 5, 25, 0], [200, 30, 30, 0], [30, 200, 30, 0]], np.int32), ['unknown', 'low', 'high']
    for role, x, size in (('reference', 'a', 1.0), ('moving', 'b', 2.0)):
        V = size * s.V * np.array([3., 2, 1.5], dtype=s.V.dtype)
        io.save(tmp_path / f'{x}.vtk', Surface(V, s.F))
        labels = 1 + ((s.V[:, 2] > 0)).astype(int); labels[:5] = -1
        fs.write_annot(tmp_path / f'{x}.annot', labels.astype(np.int32), ctab, names, fill_ctab=True)
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        for e in ('sulc.txt', 'annot'):
            client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.{e}'))
    client.post('/api/remesh', role='reference', vertices=3000)
    client.post('/api/spherify', maps=[])
    assert client.post('/api/register', maps=['sulc'])['job']['error'] is None
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result,script')))
    z.extractall(tmp_path / 'z')
    d, both = tmp_path / 'z' / 'registration', (('ref', 'mov'), ('mov', 'ref'))
    carried = lambda a, b: {f'{b}_sulc_on_{a}.txt', f'{b}_regions_on_{a}.annot', f'{b}_surf_on_{a}_vertices.vtk', f'{a}_logdetJ.txt', f'{a}_grad_logdetJ.txt', f'{a}_surf_area_change.txt', f'{a}_sulc_patch_corr_k3.txt', f'{a}_on_{b}.vtk'}
    assert {p.name for p in d.iterdir()} >= carried(*both[0]) | carried(*both[1]) and {p.name for p in (d / 'original_vertices').iterdir()} == carried(*both[0])
    x, _ = io.load_labels(d / 'ref_regions_on_mov.annot')
    assert (x == io.load_labels(tmp_path / 'b.annot')[0]).astype(float).mean() > 0.9
    assert abs(np.median(io.load_data(d / 'ref_surf_area_change.txt')) - np.log(4)) < 0.1 and abs(np.median(io.load_data(d / 'ref_logdetJ.txt'))) < 0.1
    M = io.load(d / 'original_vertices' / 'mov_surf_on_ref_vertices.vtk')
    assert M.n == s.n and np.array_equal(M.F, s.F) and abs((np.linalg.norm((M.V / np.array([6., 4, 3])), axis=1) - 1)).max() < 0.01   # on the moving surface
    (tmp_path / 'run').mkdir()
    subprocess.run([sys.executable, str(tmp_path / 'z' / 'registration.py')], check=True, cwd=tmp_path / 'run', stdout=subprocess.DEVNULL)
    for p in (p for p in d.rglob('*') if p.suffix in ('.txt', '.annot', '.vtk')):
        q = tmp_path / 'run' / 'registration' / (p.stem + '_original_vertices' * (p.parent != d) + p.suffix)
        read = dict(zip(('.txt', '.annot', '.vtk'), (io.load_data, lambda p: io.load_labels(p)[0].astype(float), lambda p: io.load(p).V)))[p.suffix]
        assert (abs(read(p) - read(q))).astype(float).mean() < 1e-3, p.name


@registers
def test_remesh(client, tmp_path):
    s = _pair(tmp_path)
    for role, x in (('reference', 'a'), ('moving', 'b')):
        io.save(tmp_path / f'{x}.vtk', Surface(s.V * np.array([3., 2, 1.5 if x == 'a' else 1.4], dtype=s.V.dtype), s.F))
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
        client.post('/api/spherify', roles=[role], maps=['curv'])
    before = client.get('/api/state')['subjects']['moving']
    st = client.post('/api/remesh', role='moving', vertices=3000)
    m = st['subjects']['moving']
    assert st['job']['error'] is None and abs(m['vertices'] - 3000) < 100 and m['original']['vertices'] == s.n and m['original']['distance'][1] < 0.1
    assert not m['sphere'] and m['maps'] == ['sulc'] and m['id'] != before['id'] and m['thin'] < 0.01 and not st['subjects']['reference']['original']
    assert len(client.array('what=values&role=moving&map=sulc')) == m['vertices']
    assert 'original triangles' in client.error('/api/open', json.dumps(dict(role='moving', kind='sphere', path=str(tmp_path / 'a.vtk'))).encode())[1]
    client.post('/api/rename', role='moving', old='sulc', new='x')
    st = client.post('/api/open', role='moving', kind='map', path=str(tmp_path / 'b.sulc.txt'))   # a file with the original vertices still goes
    assert st['subjects']['moving']['maps'] == ['x', 'sulc'] and np.array_equal(client.array('what=values&role=moving&map=sulc'), client.array('what=values&role=moving&map=x'))
    client.post('/api/spherify', roles=['moving'], maps=[])
    st = client.post('/api/register', maps=['sulc'])
    assert st['job']['error'] is None, st['job']['error']
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=reference,moving,result,script')))
    names = set(z.namelist())
    assert {'moving/surface.vtk', 'moving/sphere.vtk', 'moving/original_vertices/sphere.vtk', 'registration/original_vertices/mov_on_ref.vtk'} <= names
    assert not any(n.startswith('reference/original') or n == 'registration/original_vertices/ref_on_mov.vtk' for n in names)
    z.extractall(tmp_path / 'z')
    new, old = (io.load(tmp_path / 'z' / 'registration' / p / 'mov_on_ref.vtk') for p in ('', 'original_vertices'))
    assert (new.n, old.n) == (m['vertices'], s.n)
    x = client.session.subjects['moving']
    near = cKDTree(x.surface.V).query(x.original.surface.V[:500])[1]
    assert np.linalg.norm(old.unit().V[:500] - new.unit().V[near], axis=1).max() < 0.15
    (tmp_path / 'z' / 'run').mkdir()
    subprocess.run([sys.executable, str(tmp_path / 'z' / 'registration.py')], check=True, cwd=tmp_path / 'z' / 'run', stdout=subprocess.DEVNULL)
    out = tmp_path / 'z' / 'run' / 'registration'
    for a, b in ((new, 'mov_on_ref'), (old, 'mov_on_ref_original_vertices')):
        assert np.allclose(a.V, io.load(out / f'{b}.vtk').V, atol=1e-4)
    st = client.post('/api/unmesh', role='moving')
    assert st['subjects']['moving'] == before and st['result'] is None
    assert 'original triangles' in client.error('/api/unmesh', b'{"role": "moving"}')[1]
    st = client.post('/api/remesh', role='moving'); st = client.post('/api/remesh', role='moving', vertices=2000)   # again, from the original
    assert st['subjects']['moving']['original']['vertices'] == s.n


@registers
def test_masks_and_patches(client, tmp_path):
    s = _pair(tmp_path)
    ctab, names = np.array([[25, 5, 25, 0], [200, 30, 30, 0], [30, 200, 30, 0]], np.int32), ['Medial_wall', 'low', 'high']
    for role, x in (('reference', 'a'), ('moving', 'b')):
        client.post('/api/open', role=role, kind='surface', path=str(tmp_path / f'{x}.vtk'))
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / f'{x}.sulc.txt'))
    labels = np.where(s.V[:, 2] < -0.7, 0, 1 + (s.V[:, 0] > 0))
    fs.write_annot(tmp_path / 'x.annot', labels.astype(np.int32), ctab, names, fill_ctab=True)
    refused = lambda url, /, **a: client.error(url, json.dumps(a).encode())[1]
    assert 'no regions' in refused('/api/mask', role='moving', regions=['low']) and 'no mask' in refused('/api/mask', role='moving', invert=True)
    for role in ('reference', 'moving'):
        client.post('/api/open', role=role, kind='map', path=str(tmp_path / 'x.annot'))
    st = client.post('/api/mask', role='reference', regions=['Medial_wall'], both=True)
    assert all(abs(x['mask']['kept'] - 0.85) < 0.01 and x['mask']['from'] == ['regions', ['Medial_wall']] for x in st['subjects'].values())
    st = client.post('/api/mask', role='moving', invert=True)
    assert abs(st['subjects']['moving']['mask']['kept'] - 0.15) < 0.01 and np.array_equal(client.array('what=mask&role=moving', np.uint8), labels == 0)
    st = client.post('/api/mask', role='moving', invert=True)
    assert client.post('/api/mask', role='moving')['subjects']['moving']['mask'] is None
    io.save_data(tmp_path / 'ones.txt', np.ones(s.n)); io.save_data(tmp_path / 'm.txt', (s.V[:, 2] > -0.8).astype(float))
    assert 'keeps every vertex' in refused('/api/open', role='moving', kind='mask', path=str(tmp_path / 'ones.txt'))
    st = client.post('/api/open', role='moving', kind='mask', path=str(tmp_path / 'm.txt'))
    st = client.post('/api/register', maps=['sulc'])
    q = st['result']
    assert st['job']['error'] is None and q['masks'] and q['cc']['full']['sulc'] > 0.99
    on = client.array('what=used&role=reference&stage=full', np.uint8)
    assert 0.7 < on.mean() < 0.86 and not on[labels == 0].any()
    v = client.array('what=values&role=reference&stage=full&show=patch&map=sulc&k=2')
    means = client.get('/api/means?role=reference&stage=full&k=2')
    assert np.array_equal(np.isnan(v), on == 0) and means['sulc'] > 0.95 and client.get('/api/means?role=reference&stage=before&k=2')['sulc'] < means['sulc']
    assert 'between' in client.error('/api/means?role=reference&stage=full&k=11')[1]
    text, more = _repeat(client, tmp_path / 'files')
    assert 'masks=(ref_mask, mov_mask)' in text and 'without Medial_wall' in text and 'pm.load_mask(' in text and not more
    info = json.loads((tmp_path / 'files' / 'gui' / 'registration.json').read_text())
    assert set(info['masks']) == {'reference', 'moving'} and info['patch_correlation']['k'] == 3 and info['patch_correlation']['full']['sulc'] > 0.95
    assert 'mask.txt' in zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=moving'))).namelist()
    assert not client.post('/api/register', maps=['sulc'], masks=False)['result']['masks']
    st = client.post('/api/remesh', role='reference', vertices=3000)   # carried over
    assert abs(st['subjects']['reference']['mask']['kept'] - 0.85) < 0.02 and abs(client.post('/api/remesh', role='moving', vertices=3000)['subjects']['moving']['mask']['kept'] - 0.9) < 0.02
    assert client.post('/api/register', maps=['sulc'])['job']['error'] is None
    (tmp_path / 'z').mkdir(); (tmp_path / 'z' / 'registration.py').write_bytes(client.raw('/api/download?what=script'))
    subprocess.run([sys.executable, 'registration.py'], check=True, cwd=tmp_path / 'z', stdout=subprocess.DEVNULL)
    z = zipfile.ZipFile(stdio.BytesIO(client.raw('/api/download?what=result')))
    z.extractall(tmp_path / 'z' / 'gui')
    for a, b in (('ref_sulc_patch_corr_k3.txt',) * 2, ('original_vertices/ref_sulc_patch_corr_k3.txt', 'ref_sulc_patch_corr_k3_original_vertices.txt'), ('original_vertices/mov_sulc_patch_corr_k3.txt', 'mov_sulc_patch_corr_k3_original_vertices.txt')):
        x, y = io.load_data(tmp_path / 'z' / 'gui' / a), io.load_data(tmp_path / 'z' / 'registration' / b)
        assert np.isnan(x).any() and np.array_equal(np.isnan(x), np.isnan(y)) and np.nanmax(abs(x - y)) < 1e-3


@registers
def test_example(client, tmp_path):
    st = client.post('/api/example')
    assert st['example'] and all(x['vertices'] == 10242 and not x['sphere'] and x['files'] == [] for x in st['subjects'].values())
    client.post('/api/spherify', maps=['sulc', 'wese'])
    st = client.post('/api/register', maps=['sulc'])
    assert st['job']['error'] is None and st['result']['cc']['full']['sulc'] > st['result']['cc']['before']['sulc'] + 0.1
    text = client.session.script()
    assert 'example()[0][1]' in text
    (tmp_path / 'registration.py').write_text(text, encoding='utf-8')
    subprocess.run([sys.executable, 'registration.py'], check=True, cwd=tmp_path, stdout=subprocess.DEVNULL)
    assert np.allclose(io.load_data(tmp_path / 'registration' / 'moving_wese.txt'), client.session.subjects['moving'].maps['wese'])
