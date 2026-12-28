"""State of the graphical interface: the two surfaces, their spheres and maps, and the registration between them."""
import copy
import io as stdio
import itertools
import math
import re
import shutil
import tempfile
import threading
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .. import __version__, config as cfgmod, engines, features, io
from ..arrays import to_numpy
from ..cli import _ext, _split_map, save_result
from ..logeuclidean import load_transform
from ..masks import check, used
from ..mesh import vertex_areas
from ..register import register, similarity
from ..remesh import carry, places, quality, remesh
from ..sampling import Locator, sample, sample_labels
from ..spherify import check_surface, conformal, min_distortion, orient
from ..surface import Surface
from ..transform import Transform
from .example import example
from .script import FORMATS, carried, formats, safe, script

ROLES = ('reference', 'moving')
KNOWN = ('sulc', 'curv', 'thickness', 'area', 'volume', 'myelin')
TUNABLE = dict(iterations=(1, 100), ring=(1, 8), smooth=(0.05, 5), sigma_fusion=(0.1, 10), sigma=(0.2, 5), sigma_elastic=(0.05, 10), spin_max=(0.1, 180))   # level settings and bounds
SHORT = dict(reference='ref', moving='mov')   # in the names of the files
ORIGINAL = 'original_vertices'   # folder of the files on the vertices from before a remeshing
FOLDERS = dict(result='registration')
TRANSFORMS = ('rotation', 'mobius', 'polymobius')
FIELD = ('sigma_fusion', 'sigma', 'sigma_elastic', 'spin_max')   # without effect at the global level


SPHERES = dict(conformal=('conformal sphere', lambda V, F, progress: conformal(V, F)), min_distortion=('sphere with minimal distortion', lambda V, F, progress: min_distortion(V, F, progress=progress)))


class Cancelled(Exception):
    pass


def map_name(filename):
    """Name of a map from its file name: lh.sulc, subject.sulc.gii and sulc_lh.txt are all 'sulc'."""
    n = _split_map(filename)[0]
    for p in n.lower().replace('_', '.').replace('-', '.').split('.'):
        if p in KNOWN:
            return p
    return n[3:] if n[:3] in ('lh.', 'rh.') and len(n) > 3 else n


def _legend(labels, table):
    """Name and colour of each label value."""
    values = [int(v) for v in np.unique(labels)]
    if table and table[0] == '.annot':
        ctab, names = table[1], table[2]
        return {v: [names[v], [int(c) for c in ctab[v][:3]]] if 0 <= v < len(names) else ['', [128, 128, 128]] for v in values}
    if table:
        known = {t.key: [t.label, [round(255 * (c or 0)) for c in (t.red, t.green, t.blue)]] for t in table[1].labels}
        return {v: known.get(v, [str(v), [128, 128, 128]]) for v in values}
    rng = np.random.default_rng(0)
    return {v: [str(v), [int(c) for c in rng.integers(60, 230, 3)] if v > 0 else [128, 128, 128]] for v in values}


def _flips(V, F):
    return int((np.linalg.det(V[F]) <= 0).sum())


def _frame(X, V, F):
    """Rotation that best turns the points X of the sphere towards the directions of their vertices V on the surface."""
    a = vertex_areas(V, F)[:, None]
    D = V - (a * V).sum(0) / a.sum()
    U, _, Wt = np.linalg.svd((a * X).T @ D)
    return (U @ np.diag([1, 1, np.linalg.det(U @ Wt)]) @ Wt).T


def _sides(V):
    """Axis from left to right: that of the mirror symmetry if the surface has a clear one (both hemispheres), x otherwise."""
    V = V - (V.max(0) + V.min(0)) / 2
    tree, X = cKDTree(V), V[::max(1, len(V) // 3000)]
    e = np.array([tree.query(X * np.where(np.arange(3) == a, -1, 1))[0].mean() for a in range(3)])
    a, b = np.argsort(e)[:2]
    return 'xyz'[a] if e[a] < 0.6 * e[b] and e[b] > 0.01 * np.ptp(V, 0).max() else 'x'


class Subject:
    ids = itertools.count()

    def __init__(self, name, surface, ext):
        self.name, self.surface, self.ext, self.sphere, self.folder = name, surface, ext, None, ''
        self.mask, self.kept = None, 1.0   # True at the vertices used by the registration and the scores (None: all), and their part of the area
        self.id, self.radius = next(Subject.ids), 100.0   # radius of the sphere in the files saved, 1 everywhere here
        self.maps, self.labels, self.legend, self.table, self.report, self._locator = {}, None, {}, None, {}, None   # table: names and colours of the file of the regions
        self.source = dict(surface=None, sphere=None, maps={}, labels=None, mask=None, remesh=None)   # ('file', path, uploaded), ('surface', map of the file) or ('computed', function, options); options only for a map; maps carried from the original triangles end with True; mask: ('file', path, uploaded, inverted, carried) or ('regions', names of those left out); remesh: the number of vertices asked for
        self.frame, self.sides = np.eye(3), _sides(surface.V)
        self.original, self.distance, self._sphere = None, None, None   # before a remeshing: the subject, the distances to it (99%, largest), and the sphere of its vertices
        self.thin = float((quality(surface.V, surface.F) < 20).mean())   # part of the triangles with an angle below 20 degrees
        self.before = {}   # what the spherification has replaced: {'sphere' or name of a map: its values, None if there was nothing}

    @property
    def locator(self):
        if self._locator is None:
            self._locator = Locator(self.sphere, self.surface.F)
        return self._locator

    def set_sphere(self, V, origin):
        self.sphere, self._locator = V / np.linalg.norm(V, axis=1, keepdims=True), None
        self.frame = _frame(self.sphere, self.surface.V, self.surface.F)
        d = np.abs(features.area_distortion(self.surface.V, self.surface.F, self.sphere))
        s = features.shape_distortion(self.surface.V, self.surface.F, self.sphere)
        self.report = dict(origin=origin, method=None, shape=math.log(2) * float(np.median(s)), flips=_flips(self.sphere, self.surface.F), distortion=math.log(2) * float(np.median(d)))

    def set_mask(self, m, origin):
        a = vertex_areas(self.surface.V, self.surface.F)
        self.mask, self.kept = m, 1.0 if m is None else float(a[m].sum() / a.sum())
        self.source['mask'] = None if m is None else origin

    def left_out(self, names):
        """The mask without the regions with these names."""
        return ~np.isin(self.labels, [k for k, (n, _) in self.legend.items() if n in names])

    def keep(self, n):
        """Remember the sphere ('sphere') or a map before its first replacement by the spherification."""
        if n not in self.before:
            self.before[n] = ({k: getattr(self, k) for k in ('sphere', '_locator', 'frame', 'report', 'radius')} | {'from': self.source['sphere']}) if n == 'sphere' else (self.maps.get(n), self.source['maps'].get(n))

    def restore(self):
        for n, x in self.before.items():
            if n == 'sphere':
                self.source['sphere'] = x.pop('from')
                self.__dict__.update(x)
            else:
                for there, v in zip((self.maps, self.source['maps']), x):
                    there.pop(n, None)
                    there.update({} if v is None else {n: v})
        self.before = {}

    def remeshed(self, x, vertices):
        """The subject with the triangles x (see remesh) in place of its original ones; its maps and regions are carried over, except those computed here."""
        V, F, place, distance = x
        s, src = Subject(self.name, Surface(V, F), self.ext), copy.deepcopy(self.source)
        s.folder, s.radius, s.original, s.distance, s.legend, s.table = self.folder, self.radius, self, distance, self.legend, self.table
        s.place = place
        for n in self.maps:
            v, m = self.before.get(n, (self.maps[n], src['maps'][n]))
            if v is not None and m[0] != 'computed':
                s.maps[n], s.source['maps'][n] = s.carried(v), (*m, True)
        if self.labels is not None:
            s.labels, s.source['labels'] = s.carried(self.labels, True), (*src['labels'], True)
        s.source.update(surface=src['surface'], remesh=vertices)
        if self.mask is not None:
            m = src['mask']
            s.set_mask(*((s.left_out(m[1]), m) if m[0] == 'regions' else (s.carried(self.mask, True), (*m[:4], True))))
        if src['sphere'] == ('surface',):   # the surface is itself a sphere
            s.set_sphere(V, 'loaded')
            s.source['sphere'] = src['sphere']
        return s

    def carried(self, v, labels=False):
        return carry(v, self.original.surface.F, self.place, labels)

    def original_sphere(self):
        """The original vertices on the sphere of the new triangles."""
        o, s = self.original.surface, self.surface
        if self._sphere is None or self._sphere[0] is not self.sphere:
            X = carry(self.sphere, s.F, places(o.V, o.F, s.V, s.F))
            self._sphere = self.sphere, X / np.linalg.norm(X, axis=1, keepdims=True)
        return self._sphere[1]

    def files(self):
        """[kind, path] of the files it comes from, to load it again; empty if one was sent by the browser."""
        x = [('surface', self.source['surface']), ('sphere', self.source['sphere']), *(('map', m) for m in self.source['maps'].values()), ('map', self.source['labels']), ('mask', self.source['mask'])]
        if self.source['mask'] and (self.source['mask'][0] == 'regions' or self.source['mask'][3]):   # not a file as it is
            x.pop()
        x = [(k, m) for k, m in x if m and m[0] == 'file']
        return [] if any(m[2] for _, m in x) or self.source['surface'][0] != 'file' else [[k, m[1]] for k, m in x]

    def state(self):
        return dict(id=self.id, name=self.name, folder=self.folder, vertices=self.surface.n, triangles=len(self.surface.F), sphere=self.sphere is not None, radius=self.radius, report=self.report, frame=self.frame.flatten().tolist(), sides=self.sides, formats=formats(self.ext), files=self.files(), thin=self.thin, original=self.original and dict(vertices=self.original.surface.n, distance=self.distance),
                    maps=list(self.maps), made=list(self.before), computed=[n for n, m in self.source['maps'].items() if m[0] == 'computed'], labels=self.labels is not None, legend=self.legend,
                    mask=None if self.mask is None else {'kept': self.kept, 'from': self.source['mask']})


class Session:
    def __init__(self, config=None, engine=None):
        there = engines.available()
        self.engines = {n: self._devices(n) for n in sorted(there, key=lambda n: n != engine)}   # those installed, the default one first, and the precisions of their devices
        self.config, self.lock, self.subjects = config or cfgmod.load(), threading.RLock(), dict.fromkeys(ROLES)
        self.revision, self.job, self.result, self._cache, self._runs, self._maps = 0, None, None, {}, 0, 0
        self.live = None   # the spheres at the current iteration of the running registration
        self.compared, self.comparison, self._ids = {}, {}, itertools.count(1)   # results of other methods, and the measures of all
        self._cancel = threading.Event()
        self.example = False   # the surfaces are those of the example
        self.host = None   # name of this machine, if the browser may be on another

    @staticmethod
    def _devices(name):
        e = engines.get(name)
        return {d: e.precisions(d) for d in ('cpu', *(['gpu'] if e.gpu() and (name, e.gpu()) != ('torch', 'mps') else []))}   # on Apple GPUs, PyTorch is slower than on the CPU

    @property
    def engine(self):
        return next(iter(self.engines), None)

    # state

    def state(self):
        with self.lock:
            job = None if self.job is None else dict(self.job, seconds=(self.job['end'] or time.time()) - self.job['start'])
            res = None if self.result is None else {k: self.result[k] for k in ('stages', 'cc', 'dice', 'flips', 'saved')} | self._summary(self.result) | dict(name=self.result.get('name'))
            now = self.live
            live = now and {k: now[k] for k in ('id', 'stage', 'level', 'iteration')}
            compared = [dict(id=k, name=c['name'], file=c['source'][1], direction=c['direction'], ambiguous=c['ambiguous'], **(self._summary(c['result']) if 'result' in c else {})) for k, c in self.compared.items()]
            return dict(version=__version__, revision=self.revision, engines=[dict(name=n, devices=d) for n, d in self.engines.items()], job=job, result=res, live=live, settings=self.settings() | dict(metric=cfgmod.metric(self.config)),
                        compared=compared, comparison=self.comparison, folder=str(Path.cwd()), host=self.host, example=self.example,
                        subjects={r: None if s is None else s.state() for r, s in self.subjects.items()})

    @staticmethod
    def _summary(q):
        """Number and settings of a registration, for the tables."""
        r, info = q['registration'], q['info']
        return dict(run=q['run'], seconds=q['seconds'], features=q['features'], weights=q['weights'], transformations=info.get('transformations', []), levels=info.get('polymobius_levels', []), changed=info.get('changed_settings', {}), engine=info.get('engine'), device=info.get('device'), float32=info.get('dtype') == 'float32', masks=bool(info.get('masks')),
                    **(dict(metric=r.metric, variant=r.variant, symmetric=r.symmetric) if r else {}))

    def settings(self):
        """Default settings of the registration: those of the levels for each variant, and the rotation search."""
        ini = self.config.get('init', {})
        return dict(levels={s: [{k: lv.get(k) for k in TUNABLE if not (lv.get('global') and k in FIELD)} for lv in cfgmod.levels(self.config, s)]
                                for s in cfgmod.VARIANTS}, max_angle=ini.get('max_angle', 180.0), bounds=TUNABLE, formats=FORMATS)

    def _changed(self, keep_result=False):
        self.revision += 1
        self._cache = {}
        if not keep_result:
            self.result, self.compared, self.comparison, self._runs = None, {}, {}, 0

    def _idle(self):
        if self.job and self.job['running']:
            raise ValueError('a computation is running: wait for it or stop it first')

    def _subject(self, role, sphere=False):
        s = self.subjects[role]
        if s is None:
            raise ValueError(f'load the {role} surface first')
        if sphere and s.sphere is None:
            raise ValueError(f'the {role} surface has no sphere yet')
        return s

    # files

    def load(self, role, kind, path, uploaded=False):
        with self.lock:
            self._idle()
            src = ('file', Path(path).name if uploaded else str(Path(path).absolute()), uploaded)
            if kind == 'surface':
                self._load_surface(role, path, src)
                self.subjects[role].folder = '' if uploaded or '/' in self.subjects[role].name else Path(path).resolve().parent.name
            elif kind == 'sphere':
                self._load_sphere(role, path, src)
            elif kind == 'map':
                self._load_map(role, path, src)
            elif kind == 'mask':
                self._load_mask(role, path, src)
            elif kind == 'transform':
                self._load_transform(path, src)
            elif kind == 'result':
                self._load_result(path, src)
            else:
                raise ValueError(f'unknown kind of file: {kind}')

    def _load_surface(self, role, path, src):
        S = io.load(path)
        S.F, _ = orient(S.F)
        check_surface(S.F, S.n)
        p = Path(path)
        s = Subject(f'{p.parent.parent.name}/{p.name}' if p.parent.name == 'surf' else p.name, S, _ext(path))
        s.maps = {k: v.astype(np.float64) for k, v in S.data.items() if v.ndim == 1}
        s.source.update(surface=src, maps={k: ('surface', k) for k in s.maps})
        r = np.linalg.norm(S.V, axis=1)
        if (r.max() - r.min()) < 1e-3 * r.mean():   # the file is already a sphere
            s.set_sphere(S.V, 'loaded')
            s.source['sphere'] = ('surface',)
        self.subjects[role], self.example = s, False
        self._changed()

    def _load_sphere(self, role, path, src):
        s, S = self._subject(role), io.load(path)
        if S.n != s.surface.n:
            raise ValueError(f'{Path(path).name} has {S.n} vertices but the surface has {s.surface.n}' + (': go back to the original triangles to use it' if s.original and S.n == s.original.surface.n else ''))
        r = np.linalg.norm(S.V, axis=1)
        if (r.max() - r.min()) > 0.01 * r.mean():
            raise ValueError(f'{Path(path).name} is not a sphere centred at the origin')
        V = S.V / r[:, None]
        if _flips(V, s.surface.F) > len(s.surface.F) / 2:
            raise ValueError(f'{Path(path).name} does not go with this surface: most of its triangles are turned inside out')
        s.set_sphere(V, 'loaded')
        s.source['sphere'] = src
        s.before.pop('sphere', None)
        self._changed()

    def _load_map(self, role, path, src):
        s, name = self._subject(role), Path(path).name
        labels = io.is_labels(path)
        v, table = io.load_labels(path) if labels else (io.load_data(path), None)
        if v.ndim == 1 and s.original and len(v) == s.original.surface.n != s.surface.n:
            o, n = s.original, map_name(name)   # also for the original triangles
            if labels:
                o.labels, o.legend, o.table, o.source['labels'] = v, _legend(v, table), table, src
            else:
                o.maps[n], o.source['maps'][n] = v, src
                o.before.pop(n, None)
            v, src = s.carried(v, labels), (*src, True)
        if v.ndim != 1 or len(v) != s.surface.n:
            raise ValueError(f'{name} has {"x".join(map(str, v.shape))} values but the surface has {s.surface.n} vertices')
        if labels:
            s.labels, s.legend, s.table, s.source['labels'] = v, _legend(v, table), table, src
        else:
            s.maps[map_name(name)], s.source['maps'][map_name(name)] = v, src
            s.before.pop(map_name(name), None)
        self._changed(keep_result=True)
        self._scores()

    def _load_mask(self, role, path, src):
        s = self._subject(role)
        o = s.original
        try:
            v = io.load_mask(path, (o or s).surface.n)
        except ValueError:
            if not o or o.surface.n == s.surface.n:
                raise
            v = io.load_mask(path, s.surface.n)
        self._set_mask(role, v, (*src, False), Path(path).name)

    def _set_mask(self, role, v, origin, name='this mask'):
        """One value per vertex, also of the original triangles."""
        s = self._subject(role)
        o, first = s.original, False
        if v is not None:
            first = o is not None and len(v) == o.surface.n and origin[0] == 'file'
            check(v, (o if first else s).surface.n, name)
            if v.all():
                raise ValueError(f'{name} keeps every vertex')
        if o:
            back = v if v is None or first else carry(v, s.surface.F, places(o.surface.V, o.surface.F, s.surface.V, s.surface.F), True)
            o.set_mask(o.left_out(origin[1]) if v is not None and origin[0] == 'regions' and o.labels is not None and carried(s.source['labels']) else back, origin)
        s.set_mask(s.carried(v, True) if first else v, (*origin, True) if first else origin)
        self._changed(keep_result=True)
        self._scores()

    def mask(self, role, regions=None, both=False, invert=False):
        """The mask of a surface from the regions left out, by name (both: on the other surface too), the others instead, or none."""
        with self.lock:
            self._idle()
            s = self._subject(role)
            if invert:
                if s.mask is None:
                    raise ValueError('there is no mask')
                m = s.source['mask']
                if m[0] == 'regions':
                    regions, both = [n for n in dict.fromkeys(n for n, _ in s.legend.values()) if n not in m[1]], False
                else:
                    o = s.original
                    s.set_mask(~s.mask, (*m[:3], not m[3], *m[4:]))
                    if o and o.mask is not None:
                        o.set_mask(~o.mask, (*m[:3], not m[3]))
                    self._changed(keep_result=True)
                    return self._scores()
            if not regions:
                return self._set_mask(role, None, None)
            if s.labels is None:
                raise ValueError('no regions on this surface')
            for r in ROLES if both else [role]:
                x = self.subjects[r]
                if x and x.labels is not None and (r == role or any(n in regions for n, _ in x.legend.values())):
                    self._set_mask(r, x.left_out(regions), ('regions', list(regions)), 'this choice')

    def _used(self, role, Y):
        """The vertices of a surface that count, at their places Y on the other one (None: all)."""
        o = self.subjects[ROLES[role == 'reference']]
        return used(self.subjects[role].mask, o.mask, o.locator, Y)

    def _masks(self):
        return [self.subjects[r].mask for r in ROLES]

    def load_example(self):
        with self.lock:
            self._idle()
            surfaces, F = example()
            for role, V in zip(ROLES, surfaces):
                s = Subject(f'example_{role}.ply', Surface(V, F.copy()), '.ply')
                s.source['surface'] = ('example', ROLES.index(role))
                self.subjects[role] = s
            self.example = True
            self._changed()

    def remesh(self, role, vertices=None):
        """Even triangles for a surface, always made from the original ones; its sphere, the computed maps and the registrations are removed."""
        o = self._subject(role)
        o = o.original or o
        vertices = o.surface.n if vertices is None else int(_within('number of vertices', vertices, 1000, 1e6))

        def work():
            self._next()
            self._log(f'{o.name}: from {o.surface.n} vertices to about {vertices}')
            s = o.remeshed(remesh(o.surface.V, o.surface.F, vertices, progress=self._progress), vertices)
            self._log(f'{s.surface.n} vertices; distance to the original surface: 99% below {s.distance[0]:.3g}, at most {s.distance[1]:.3g}')
            with self.lock:
                self.subjects[role] = s
                self._changed()
            self._next()
        self._run('load', work, [(f'{role.capitalize()} triangles', 8)])

    def unmesh(self, role):
        """Back to the original triangles, with the sphere and maps they had."""
        with self.lock:
            self._idle()
            s = self._subject(role)
            if s.original is None:
                raise ValueError(f'the {role} surface has its original triangles')
            self.subjects[role], self.job = s.original, None
            self._changed()

    def swap(self):
        """Exchange the two surfaces; the registration and the compared results, which go from one to the other, are removed."""
        with self.lock:
            self._idle()
            self.subjects = dict(zip(ROLES, (self.subjects[r] for r in ROLES[::-1])))
            self._changed()

    def reset(self, what, role=None):
        """Undo a step: 'load' removes a surface, 'spherify' what was computed for it, 'register' the registrations made here."""
        with self.lock:
            self._idle()
            if what == 'load':
                self._subject(role)
                self.subjects[role], self.example = None, False
                self._changed()
            elif what == 'spherify':
                s = self._subject(role)
                sphere = 'sphere' in s.before and s.source['sphere'] != s.before['sphere']['from']
                s.restore()
                self._changed(keep_result=not sphere)
                self._scores()
            elif what == 'register':
                self.result, self._runs = None, 0
                self.compared = {k: c for k, c in self.compared.items() if 'result' not in c}
                self.comparison = {k: self.comparison[k] for k in ('before', *self.compared)} if self.compared else {}
                self._changed(keep_result=True)
            else:
                raise ValueError(f'unknown step: {what}')
            if self.job and (what == 'load' or self.job['kind'] == what):
                self.job = None

    def rename(self, role, old, new):
        with self.lock:
            self._idle()
            s = self._subject(role)
            if old not in s.maps or not new or (new in s.maps and new != old):
                raise ValueError(f'cannot rename {old!r} to {new!r}')
            s.maps, s.source['maps'] = ({new if k == old else k: v for k, v in x.items()} for x in (s.maps, s.source['maps']))
            if old in s.before:
                s.before[new] = s.before.pop(old)
            self._changed(keep_result=True)
            self._scores()

    def _load_transform(self, path, src):
        for r in ROLES:
            self._subject(r, sphere=True)
        stages = {}
        for n in ('rotation', 'mobius'):
            f = Path(path).parent / f'{n}{Path(path).suffix}'
            if Path(path).stem == 'transform' and f.exists():
                stages[n] = load_transform(f, self.engine).to('cpu', 'float64')
        stages['full'] = load_transform(path, self.engine).to('cpu', 'float64')
        self._set_result(stages)
        self.result['file'] = src

    def _load_result(self, path, src):
        """Result of another method to compare: a transform.npz, or the vertices of one surface at their places on the sphere of the other (such as sphere.reg)."""
        R, M = (self._subject(r, sphere=True) for r in ROLES)
        p = Path(path)
        if p.suffix in ('.npz', '.pt'):
            T = load_transform(path, self.engine).to('cpu', 'float64')
            c = dict(placed=None, direction='both', ambiguous=False, moved=dict(reference=T(R.sphere), moving=T.inverse(M.sphere)))
        else:
            S = io.load(path)
            r = np.linalg.norm(S.V, axis=1)
            if S.n not in (R.surface.n, M.surface.n):
                raise ValueError(f'{p.name} has {S.n} vertices, but the moving surface has {M.surface.n} and the reference {R.surface.n}')
            if (r.max() - r.min()) > 0.01 * r.mean():
                raise ValueError(f'{p.name} is not a sphere centred at the origin')
            role = 'moving' if S.n == M.surface.n else 'reference'
            c = dict(placed=S.V / r[:, None], ambiguous=R.surface.n == M.surface.n)
            self._place(c, role)
        generic = p.stem in ('transform', 'run') or p.name.startswith(('lh.', 'rh.', 'sphere'))
        up = [x for x in reversed(p.absolute().parent.parts) if x != p.anchor] if generic and not src[2] else []
        k = f'c{next(self._ids)}'
        self.compared[k] = dict(c, up=up or [p.name], name=None, source=src)
        self._names()
        self._changed(keep_result=True)
        self._compare([k])

    def _names(self):
        """Default names: the folder of the file, or the first folder above it that tells it apart from the others."""
        auto = [c for c in self.compared.values() if c.get('up')]
        for c in auto:
            same = [o['up'] for o in auto if o is not c and o['up'][0] == c['up'][0]]
            c['name'] = next((x for i, x in enumerate(c['up']) if all(i >= len(o) or o[i] != x for o in same)), c['up'][0]) if same else c['up'][0]

    def _place(self, c, role):
        """Both directions of a result giving the vertices of `role` on the sphere of the other surface."""
        s, o = self.subjects[role], self.subjects[ROLES[role == 'reference']]
        Y = c['placed']
        if _flips(Y, s.surface.F) > len(s.surface.F) / 2:
            raise ValueError(f'this sphere does not go with the {role} surface: most of its triangles are turned inside out')
        X = sample(Locator(Y, s.surface.F), s.sphere, o.sphere)
        c.update(direction=role, moved={role: Y, ROLES[role == 'reference']: X / np.linalg.norm(X, axis=1, keepdims=True)})

    def edit(self, id, name=None, reverse=False, remove=False, current=False):
        """Rename, remove or reverse the direction of a compared result, or make an earlier registration the current one."""
        with self.lock:
            self._idle()
            if id == 'result' and self.result and name and name.strip():
                self.result['name'] = name.strip()
                self.revision += 1
                return
            if id not in self.compared:
                raise ValueError('no such result')
            c = self.compared[id]
            if current:
                if 'result' not in c:
                    raise ValueError('only a registration made here can be the current one')
                x, name = self.comparison.pop(id), c['name']
                del self.compared[id]
                self._keep()
                self.result = c['result'] | dict(name=name)
                self.comparison['result'] = x
                if self.result['maps'] != self._maps:   # the maps have changed since
                    self._stage_scores(self.result)
            elif remove:
                del self.compared[id]
                self.comparison.pop(id, None)
                self._names()
            elif reverse:
                if not c['ambiguous']:
                    raise ValueError('the direction of this result is fixed by its number of vertices')
                self._place(c, ROLES[c['direction'] == 'reference'])
            elif name and name.strip():
                c['name'], c['up'] = name.strip(), None
            self._changed(keep_result=True)
            if reverse:
                self._compare([id])

    # computations

    def _run(self, kind, work, steps):
        with self.lock:
            self._idle()
            self._cancel.clear()
            self.job = job = dict(kind=kind, running=True, error=None, log=[], steps=[], start=time.time(), end=None)
            job['steps'] = [dict(name=n, total=t, done=0, state='waiting', start=None, seconds=None) for n, t in steps]

        def target():
            try:
                work()
            except Cancelled:
                job['error'] = 'Stopped.'
            except Exception as e:
                traceback.print_exc()
                job['error'] = str(e) or type(e).__name__
            finally:
                with self.lock:
                    job['running'], job['end'], self.live = False, time.time(), None
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def _log(self, line):
        if self._cancel.is_set():
            raise Cancelled
        self.job['log'].append(line)

    def cancel(self):
        self._cancel.set()

    def spherify(self, roles=ROLES, sphere=True, maps=('sulc', 'curv'), replace=False, sulc_time=0.0015, curv_ring=2, curv_time=5e-5, radius=None, method='conformal'):
        """Compute the spheres and the maps of the surfaces, only those they do not have unless replace is true; a sphere already there only takes
        the radius, unless it was computed with the other method."""
        if method not in SPHERES:
            raise ValueError(f'unknown method: {method}')
        radius = None if radius is None else _within('radius', radius, 1e-3, 1e6)
        options = dict(sulc=dict(time=_within('flow time', sulc_time, 1e-5, 0.1)),
                       curv=dict(ring=int(_within('neighbourhood', curv_ring, 1, 6)), time=_within('smoothing time', curv_time, 0, 0.01)), hull_depth={}, wese={})
        if set(maps) - set(options):
            raise ValueError(f'unknown map: {", ".join(sorted(set(maps) - set(options)))}')
        todo = []
        for s in map(self._subject, roles):
            todo += [(s, 'sphere')] * (sphere and (replace or s.sphere is None or s.report['method'] not in (None, method))) + [(s, n) for n in options if n in maps and (replace or n not in s.maps)]
        resize = [s for s in map(self._subject, roles) if sphere and radius not in (None, s.radius)]
        if not todo and not resize:
            raise ValueError('nothing to compute: the surfaces already have these spheres and maps')

        def work():
            for s, n in todo:
                self._next()
                self._log(f'{s.name}: {SPHERES[method][0] if n == "sphere" else n}')
                x = SPHERES[method][1](s.surface.V, s.surface.F, self._progress) if n == 'sphere' else getattr(features, n)(s.surface.V, s.surface.F, **options[n])
                with self.lock:
                    s.keep(n)
                    if n == 'sphere':
                        s.set_sphere(x, 'computed')
                        s.source['sphere'], s.radius, s.report['method'] = ('computed', method), radius or s.radius, method
                    else:
                        s.maps[n], s.source['maps'][n] = x, ('computed', n, options[n])
                    self._changed(keep_result=n != 'sphere')
                    self._scores()
            self._next()
        if todo:
            self._run('spherify', work, [(f'{next(r for r in ROLES if self.subjects[r] is s).capitalize()} {n}', 100 if n == 'sphere' and method == 'min_distortion' else None) for s, n in todo])
        with self.lock:
            for s in resize:
                if (s, 'sphere') not in todo:
                    s.keep('sphere')
                    s.radius = radius
            self.revision += 1

    def _next(self, iterations=None):
        """End the current step of the computation and start the next one."""
        now, steps = time.time(), self.job['steps']
        for s in steps:
            if s['state'] == 'running':
                s.update(state='done', seconds=now - s['start'], **({} if iterations is None else {'done': iterations}))
        s = next((s for s in steps if s['state'] == 'waiting'), None)
        if s:
            s.update(state='running', start=now)

    def _progress(self, done):
        if self._cancel.is_set():
            raise Cancelled
        next(s for s in self.job['steps'] if s['state'] == 'running').update(done=done)

    def _tuned(self, levels=(), max_angle=None, fold_guard=True):
        """The configuration with the settings changed in the interface, and these settings."""
        cfg, changed = copy.deepcopy(self.config), {}
        if len(levels) > len(cfg['levels']):
            raise ValueError('too many levels')
        for i, lv in enumerate(levels):
            if set(lv) - set(TUNABLE):
                raise ValueError(f'unknown setting: {", ".join(sorted(set(lv) - set(TUNABLE)))}')
            lv = {k: _within(f'{k} at level {i}', v, *TUNABLE[k]) for k, v in lv.items()}
            lv.update({k: int(lv[k]) for k in ('iterations', 'ring') if k in lv})
            cfg['levels'][i].update(lv)
            if lv:
                changed[f'level {i}'] = lv
        cfg.setdefault('init', {})
        if max_angle is not None and _within('largest rotation', max_angle, 0, 180) != self.settings()['max_angle']:
            cfg['init']['max_angle'] = changed['max_angle'] = float(max_angle)
        if not fold_guard:
            for lv in cfg['levels']:
                lv['fold_guard'] = False
            changed['fold_guard'] = False
        return cfg, changed

    def register(self, maps, weights=None, transforms=TRANSFORMS, levels=None, variant='B', symmetric=True, engine=None, device='cpu', float32=False, settings=None, metric=None, masks=True):
        """Start a registration; levels: numbers of the polymöbius levels to run (all by default); masks: use those of the surfaces."""
        R, M = (self._subject(r, sphere=True) for r in ROLES)
        masks = masks and any(m is not None for m in self._masks())
        kept = dict(masks=dict(reference=R.kept, moving=M.kept)) if masks else {}
        if not maps:
            raise ValueError('choose at least one map')
        for n in maps:
            if n not in R.maps or n not in M.maps:
                raise ValueError(f'the map {n!r} is not available on both surfaces')
        engine = engine or self.engine
        if engine not in self.engines:
            raise ImportError('the registration needs JAX or PyTorch: pip install jax, or pip install torch' if engine is None else f'{engine} is not installed')
        if device not in self.engines[engine]:
            raise ValueError('no usable GPU was found')
        cfg, changed = self._tuned(**(settings or {}))
        metric = cfgmod.metric(cfg, metric)
        if not transforms or set(transforms) - set(TRANSFORMS):
            raise ValueError(f'choose at least one transformation among {", ".join(TRANSFORMS)}')
        search = cfg['init']['search'] = 'rotation' in transforms
        every = list(enumerate(cfgmod.levels(cfg, variant)))
        local = [i for i, lv in every if not lv.get('global')]
        chosen = [i for i in local if 'polymobius' in transforms and (levels is None or i in levels)]
        if set(levels or ()) - set(local) or ('polymobius' in transforms and not chosen):
            raise ValueError(f'choose at least one polymöbius level among {", ".join(map(str, local))}')
        levels = [(i, lv) for i, lv in every if i in chosen or (lv.get('global') and 'mobius' in transforms)]
        cfg['levels'] = [cfg['levels'][i] for i, _ in levels]
        steps = [('Rotation', None)] * search + [('Möbius' if lv.get('global') else f'Polymöbius, level {i}', lv['iterations']) for i, lv in levels] + [('Final checks', None)]
        weights = [float(w) for w in weights or [1.0] * len(maps)]
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError('the weights must be positive')
        ref, mov = (Surface(s.sphere, s.surface.F, {n: s.maps[n] for n in maps}) for s in (R, M))
        source = {r: copy.deepcopy(self.subjects[r].source) for r in ROLES}

        dtype = 'float32' if float32 else self.engines[engine][device][0]
        X, Y = (Surface(engines.get(engine).array(s.V, device, dtype), s.F).unit().V for s in (ref, mov))   # the points the fold check follows, so that their positions are already known
        ids = itertools.count()

        def show(T, stage, level=None, iteration=0):
            a, b = (T(X), T.inverse(Y)) if T else (X, Y)
            self.live = dict(id=next(ids), stage=stage, level=level, iteration=iteration, moved={r: to_numpy(x).astype(np.float64) for r, x in zip(ROLES, (a, b))})

        def each(k, done, total, T):
            self._progress(done)
            if done:
                i, lv = levels[k]
                show(T, 'mobius' if lv.get('global') else 'full', i, done)

        def after(stage, T, info):
            if stage == 'init':
                show(T, 'rotation')
            self._next(len(info['history']) - 1 if 'history' in info else None)

        def work():
            self._next()
            show(None, 'before')
            r = register(ref, mov, variant=variant, metric=metric, symmetric=symmetric, config=cfg, features=list(maps), weights=weights, callback=after, progress=each,
                         levels=len(levels), engine=engine, dtype=dtype, device=device, masks=self._masks() if masks else None,
                         log=lambda line: self._log(re.sub(r'^level (\d+)', lambda m: f'level {levels[int(m[1])][0]}', line)))
            for x, (i, _) in zip(r.levels, levels):
                x['level'] = i   # its number in the configuration, also when other levels are skipped
            parts = dict(rotation=r.rotation, mobius=r.mobius if 'mobius' in transforms else None, full=r.transform if 'polymobius' in transforms else None)
            self._log('comparing the maps')
            self._set_result({n: T.to('cpu', 'float64') for n, T in parts.items() if T is not None}, r, list(maps), weights,
                             dict(engine=engine, device=device, dtype=dtype, transformations=[n for n in TRANSFORMS if n in transforms], polymobius_levels=chosen, changed_settings=changed, **kept), source)
            self._next()
        self._run('register', work, steps)

    def _keep(self):
        """Keep the current registration, about to be replaced, among the results to compare."""
        q = self.result
        if q is None or not q['saved']:
            return
        k = f'c{next(self._ids)}'
        self.compared[k] = dict(placed=None, direction='both', ambiguous=False, moved=q['moved'][q['stages'][-1]], up=None, name=q.get('name') or f'Run {q["run"]}', source=('run', ''), result=q)
        if 'result' in self.comparison:
            self.comparison[k] = self.comparison.pop('result')

    def _set_result(self, stages, r=None, maps=(), weights=(), info=None, source=None):
        """The new registration with its scores, computed first so that the page is served meanwhile (nothing else can change then)."""
        R, M = (self.subjects[n] for n in ROLES)
        stages = {'before': Transform(), **stages}
        moved = {n: dict(reference=T(R.sphere), moving=T.inverse(M.sphere)) for n, T in stages.items()}
        flips = {n: _flips(p['reference'], R.surface.F) + _flips(p['moving'], M.surface.F) for n, p in moved.items()}
        q = dict(stages=list(stages), moved=moved, flips=flips, transforms=stages, registration=r, seconds=r.seconds if r else None,
                 saved=r is not None, features=list(maps), weights=list(weights), info=info or {}, **({'source': source} if source else {}))
        self._stage_scores(q)
        rows = self._measures({k: v for k, v in dict(before=dict(reference=R.sphere, moving=M.sphere), result=moved[q['stages'][-1]]).items() if k == 'result' or k not in self.comparison})
        with self.lock:
            self._keep()
            self._runs += r is not None
            self.result = q | dict(run=self._runs if r else None)
            self.comparison = {**self.comparison, **rows}
            self._changed(keep_result=True)

    def _scores(self, only=None):
        """Correlation of the maps the two surfaces share, and overlap of their parcellations, at each stage; measures of the compared results."""
        self._maps += only is None
        self._compare(only)
        if self.result is not None:
            self._stage_scores(self.result)

    def _stage_scores(self, q):
        R, M = (self.subjects[n] for n in ROLES)
        names = [n for n in R.maps if n in M.maps]
        ref, mov = Surface(R.sphere, R.surface.F), Surface(M.sphere, M.surface.F)
        q['cc'], q['dice'], q['maps'] = {}, {}, self._maps
        for stage, p in q['moved'].items():
            if names:
                c = similarity(ref, mov, *(np.stack([s.maps[n] for n in names], 1) for s in (R, M)), lambda X, Y=p['reference']: Y, self._masks())
                q['cc'][stage] = dict(zip(names, c))
            if R.labels is not None and M.labels is not None:
                q['dice'][stage] = self._dice(sample_labels(M.locator, M.labels, p['reference']), used=self._used('reference', p['reference']))

    def _compare(self, only=None):
        """The same measures for every result (or only for some, and those not measured yet), on the moving surface with each vertex at its place on the reference sphere."""
        R, M = self.subjects['reference'], self.subjects['moving']
        if not self.compared and self.result is None:
            self.comparison = {}
            return
        rows = {'before': dict(reference=R.sphere, moving=M.sphere)}
        if self.result is not None:
            rows['result'] = self.result['moved'][self.result['stages'][-1]]
        rows.update({k: c['moved'] for k, c in self.compared.items()})
        done = {} if only is None else {k: self.comparison[k] for k in rows if k in self.comparison and k not in only}
        new = self._measures({k: v for k, v in rows.items() if k not in done})
        self.comparison = {k: done.get(k) or new[k] for k in rows}

    def _measures(self, rows):
        R, M = (self.subjects[n] for n in ROLES)
        names = [n for n in R.maps if n in M.maps]
        ref, mov, F = Surface(R.sphere, R.surface.F), Surface(M.sphere, M.surface.F), M.surface.F
        own, out = np.linalg.det(M.sphere[F]) > 0, {}
        for k, moved in rows.items():
            Y = moved['moving']
            a = math.log(2) * features.area_distortion(M.sphere, F, Y)
            _, d, w = features.area_change_gradient(100 * M.sphere, F, Y)
            if M.mask is not None:
                a, w = a[M.mask], w * M.mask[F].all(1)
            o = d.argsort()
            x = dict(flips=int((own & (np.linalg.det(Y[F]) <= 0)).sum()), area_sd=float(np.std(a)), area_p99=float(np.percentile(np.abs(a), 99)),
                     grad_p95=float(d[o[np.searchsorted(w[o].cumsum(), 0.95 * w.sum())]]))
            if names:
                x['cc'] = dict(zip(names, similarity(mov, ref, *(np.stack([s.maps[n] for n in names], 1) for s in (M, R)), lambda X, Y=Y: Y, self._masks()[::-1])))
            if R.labels is not None and M.labels is not None:
                x['dice'] = self._dice(sample_labels(R.locator, R.labels, Y), on='moving', used=self._used('moving', Y))
            out[k] = x
        return out

    def _dice(self, moved, on='reference', used=None):
        """Area-weighted Dice overlap on one surface (the reference by default), averaged over the regions with the same name in both."""
        R, M = (self.subjects[n] for n in (ROLES if on == 'reference' else ROLES[::-1]))
        w, other, out = vertex_areas(R.surface.V, R.surface.F) * (1 if used is None else used), {v[0]: k for k, v in M.legend.items()}, []
        for k, (name, _) in R.legend.items():
            if name and k > 0 and name.lower() not in ('unknown', 'medial_wall', '???') and name in other:
                a, b = R.labels == k, moved == other[name]
                if (total := w[a].sum() + w[b].sum()) > 0:
                    out.append(float(2 * w[a & b].sum() / total))
        return float(np.mean(out)) if out else None

    # arrays for the viewer

    def patches(self, role, stage='before', k=3):
        """Correlation of each map with that of the other surface over the k-ring of each vertex, and its mean weighted as the global correlation."""
        k, key = int(_within('k', k, 1, 10)), ('patches', role, stage, k)
        with self.lock:
            if stage != 'live' and key in self._cache:
                return self._cache[key]
            s, o, Y = self._subject(role, sphere=True), self.subjects[ROLES[role == 'reference']], self._moved(stage)[role]
            on, w = self._used(role, Y), vertex_areas(s.sphere, s.surface.F)
            maps = {n: features.patch_correlation(s.surface.F, s.maps[n], sample(o.locator, o.maps[n], Y), k, on) for n in s.maps if n in o.maps}
            means = {n: float((w * np.nan_to_num(v)).sum() / w[~np.isnan(v)].sum()) if not np.isnan(v).all() else None for n, v in maps.items()}
            if stage != 'live':
                self._cache[key] = maps, means
            return maps, means

    def array(self, what, role, stage='before', name=None, show='own', k=3):
        if show == 'patch':
            maps = self.patches(role, stage, k)[0]
            if name not in maps:
                raise ValueError(f'no map {name!r} on both surfaces')
            return maps[name].astype(np.float32)
        key = (what, role, stage, name, show)
        if stage == 'live':
            return np.ascontiguousarray(self._array(*key))
        with self.lock:
            if key not in self._cache:
                self._cache[key] = np.ascontiguousarray(self._array(*key))
            return self._cache[key]

    def _array(self, what, role, stage, name, show):
        s = self._subject(role, sphere=what not in ('faces', 'surface', 'mask') and not (what in ('values', 'labels') and show == 'own'))
        if what == 'faces':
            return s.surface.F.astype(np.int32)
        if what == 'mask':
            return (np.ones(s.surface.n, bool) if s.mask is None else s.mask).astype(np.uint8)
        if what == 'surface':
            return s.surface.V.astype(np.float32)
        if what == 'sphere':
            return s.sphere.astype(np.float32)
        if what == 'values' and show == 'own':
            return self._map(s, name).astype(np.float32)
        if what == 'labels' and show == 'own':
            return self._labels(s).astype(np.int32)
        if what == 'values' and show == 'distortion':
            return (math.log(2) * features.area_distortion(s.surface.V, s.surface.F, s.sphere)).astype(np.float32)
        Y, other = self._moved(stage)[role], self.subjects[ROLES[role == 'reference']]
        if what == 'moved':
            return Y.astype(np.float32)
        if what == 'used':
            on = self._used(role, Y)
            return (np.ones(s.surface.n, bool) if on is None else on).astype(np.uint8)
        if what == 'match':
            return sample(other.locator, other.surface.V, Y).astype(np.float32)
        if what == 'values' and show == 'other':
            return sample(other.locator, self._map(other, name), Y).astype(np.float32)
        if what == 'values' and show == 'area':
            return (math.log(2) * features.area_distortion(s.sphere, s.surface.F, Y)).astype(np.float32)
        if what == 'values' and show == 'gradient':   # per unit of a sphere of radius 100
            return features.area_change_gradient(100 * s.sphere, s.surface.F, Y)[0].astype(np.float32)
        if what == 'values' and show == 'surfaces':
            return features.area_change(s.surface.V, s.surface.F, sample(other.locator, other.surface.V, Y)).astype(np.float32)
        if what == 'labels' and show == 'other':
            return sample_labels(other.locator, self._labels(other), Y).astype(np.int32)
        raise ValueError(f'unknown array: {what} {show}')

    def _moved(self, stage):
        """Both spheres moved by a stage of the result, by a compared result, or by the current iteration (live)."""
        if stage in self.compared:
            return self.compared[stage]['moved']
        if stage == 'before':
            return {r: self._subject(r, sphere=True).sphere for r in ROLES}
        moved = (self.live or {}).get('moved') if stage == 'live' else (self.result or {}).get('moved', {}).get(stage)
        if moved is None:
            raise ValueError('no such registration stage')
        return moved

    @staticmethod
    def _map(s, name):
        if name not in s.maps:
            raise ValueError(f'{s.name} has no map {name!r}')
        return s.maps[name]

    @staticmethod
    def _labels(s):
        if s.labels is None:
            raise ValueError(f'{s.name} has no parcellation')
        return s.labels

    # downloads

    def script(self, chosen=None, k=3):
        with self.lock:
            return script(self.subjects, self.config, self.result, chosen, int(_within('k', k, 1, 10)))

    def _write(self, d, what, chosen=None, k=3):
        """Write in the folder d the sphere and maps of a surface, the outputs of the registration, or the script, in the chosen formats: {what: dict(mesh=, map=)}."""
        if what == 'script':
            (d / 'registration.py').write_text(self.script(chosen, k), encoding='utf-8')
        elif what in ROLES:
            s = self._subject(what, sphere=True)
            e = formats(s.ext, (chosen or {}).get(what))
            io.save(d / f'sphere{e["mesh"]}', Surface(s.radius * s.sphere, s.surface.F))
            for n, v in s.maps.items():
                io.save_data(d / f'{safe(n)}{e["map"]}', v)
            if s.mask is not None:
                io.save_data(d / f'mask{e["map"]}', s.mask.astype(float))
            if s.original:
                io.save(d / f'surface{e["mesh"]}', s.surface)
                (d / ORIGINAL).mkdir()
                io.save(d / ORIGINAL / f'sphere{e["mesh"]}', Surface(s.radius * s.original_sphere(), s.original.surface.F))
        elif what == 'result':
            if self.result is None or self.result['registration'] is None:
                raise ValueError('no registration to save')
            R, M, q = *(self.subjects[n] for n in ROLES), self.result
            ref, mov = (Surface(s.sphere, s.surface.F, dict(s.maps)) for s in (R, M))
            names, e = list(M.maps), formats(M.ext, (chosen or {}).get(what))
            save_result(d, q['registration'], ref, mov, names, [f'mov_{safe(n)}_on_ref{e["map"]}' for n in names], e['mesh'], 'both',
                        dict(reference=R.name, moving=M.name, features=q['features'], weights=q['weights'], patch_correlation=dict(k=k, **{x: self.patches('reference', x, k)[1] for x in q['stages']}), **q['info']),
                        matrices=[n for n in ('rotation', 'mobius') if n in q['stages']], radii=(R.radius, M.radius),
                        moved=[q['moved'][q['stages'][-1]][r] for r in ROLES])
            self._write_carried(d, e, k)
        else:
            raise ValueError(f'unknown download: {what}')

    def _write_carried(self, d, e, k):
        """Each surface on the other: its maps and regions, the other surface with its vertices, the patch correlations and the area changes; also with the vertices from before a remeshing."""
        end, (R, M) = self.result['stages'][-1], (self.subjects[n] for n in ROLES)
        T, moved = self.result['transforms'][end], self.result['moved'][end]
        for role, s, o, move in (('moving', M, R, T.inverse), ('reference', R, M, T)):
            a, b = SHORT[role], SHORT[ROLES[role == 'reference']]
            sides = [(d, s, s.sphere, moved[role])]
            if s.original:
                (d / ORIGINAL).mkdir(exist_ok=True)
                X = move(s.original_sphere())
                sides.append((d / ORIGINAL, s.original, s.original_sphere(), X))
                io.save(d / ORIGINAL / f'{a}_on_{b}{e["mesh"]}', Surface(o.radius * X, s.original.surface.F))
            for f, x, sphere, X in sides:
                S = x.surface
                match = sample(o.locator, o.surface.V, X)
                for n, v in o.maps.items():
                    io.save_data(f / f'{b}_{safe(n)}_on_{a}{e["map"]}', sample(o.locator, v, X))
                if o.labels is not None:
                    io.save_labels(f / f'{b}_regions_on_{a}{o.table[0]}', sample_labels(o.locator, o.labels, X), o.table)
                io.save(f / f'{b}_surf_on_{a}_vertices{e["mesh"]}', Surface(match, S.F))
                on = used(x.mask, o.mask, o.locator, X)
                for n in [n for n in x.maps if n in o.maps and n in s.maps and (x is s or carried(s.source['maps'][n]))]:
                    io.save_data(f / f'{a}_{safe(n)}_patch_corr_k{k}{e["map"]}', features.patch_correlation(S.F, x.maps[n], sample(o.locator, o.maps[n], X), k, on))
                io.save_data(f / f'{a}_logdetJ{e["map"]}', math.log(2) * features.area_distortion(sphere, S.F, X))
                io.save_data(f / f'{a}_grad_logdetJ{e["map"]}', features.area_change_gradient(100 * sphere, S.F, X)[0])
                io.save_data(f / f'{a}_surf_area_change{e["map"]}', features.area_change(S.V, S.F, match))

    def _write_all(self, d, whats, chosen, k):
        """The same, each in its own folder; the script beside them."""
        for w in whats:
            f = d if w == 'script' else d / FOLDERS.get(w, w)
            f.mkdir(exist_ok=True)
            self._write(f, w, chosen, k)

    def archive(self, what, chosen=None, k=3):
        """Zip file of one item, or of several (a list), each in its folder; k: size of the patches of the patch correlations."""
        k = int(_within('k', k, 1, 10))
        with self.lock, tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._write(d, what, chosen, k) if isinstance(what, str) else self._write_all(d, what, chosen, k)
            b = stdio.BytesIO()
            with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
                for f in sorted(f for f in d.rglob('*') if f.is_file()):
                    z.write(f, f.relative_to(d))
            return b.getvalue()

    def save(self, folder, what, chosen=None, replace=False, k=3):
        """Save items in a folder of this machine, made if needed: one directly in it (the script: in this file), several each in its own
        folder. Files already there are only replaced if replace is true."""
        out, k = Path(folder.strip()).expanduser(), int(_within('k', k, 1, 10))
        path = out
        if not what:
            raise ValueError('choose what to save')
        if not out.is_absolute():
            raise ValueError('give the full path of the folder')
        with self.lock, tempfile.TemporaryDirectory() as d:
            d = Path(d)
            if len(what) > 1:
                self._write_all(d, what, chosen, k)
            else:
                self._write(d, what[0], chosen, k)
            if what == ['script']:
                (d / 'registration.py').rename(d / path.name)
                out = path.parent
            files = [f.relative_to(d) for f in sorted(d.rglob('*')) if f.is_file()]
            there = [f for f in files if (out / f).exists()]
            if there and not replace:
                raise ValueError(f'{path} already exists' if what == ['script'] else f'{len(there)} of these files already exist in {out}')
            for f in files:
                (out / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(d / f, out / f)
        return dict(folder=str(path), files=len(files))


def _within(name, x, lo, hi):
    x = float(x)
    if not lo <= x <= hi:
        raise ValueError(f'{name}: expected a value between {lo:g} and {hi:g}')
    return x
