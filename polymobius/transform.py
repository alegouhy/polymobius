"""Velocity fields blended from local Möbius generators, their flow, and the resulting transformation of the sphere."""
import math
import zipfile

import numpy as np

from . import engines, pt
from .arrays import cast, copy, equal, full, library, through, to_numpy, zeros
from .mobius import apply, inverse, unit, xi
from .sampling import CubeGrid, kernel


class PolyField:
    """Stationary tangent velocity field v(x) = xi(sum_i K_i(x) L_i / (sum_i K_i(x) + bg), x).

    L holds one generator (ω, β) per anchor; K_i are Gaussian kernels of the geodesic distance (width sigma, compact taper
    at cutoff * sigma); bg pulls the field to zero where no anchor is near."""

    def __init__(self, anchors, sigma, bg=0.1, L=None, cutoff=3.0):
        self.anchors, self.sigma, self.bg, self.cutoff = anchors, sigma, bg, cutoff
        self.L = L if L is not None else zeros((anchors.shape[0], 6), anchors)
        self.support = cutoff * sigma
        self._grid = CubeGrid(max(2, math.ceil(6.0 / min(self.support, math.pi))), anchors)
        self._tab = self._grid.table(anchors, full(anchors.shape[0], min(self.support, math.pi), anchors))
        self._pos = anchors[self._tab.clip(min=0)]

    def generators(self, X, chunk=1 << 15):
        if X.shape[0] > chunk:
            return library(X).concatenate([self.generators(X[i:i + chunk], chunk) for i in range(0, len(X), chunk)])
        k = self._grid.cell(X)
        c = self._tab[k]
        d2 = ((X[:, None] - self._pos[k]) ** 2).sum(-1)
        K = kernel(d2, self.sigma, self.cutoff) * (c >= 0)
        return (K[..., None] * self.L[c.clip(min=0)]).sum(1) / (K.sum(1) + self.bg)[:, None]


def live(fields):
    return [f for f in fields if getattr(f.L, 'requires_grad', False) or f.L.any()]


def velocity(X, fields):
    """Sum of the fields of all levels at the points X."""
    fields = live(fields)
    g = sum(f.generators(X) for f in fields) if fields else zeros((*X.shape[:-1], 6), X)
    return xi(g[..., :3], g[..., 3:], X)


def flow(X, fields, t=1.0, steps=8, order=4, record=None):
    """Move the points X along the summed velocity field for a time t (midpoint, order 2, or Runge-Kutta 4, order 4)."""
    if not fields or t == 0:
        return X
    if all(hasattr(f, 'arrays') for f in fields):   # compiled fields
        return engines.get('jax').flow(X, fields, t, steps, order, record)
    def v(Y):
        if record is not None:
            record.append(Y)
        return velocity(Y, fields)
    h = t / steps
    for _ in range(steps):
        if order == 2:
            X = unit(X + h * v(unit(X + h / 2 * v(X))))
        else:
            k1 = v(X); k2 = v(unit(X + h / 2 * k1)); k3 = v(unit(X + h / 2 * k2)); k4 = v(unit(X + h * k3))
            X = unit(X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return X


def _same(a, b):
    return a is b or (a is not None and b is not None and equal(a, b))


class Memo:
    """Cache of full-mesh maps, shared by the fold guard and the final transformation (keyed on the exact field values)."""

    def __init__(self):
        self.items = []

    @staticmethod
    def key(X, pre, post, fields, t, steps, order):
        return X, pre, post, [(f, f.L) for f in live(fields)], (t, steps, order)

    def get(self, *key):
        k = self.key(*key)
        for a, v in self.items:
            if a[4] == k[4] and all(_same(x, y) for x, y in zip(a[:3], k[:3])) and len(a[3]) == len(k[3]) and \
                    all(f is g and equal(L, M) for (f, L), (g, M) in zip(a[3], k[3])):
                return v

    def put(self, value, *key):
        k = self.key(*key)
        k = (*k[:3], [(f, copy(L)) for f, L in k[3]], k[4])
        self.items = [(a, v) for a, v in self.items if not (a[0] is k[0] and a[4] == k[4])] + [(k, value)]


class Transform:
    """phi = G ∘ exp(v) ∘ pre, with v the sum of the level fields. Forward mode: pre = identity; symmetric mode:
    G = pre = H, the half of the global Möbius transformation, so that phi = H ∘ exp(v) ∘ H.

    Points may be NumPy arrays or PyTorch tensors, whatever the engine; the result is of the same kind."""

    def __init__(self, G=None, fields=(), steps=8, order=4, pre=None, memo=None):
        self.fields, self.steps, self.order = list(fields), steps, order
        self.G, self.pre, self.memo = G, pre, memo

    def _map(self, X, pre, post, t):
        hit = None if self.memo is None else self.memo.get(X, pre, post, self.fields, t, self.steps, self.order)
        if hit is not None:
            return copy(hit[0])
        X = X if pre is None else apply(pre, X)
        X = flow(X, self.fields, t, self.steps, self.order)
        return X if post is None else apply(post, X)

    def _own(self):
        return self.G if self.G is not None else self.fields[0].L if self.fields else self.pre

    def __call__(self, X):
        """Map points of the reference sphere to the moving sphere."""
        return through(lambda X: self._map(X, self.pre, self.G, 1.0), X, self._own())

    def inverse(self, Y):
        """Map points of the moving sphere to the reference sphere."""
        back = lambda E: None if E is None else inverse(E)
        return through(lambda Y: self._map(Y, back(self.G), back(self.pre), -1.0), Y, self._own())

    def to(self, device=None, dtype=None):
        """The same in another precision ('float32' or 'float64') or, for PyTorch, on another device."""
        c = lambda x: cast(x, device, dtype)
        return Transform(c(self.G), [type(f)(c(f.anchors), f.sigma, f.bg, c(f.L), f.cutoff) for f in self.fields], self.steps, self.order, c(self.pre))

    def save(self, path):
        d = {k: x for k, x in dict(G=self.G, pre=self.pre).items() if x is not None}
        for i, f in enumerate(self.fields):
            d.update({f'anchors_{i}': f.anchors, f'L_{i}': f.L, f'kernel_{i}': [f.sigma, f.bg, f.cutoff]})
        write(path, 'transform', steps=self.steps, order=self.order, fields=len(self.fields), **d)

    @classmethod
    def load(cls, path, engine=None):
        return cls._read(read(path), engine)

    @classmethod
    def _read(cls, d, engine=None):
        if d['type'] != 'transform':
            raise ValueError('not a transform: read it with load_transform')
        e = engines.get(engine) if engine or engines.available() else None
        a, Field = (np.asarray, PolyField) if e is None else (e.array, e.Field)
        fields = [Field(a(d[f'anchors_{i}']), *d[f'kernel_{i}'].tolist()[:2], a(d[f'L_{i}']), float(d[f'kernel_{i}'][2])) for i in range(int(d['fields']))]
        G, pre = (a(d[k]) if k in d else None for k in ('G', 'pre'))
        return cls(G, fields, int(d['steps']), int(d['order']), pre)


def write(path, type, **arrays):
    with open(path, 'wb') as f:   # np.savez would add an extension to a name
        np.savez(f, type=type, **{k: to_numpy(x) for k, x in arrays.items()})


def read(path):
    """The arrays of a file written by write(), or by version 1.0 (.pt)."""
    if not zipfile.is_zipfile(path):
        open(path, 'rb').close()
        raise ValueError(f'{path}: this is not a transformation of polymobius')
    with zipfile.ZipFile(path) as z:
        old = 'type.npy' not in z.namelist()
    if not old:
        with np.load(path) as d:
            return {k: d[k] for k in d.files} | dict(type=str(d['type']))
    d = pt.load(path)
    if d.get('type'):
        return d
    out = dict(type='transform', steps=d['steps'], order=d['order'], fields=len(d['fields']), **{k: d[k] for k in ('G', 'pre') if d.get(k) is not None})
    for i, f in enumerate(d['fields']):
        out.update({f'anchors_{i}': f['nodes'], f'L_{i}': f['L'], f'kernel_{i}': np.array([f['sigma'], f.get('bg', 0.1), f.get('cutoff', 3.0)])})
    return out
