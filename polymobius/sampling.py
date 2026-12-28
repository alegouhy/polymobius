"""Point location on spherical triangle meshes, neighbour search, kernels and interpolation."""
import math

import numpy as np

from .arrays import arange, argsort, copy, cross, index_add, integers, is_torch, library, like, median, pieces, repeat, take, where1, zeros
from .mesh import vertex_areas

OFFSETS = [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]


def _unit(X):
    return X / library(X).linalg.norm(X, axis=-1, keepdims=True)


def edge_normals(V, F):
    a, b, c = (V[F[..., i]] for i in range(3))
    return library(V).stack([cross(b, c), cross(c, a), cross(a, b)], -2)


def _raw(C, y):
    return (C @ y[..., None])[..., 0]


def _score(raw):
    xp, s = library(raw), raw.sum(-1)
    return xp.where(s > 0, xp.amin(raw, -1) / xp.where(s > 0, s, 1.0), -math.inf)


def _arccos(x):
    return library(x).arccos(x.clip(-1, 1))


def _caps(V, F):
    T = V[F]
    g = _unit(T.sum(1))
    return g, library(V).amax(_arccos((T * g[:, None]).sum(-1)), 1)


class CubeGrid:
    def __init__(self, n, a=None):
        self.n, a = n, np.zeros(1) if a is None else a
        xp, one = library(a), library(a).ones_like(a.reshape(-1)[:1])
        g = (arange(n, a) * one + 0.5) / n * 2 - 1
        e = (arange(n + 1, a) * one / n * 2 - 1)
        c, k = [], []
        for f in range(6):
            c.append(self._point(f, *xp.meshgrid(g, g, indexing='ij')))
            k.append(self._point(f, *xp.meshgrid(e, e, indexing='ij')))
        self.centers = xp.stack(c).reshape(-1, 3)
        K = xp.stack(k)
        corners = xp.stack([K[:, :-1, :-1], K[:, 1:, :-1], K[:, :-1, 1:], K[:, 1:, 1:]], -2).reshape(-1, 4, 3)
        self.radius = xp.amax(_arccos((corners * self.centers[:, None]).sum(-1)), 1)

    @staticmethod
    def _point(f, u, v):
        xp, ax = library(u), f // 2
        out = [None] * 3
        out[ax], out[(ax + 1) % 3], out[(ax + 2) % 3] = xp.ones_like(u) * (1.0 - 2.0 * (f % 2)), xp.tan(u * math.pi / 4), xp.tan(v * math.pi / 4)
        return _unit(xp.stack(out, -1))

    def cell(self, y):
        xp, a = library(y), abs(y)
        ax = a.argmax(-1)[..., None]
        m = take(y, ax)
        u, v = (xp.arctan(take(y, (ax + i) % 3) / abs(m)) * (4 / math.pi) for i in (1, 2))
        f = 2 * ax + integers(m < 0)
        iu, iv = (integers((t + 1) / 2 * self.n).clip(0, self.n - 1) for t in (u, v))
        return ((f * self.n + iu) * self.n + iv)[..., 0]

    def table(self, g, r):
        """Numbers of the caps (centres g, radii r) that meet each cell, padded with -1."""
        xp, qs, js, lo, hi = library(g), [], [], -1.0, max(float(median(r)) * 2, 1e-9)
        while lo < float(r.max()):
            sel = where1((r > lo) & (r <= hi))
            if len(sel):
                q, j, _ = Neighbors(g[sel], hi + float(self.radius.max())).pairs(self.centers)
                j = sel[j]
                keep = _arccos((g[j] * self.centers[q]).sum(-1)) <= r[j] + self.radius[q] + 1e-9
                qs.append(q[keep]); js.append(j[keep])
            lo, hi = hi, hi * 2
        q, j = xp.concatenate(qs), xp.concatenate(js)
        o = argsort(q, stable=True)
        q, j = q[o], j[o]
        cnt = xp.bincount(q, minlength=self.centers.shape[0])
        ptr = xp.cumsum(cnt, 0) - cnt
        T = zeros((self.centers.shape[0], max(1, int(cnt.max()))), j) - 1
        T[q, arange(len(q), g) - ptr[q]] = j
        return T


def face_ring(F, n):
    xp = library(F)
    o = argsort(F.reshape(-1), stable=True)
    v, deg = F.reshape(-1)[o], xp.bincount(F.reshape(-1), minlength=n)
    T = zeros((n, int(deg.max())), F) - 1
    T[v, arange(len(v), F) - (xp.cumsum(deg, 0) - deg)[v]] = o // 3
    return T[F].reshape(len(F), -1)


class Locator:
    def __init__(self, V, F, cells=2.0, chunk=1 << 16, tiled=False, eps=1e-9):
        self.V, self.F, self.chunk, self.tiled, self.eps = _unit(V), F, chunk, tiled, eps
        self.C = edge_normals(self.V, F)
        self.grid = CubeGrid(max(2, round(math.sqrt(F.shape[0] / (6 * cells)))), V)
        self.table = self.grid.table(*_caps(self.V, F))
        self.ring = face_ring(F, self.V.shape[0]) if tiled else None

    def bary(self, f, y):
        raw = _raw(self.C[f], y)
        return raw / raw.sum(-1, keepdims=True)

    def _faces(self, y):
        c = self.table[self.grid.cell(y)]
        s = library(y).where(c < 0, -math.inf, _score(_raw(self.C[c.clip(min=0)], y[:, None])))
        return take(c, s.argmax(1)[:, None], 1)[:, 0]

    def _search(self, y):
        return library(y).concatenate([self._faces(y[i:i + self.chunk]) for i in range(0, max(1, len(y)), self.chunk)]) if len(y) else zeros(0, self.F)

    def _hinted(self, y, f):
        f = copy(f)
        out = where1(_score(_raw(self.C[f], y)) <= self.eps)
        if len(out):
            nb = self.ring[f[out]]
            s = library(y).where(nb < 0, -math.inf, _score(_raw(self.C[nb.clip(min=0)], y[out, None])))
            i = s.argmax(1)[:, None]
            ok = take(s, i, 1)[:, 0] > self.eps
            f[out[ok]] = take(nb, i, 1)[ok, 0]
            out = out[~ok]
            f[out] = self._search(y[out])
        return f

    def faces(self, y, prev=None, hint=None):
        """Triangles that contain the points y, given if possible triangles that do (prev) or that are close (hint)."""
        sh, y = y.shape[:-1], y.reshape(-1, 3)
        if prev is not None:
            f = copy(prev.reshape(-1))
            out = where1(_score(_raw(self.C[f], y)) < 0)
            if len(out):
                f[out] = self._hinted(y[out], f[out]) if self.tiled else self._search(y[out])
            return f.reshape(sh)
        if hint is not None and self.tiled:
            return self._hinted(y, hint.reshape(-1)).reshape(sh)
        return self._search(y).reshape(sh)

    def locate(self, y):
        f = self.faces(y)
        return f, self.bary(f, y)


class Neighbors:
    def __init__(self, P, radius):
        xp, self.P = library(P), P
        self.rc = 2 * math.sin(min(radius, math.pi) / 2)
        self.cs = max(self.rc, 2 / 128)
        self.nc = int(math.ceil(2 / self.cs)) + 1
        key = self._key(self._cell(P))
        self.items = argsort(key)
        self.ptr = xp.concatenate([zeros(1, key), xp.cumsum(xp.bincount(key, minlength=self.nc ** 3), 0)])
        self.mean = 27 * P.shape[0] / max(1, int((self.ptr[1:] > self.ptr[:-1]).sum()))

    def _cell(self, X):
        return integers(library(X).floor((X + 1) / self.cs)).clip(0, self.nc - 1)

    def _key(self, c):
        return (c[..., 0] * self.nc + c[..., 1]) * self.nc + c[..., 2]

    def near(self, X, split=4):
        xp, cs = library(X), max(self.rc / split, 2 / 192)
        nc, k = int(math.ceil(2 / cs)) + 1, int(math.ceil(self.rc / cs))
        r = np.arange(-k, k + 1)
        off = np.stack(np.meshgrid(r, r, r, indexing='ij'), -1).reshape(-1, 3)
        off = like(off[np.linalg.norm((abs(off) - 1).clip(min=0) * cs, axis=1) <= self.rc], X)
        cell = lambda Y: integers(xp.floor((Y + 1) / cs)).clip(0, nc - 1)
        key = lambda c: (c[..., 0] * nc + c[..., 1]) * nc + c[..., 2]
        occ = zeros(nc ** 3, X, bool)
        occ[key((cell(self.P)[:, None] + off).clip(0, nc - 1)).reshape(-1)] = True
        return occ[key(cell(X))]

    def pairs(self, X):
        """Pairs of a point X[q] and a point P[j] closer than the radius, and their squared chords."""
        xp, m, size = library(X), len(OFFSETS), max(64, int((1 << 18) / self.mean))
        if xp is np and len(X) > size:   # in pieces that stay in the cache
            q, j, d2 = zip(*pieces(self.pairs, X, size))
            return np.concatenate([a + i * size for i, a in enumerate(q)]), np.concatenate(j), np.concatenate(d2)
        cc = self._cell(X)[:, None] + like(OFFSETS, X)
        ok = ((cc >= 0) & (cc < self.nc)).all(-1)
        k = self._key(cc.clip(0, self.nc - 1))
        s, n = self.ptr[k].reshape(-1), ((self.ptr[k + 1] - self.ptr[k]) * ok).reshape(-1)
        q = repeat(repeat(arange(X.shape[0], X), m), n)
        j = self.items[repeat(s - (xp.cumsum(n, 0) - n), n) + arange(int(n.sum()), X)]
        d2 = ((X[q] - self.P[j]) ** 2).sum(-1)
        keep = d2 <= self.rc ** 2
        return q[keep], j[keep], d2[keep]


def kernel(d2, sigma, cutoff=3.0):
    xp = library(d2)
    d = 2 * xp.arcsin((xp.sqrt(d2.clip(min=0)) / 2).clip(max=1))
    t = ((d / sigma - (cutoff - 1)).clip(0, 1))
    return xp.exp(-d ** 2 / (2 * sigma ** 2)) * (1 - t ** 3 * (10 - 15 * t + 6 * t ** 2))


def interp(values, F, f, lam):
    v = values[F[f]]
    return (lam * v).sum(-1) if values.ndim == 1 else (lam[..., None] * v).sum(-2)


def sample(locator, values, y):
    f, lam = locator.locate(y)
    return interp(values, locator.F, f, lam)


def sample_labels(locator, labels, y):
    """Labels at the points y: in each triangle, the label with the largest total barycentric weight."""
    return nearest(labels, locator.F, *locator.locate(y))


def nearest(labels, F, f, lam):
    v = labels[F[f]]
    score = (lam[:, None] * (v[:, :, None] == v[:, None])).sum(-1)
    return take(v, score.argmax(1)[:, None], 1)[:, 0]


def transfer(transform, values, reference, moving, inverse=False, labels=False):
    """Resample a map of the moving sphere on the vertices of the reference sphere (M ∘ φ), or, with inverse=True, a map of
    the reference sphere on the vertices of the moving sphere (R ∘ φ⁻¹). labels=True for integer labels, which are not
    interpolated."""
    src, dst = (reference, moving) if inverse else (moving, reference)
    if values.shape[0] != src.n:
        raise ValueError(f'the map has {values.shape[0]} values but the {"reference" if inverse else "moving"} sphere has {src.n} vertices')
    y = (transform.inverse if inverse else transform)(_unit(dst.V))
    return (sample_labels if labels else sample)(Locator(src.V, src.F), values, y)


def gaussian(V, F, values, X, sigma, cutoff=3.0, budget=1 << 24):
    """Area-weighted Gaussian smoothing of per-vertex values of the mesh (V, F), evaluated at the points X."""
    xp, V = library(V), _unit(V)
    A, nb = vertex_areas(V, F), Neighbors(V, cutoff * sigma)
    vals = values[:, None] if values.ndim == 1 else values
    def part(Xc):
        q, j, d2 = nb.pairs(Xc)
        w = A[j] * kernel(d2, sigma, cutoff)
        with np.errstate(invalid='ignore', divide='ignore'):
            return index_add(len(Xc), q, w[:, None] * vals[j]) / index_add(len(Xc), q, w)[:, None]
    r = xp.concatenate(pieces(part, X, max(64, int((budget if is_torch(X) else 1 << 18) / nb.mean))))
    bad = ~xp.isfinite(r).all(1)
    if bad.any():
        r[bad] = sample(Locator(V, F), vals, X[bad])
    return r[:, 0] if values.ndim == 1 else r
