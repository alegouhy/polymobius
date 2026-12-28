"""The heavy steps of the registration compiled with JAX, with the same functions as torch_engine.py; the arrays between them are NumPy's.

A similarity is a function metric(a, b, mask, weights) -> residuals, score, as in metrics.py; it is differentiated automatically, unless it
has an entry in NORMAL, which returns the loss, its gradient and the Gauss-Newton matrix.
"""
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from importlib.metadata import distributions

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from scipy.spatial import cKDTree

from . import engines
from .arrays import THREADS, solve, to_numpy
from .fusion import neighbourhoods
from .mesh import adjacency, count, rings, spacing
from .metrics import METRICS, _center
from .mobius import frames
from .sampling import CubeGrid, _caps, kernel
from .search import AMAX, BOX_FACTOR, DOF, LM_ITERS, Match, candidates, contrast
from .transform import PolyField

jax.config.update('jax_enable_x64', True)
if sys.platform == 'darwin' and not jax.config.jax_platforms:   # Apple GPUs: with the plugin jax-mps; jax-metal does not work with recent versions
    jax.config.update('jax_platforms', 'cpu,mps' if any(distributions(name='jax-mps')) else 'cpu')
_x64 = jax.enable_x64 if hasattr(jax, 'enable_x64') else jax.experimental.enable_x64
EPS, DEVICE, BATCH = 1e-12, [None], 64   # BATCH: slices computed together on a GPU


def gpu():
    """The kind of GPU that JAX can use: 'cuda', 'rocm', 'mps' (Apple) or None."""
    for p in ('cuda', 'rocm', 'mps'):
        try:
            if jax.devices(p):
                return p
        except RuntimeError:
            pass


def precisions(device='cpu'):
    return ('float32',) if device != 'cpu' and gpu() == 'mps' else ('float64', 'float32')


def array(x, device=None, dtype='float64'):
    """x as an array of the engine; device, 'cpu' or 'gpu': where the next computations run."""
    if device:
        DEVICE[0] = jax.devices(engines.device(sys.modules[__name__], str(device)))[0]
    x = to_numpy(x)
    return x.astype(dtype) if x.dtype.kind == 'f' else x


def _device(dtype):
    cpu = jax.devices('cpu')[0]
    d = DEVICE[0] or cpu
    return cpu if dtype == np.float64 and d.platform == 'mps' else d


@contextmanager
def on(dtype):
    """Computations on the chosen device, in the given precision."""
    with _x64(dtype == np.float64), jax.default_device(_device(dtype)):
        yield


def put(dtype, *arrays):
    """The arrays on the chosen device, once for several computations."""
    with on(dtype):
        return tuple(jnp.asarray(x, dtype if np.asarray(x).dtype.kind == 'f' else None) for x in arrays)


def threads(n=None):
    """Number of CPU threads, set first if n is given."""
    if n:
        THREADS[0] = n
    return THREADS[0]


def chunked(f, size, *arrays):
    """f on slices of the arrays, in several threads on a CPU; the last slice is padded so that all have the same shape."""
    n, dtype = len(arrays[0]), next(x.dtype for x in arrays if x.dtype.kind == 'f')
    parallel = _device(dtype).platform == 'cpu'
    if not parallel:
        size = min(BATCH, 2 ** math.ceil(math.log2(max(1, n / size)))) * size
    def part(s):
        a = [x[s:s + size] for x in arrays]
        k = len(a[0])
        if k < size:
            a = [np.concatenate([x, np.repeat(x[:1], size - k, 0)]) for x in a]
        with on(dtype):
            return jax.tree.map(lambda y: np.array(y)[:k], f(*a))
    if n <= size:
        return part(0)
    if parallel:
        with ThreadPoolExecutor(threads()) as ex:
            out = list(ex.map(part, range(0, n, size)))
    else:
        out = [part(s) for s in range(0, n, size)]
    return jax.tree.map(lambda *y: np.concatenate(y), *out)


# derivatives of the similarities

def _prep(a, mask, w):
    return mask[..., None].astype(a.dtype), w / w.sum()


def _norm(x, m):
    x, n = _center(x, m)
    n = jnp.maximum(n, EPS)
    return x / n, n


def _cc_normal(a, b, db, mask, weights, signed=False):   # db: derivatives of b, on the last axis
    m, w = _prep(a, mask, weights)
    a, (b, n) = _norm(a, m)[0], _norm(b, m)
    if signed:
        a = a * jnp.where((a * b).sum(-2, keepdims=True) < 0, -1.0, 1.0)
    m = m[..., None]
    db = (db - (m * db).sum(-3, keepdims=True) / jnp.maximum(m.sum(-3, keepdims=True), 1)) * m
    p, q, n = jnp.einsum('...pc,...pcd->...cd', b, db), jnp.einsum('...pc,...pcd->...cd', a, db), n[..., 0, :]
    H = jnp.einsum('c,...c,...pcd,...pce->...de', w, n ** -2, db, db) - jnp.einsum('c,...c,...cd,...ce->...de', w, n ** -2, p, p)
    g = -jnp.einsum('c,...c,...cd->...d', w, 1 / n, q - p * (a * b).sum(-2)[..., None])
    return (((a - b) ** 2).sum(-2) * w).sum(-1), g, H


def _mse_normal(a, b, db, mask, weights):
    m, w = _prep(a, mask, weights)
    r = (a - b) * m
    return ((r * r).sum(-2) * w).sum(-1), -jnp.einsum('c,...pc,...pcd->...d', w, r, db), jnp.einsum('c,...pc,...pcd,...pce->...de', w, m * jnp.ones_like(b), db, db)


NORMAL = {METRICS['cc']: _cc_normal, METRICS['cc2']: partial(_cc_normal, signed=True), METRICS['mse']: _mse_normal}


def normal(metric, a, b, db, mask, weights):
    if metric in NORMAL:
        return NORMAL[metric](a, b, db, mask, weights)
    f = lambda x: metric(a, x, mask, weights)[0]
    r, push = jax.linearize(f, b)
    J = jax.vmap(push, -1, -1)(db)
    return (r * r).sum(-1), jnp.einsum('...r,...rd->...d', r, J), jnp.einsum('...rd,...re->...de', J, J)


# geometry

def _tiny(x):
    return 1e-300 if x.dtype == jnp.float64 else float(jnp.finfo(x.dtype).tiny)


def rotation(w):
    """Rotation matrices of the vectors w, and the coefficients of their left Jacobians."""
    t2 = (w * w).sum(-1)[..., None, None]
    s, u = t2 < 1e-8, jnp.where(t2 < 1e-8, 1.0, t2)
    t = jnp.sqrt(u)
    A, B = jnp.where(s, 1 - t2 / 6, jnp.sin(t) / t), jnp.where(s, 0.5 - t2 / 24, (1 - jnp.cos(t)) / u)
    x, y, z, o = w[..., 0], w[..., 1], w[..., 2], jnp.zeros_like(w[..., 0])
    K = jnp.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape, 3)
    K2 = w[..., None] * w[..., None, :] - t2 * jnp.eye(3)
    return jnp.eye(3) + A * K + B * K2, jnp.eye(3) + B * K + jnp.where(s, 1 / 6, (1 - A) / u) * K2


def cell(y, n):
    """Cell of the points y in a grid of 6 n² cells on the faces of a cube."""
    a = jnp.abs(y)
    ax = jnp.where((a[..., 0] >= a[..., 1]) & (a[..., 0] >= a[..., 2]), 0, jnp.where(a[..., 1] >= a[..., 2], 1, 2))
    x, u, v = (jnp.choose(ax, [y[..., (i + k) % 3] for i in range(3)], mode='clip') for k in range(3))
    s = 1 / jnp.abs(x)
    i, j = (jnp.clip(((t * s + 1) / 2 * n).astype(jnp.int32), 0, n - 1) for t in (u, v))
    return ((2 * ax + (x < 0)) * n + i) * n + j


class Grid(CubeGrid):   # the cells of cell(): planes instead of angles, no arc tangent
    @staticmethod
    def _point(f, u, v):
        ax, out = f // 2, np.empty((*u.shape, 3))
        out[..., ax], out[..., (ax + 1) % 3], out[..., (ax + 2) % 3] = 1.0 - 2.0 * (f % 2), u, v
        return out / np.linalg.norm(out, axis=-1, keepdims=True)


class Mesh:
    """Point location on an icosphere: a triangle close to the point, then a walk from triangle to triangle."""

    def __init__(self, V, F):
        T, m = V[F].astype(float), len(F)
        C = np.stack([np.cross(T[:, (i + 1) % 3], T[:, (i + 2) % 3]) for i in range(3)], 1)
        a, b = F[:, [1, 2, 0]].reshape(-1), F[:, [2, 0, 1]].reshape(-1)   # edge opposite to each corner
        o = np.lexsort((np.maximum(a, b), np.minimum(a, b)))
        nx = np.empty(3 * m, np.int32)
        nx[o[::2]], nx[o[1::2]] = o[1::2] // 3, o[::2] // 3
        n = max(2, round(math.sqrt(m / 12)))
        g = T.sum(1)
        start = cKDTree(g / np.linalg.norm(g, axis=1, keepdims=True)).query(Grid(n).centers)[1]
        self.F, self.data = F, put(V.dtype, C, nx.reshape(m, 3), start.astype(np.int32), np.int32(n))

    def values(self, D):
        return put(D.dtype, D[self.F])[0]


def raw(C, f, y):
    c = C[f]
    return c, (c * y[..., None, :]).sum(-1)


def walk(mesh, y, f=None):
    C, nx, start, n = mesh
    f = start[cell(y, n)] if f is None else f
    def step(s):
        f, _, k = s
        r = raw(C, f, y)[1]
        i, out = r.argmin(-1), r.min(-1) < (-1e-15 if y.dtype == jnp.float64 else -2e-6 / len(C) ** 0.5)
        return jnp.where(out, nx[f, i], f), out.any(), k + 1
    return lax.while_loop(lambda s: s[1] & (s[2] < 1000), step, (f, jnp.array(True), 0))[0]


def interp(mesh, D, f, y):
    r = raw(mesh[0], f, y)[1]
    return (r[..., None] * D[f]).sum(-2) / r.sum(-1)[..., None]


_walk = jax.jit(walk)


@jax.jit
def _sample(mesh, D, y):
    return interp(mesh, D, walk(mesh, y), y)


@jax.jit
def _sample_any(C, F, table, n, D, y):   # any mesh: the best of the triangles that meet the cell of the point
    c = table[cell(y, n)]
    r = raw(C, jnp.maximum(c, 0), y[:, None])[1]
    s = r.sum(-1)
    k = jnp.where((c >= 0) & (s > 0), r.min(-1) / jnp.where(s > 0, s, 1.0), -jnp.inf).argmax(1)[:, None]
    f, r = jnp.take_along_axis(c, k, 1)[:, 0], jnp.take_along_axis(r, k[..., None], 1)[:, 0]
    return (r[..., None] * D[F[f]]).sum(1) / r.sum(-1, keepdims=True)


_meshes = []


def sample(V, F, D, y):
    """The maps D of the mesh (V, F) at the points y."""
    hit = next((d for v, d in _meshes if v is V), None)
    if hit is None:
        v = V / np.linalg.norm(V, axis=1, keepdims=True)
        T = v[F].astype(float)
        C = np.stack([np.cross(T[:, (i + 1) % 3], T[:, (i + 2) % 3]) for i in range(3)], 1)
        g = Grid(max(2, round(math.sqrt(len(T) / 12))))
        hit = put(V.dtype, C, F, g.table(*_caps(v, F)), np.int32(g.n))
        _meshes[:] = [*_meshes[-1:], (V, hit)]   # the last two
    return chunked(partial(_sample_any, *hit, *put(D.dtype, D)), 1 << 11, y)


# blocks

@jax.jit
def _points(theta, ax, P):
    R, J = rotation((theta[..., None] * ax).sum(-2))
    return (R[..., None, :, :] * P[..., None, :]).sum(-1), J


@partial(jax.jit, static_argnums=0)
def _locate_candidates(_, mesh, cand, P, ax):
    return walk(mesh, _points(cand[None], ax[:, None], P[:, None])[0])


@partial(jax.jit, static_argnums=0)
def _discrete(metric, mesh, D, w, cand, P, ax, mask, a, f):
    y = _points(cand[None], ax[:, None], P[:, None])[0]
    r = metric(a[:, None], interp(mesh, D, f, y), mask[:, None], w)[0]
    k = (r * r).sum(-1).argmin(1)
    return cand[k], jnp.take_along_axis(f, k[:, None, None], 1)[:, 0]


@partial(jax.jit, static_argnums=(0, 1))
def _lm(metric, iters, mesh, D, w, hi, P, ax, mask, a, theta, f):
    C = mesh[0]
    def system(theta, f):
        y, J = _points(theta, ax, P)
        c, r = raw(C, f, y)
        v, s = D[f], 1 / r.sum(-1)[..., None]
        b = (r[..., None] * v).sum(-2) * s
        G = ((c[..., None, :] * v[..., None]).sum(-3) - b[..., None] * c.sum(-2)[..., None, :]) * s[..., None]
        u = (J[:, None] * ax[..., None, :]).sum(-1)   # the point y moves by u × y
        return normal(metric, a, b, jnp.einsum('bpcx,bdx->bpcd', jnp.cross(y[..., None, :], G), u), mask, w)
    def step(s, _):
        theta, f, loss, g, H, mu = s
        d = jnp.einsum('...ii->...i', H)
        d = jnp.maximum(d, 1e-9 * jnp.maximum(d.max(-1, keepdims=True), 1e-30))
        new = jnp.clip(theta - solve(H + (mu[:, None] * d + 1e-12)[..., None] * jnp.eye(DOF), g), -hi, hi)
        fn = walk(mesh, _points(new, ax, P)[0], f)
        ln, gn, Hn = system(new, fn)
        ok = ln < loss
        pick = lambda x, y: jnp.where(ok.reshape(-1, *(1,) * (x.ndim - 1)), x, y)
        return (pick(new, theta), pick(fn, f), pick(ln, loss), pick(gn, g), pick(Hn, H), jnp.where(ok, mu / 3, mu * 4)), None
    theta = jnp.clip(theta, -hi, hi)
    y = _points(theta, ax, P)[0]
    f = walk(mesh, y, f)
    (theta, f, loss, *_), _ = lax.scan(step, (theta, f, *system(theta, f), jnp.full(len(theta), 1e-3)), None, iters)
    return theta, loss, metric(a, interp(mesh, D, f, _points(theta, ax, P)[0]), mask, w)[1]


@partial(jax.jit, static_argnums=0)
def _score(metric, a, b, mask, w):
    return metric(a, b, mask, w)[1]


class Blocks:
    def __init__(self, W, k, q=3, metric='cc'):
        self.V, self.F, self.k, self.q, self.dof, self.h = W.V / np.linalg.norm(W.V, axis=1, keepdims=True), W.F, k, q, DOF, spacing(k)
        c = np.arange(count(k))
        idx, self.mask = rings(adjacency(W.F, W.V.shape[0]), c, q)
        self.idx, self.full, self.used = np.where(self.mask, idx, c[:, None]), self.mask, None
        self.n, self.centres, self.P = len(c), self.V[c], self.V[self.idx]
        fr = frames(self.centres)
        self.ax = np.stack([fr[:, 1], -fr[:, 0], fr[:, 2]], 1)
        self.metric, self.mesh, self._cand = METRICS[metric] if isinstance(metric, str) else metric, Mesh(self.V, W.F), None

    def restrict(self, valid):
        """Leave out the vertices that are not valid, and the blocks centred there or with less than half of their vertices."""
        self.mask = self.full & valid[self.idx]
        self.inside = valid[:self.n]
        self.used = self.inside & (2 * self.mask.sum(1) >= self.full.sum(1))

    def _w(self, D, weights):
        return put(self.V.dtype, np.asarray(weights if weights is not None else [1.0] * D.shape[1], dtype=float))[0]

    def reference(self, D):
        return D[self.idx]

    def sample(self, D, y, key=None):
        v = self.mesh.values(D)
        return chunked(lambda y: _sample(self.mesh.data, v, y), 1 << 13, y)

    def score(self, a, D, weights=None):
        """Similarity of the blocks where they are."""
        return chunked(lambda a, b, m: _score(self.metric, a, b, m, self._w(D, weights)), 1 << 10, a, D[self.idx], self.mask)

    def points(self, theta):
        return chunked(lambda t, ax, P: _points(t, ax, P)[0], 1 << 10, theta, self.ax, self.P)

    def generators(self, theta):
        w = (theta[..., None] * self.ax).sum(1)
        return np.concatenate([w, np.zeros_like(w)], 1)

    def match(self, Rw, Mw, r, spins=(0,), keep=None, iters=LM_ITERS, amax=AMAX, box_factor=BOX_FACTOR, alpha=0.3, discrete=0.5, weights=None):
        a, D, w = self.reference(Rw), self.mesh.values(Mw), self._w(Mw, weights)
        keep = contrast(a, self.mask, alpha, self.used) if keep is None else keep
        P, ax, mask = self.P, self.ax, self.mask
        if r > discrete * self.h:
            cand = candidates(r, spins).astype(P.dtype)
            if self._cand is None or not np.array_equal(self._cand[0], cand):
                self._cand = cand, chunked(partial(_locate_candidates, 0, self.mesh.data, *put(cand.dtype, cand)), 16, P, ax)
            theta, f = chunked(partial(_discrete, self.metric, self.mesh.data, D, w, *put(cand.dtype, cand)), 16, P, ax, mask, a, self._cand[1])
        else:
            theta = np.zeros((self.n, DOF), P.dtype)
            f = chunked(partial(_walk, self.mesh.data), 1 << 10, P)
        hi = np.array([1.5 * r, 1.5 * r, amax], P.dtype)
        theta, loss, conf = chunked(partial(_lm, self.metric, iters, self.mesh.data, D, w, *put(hi.dtype, hi)), 256, P, ax, mask, a, theta, f)
        boxed = (np.abs(theta) >= hi * (1 - 1e-6)).any(-1)
        return Match(theta, conf, boxed, conf * np.where(boxed, box_factor, 1.0).astype(conf.dtype) * keep, loss)


# variant B: one Möbius transformation (rotation, and dilation along the centre) per neighbourhood

def _expm(p, n):
    b, o = p[..., 3:4] * n / 8, jnp.zeros_like(p[..., 0])
    x, y, z = (p[..., i] / 8 for i in range(3))
    A = jnp.stack([o, -z, y, b[..., 0], z, o, -x, b[..., 1], -y, x, o, b[..., 2], b[..., 0], b[..., 1], b[..., 2], o], -1).reshape(*p.shape[:-1], 4, 4)
    E = T = jnp.broadcast_to(jnp.eye(4), A.shape)
    for k in range(1, 12):
        T = T @ A / k
        E = E + T
    for _ in range(3):
        E = E @ E
    return E


@partial(jax.jit, static_argnums=(0, 1))
def _fit(iters, passes, sigma_o, X, Q, l, valid, n):
    dot = lambda a, b: (a * b).sum(-1)
    def solution(B, u, l):   # B: b, p, d, 3
        H, g = jnp.einsum('bp,bpdx,bpex->bde', l, B, B), jnp.einsum('bp,bpdx,bpx->bd', l, B, u)
        d = jnp.einsum('bii->b', H) / 4
        return solve(H + (1e-6 * jnp.maximum(d, 1e-30) + 1e-18)[:, None, None] * jnp.eye(4), g)
    c = jnp.clip(dot(Q, X), -1, 1)[..., None]
    t = Q - c * X
    u0 = t * (jnp.arccos(c) / jnp.maximum(jnp.sqrt(dot(t, t))[..., None], _tiny(X)))
    m = n[:, None]
    B0 = jnp.concatenate([jnp.cross(jnp.eye(3), X[..., None, :]), (m - dot(m, X)[..., None] * X)[..., None, :]], -2)
    def moved(E, X):
        return (E[:, None, :3, :3] * X[..., None, :]).sum(-1) + E[:, None, :3, 3]
    def arc(p):
        h = moved(_expm(p, n), X)
        s = 1 / jnp.sqrt(dot(h, h))[..., None]
        y = h * s
        d = y - Q
        r2 = dot(d, d)[..., None]
        small, r = r2 < 1e-6, jnp.sqrt(jnp.where(r2 < 1e-6, 1.0, r2))
        k = jnp.where(small, 1 + r2 / 24 + 3 * r2 * r2 / 640, 2 * jnp.arcsin(jnp.minimum(r / 2, 1)) / r)
        return y, s, d, r2, small, k
    def step(p, l):
        y, s, d, r2, small, k = arc(p)
        dE = jax.vmap(lambda v: jax.jvp(lambda p: _expm(p, n), (p,), (jnp.broadcast_to(v, p.shape),))[1])(jnp.eye(4))
        dh = jnp.stack([moved(dE[i], X) for i in range(4)], -2) * s[..., None]
        dy = dh - dot(dh, y[..., None, :])[..., None] * y[..., None, :]
        dk = jnp.where(small, 1 / 12 + 3 * r2 / 160, (1 / jnp.sqrt(jnp.maximum(1 - r2 / 4, EPS)) - k) / jnp.where(small, 1.0, r2))
        return p - solution(k[..., None] * dy + (dk * dot(dy, d[..., None, :]))[..., None] * d[..., None, :], k * d, l)
    def fit(l):
        p = solution(B0, u0, l)
        for _ in range(iters):
            p = step(p, l)
        return p
    p = fit(l)
    for _ in range(passes):
        *_, r2, _, k = arc(p)
        e = (r2 * k * k)[..., 0]
        eb = (l * e).sum(1, keepdims=True) / jnp.maximum(l.sum(1, keepdims=True), _tiny(X))
        l = l * jnp.exp(-e / jnp.maximum(sigma_o * eb, _tiny(X)))
        p = fit(l)
    return jnp.concatenate([p[:, :3], p[:, 3:] * n], -1), l.sum(1) / jnp.maximum(valid.sum(1), 1)


class Neighbourhoods:
    def __init__(self, centres, iters=2, passes=1):
        self.S, self.Sm = neighbourhoods(centres)
        self.iters, self.passes = iters, passes

    def __call__(self, P, m, sigma_o=3.0):
        X, Y, mask, lam = P.P, P.points(m.theta), P.mask, m.weight
        def f(S, Sm, n):
            v = (mask[S] & Sm[..., None]).reshape(len(S), -1)
            return _fit(self.iters, self.passes, sigma_o, X[S].reshape(len(S), -1, 3), Y[S].reshape(len(S), -1, 3), np.repeat(lam[S], mask.shape[1], 1) * v, v, n)
        return chunked(f, 128, self.S, self.Sm, P.centres)


# velocity field

class Field(PolyField):
    def __init__(self, anchors, sigma, bg=0.1, L=None, cutoff=3.0, knots=4096):
        super().__init__(anchors, sigma, bg, L, cutoff)
        r = min(self.support, math.pi)
        g = Grid(max(2, math.ceil(8 / r)))
        T = g.table(anchors, np.full(len(anchors), r))
        T = np.where(T < 0, len(anchors), T).astype(np.int32)
        top = (2 * math.sin(r / 2)) ** 2
        x = np.linspace(0, top, knots + 1)
        h, k = top / knots, lambda x: kernel(x, sigma, cutoff)
        e = h * 1e-3
        y, d = k(x), (k(x + e) - k((x - e).clip(min=0))) / (2 * e) * h
        d[0] = (-3 * y[0] + 4 * k(x[0] + e) - k(x[0] + 2 * e)) / (2 * e) * h
        a, b, p, q = y[:-1], d[:-1], y[1:] - y[:-1] - d[:-1], d[1:] - d[:-1]
        C = np.stack([a, b, 3 * p - q, q - 2 * p], 1)   # the kernel by cubic interpolation in the squared chord
        far = np.concatenate([anchors, np.full((1, 3), 9.0)])
        self._data = put(self.anchors.dtype, T, far, C, np.int32(g.n), top, bg)
        self._L = None

    def arrays(self):
        if self._L is None or self._L[0] is not self.L:
            self._L = self.L, *put(self.anchors.dtype, np.concatenate([self.L, np.zeros((1, 6), self.L.dtype)]))
        return (*self._data, self._L[1])


def _blend(x, field):
    T, A, C, n, top, bg, L = field
    j = T[cell(x, n)]
    d2 = sum((x[:, None, c] - A[j, c]) ** 2 for c in range(3))
    t = d2 * (len(C) / top)
    i = jnp.minimum(t, len(C) - 1.0).astype(jnp.int32)
    u, c = t - i, C[i]
    w = jnp.where(d2 < top, c[..., 0] + u * (c[..., 1] + u * (c[..., 2] + u * c[..., 3])), 0.0)
    return jnp.stack([(w * L[j, c]).sum(1) for c in range(6)], 1) / (w.sum(1) + bg)[:, None]


@partial(jax.jit, static_argnums=(0, 1))
def _flow(steps, order, fields, t, X):   # and the points where the velocity is evaluated
    unit = lambda x: x / jnp.sqrt((x * x).sum(-1, keepdims=True))
    h = t / steps
    def v(x):
        g = sum(_blend(x, f) for f in fields)
        return jnp.cross(g[:, :3], x) + g[:, 3:] - (g[:, 3:] * x).sum(-1, keepdims=True) * x
    def step(x, _):
        if order == 2:
            a = unit(x + h / 2 * v(x))
            return unit(x + h * v(a)), jnp.stack([x, a], 1)
        k1 = v(x); a = unit(x + h / 2 * k1)
        k2 = v(a); b = unit(x + h / 2 * k2)
        k3 = v(b); c = unit(x + h * k3)
        return unit(x + h / 6 * (k1 + 2 * k2 + 2 * k3 + v(c))), jnp.stack([x, a, b, c], 1)
    X, r = lax.scan(step, X, None, steps)
    return X, jnp.moveaxis(r, 0, 1).reshape(len(X), -1, 3)


def flow(X, fields, t, steps, order, record=None):
    fields = [f for f in fields if f.L.any()]
    if not fields:
        return X / np.linalg.norm(X, axis=-1, keepdims=True)
    kind, fs = X.dtype, tuple(f.arrays() for f in fields)
    Y, r = chunked(partial(_flow, steps, order, fs, t), 1 << 12, X.astype(fields[0].anchors.dtype, copy=False))
    Y, r = Y.astype(kind, copy=False), r.astype(kind, copy=False)
    if record is not None:
        record.extend(np.moveaxis(r, 1, 0))
    return Y


# rotation search

@partial(jax.jit, static_argnums=(0, 1, 2))
def _rotations(metric, symmetric, masked, mesh, D, X, w, least, c):
    H = rotation(c / 2 if symmetric else c)[0]
    at = lambda D, H: (lambda y: interp(mesh, D, walk(mesh, y), y))((H[:, None] * X[None, :, None]).sum(-1))
    a, b = at(D[0], jnp.swapaxes(H, 1, 2)) if symmetric else at(D[0], jnp.broadcast_to(jnp.eye(3), H.shape)), at(D[1], H)
    n, ok = a.shape[-2], True
    if masked:
        m = ((a[..., -1:] >= 0.5) & (b[..., -1:] >= 0.5)).astype(a.dtype)
        n = m.sum(-2, keepdims=True)
        a, b, ok, n = a[..., :-1] * m, b[..., :-1] * m, n[..., 0, 0] >= least, jnp.maximum(n, 1)
    if metric == 'mse':
        return jnp.where(ok, -(((a - b) ** 2).sum(-2, keepdims=True) / n * w).sum((-2, -1)) / w.sum(), -jnp.inf)
    a, b = a - a.sum(-2, keepdims=True) / n, b - b.sum(-2, keepdims=True) / n
    if masked:
        a, b = a * m, b * m
    r = (a * b).sum(-2) / jnp.maximum(jnp.sqrt((a * a).sum(-2) * (b * b).sum(-2)), 1e-30)
    return jnp.where(ok, ((r ** 2 if metric == 'cc2' else r) * w).sum(-1) / w.sum(), -jnp.inf)


def search_rotations(W, Rw, Mw, cand, w, symmetric=False, metric='cc', masked=False):
    """Similarity of the maps Rw and Mw of the icosphere W for each rotation vector of cand; masked: their last column is a mask."""
    least = 0.5 * min((x[:, -1] >= 0.5).sum() for x in (Rw, Mw)) if masked else 0.0
    m = Mesh(W.V, W.F)
    D = m.values(Rw), m.values(Mw)
    return chunked(partial(_rotations, metric, symmetric, masked, m.data, D, *put(cand.dtype, W.V, w, np.float64(least))), 64, cand)
