"""Even triangulation of a closed surface: long edges split, short ones collapsed, edges flipped, vertices spread along the surface and
put back on it (Botsch and Kobbelt 2004). Each pass changes edges that are apart from one another, in an order that does not depend on chance."""
import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import mutable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator

from .arrays import to_numpy
from .sampling import interp, nearest
from .spherify import check_surface

NEXT = np.array([1, 2, 0])


class Closest:
    """Closest points on a surface."""
    def __init__(self, V, F):
        self.V, self.F = V, F
        p, c = vtkPoints(), vtkCellArray()
        p.SetData(numpy_to_vtk(np.ascontiguousarray(V), deep=1))
        c.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(F) + 1, 3, dtype=np.int64), deep=1), numpy_to_vtkIdTypeArray(F.ravel().astype(np.int64), deep=1))
        self.mesh = vtkPolyData()
        self.mesh.SetPoints(p)
        self.mesh.SetPolys(c)
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(self.mesh)
        self.locator.BuildLocator()

    def __call__(self, X, N=None, step=0.0):
        """Triangles, barycentric coordinates and distances of the closest points. Given the normals N at the points, a triangle facing the
        other way (another part of the surface, close by) is avoided if one facing the same way is found within 8 steps."""
        f, lam, d = self._find(X)
        if N is not None:
            M = _normals(self.V, self.F)
            for e in step * np.array([1, -1, 2, -2, 4, -4, 8, -8]):
                i = np.flatnonzero(np.einsum('ij,ij->i', M[f], N) < 0) if e == step else i[np.einsum('ij,ij->i', M[f[i]], N[i]) < 0]
                if not len(i):
                    break
                g, l, _ = self._find(X[i] + e * N[i])
                ok = np.einsum('ij,ij->i', M[g], N[i]) > 0
                j = i[ok]
                f[j], lam[j] = g[ok], l[ok]
                d[j] = np.linalg.norm(self.at(self.V, f[j], lam[j]) - X[j], axis=1)
        return f, lam, d

    def _find(self, X):
        f, P = np.empty(len(X), np.int64), np.empty((len(X), 3))
        c, s, d, q, find = mutable(0), mutable(0), mutable(0.0), [0.0] * 3, self.locator.FindClosestPoint
        for i, x in enumerate(X.tolist()):
            find(x, q, c, s, d)
            f[i], P[i] = c.get(), q
        a, b, c = (self.V[self.F[f, k]] for k in range(3))
        u, v, w = b - a, c - a, P - a
        uu, uv, vv, wu, wv = (np.einsum('ij,ij->i', x, y) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v)))
        det = np.maximum(uu * vv - uv * uv, 1e-300)
        s, t = np.clip((vv * wu - uv * wv) / det, 0, 1), np.clip((uu * wv - uv * wu) / det, 0, 1)
        lam = np.stack([np.maximum(1 - s - t, 0), s, t], 1)
        return f, lam / lam.sum(1, keepdims=True), np.linalg.norm(P - X, axis=1)

    def at(self, values, f, lam):
        return np.einsum('ij,ij...->i...', lam, values[self.F[f]])


def _twins(F, n):
    """Half-edge 3 f + i goes from F[f, i] to F[f, i + 1]; the number of the opposite one."""
    a, b = F.ravel(), F[:, NEXT].ravel()
    i, t = np.argsort(np.minimum(a, b) * n + np.maximum(a, b)), np.empty(len(a), np.int64)
    t[i[::2]], t[i[1::2]] = i[1::2], i[::2]
    return a, b, t


def _normals(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])


def _vertex_normals(N, F, n):
    U = np.stack([np.bincount(F.ravel(), np.repeat(N[:, k], 3), n) for k in range(3)], 1)
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-300)


def _tensors(V, F):
    """At each vertex, the squared distances to the planes of the triangles around, and to the lines of the edges where the surface bends sharply."""
    n, (a, b, t) = len(V), _twins(F, len(V))
    N = np.repeat(_normals(V, F), 3, 0)
    s = np.linalg.norm(N, axis=1)
    U, D = N / np.maximum(s, 1e-300)[:, None], V[b] - V[a]
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-300)
    w = (s + s[t]) * (1 - np.einsum('ij,ij->i', U, U[t])) / 2
    T = [np.bincount(a, s * U[:, i] * U[:, j] + w * ((i == j) - D[:, i] * D[:, j]), n) for i in range(3) for j in range(3)]
    return np.stack(T, 1).reshape(-1, 3, 3)


def _length2(V, a, b):
    d = V[a] - V[b]
    return np.einsum('ij,ij->i', d, d)


def _rank(x):
    r = np.empty(len(x), np.int64)
    r[np.argsort(x, kind='stable')] = np.arange(len(x))
    return r


def _spread(m, a, b):
    """At each vertex, the smallest value around it."""
    out = m.copy()
    np.minimum.at(out, a, m[b])
    return out


def _split(V, F, longest):
    while True:
        n = len(V)
        a, b, t = _twins(F, n)
        l = _length2(V, a, b)
        key = _rank(np.where(np.arange(len(a)) < t, l, l[t]))
        key = np.maximum(key, key[t]).reshape(-1, 3)
        top = key.argmax(1)
        h = 3 * np.arange(len(F)) + top
        h = h[(l[h] > longest ** 2) & (h < t[h])]
        h = h[top[t[h] // 3] == t[h] % 3]
        if not len(h):
            return V, F
        m, new = n + np.arange(len(h)), []
        V = np.concatenate([V, (V[a[h]] + V[b[h]]) / 2])
        F = F.copy()
        for h in (h, t[h]):
            f, i = h // 3, h % 3
            p, q, r = F[f, i], F[f, NEXT[i]], F[f, NEXT[NEXT[i]]]
            new.append(np.stack([m, q, r], 1))
            F[f] = np.stack([p, m, r], 1)
        F = np.concatenate([F, *new])


def _around(F, n):
    """The half-edges leaving each vertex: those of v are order[start[v]:start[v + 1]]."""
    a = F.ravel()
    return np.argsort(a, kind='stable'), np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))])


def _expand(start, v):
    """For each v, its range in start: the number of the v and the place in the list."""
    k = start[v + 1] - start[v]
    i = np.repeat(np.arange(len(v)), k)
    return i, start[v][i] + np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k)


def _collapse(V, F, shortest, longest, rounds=30):
    T = _tensors(V, F)
    for _ in range(rounds):
        n = len(V)
        a, b, t = _twins(F, n)
        l = _length2(V, a, b)
        h = np.flatnonzero((l < shortest ** 2) & (np.arange(len(a)) < t))
        order, start = _around(F, n)
        valence, apex = np.diff(start), F.ravel()[3 * (np.arange(len(a)) // 3) + NEXT[NEXT[np.arange(len(a)) % 3]]]
        h = h[(valence[apex[h]] > 3) & (valence[apex[t[h]]] > 3) & (valence[a[h]] + valence[b[h]] > 6)]
        if not len(h):
            break
        N, ok = _normals(V, F), np.ones(len(h), bool)
        rings, mid, best = [_expand(start, v) for v in (a[h], b[h])], (V[a[h]] + V[b[h]]) / 2, None
        for x in (mid, V[a[h]], V[b[h]]):   # an end if it keeps the shape clearly better than the middle
            q = sum(np.einsum('ij,ijk,ik->i', x - V[v], T[v], x - V[v]) for v in (a[h], b[h]))
            better = None if best is None else q < best
            mid, best = (mid, q / 2) if best is None else (np.where(better[:, None], x, mid), np.where(better, q, best))
        near = []
        for i, j in rings:
            e = order[j]
            w = b[e]
            near.append(i * n + w)
            d = V[w] - mid[i]
            far = np.einsum('ij,ij->i', d, d) > longest ** 2
            f, k = e // 3, apex[e]
            M = np.cross(V[w] - mid[i], V[k] - mid[i])
            old = N[f]
            gone = (w == a[h][i]) | (w == b[h][i]) | (k == a[h][i]) | (k == b[h][i])
            turned = np.einsum('ij,ij->i', M, old) <= 0.5 * np.linalg.norm(M, axis=1) * np.linalg.norm(old, axis=1)
            ok[i[(far & (w != a[h][i]) & (w != b[h][i])) | (turned & ~gone & (np.linalg.norm(old, axis=1) > 0))]] = False
        i, c = np.unique(np.concatenate(near), return_counts=True)
        ok &= np.bincount(i[c == 2] // n, minlength=len(h)) == 2   # no other vertex next to both
        h, mid = h[ok], mid[ok]
        if not len(h):
            break
        key, m = _rank(l[h]), np.full(n, len(a))
        np.minimum.at(m, a[h], key)
        np.minimum.at(m, b[h], key)
        m = _spread(m, a, b)
        ok = (m[a[h]] == key) & (m[b[h]] == key)
        ends = np.stack([apex[h], apex[t[h]]], 1)   # each collapse takes an edge from these two vertices: at least 3 must remain
        lost, first = np.bincount(ends[ok].ravel(), minlength=n), np.full(n, len(a))
        np.minimum.at(first, ends[ok].ravel(), np.repeat(key[ok], 2))
        ok &= ((valence[ends] - lost[ends] >= 3) | (first[ends] == key[:, None])).all(1)
        h = h[ok]
        V, T, to = V.copy(), T.copy(), np.arange(n)
        T[a[h]] += T[b[h]]
        V[a[h]] = mid[ok]
        to[b[h]] = a[h]
        keep = np.ones(n, bool)
        keep[b[h]] = False
        F = to[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
        V, T, F = V[keep], T[keep], (np.cumsum(keep) - 1)[F]
        if ok.sum() < n / 1000:   # the few left are for the next iteration
            break
    return V, F


def _flip(V, F, rounds=60):
    """Flips the edges whose two opposite angles add up to more than 180 degrees, where the surface is flat enough."""
    n = len(V)
    for _ in range(rounds):
        a, b, t = _twins(F, n)
        h = np.flatnonzero(np.arange(len(a)) < t)
        o = lambda h: F.ravel()[3 * (h // 3) + NEXT[NEXT[h % 3]]]
        p, q, c, d = a[h], b[h], o(h), o(t[h])
        cot = 0
        for x in (c, d):
            u, v = V[p] - V[x], V[q] - V[x]
            cot = cot + np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-300)
        valence = np.bincount(a, minlength=n)
        ok = (cot < -1e-6) & (valence[p] > 3) & (valence[q] > 3) & (c != d)
        h, p, q, c, d, cot = (x[ok] for x in (h, p, q, c, d, cot))
        ok = ~np.isin(np.minimum(c, d) * n + np.maximum(c, d), np.minimum(a, b) * n + np.maximum(a, b))
        A, B = np.stack([c, d, q], 1), np.stack([d, c, p], 1)
        N, X, Y = _normals(V, F), _normals(V, A), _normals(V, B)
        s = N[h // 3] + N[t[h] // 3]
        for x in (X, Y):
            ok &= np.einsum('ij,ij->i', x, s) > 0.7 * np.linalg.norm(x, axis=1) * np.linalg.norm(s, axis=1)
        h, p, q, c, d, cot, A, B = (x[ok] for x in (h, p, q, c, d, cot, A, B))
        if not len(h):
            break
        key, m = _rank(cot), np.full(n, len(a))
        for v in (p, q, c, d):
            np.minimum.at(m, v, key)
        ok = (m[p] == key) & (m[q] == key) & (m[c] == key) & (m[d] == key)
        F = F.copy()
        F[h[ok] // 3], F[t[h[ok]] // 3] = A[ok], B[ok]
    return F


def _relax(V, F, surface, step, passes=3):
    """Moves each vertex along the surface towards the centre of its neighbours, then onto the surface; not where a triangle would turn over."""
    n, (a, b) = len(V), (F.ravel(), F[:, NEXT].ravel())
    for _ in range(passes):
        N = _normals(V, F)
        area = np.bincount(a, np.repeat(np.linalg.norm(N, axis=1), 3), n)
        w = area[b]
        G = np.stack([np.bincount(a, w * V[b, k], n) for k in range(3)], 1) / np.bincount(a, w, n)[:, None]
        l, E = np.linalg.eigh(_tensors(V, F))
        free = np.maximum(0, 1 - 5 * l / np.maximum(l[:, 2:], 1e-300))   # not across the surface, nor across a ridge
        X = V + np.einsum('ijk,ik,ilk,il->ij', E, free, E, G - V, optimize=True)
        f, lam, _ = surface(X, _vertex_normals(N, F, n), step)
        X = surface.at(surface.V, f, lam)
        for _ in range(10):
            M = _normals(X, F)
            bad = np.einsum('ij,ij->i', M, N) <= 0.3 * np.linalg.norm(M, axis=1) * np.linalg.norm(N, axis=1)
            if not bad.any():
                break
            v = np.unique(F[bad])
            X[v] = V[v]
        V = X
    return V


def quality(V, F):
    """Smallest angle of each triangle, in degrees."""
    V, F = _numpy(V, F)
    T = V[F]
    E = T[:, NEXT] - T
    l = np.linalg.norm(E, axis=2)
    cos = -np.einsum('ijk,ijk->ij', E, E[:, NEXT[NEXT]]) / np.maximum(l * l[:, NEXT[NEXT]], 1e-300)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))).min(1)


def remesh(V, F, vertices=None, iterations=8, progress=None):
    """The surface with about the given number of vertices (as many as before by default), evenly spaced. Returns its vertices and triangles;
    for each new vertex, its place on the original surface (triangle, barycentric coordinates); and the distance between the two surfaces: 99% of it is below the first value, all of it below the second."""
    V0, F0 = _numpy(V, F)
    check_surface(F0, len(V0))
    vertices = len(V0) if vertices is None else int(vertices)
    if vertices < 100:
        raise ValueError('at least 100 vertices are needed')
    surface = Closest(V0, F0)
    L = np.sqrt(np.linalg.norm(_normals(V0, F0), axis=1).sum() / (3 ** 0.5 * vertices))   # edge of the equilateral triangles with the same total area
    V, F, e = V0, F0, L
    for i in range(iterations):
        V, F = _split(V, F, 4 / 3 * e)
        V, F = _collapse(V, F, 4 / 5 * e, 4 / 3 * e)
        F = _flip(V, F)
        V = _relax(V, F, surface, L / 20)
        if i < iterations - 1:
            e *= np.clip((len(V) / vertices) ** 0.5, 0.8, 1.25)
        if progress:
            progress(i + 1)
    F = _flip(V, F)
    check_surface(F, len(V))
    f, lam, _ = surface(V, _vertex_normals(_normals(V, F), F, len(V)), L / 20)
    d = np.concatenate([Closest(V, F)(V0, _vertex_normals(_normals(V0, F0), F0, len(V0)), L / 20)[2], surface(V[F].mean(1), _normals(V, F), L / 20)[2]])
    return V, F, (f, lam), (float(np.percentile(d, 99)), float(d.max()))


def _numpy(V, F):
    return to_numpy(V).astype(np.float64), to_numpy(F).astype(np.int64)


def places(V, F, V2, F2):
    """Places of the vertices of the surface (V, F) on another triangulation (V2, F2) of it: triangles and barycentric coordinates."""
    (X, G), (Y, H) = _numpy(V, F), _numpy(V2, F2)
    N = _normals(X, G)
    f, lam, _ = Closest(Y, H)(X, _vertex_normals(N, G, len(X)), np.sqrt(np.linalg.norm(N, axis=1).sum() / len(X)) / 20)
    return f, lam


def carry(values, F, place, labels=False):
    """Values of the vertices of a surface with triangles F, at the given places on it (see remesh and places)."""
    values, F = to_numpy(values), to_numpy(F)
    return (nearest if labels else interp)(values, F, *place)
