import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .arrays import index_add, to_numpy
from .mesh import adjacency, vertex_areas
from .mobius import apply, expm


def orient(F):
    """Triangles of a closed manifold surface with consistent orientations, that of the majority, and the number of triangles
    reversed. Surfaces that are not closed or not manifold are returned as they are (see check_surface)."""
    G = to_numpy(F).astype(np.int64)
    m, n = len(G), int(G.max()) + 1 if len(G) else 0
    D = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]])
    face, up = np.tile(np.arange(m), 3), D[:, 0] < D[:, 1]
    key = D.min(1) * n + D.max(1)
    o = np.argsort(key, kind='stable')
    if len(o) % 2 or (key[o[::2]] != key[o[1::2]]).any() or (key[o[1:-1:2]] == key[o[2::2]]).any():
        return G, 0
    a, b, same = face[o[::2]], face[o[1::2]], up[o[::2]] == up[o[1::2]]      # pairs of neighbours, and whether they disagree
    if not same.any():
        return G, 0
    # patches of triangles that agree; neighbouring patches need opposite orientations
    _, patch = connected_components(sp.coo_matrix((np.ones((~same).sum()), (a[~same], b[~same])), shape=(m, m)), directed=False)
    k, size = patch.max() + 1, np.bincount(patch)
    Q = sp.coo_matrix((np.ones(same.sum()), (patch[a[same]], patch[b[same]])), shape=(k, k)).tocsr()
    sign = np.zeros(k, np.int64)
    for s in np.argsort(-size, kind='stable'):
        if sign[s] == 0:
            order, pred = breadth_first_order(Q, s, directed=False)
            sign[s] = 1
            for q in order[1:]:
                sign[q] = -sign[pred[q]]
            if (size[order] * sign[order]).sum() < 0:
                sign[order] *= -1
    flip = sign[patch] < 0
    G = np.where(flip[:, None], G[:, ::-1], G)
    return G, int(flip.sum())


def check_surface(F, n):
    """Raise ValueError unless the triangles F on n vertices form a closed, connected, consistently oriented genus-0
    surface, which a map to the sphere needs. The message says what is wrong."""
    F = to_numpy(F).astype(np.int64)
    if F.ndim != 2 or F.shape[1] != 3 or len(F) == 0:
        raise ValueError('the surface needs triangles')
    if F.min() < 0 or F.max() >= n:
        raise ValueError(f'triangles refer to vertices outside 0..{n - 1}')
    if ((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])).any():
        raise ValueError(f'{int(((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 2] == F[:, 0])).sum())} degenerate triangles '
                         '(a vertex repeated)')
    used = np.zeros(n, bool); used[F.ravel()] = True
    if not used.all():
        raise ValueError(f'{int((~used).sum())} vertices belong to no triangle')
    D = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    U = np.sort(D, 1)
    _, cnt = np.unique(U[:, 0] * n + U[:, 1], return_counts=True)
    if (cnt == 1).any():
        raise ValueError(f'the surface is not closed: {int((cnt == 1).sum())} edges belong to a single triangle (holes or a cut, '
                         'e.g. of the medial wall)')
    if (cnt > 2).any():
        raise ValueError(f'the surface is not manifold: {int((cnt > 2).sum())} edges belong to more than two triangles')
    _, dcnt = np.unique(D[:, 0] * n + D[:, 1], return_counts=True)
    if (dcnt > 1).any():
        raise ValueError(f'the triangles are not consistently oriented ({int((dcnt > 1).sum())} edges traversed twice in the same '
                         'direction)')
    E = U[np.unique(U[:, 0] * n + U[:, 1], return_index=True)[1]]
    k, _ = connected_components(sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    if k > 1:
        raise ValueError(f'the surface has {k} connected components; keep only the cortical one')
    chi = n - len(E) + len(F)
    if chi != 2:
        raise ValueError(f'the surface has genus {(2 - chi) // 2} (Euler characteristic {chi}, 2 expected): it has handles, '
                         'e.g. uncorrected topological defects')


def cotan_laplacian(V, F, weights=1.0):
    n = V.shape[0]
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]
        u, v = V[i] - V[o], V[j] - V[o]
        cot = weights * (u * v).sum(1) / np.linalg.norm(np.cross(u, v), axis=1).clip(1e-300)
        rows += [i, j]; cols += [j, i]; vals += [-0.5 * cot, -0.5 * cot]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return W - sp.diags(np.asarray(W.sum(1)).ravel())


def _harmonic(L, fixed, values):
    n = L.shape[0]
    free = np.setdiff1d(np.arange(n), fixed)
    X = np.zeros((n, values.shape[1]))
    X[fixed] = values
    X[free] = spl.splu(L[free][:, free].tocsc()).solve(-(L[free][:, fixed] @ values))
    return X


def _to_sphere(z):
    r2 = (z ** 2).sum(1, keepdims=True)
    return np.concatenate([2 * z, r2 - 1], 1) / (1 + r2)


def _to_plane(x):
    return x[:, :2] / (1 - x[:, 2:]).clip(1e-300)


def _dipole(V, F, f0):
    a, b, c = F[f0]
    A, B, C = V[a], V[b], V[c]
    ab = np.linalg.norm(B - A)
    t = np.dot(C - A, B - A) / ab ** 2
    E = A + t * (B - A)
    ce = np.linalg.norm(C - E)
    rhs = np.zeros((V.shape[0], 2))
    rhs[[a, b], 0] = [-1 / ab, 1 / ab]
    rhs[[a, b, c], 1] = [(1 - t) / ce, t / ce, -1 / ce]
    return rhs


def unfold(X, F, rings=2, rounds=8):
    n = len(X)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    W = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    W = ((W + W.T) > 0).astype(np.float64)
    Lu = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    Y = X.copy()
    for r in range(rounds):
        bad = np.linalg.det(Y[F]) <= 0
        if not bad.any():
            break
        v = np.zeros(n, bool)
        v[F[bad].ravel()] = True
        for _ in range(rings + 2 * r):
            v = v | (W @ v.astype(np.float64) > 0)
        free, fixed = np.nonzero(v)[0], np.nonzero(~v)[0]
        Y[free] = spl.splu(Lu[free][:, free].tocsc()).solve(-(Lu[free][:, fixed] @ Y[fixed]))
        Y[free] /= np.linalg.norm(Y[free], axis=1, keepdims=True).clip(1e-12)
    return Y


def untangle(Y, F, iters=200, rings=1):
    A = adjacency(F, Y.shape[0])
    m = (A >= 0).astype(float)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    for it in range(iters):
        bad = np.linalg.det(Y[F]) <= 0
        if not bad.any():
            break
        v = np.zeros(len(Y), bool)
        v[F[bad].reshape(-1)] = True
        for _ in range(rings + it // 50):
            v = v | (v[A] & (A >= 0)).any(1)
        avg = (Y[A] * m[..., None]).sum(1)
        Y = np.where(v[:, None], avg / np.linalg.norm(avg, axis=1, keepdims=True).clip(min=1e-12), Y)
    return Y


def conformal(V, F, region=0.1, balance=True, align=True, iters=200):
    V, Fn = to_numpy(V).astype(np.float64), to_numpy(F)
    Vn = V - V.mean(0)
    L = cotan_laplacian(Vn, Fn)
    e = np.stack([np.linalg.norm(Vn[Fn[:, (k + 1) % 3]] - Vn[Fn[:, k]], axis=1) for k in range(3)], 1)
    area = 0.5 * np.linalg.norm(np.cross(Vn[Fn[:, 1]] - Vn[Fn[:, 0]], Vn[Fn[:, 2]] - Vn[Fn[:, 0]]), axis=1)
    f0 = int(np.argmax(4 * np.sqrt(3) * area / (e ** 2).sum(1) * (area >= np.median(area))))
    rhs = _dipole(Vn, Fn, f0)
    pin = np.array([(Fn[f0, 0] + 1) % len(Vn) if (Fn[f0, 0] + 1) % len(Vn) not in Fn[f0] else (Fn[f0].max() + 1) % len(Vn)])
    free = np.setdiff1d(np.arange(len(Vn)), pin)
    z = np.zeros((len(Vn), 2))
    z[free] = spl.splu(L[free][:, free].tocsc()).solve(rhs[free])
    z = z - np.median(z, 0)
    z = z / np.median(np.linalg.norm(z, axis=1))
    S = _to_sphere(z)
    tri = S[Fn]
    if np.median(np.linalg.det(tri)) < 0:
        S[:, 1] = -S[:, 1]
    if region > 0:
        w = _to_plane(-S)
        bad = np.argsort(-S[:, 2])[:max(3, int(region * len(S)))]
        good = np.setdiff1d(np.arange(len(S)), bad)
        S = -_to_sphere(_harmonic(L, good, w[good]))
    X = unfold(S / np.linalg.norm(S, axis=1, keepdims=True), Fn)
    A = vertex_areas(Vn, Fn)
    if balance:
        for _ in range(iters):
            m = (A[:, None] * X).sum(0) / A.sum()
            if np.linalg.norm(m) < 1e-10:
                break
            X = apply(expm(np.zeros(3), -m), X)
    return _aligned(X, Vn, A) if align else X


def _aligned(X, V, A):
    U, _, Wt = np.linalg.svd((A[:, None] * X).T @ (V - V.mean(0)))
    return X @ (U @ np.diag([1.0, 1.0, np.linalg.det(U @ Wt)]) @ Wt)


class _Distortion:
    """Symmetric Dirichlet energy of the maps X from a surface to the sphere, both of area 4 pi: mean over the surface of
    e = (s1^2 + s2^2 + 1/s1^2 + 1/s2^2) / 4, where s1 and s2 are the principal stretches of a triangle (1 for an isometry).
    Beyond cap, e only counts through its logarithm, for the triangles that the first map has crushed."""

    def __init__(self, V, F, cap=100.0, thinnest=0.15):
        self.F, self.cap = F, cap
        E = np.stack([V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]], 1)
        Q = np.array([[1, 0.5], [0, 0.75 ** 0.5]])     # equilateral triangle
        P = np.linalg.inv(Q)
        l, U = np.linalg.eigh(P.T @ E @ E.swapaxes(1, 2) @ P)     # slivers are thickened
        top = l[:, 1].clip(min=1e-6 * np.median(l[:, 1]))
        G = Q.T @ (U * np.stack([np.maximum(l[:, 0], thinnest ** 2 * top), top], 1)[:, None]) @ U.swapaxes(1, 2) @ Q
        A = np.sqrt(np.linalg.det(G)) / 2
        k = 4 * np.pi / A.sum()
        self.A, self.aa, self.ab, self.bb = A * k, G[:, 0, 0] * k, G[:, 0, 1] * k, G[:, 1, 1] * k

    def _terms(self, X):
        u, v = X[self.F[:, 1]] - X[self.F[:, 0]], X[self.F[:, 2]] - X[self.F[:, 0]]
        uu, uv, vv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1)
        t = (self.bb * uu - 2 * self.ab * uv + self.aa * vv) / (4 * self.A ** 2)     # s1^2 + s2^2
        r = 4 * self.A ** 2 / (uu * vv - uv ** 2).clip(min=1e-300)     # 1 / (s1 s2)^2
        return u, v, uu, uv, vv, t, r, t * (1 + r) / 4

    def __call__(self, X):
        e = self._terms(X)[-1]
        return float((self.A * np.where(e < self.cap, e, self.cap * (1 + np.log(e.clip(min=self.cap) / self.cap)))).sum() / (4 * np.pi))

    def gradient(self, X):
        u, v, uu, uv, vv, t, r, e = self._terms(X)
        w = self.A * (self.cap / e).clip(max=1) / (16 * np.pi)
        p, q = w * (1 + r) / (2 * self.A ** 2), 2 * w * t * r ** 2 / (4 * self.A ** 2)
        gu = (p * self.bb - q * vv)[:, None] * u - (p * self.ab - q * uv)[:, None] * v
        gv = (p * self.aa - q * uu)[:, None] * v - (p * self.ab - q * uv)[:, None] * u
        g = index_add(len(X), self.F.T.reshape(-1), np.concatenate([-gu - gv, gu, gv]))
        return g - (g * X).sum(1, keepdims=True) * X

    def preconditioner(self, X):
        """Factorised Laplacian of the sphere, each triangle weighted by the stiffness of its energy."""
        *_, r, e = self._terms(X)
        L = cotan_laplacian(X, self.F, 2 * np.sqrt(r) * e.clip(max=self.cap))
        m = np.bincount(self.F.ravel(), np.repeat(self.A / 3, 3), len(X))
        return spl.splu(((L + sp.diags(m)) / (4 * np.pi)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))


def min_distortion(V, F, align=True, iters=100, tol=5e-4, progress=None):
    """Map of a closed genus-0 surface to the unit sphere with the least distortion of both areas and shapes: minimum of the
    symmetric Dirichlet energy from the conformal map, without flipped triangles (preconditioned L-BFGS). progress(i) is called at
    each iteration."""
    V, F = to_numpy(V).astype(np.float64), to_numpy(F).astype(np.int64)
    X, f = conformal(V, F, align=False), _Distortion(V, F)
    turned = lambda X: np.linalg.det(X[F]) <= 0
    flips, e, g, step, age = turned(X), f(X), f.gradient(X), 1.0, None
    past = [e]
    for i in range(iters):
        if progress:
            progress(i)
        if age is None or age == 10 or (step < 0.1 and age):
            P, memory, age = f.preconditioner(X), [], 0
        age += 1
        q, a = g.copy(), []
        for s, y, r in reversed(memory):
            a.append(r * (s * q).sum())
            q -= a[-1] * y
        d = P.solve(q)
        for (s, y, r), b in zip(memory, reversed(a)):
            d += (b - r * (y * d).sum()) * s
        d = (d * X).sum(1, keepdims=True) * X - d
        slope, step = float((g * d).sum()), min(1.0, 0.3 / max(np.linalg.norm(d, axis=1).max(), 1e-300))
        while step > 1e-8:
            Y = X + step * d
            Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
            if not (turned(Y) & ~flips).any() and f(Y) <= e + 1e-4 * step * slope:
                break
            step /= 2
        else:
            if age == 1:
                break
            step = 0.0
            continue
        h, s = f.gradient(Y), Y - X
        s = s - (s * Y).sum(1, keepdims=True) * Y
        y = h - g + (g * Y).sum(1, keepdims=True) * Y
        if (s * y).sum() > 0:
            memory = (memory + [(s, y, 1 / (s * y).sum())])[-6:]
        X, g, e = Y, h, f(Y)
        past.append(e)
        if len(past) > 10 and past[-11] - e < tol * e:
            break
    return _aligned(X, V, vertex_areas(V, F)) if align else X
