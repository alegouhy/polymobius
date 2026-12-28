"""Feature maps of a cortical surface: sulcal depth (sulc), mean curvature (curv) and convex-hull depth (hull_depth), one value
per vertex."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import ConvexHull

from .arrays import to_numpy
from .mesh import adjacency, edges, rings, vertex_areas
from .spherify import cotan_laplacian


def _np(V, F):
    return to_numpy(V).astype(np.float64), to_numpy(F).astype(np.int64)


def normals(V, F):
    """Unit vertex normals (area-weighted face normals), oriented outward."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True).clip(1e-300)
    if (N * (V - V.mean(0))).sum() < 0:
        N = -N
    return N


def sulc(V, F, time=0.0015, steps=10):
    """Sulcal depth (positive in sulci, zero mean), in the units of the surface: displacement along the normal accumulated
    during a conformalized mean curvature flow. time: total flow time, as a fraction of the surface area."""
    V0, Fn = _np(V, F)
    L = cotan_laplacian(V0, Fn)
    X = V0 - V0.mean(0)
    A0 = vertex_areas(X, Fn).sum()
    dt = time * A0 / steps
    s, scale = np.zeros(len(X)), 1.0
    for _ in range(steps):
        M = sp.diags(vertex_areas(X, Fn))
        N = normals(X, Fn)
        Y = spl.splu((M + dt * L).tocsc()).solve(M @ X)
        s += ((Y - X) * N).sum(1) * scale
        a = vertex_areas(Y, Fn)
        c = np.sqrt(A0 / a.sum())
        X = (Y - (a[:, None] * Y).sum(0) / a.sum()) * c
        scale /= c
    a = vertex_areas(V0, Fn)
    return s - (a * s).sum() / a.sum()


def smooth(x, V, F, time=5e-5, edges=2.0):
    """Heat diffusion of a map x on the surface, for the time max(time * surface area, edges * mean edge length²)."""
    Vn, Fn = _np(V, F)
    a = vertex_areas(Vn, Fn)
    e2 = (np.linalg.norm(Vn[Fn[:, 0]] - Vn[Fn[:, 1]], axis=1) ** 2).mean()
    M = sp.diags(a)
    return spl.splu((M + max(time * a.sum(), edges * e2) * cotan_laplacian(Vn, Fn)).tocsc()).solve(M @ to_numpy(x).astype(np.float64))


def curv(V, F, ring=2, time=5e-5, edges=2.0):
    """Mean curvature (positive in sulci), in 1 / the units of the surface: quadric fit on the ring-neighbourhood of each
    vertex, then heat diffusion (see smooth; time=0 and edges=0 for none)."""
    Vn, Fn = _np(V, F)
    N = normals(Vn, Fn)
    t = np.where(np.abs(N[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(N, t); e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(N, e1)
    n = len(Vn)
    S, mask = rings(adjacency(Fn, n), np.arange(n), ring)
    mask &= S != np.arange(n)[:, None]
    D = Vn[S] - Vn[:, None]
    u, v, w = (D * e1[:, None]).sum(2), (D * e2[:, None]).sum(2), (D * N[:, None]).sum(2)
    B = np.stack([u * u, u * v, v * v, u, v], 2) * mask[..., None]
    G = np.einsum('nki,nkj->nij', B, B)
    G += 1e-12 * np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(B.shape[2])
    c = np.linalg.solve(G, np.einsum('nki,nk->ni', B, w * mask)[..., None])[..., 0]
    H = c[:, 0] + c[:, 2]
    return smooth(H, Vn, Fn, time, edges) if time or edges else H


def hull_depth(V, F, smooth=2, chunk=4096):
    """Distance of each vertex from the convex hull of the surface (zero on the hull, positive inside), relative to the radius of
    the sphere with the volume of the hull, then averaged smooth times with the neighbours."""
    X, Fn = _np(V, F)
    h = ConvexHull(X)
    N, b = h.equations[:, :3], h.equations[:, 3]
    d = np.concatenate([(-(x @ N.T + b)).min(1) for x in np.array_split(X, max(1, len(X) // chunk))]).clip(min=0)
    d /= (3 * h.volume / (4 * np.pi)) ** (1 / 3)
    E = edges(Fn)
    i, j = np.concatenate([E, E[:, ::-1]]).T
    deg = np.bincount(i, minlength=len(d)) + 1
    for _ in range(smooth):
        d = (d + np.bincount(i, d[j], len(d))) / deg
    return d


def wese(V, F):
    X, Fn = _np(V, F)
    a, eq = vertex_areas(X, Fn), ConvexHull(X).equations
    c = (a[:, None] * X).sum(0) / a.sum()
    b, X, m = -eq[:, 3] - eq[:, :3] @ c, X - c, []
    for x in np.array_split(X, max(1, len(X) // 4096)):
        s = x @ eq[:, :3].T
        m.append(np.where(s > 0, b / np.where(s > 0, s, 1), np.inf).min(1))
    return (np.concatenate(m) - 1).clip(min=0) * np.linalg.norm(X, axis=1)


def patch_correlation(F, a, b, k=3, used=None, chunk=16384):
    """Correlation of the maps a and b over the k-ring of each vertex (only over the vertices used, if given); NaN where it has no value:
    at the vertices not used, and where a map is constant."""
    F, a, b = to_numpy(F), *(to_numpy(x).astype(np.float64) for x in (a, b))
    n, on = len(a), np.ones(len(a), bool) if used is None else to_numpy(used).astype(bool)
    out = np.full(n, np.nan)
    if not on.any():
        return out
    E = edges(F)
    A = sp.coo_matrix((np.ones(2 * len(E) + n), (np.concatenate([E.ravel('F'), np.arange(n)]), np.concatenate([E[:, ::-1].ravel('F'), np.arange(n)]))), (n, n)).tocsr()
    a, b = (np.where(on, x - x[on].mean(), 0) for x in (a, b))
    D = np.stack([on.astype(float), a, b, a * a, b * b, a * b], 1)
    least = [1e-12 * (x ** 2).sum() / on.sum() for x in (a, b)]
    for i in np.array_split(np.flatnonzero(on), max(1, on.sum() // chunk)):
        P = A[i]
        for _ in range(k - 1):
            P = P @ A
            P.data[:] = 1
        m, x, y, xx, yy, xy = (P @ D).T
        u, v = xx - x * x / m, yy - y * y / m
        ok = (u > m * least[0]) & (v > m * least[1])
        out[i[ok]] = ((xy - x * y / m)[ok] / np.sqrt((u * v)[ok])).clip(-1, 1)
    return out


def area_distortion(V, F, X):
    """log2 of the ratio of the vertex areas on the sphere X to those on the surface V, each normalised by its total."""
    Vn, Fn = _np(V, F)
    Xn, _ = _np(X, F)
    a, b = vertex_areas(Vn, Fn), vertex_areas(Xn, Fn)
    return np.log2((b / b.sum()).clip(1e-300) / (a / a.sum()).clip(1e-300))


def area_change(V, F, X):
    """Log of the ratio of the vertex areas on the surface X to those on V."""
    a, b = (vertex_areas(*_np(Y, F)).clip(min=1e-300) for Y in (V, X))
    return np.log(b / a)


def area_change_gradient(V, F, X, clamp=6 * np.log(2)):
    """Norm of the gradient, on the sphere V, of the log area change to the sphere X: at the vertices, at the triangles, and
    the areas of the triangles. Triangles turned over are left out of the area change."""
    (Vn, Fn), (Xn, _) = _np(V, F), _np(X, F)
    A, B, C = (Vn[Fn[:, k]] for k in range(3))
    N, M = np.cross(B - A, C - A), np.cross(Xn[Fn[:, 1]] - Xn[Fn[:, 0]], Xn[Fn[:, 2]] - Xn[Fn[:, 0]])
    a, b = (np.linalg.norm(x, axis=1).clip(1e-300) for x in (N, M))
    w = a * (((N * A).sum(1) > 0) == ((M * Xn[Fn[:, 0]]).sum(1) > 0))
    mean = lambda x, w: np.bincount(Fn.ravel(), np.repeat(w * x, 3), len(Vn)) / np.bincount(Fn.ravel(), np.repeat(w, 3), len(Vn)).clip(1e-300)
    f = mean(np.log(b / b.sum() / (a / a.sum())).clip(-clamp, clamp), w)[Fn]
    g = np.linalg.norm((f[:, 1] - f[:, 0])[:, None] * (C - A) - (f[:, 2] - f[:, 0])[:, None] * (B - A), axis=1) / a
    return mean(g, a), g, a


def shape_distortion(V, F, X):
    """log2 of the ratio of the two principal stretches of each triangle, from the surface V to the sphere X (0: conformal)."""
    Vn, Fn = _np(V, F)
    Xn, _ = _np(X, F)
    (a, b), (u, v) = [(Y[Fn[:, 1]] - Y[Fn[:, 0]], Y[Fn[:, 2]] - Y[Fn[:, 0]]) for Y in (Vn, Xn)]
    dot, area = lambda p, q: (p * q).sum(1), lambda p, q: np.linalg.norm(np.cross(p, q), axis=1).clip(1e-300)
    t = (dot(b, b) * dot(u, u) - 2 * dot(a, b) * dot(u, v) + dot(a, a) * dot(v, v)) / (area(a, b) * area(u, v))     # s1/s2 + s2/s1
    return np.arccosh((t / 2).clip(1)) / np.log(2)
