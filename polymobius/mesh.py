import math
from functools import lru_cache

import numpy as np

from .arrays import arange, argsort, cross, index_add, library, like, repeat, sort, zeros
from .surface import Surface


def _unit(X):
    return X / library(X).linalg.norm(X, axis=-1, keepdims=True)


def _base(a):
    p = (1 + 5 ** 0.5) / 2
    V = _unit(like([[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p],
                    [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]], a))
    F = like([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
              [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], a)
    flip = library(a).linalg.det(V[F]) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return V, F


def subdivide(V, F):
    xp, n = library(V), V.shape[0]
    key = sort(xp.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1).reshape(-1, 2), 1)
    uniq, inv = xp.unique(key[:, 0] * n + key[:, 1], return_inverse=True)
    E = (n + inv).reshape(-1, 3)
    (ab, bc, ca), (a, b, c) = ([x[:, i] for i in range(3)] for x in (E, F))
    F2 = xp.stack([xp.stack(t, 1) for t in ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))], 1).reshape(-1, 3)
    return xp.concatenate([V, _unit(V[xp.stack([uniq // n, uniq % n], 1)].sum(1))]), F2


@lru_cache(maxsize=None)
def _levels(k, xp):
    if k == 0:
        V, F = _base(xp.zeros(1, dtype=xp.float64))
        return V, (F,)
    V, Fs = _levels(k - 1, xp)
    V, F = subdivide(V, Fs[-1])
    return V, Fs + (F,)


def count(k):
    return 10 * 4 ** k + 2


def spacing(k):
    return math.atan(2) / 2 ** k


def faces(k):
    return list(_levels(k, np)[1])


def icosphere(k, a=None):
    """The icosphere of order k, as NumPy arrays or with the library, precision and device of the array a."""
    V, Fs = _levels(k, np if a is None else library(a))
    return Surface(V.copy(), Fs[-1].copy()) if a is None else Surface(like(V, a), like(Fs[-1], a))


def edges(F):
    xp, n = library(F), int(F.max()) + 1
    E = sort(xp.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    k = xp.unique(E[:, 0] * n + E[:, 1])
    return xp.stack([k // n, k % n], 1)


def adjacency(F, n):
    E, xp = edges(F), library(F)
    src, dst = xp.concatenate([E[:, 0], E[:, 1]]), xp.concatenate([E[:, 1], E[:, 0]])
    o = argsort(src * n + dst)
    src, dst = src[o], dst[o]
    deg = xp.bincount(src, minlength=n)
    ptr = xp.cumsum(deg, 0) - deg
    A = zeros((n, int(deg.max())), F) - 1
    A[src, arange(len(src), F) - ptr[src]] = dst
    return A


def _row_unique(X):
    xp = library(X)
    X = -sort(-X, 1)
    dup = zeros(X.shape, X, bool)
    dup[:, 1:] = X[:, 1:] == X[:, :-1]
    X = -sort(-xp.where(dup, -1, X), 1)
    return X[:, :int((X >= 0).sum(1).max())]


def rings(A, centers, q):
    xp, S = library(A), centers[:, None]
    for _ in range(q):
        nb = xp.where(S[..., None] >= 0, A[S.clip(min=0)], -1).reshape(len(S), -1)
        S = _row_unique(xp.concatenate([S, nb], 1))
    mask = S >= 0
    return S.clip(min=0), mask


def face_areas(V, F):
    a, b, c = (V[F[:, i]] for i in range(3))
    return 0.5 * library(V).linalg.norm(cross(b - a, c - a), axis=1)


def vertex_areas(V, F):
    return index_add(V.shape[0], F.reshape(-1), repeat(face_areas(V, F), 3) / 3)
