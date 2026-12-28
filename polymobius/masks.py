"""The part of a surface that a registration uses: 1 at the vertices used, 0 at those left out."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .arrays import like, to_numpy
from .mesh import edges

INSIDE = 1 - 1e-6   # an interpolated mask, at the points whose triangle is all inside


def fill(F, known, X):
    """The rows of X that are not known, harmonic between those that are, on the triangles F."""
    k, Y = to_numpy(known).astype(bool), to_numpy(X)
    if k.all():
        return X
    if not k.any():
        raise ValueError('the masks leave nothing to use')
    E, n = to_numpy(edges(F)), len(k)
    A = sp.coo_matrix((np.ones(2 * len(E)), (E.ravel('F'), E[:, ::-1].ravel('F'))), (n, n)).tocsr()
    A = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    Y = Y.copy()
    Y[~k] = splu(A[~k][:, ~k].tocsc()).solve(np.asarray(-A[~k][:, k] @ Y[k], float))
    return like(Y, X)


def check(mask, n, name='this mask'):
    """The mask as booleans, or None if it keeps everything."""
    if mask is None:
        return None
    m = to_numpy(mask) != 0
    if m.shape != (n,):
        raise ValueError(f'{name} has {"x".join(map(str, m.shape))} values for {n} vertices')
    if not m.any():
        raise ValueError(f'{name} keeps no vertex')
    return None if m.all() else m


def used(own, other, locator, Y):
    """The vertices in their own mask and, at their places Y on the other surface, in its mask too; None without masks."""
    from .sampling import sample
    if own is None and other is None:
        return None
    there = np.ones(len(Y), bool) if other is None else sample(locator, other.astype(float), Y) >= INSIDE
    return there if own is None else own & there
