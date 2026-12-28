"""What NumPy and PyTorch call differently, so that the same code takes the arrays of either."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

THREADS = [int(os.environ.get('OMP_NUM_THREADS') or os.cpu_count() or 1)]   # for NumPy and JAX


def is_torch(x):
    t = sys.modules.get('torch')
    return t is not None and isinstance(x, t.Tensor)


def library(x):
    """The module that goes with the array x: torch, jax.numpy or numpy."""
    if is_torch(x):
        return sys.modules['torch']
    j = sys.modules.get('jax')
    return j.numpy if j is not None and isinstance(x, j.Array) else np


def to_numpy(x):
    return x.detach().cpu().numpy() if is_torch(x) else np.asarray(x)


def cast(x, device=None, dtype=None):
    """x on another device (PyTorch only) or in another precision ('float32' or 'float64'; integers are left as they are)."""
    if x is None:
        return None
    if is_torch(x):
        t = sys.modules['torch']
        dtype = (getattr(t, dtype) if isinstance(dtype, str) else dtype) if x.is_floating_point() else None
        return x.to(device=device).to(dtype=dtype) if x.device.type == 'mps' else x.to(device=device, dtype=dtype)   # no double precision on Apple GPUs
    return x if dtype is None or x.dtype.kind != 'f' else x.astype(dtype, copy=False)


def like(x, a):
    """x with the library and device of a, and its precision unless x holds integers or booleans."""
    if is_torch(a):
        t = sys.modules['torch']
        x = x.detach() if is_torch(x) else t.as_tensor(np.asarray(x))
        return x.to(dtype=a.dtype if x.is_floating_point() else None).to(device=a.device)
    x = to_numpy(x) if library(a) is np else x
    xp = library(a)
    return xp.asarray(x, dtype=a.dtype if xp.asarray(x).dtype.kind == 'f' else None)


def through(f, X, a):
    """f(X) computed in the library of a and returned in that of X."""
    return f(X) if a is None or is_torch(X) == is_torch(a) else like(f(like(X, a)), X)


def pieces(f, X, size):
    """f on slices of X, for NumPy in several threads."""
    cut = [X[i:i + size] for i in range(0, len(X), size)]
    if is_torch(X) or len(cut) < 2:
        return [f(x) for x in cut]
    with ThreadPoolExecutor(THREADS[0]) as ex:
        return list(ex.map(f, cut))


def zeros(shape, a, dtype=None):
    return library(a).zeros(shape, dtype=dtype or a.dtype, **({'device': a.device} if is_torch(a) else {}))


def eye(n, a):
    return library(a).eye(n, dtype=a.dtype, **({'device': a.device} if is_torch(a) else {}))


def arange(n, a, start=0):
    """Integers from start to n."""
    return sys.modules['torch'].arange(start, n, device=a.device) if is_torch(a) else np.arange(start, n)


def full(shape, value, a):
    return zeros(shape, a) + value


def copy(x):
    return x.clone() if is_torch(x) else x.copy()


def integers(x):
    return x.long() if is_torch(x) else x.astype(np.int64)


def where1(mask):
    """Numbers of the true elements."""
    return mask.nonzero()[:, 0] if is_torch(mask) else np.flatnonzero(mask)


def sort(x, axis=-1):
    return x.sort(axis).values if is_torch(x) else np.sort(x, axis)


def argsort(x, stable=False):
    return sys.modules['torch'].argsort(x, stable=stable) if is_torch(x) else np.argsort(x, kind='stable')


def median(x):
    """The middle value, the lower one of two."""
    return x.median() if is_torch(x) else np.partition(x, (len(x) - 1) // 2)[(len(x) - 1) // 2]


def repeat(x, n):
    return x.repeat_interleave(n) if is_torch(x) else np.repeat(x, n)


def take(x, i, axis=-1):
    """Elements i along an axis."""
    return sys.modules['torch'].take_along_dim(x, i, axis) if is_torch(x) else np.take_along_axis(x, i, axis)


def index_add(n, i, x):
    """Sums of the rows of x that have the same number i, for i below n."""
    if is_torch(x):
        return x.new_zeros(n, *x.shape[1:]).index_add_(0, i, x)
    s = np.stack([np.bincount(i, c, n) for c in x.reshape(len(x), int(np.prod(x.shape[1:]))).T], 1).reshape(n, *x.shape[1:])
    return s.astype(x.dtype, copy=False) if x.dtype.kind == 'f' else s


def cross(a, b):
    if is_torch(a):
        return sys.modules['torch'].linalg.cross(a, b)
    (x, y, z), (u, v, w) = ([c[..., i] for i in range(3)] for c in (a, b))
    return library(a).stack([y * w - z * v, z * u - x * w, x * v - y * u], -1)


def equal(a, b):
    return a.shape == b.shape and is_torch(a) == is_torch(b) and bool((a == b).all())


def solve(H, g):
    """Solution of the small symmetric positive systems H x = g."""
    n = g.shape[-1]
    L, d, y = [[None] * n for _ in range(n)], [None] * n, [None] * n
    for i in range(n):
        for j in range(i):
            L[i][j] = (H[..., i, j] - sum(L[i][k] * L[j][k] * d[k] for k in range(j))) / d[j]
        d[i] = H[..., i, i] - sum(L[i][k] ** 2 * d[k] for k in range(i))
        y[i] = g[..., i] - sum(L[i][k] * y[k] for k in range(i))
    x = [None] * n
    for i in reversed(range(n)):
        x[i] = y[i] / d[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))
    return library(g).stack(x, -1)
