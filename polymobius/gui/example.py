"""Two invented surfaces to try the interface: a folded ball, and the same one folded a little differently after a smooth deformation of the sphere."""
import numpy as np

from ..mesh import icosphere
from ..mobius import apply, expm


def _waves(seed, n, f):
    def r():
        nonlocal seed
        seed = seed * 16807 % 2147483647
        return seed / 2147483647
    out = []
    for _ in range(n):
        x = np.array([np.sqrt(-2 * np.log(r())) * np.cos(6.283 * r()) for _ in range(3)])
        out.append([*(f * (0.7 + 0.6 * r()) * x / np.linalg.norm(x)), 6.283 * r()])
    return np.array(out)


def _field(W, X):
    return np.sin(X @ W[:, :3].T + W[:, 3]).sum(1) / np.sqrt(len(W) / 2)


def example(order=5):
    """Vertices of the reference and of the moving surface, and their triangles."""
    S = icosphere(order)
    folds, own, bend = _waves(7, 40, 11), [_waves(11, 40, 13), _waves(13, 40, 13)], [_waves(100 + s, 8, 2.5) for s in (1, 2, 3)]
    X = apply(expm(np.array([0.35, -0.5, 0.3]), np.array([0.08, -0.05, 0.1])), S.V)
    for _ in range(10):
        X = X + 0.022 * np.stack([_field(W, X) for W in bend], 1)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    size = np.array([0.85, 1.15, 0.9])
    return [50 * (1 - 0.11 * np.tanh(1.2 * (_field(folds, P) + 0.25 * _field(o, P))))[:, None] * size * S.V for P, o in zip((S.V, X), own)], S.F
