"""Block similarities over several feature channels, with channel weights. Each returns residuals r, whose sum of squares is
minimised, and a score between 0 and 1 of each block. The same functions serve both engines: xp is torch or jax.numpy."""
from .arrays import library, like

EPS = 1e-12


def _prep(a, b, mask, weights):
    if a.ndim == mask.ndim:
        a, b = a[..., None], b[..., None]
    w = library(a).ones_like(a[(0,) * (a.ndim - 1)]) if weights is None else like(weights, a)
    return library(a), a, b, mask[..., None] * library(a).ones_like(a[..., :1]), w / w.sum()


def _center(x, m):
    x = (x - (m * x).sum(-2, keepdims=True) / m.sum(-2, keepdims=True).clip(min=1)) * m
    return x, library(x).linalg.norm(x, axis=-2, keepdims=True)


def _norm(x, m):
    x, n = _center(x, m)
    return x / n.clip(min=EPS)


def _flat(r):
    return r.reshape(*r.shape[:-2], -1)


def cc(a, b, mask, weights=None):
    """Correlation: the score is 1 - |r|²/2, clamped at 0."""
    xp, a, b, m, w = _prep(a, b, mask, weights)
    r = _flat((_norm(a, m) - _norm(b, m)) * xp.sqrt(w))
    return r, (1 - 0.5 * (r ** 2).sum(-1)).clip(min=0)


def cc2(a, b, mask, weights=None):
    """Squared correlation: the contrast of each channel may be inverted."""
    xp, a, b, m, w = _prep(a, b, mask, weights)
    a, b = _norm(a, m), _norm(b, m)
    r = _flat((a - xp.where((a * b).sum(-2, keepdims=True) < 0, -1.0, 1.0) * b) * xp.sqrt(w))
    return r, (1 - 0.5 * (r ** 2).sum(-1)) ** 2


def mse(a, b, mask, weights=None):
    """Squared differences: the score is exp(-mean squared difference / variance of a)."""
    xp, a, b, m, w = _prep(a, b, mask, weights)
    r = _flat((a - b) * m * xp.sqrt(w))
    q = m.sum((-2, -1)).clip(min=1)
    var = ((_center(a, m)[1] ** 2)[..., 0, :] * w).sum(-1) / q
    return r, xp.exp(-(r ** 2).sum(-1) / q / var.clip(min=EPS))


METRICS = dict(cc=cc, cc2=cc2, mse=mse)
